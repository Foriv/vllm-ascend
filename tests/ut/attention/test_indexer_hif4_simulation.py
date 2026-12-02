# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu

from vllm_ascend.attention import indexer as indexer_module
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadImpl
from vllm_ascend.device.device_op import A5DeviceAdaptor
from vllm_ascend.quantization.hif4_activation import (
    decode_hif4_pages,
    fake_quant_hif4_activation,
    pack_hif4_key,
    unpack_hif4_key,
)


def _backend():
    backend = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    torch.nn.Module.__init__(backend)
    backend.simulate_hif4 = True
    backend.enable_sparse_li_c8 = False
    backend.enable_sparse_li_c4 = False
    backend.head_dim = 128
    backend.q_hadamard = torch.eye(128, dtype=torch.bfloat16)
    backend.use_pcp = False
    return backend


def _values():
    x = torch.zeros(2, 1, 128, dtype=torch.bfloat16)
    x[..., 3], x[..., 9], x[..., 12] = -2.5, 3, -2.375
    x[..., 13], x[..., 57], x[..., 62] = -5, 4.5, 8.75
    return x


def _cache(pages, page_size):
    return tuple(torch.zeros(pages, page_size, 1, width, dtype=torch.uint8) for width in (64, 8))


def test_offload_bf16_selector_decodes_only_visible_pages(monkeypatch):
    physical = torch.randn(4, 128, 1, 128, dtype=torch.bfloat16)
    indexer = _backend()
    indexer.k_cache = SimpleNamespace(kv_cache=pack_hif4_key(physical))
    metadata = SimpleNamespace(
        copy_sfa_pool_entries=torch.tensor([0]),
        num_decode_tokens=1,
        lim_request_state=None,
        copy_sfa_prefix_lens=torch.tensor([1]),
        copy_sfa_seq_lens=torch.tensor([129]),
        copy_sfa_cache_tokens=None,
        copy_sfa_query_ends=None,
        copy_sfa_reuse_logical_lens=None,
    )
    selector = Mock(_copy_sfa_metadata=metadata, lim_key_scale=None, lim_query_scale=None)
    for name in ("lim_topk_src", "lim_topk_dst", "lim_topk_misses", "lim_miss_src", "lim_miss_dst", "lim_misses"):
        setattr(selector, name, torch.zeros(1, 1, dtype=torch.int32))
    op = Mock()
    monkeypatch.setattr(torch.ops._C_ascend, "npu_fused_lightning_indexer_manage", op, raising=False)
    table = torch.tensor([[3, 1, -1]], dtype=torch.int32)
    query = _values()[:1]
    for length in (129, 1):
        metadata.copy_sfa_seq_lens.fill_(length)
        AscendSFAKVOffloadImpl._lim_select(
            selector, query, torch.ones(1, 1), indexer, SimpleNamespace(block_table=table)
        )
        dummy_scales, decoded, compact = op.call_args.args[3:6]
        visible = (length + 127) // 128
        assert decoded.shape == (visible, 128, 1, 128)
        assert dummy_scales.shape == decoded.shape[:3]
        ids = table[0, :visible].long()
        torch.testing.assert_close(
            decoded[compact[0, :visible].long()], fake_quant_hif4_activation(physical[ids]), rtol=0, atol=0
        )
    assert table.tolist() == [[3, 1, -1]]


def test_simulated_q_and_decoded_k_match_original_roundtrip():
    backend = _backend()
    x = _values()
    weights = torch.tensor([[1.0], [2.0]])
    backend._project_q = Mock(return_value=x)
    backend._project_k = Mock(return_value=(x, weights))
    q, q_scale, q_shape = backend._forward_q(x, x, x, x)
    k, k_scale, returned_weights = backend.forward_k(x, x, x)
    torch.testing.assert_close(q, fake_quant_hif4_activation(x), rtol=0, atol=0)
    torch.testing.assert_close(unpack_hif4_key(k, k_scale), q, rtol=0, atol=0)
    assert q[0, 0, 9] == 3.125 and q[0, 0, 12] == -2.5
    assert q_scale is q_shape is None
    assert k.dtype == k_scale.dtype == torch.uint8
    assert returned_weights is weights and q.dtype == torch.bfloat16


def test_simulation_disables_native_fast_paths():
    backend = _backend()
    backend._can_fuse_k_cache = Mock(side_effect=AssertionError("native quant cache must not be used"))
    backend._q_stream = object()
    backend._use_fused_cache_store = True
    paths = backend._select_execution_paths(_values(), SimpleNamespace(num_actual_tokens=2), True)
    assert paths == (None, False, False)


def test_shared_topk_still_writes_simulated_k(monkeypatch):
    backend = _backend()
    x = _values()
    backend._project_k = Mock(return_value=(x, torch.ones(2, 1)))
    backend._project_q = Mock(side_effect=AssertionError("shared top-k must not project Q"))
    cache = _cache(1, 4)
    backend.k_cache = SimpleNamespace(kv_cache=cache)

    def scatter(destination, slots, updates):
        destination[slots.flatten().long()] = updates

    monkeypatch.setattr(indexer_module.DeviceOperator, "scatter_cache", scatter)
    metadata = SimpleNamespace(
        cos=x,
        sin=x,
        slot_mapping=torch.tensor([0, 3]),
        cache_scatter_indices=None,
        num_actual_tokens=2,
    )
    assert backend.forward(x, x, x, metadata, compute_topk=False) is None
    decoded = unpack_hif4_key(*cache)
    torch.testing.assert_close(decoded.view(4, 128)[[0, 3]], fake_quant_hif4_activation(x).view(2, 128))
    for component in cache:
        assert torch.count_nonzero(component[0, [1, 2]]) == 0


def test_disabled_simulation_preserves_bf16_path():
    backend = _backend()
    backend.simulate_hif4 = False
    x = _values()
    weights = torch.ones(2, 1)
    backend._project_q = Mock(return_value=x)
    backend._project_k = Mock(return_value=(x, weights))
    q, _, _ = backend._forward_q(x, x, x, x)
    k, _, _ = backend.forward_k(x, x, x)
    assert q is x and k is x


def test_simulation_cache_spec_is_packed_independent_of_main_fp8(monkeypatch):
    backend = _backend()
    backend.customize_spec = Mock(side_effect=lambda source, **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(indexer_module, "enable_sfa_dcp_replicated_indexer", lambda _: False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
    )
    spec = backend._build_cache_spec(object(), config)
    assert spec.dtype == spec.scale_dtype == torch.uint8 and spec.head_size == 64
    assert spec.scale_dim == 8 and backend.num_cache_tensors == 2
    assert not spec.cache_sparse_li_c4 and not spec.cache_sparse_li_c8
    assert config.cache_config.cache_dtype == "fp8"


def test_hadamard_is_applied_once_before_reused_quantization():
    backend = _backend()
    # A nonidentity involution detects both a missing and a repeated rotation.
    backend.q_hadamard = torch.eye(128, dtype=torch.bfloat16).flip(0)
    x = _values()
    backend._project_q = Mock(return_value=x)
    backend._project_k = Mock(return_value=(x, torch.ones(2, 1)))
    expected = fake_quant_hif4_activation(x @ backend.q_hadamard)
    q, _, _ = backend._forward_q(x, x, x, x)
    k, scales, _ = backend.forward_k(x, x, x)
    torch.testing.assert_close(q, expected, rtol=0, atol=0)
    torch.testing.assert_close(unpack_hif4_key(k, scales), expected, rtol=0, atol=0)
    assert not torch.equal(expected, fake_quant_hif4_activation(x))


def test_prefill_and_decode_reach_bf16_li_with_simulated_history(monkeypatch):
    backend = _backend()
    backend.topk_tokens = 2
    backend._sharded_dcp = False
    backend.use_torch_npu_lightning_indexer = True
    backend.wk_weights_proj = Mock()
    backend.wq_b = Mock()
    cache = _cache(5, 2)
    backend.k_cache = SimpleNamespace(kv_cache=cache)
    captured = []

    def scatter(destination, slots, updates):
        destination[slots.flatten().long()] = updates

    def lightning_indexer(**kwargs):
        # CPU reference for one request, including the paged read and causal mask.
        captured.append({**kwargs, "query": kwargs["query"].clone(), "key": kwargs["key"].clone()})
        length = int(kwargs["actual_seq_lengths_key"][0])
        key = kwargs["key"][kwargs["block_table"][0].long()].reshape(-1, 128)[:length]
        scores = (kwargs["query"].float() @ key.float().T).relu()
        scores = (scores * kwargs["weights"].float().unsqueeze(-1)).sum(1)
        scores = scores.masked_fill(
            torch.ones_like(scores, dtype=torch.bool).triu(length - scores.size(0) + 1), -torch.inf
        )
        return scores.topk(kwargs["sparse_count"]).indices.int().unsqueeze(1), None

    monkeypatch.setattr(indexer_module.DeviceOperator, "scatter_cache", staticmethod(scatter))
    monkeypatch.setattr(
        indexer_module.DeviceOperator,
        "indexer_select_post_process",
        staticmethod(A5DeviceAdaptor.indexer_select_post_process),
    )
    monkeypatch.setattr(torch_npu, "npu_lightning_indexer", lightning_indexer, raising=False)

    prefill_k = _values()
    decode_k = _values()[:1] * 2
    history = []
    for keys, slots, key_len in ((prefill_k, [6, 7], 2), (decode_k, [2], 3), (decode_k * 2, [3], 4)):
        tokens = keys.shape[0]
        query = keys.repeat(1, 32, 1)
        weights = torch.ones(tokens, 32, dtype=torch.bfloat16)
        hidden = torch.zeros(tokens, 128, dtype=torch.bfloat16)
        backend._project_k = Mock(return_value=(keys, weights))
        backend._project_q = Mock(return_value=query)
        metadata = SimpleNamespace(
            cos=hidden,
            sin=hidden,
            slot_mapping=torch.tensor(slots),
            cache_scatter_indices=None,
            num_actual_tokens=tokens,
            kv_gather_block_ids=None,
            actual_seq_lengths_query=torch.tensor([tokens], dtype=torch.int32),
            actual_seq_lengths_key=torch.tensor([key_len], dtype=torch.int32),
            block_table=torch.tensor([[3, 1, -1]], dtype=torch.int32),
        )
        indices = backend.forward(hidden, hidden, hidden, metadata)
        assert indices.shape == (tokens, 1, 2) and indices.dtype == torch.int32
        torch.testing.assert_close(captured[-1]["query"], fake_quant_hif4_activation(query), rtol=0, atol=0)
        assert captured[-1]["query"].dtype == captured[-1]["key"].dtype == torch.bfloat16
        assert captured[-1]["layout_query"] == "TND" and captured[-1]["layout_key"] == "PA_BSND"
        assert captured[-1]["sparse_mode"] == 3
        history.append(fake_quant_hif4_activation(keys))
        logical = captured[-1]["key"][captured[-1]["block_table"][0].long()].reshape(-1, 1, 128)[:key_len]
        reference = torch.cat(history)
        torch.testing.assert_close(logical, reference, rtol=0, atol=0)
        torch.testing.assert_close(metadata.block_table, torch.tensor([[3, 1, -1]], dtype=torch.int32))
        if tokens == 1:
            scores = (fake_quant_hif4_activation(query).float() @ reference[:, 0].float().T).relu().sum(1)
            torch.testing.assert_close(indices[:, 0], scores.topk(2).indices.int())


def test_shared_and_padded_pages_preserve_request_mapping():
    keys = torch.randn(5, 4, 1, 128, generator=torch.Generator().manual_seed(12)).bfloat16()
    packed, scales = pack_hif4_key(keys)
    table = torch.tensor([[4, 2, -1], [4, 0, 999], [-1, -1, -1]], dtype=torch.int32)
    decoded, compact = decode_hif4_pages(packed, scales, table, torch.tensor([7, 4, 0]))
    assert decoded.size(0) == 2
    assert compact[0, 0] == compact[1, 0]
    torch.testing.assert_close(decoded[compact[0, :2].long()], fake_quant_hif4_activation(keys[[4, 2]]), rtol=0, atol=0)


def test_packed_key_bytes_and_scale_field_order():
    # EA=1, EB=1 for the second octet, EC=1 for the fourth quartet.
    key = torch.zeros(1, 64, dtype=torch.bfloat16)
    key[0, :2] = torch.tensor([0.25, -0.5])
    key[0, 12] = 7
    packed, scales = pack_hif4_key(key)
    assert scales.tolist() == [[0xC0, 0x02, 0x08, 0x00]]
    assert packed[0, 0] == 0xA1 and packed[0, 6] == 0x07
    torch.testing.assert_close(unpack_hif4_key(packed, scales), fake_quant_hif4_activation(key), rtol=0, atol=0)


@pytest.mark.parametrize("factor", [2.0**-50, 0.03125, 1.0, 4096.0, 2.0**20])
def test_packed_key_matches_unchanged_reference(factor):
    x = (torch.randn(5, 7, 256, generator=torch.Generator().manual_seed(5)) * factor).bfloat16().transpose(0, 1)
    decoded = unpack_hif4_key(*pack_hif4_key(x))
    torch.testing.assert_close(decoded, fake_quant_hif4_activation(x), rtol=0, atol=0)


def test_strided_page_write_skips_padding_and_keeps_scale_plane(monkeypatch):
    backend = _backend()
    backing = torch.zeros(3, 144, dtype=torch.uint8)
    data = backing[:, :128].view(3, 2, 1, 64)
    scales = backing[:, 128:].view(3, 2, 1, 8)
    backend.k_cache = SimpleNamespace(kv_cache=(data, scales))

    def scatter(destination, page_and_row, updates):
        destination[page_and_row[:, 0], page_and_row[:, 1]] = updates

    monkeypatch.setattr(indexer_module.DeviceOperator, "scatter_cache", staticmethod(scatter))
    keys = _values()
    backend.write_cache(*pack_hif4_key(keys), torch.tensor([2, -1]), torch.tensor([[1, 0], [-1, 1]]))
    torch.testing.assert_close(unpack_hif4_key(data[1, :1], scales[1, :1]), fake_quant_hif4_activation(keys[:1]))
    assert torch.count_nonzero(backing[[0, 2]]) == 0


@pytest.mark.parametrize("strided", [False, True])
def test_cache_slot_reuse_updates_both_planes_and_preserves_other_tokens(monkeypatch, strided):
    backend = _backend()
    if strided:
        backing = torch.full((3, 144), 17, dtype=torch.uint8)
        cache = (backing[:, :128].view(3, 2, 1, 64), backing[:, 128:].view(3, 2, 1, 8))
    else:
        cache = _cache(3, 2)
    backend.k_cache = SimpleNamespace(kv_cache=cache)

    def scatter(destination, slots, updates):
        if strided:
            destination[slots[:, 0], slots[:, 1]] = updates
        else:
            destination[slots.flatten().long()] = updates

    monkeypatch.setattr(indexer_module.DeviceOperator, "scatter_cache", staticmethod(scatter))
    generator = torch.Generator().manual_seed(61)
    keys = torch.randn(2, 1, 128, generator=generator).bfloat16()
    for step, amplitude in enumerate((1, 64, 0.03125)):
        before = tuple(component.clone() for component in cache)
        values = keys * amplitude
        slots = torch.tensor([2, -1 if step else 5])
        scatter_ids = torch.stack((slots // 2, slots % 2), dim=-1) if strided else None
        codes, scales = pack_hif4_key(values)
        backend.write_cache(codes, scales, slots, scatter_ids)
        for plane, update, previous in zip(cache, (codes, scales), before):
            expected = previous.clone()
            for token, slot in enumerate(slots.tolist()):
                if slot >= 0:
                    expected[slot // 2, slot % 2] = update[token]
            assert torch.equal(plane, expected)
        torch.testing.assert_close(
            unpack_hif4_key(cache[0][1, :1], cache[1][1, :1]),
            fake_quant_hif4_activation(values[:1]),
            rtol=0,
            atol=0,
        )


def test_all_padding_slots_do_not_call_scatter(monkeypatch):
    backend = _backend()
    cache = _cache(2, 2)
    backend.k_cache = SimpleNamespace(kv_cache=cache)
    forbidden = Mock(side_effect=AssertionError("Padding must never write either cache plane"))
    monkeypatch.setattr(indexer_module.DeviceOperator, "scatter_cache", forbidden)
    backend.write_cache(*pack_hif4_key(_values()), torch.tensor([-1, -1]))
    forbidden.assert_not_called()
    assert all(torch.count_nonzero(plane) == 0 for plane in cache)


def test_dense_hadamard_precedes_quantization_and_history_is_not_requantized(monkeypatch):
    backend = _backend()
    hadamard = torch.ones(1, 1)
    for _ in range(7):
        hadamard = torch.cat((torch.cat((hadamard, hadamard), 1), torch.cat((hadamard, -hadamard), 1)), 0)
    backend.q_hadamard = (hadamard / 128**0.5).bfloat16()
    generator = torch.Generator().manual_seed(67)
    q_input = torch.randn(3, 32, 128, generator=generator).bfloat16()
    k_input = torch.randn(3, 1, 128, generator=generator).bfloat16()
    weights = torch.rand(3, 32, generator=generator).bfloat16()
    backend._project_q = Mock(return_value=q_input)
    backend._project_k = Mock(return_value=(k_input, weights))
    q, _, _ = backend._forward_q(q_input, q_input, q_input, q_input)
    codes, scales, _ = backend.forward_k(k_input, k_input, k_input)
    expected_q = fake_quant_hif4_activation(q_input @ backend.q_hadamard)
    expected_k = fake_quant_hif4_activation(k_input @ backend.q_hadamard)
    torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
    torch.testing.assert_close(unpack_hif4_key(codes, scales), expected_k, rtol=0, atol=0)
    assert not torch.equal(expected_q, fake_quant_hif4_activation(q_input) @ backend.q_hadamard)
    before = codes.clone(), scales.clone()
    decoded, table = decode_hif4_pages(codes.unsqueeze(0), scales.unsqueeze(0), torch.tensor([[0]]), torch.tensor([3]))
    actual_scores = (q.float() @ decoded[table[0]].reshape(3, 128).float().T).relu()
    reference_scores = (expected_q.float() @ expected_k[:, 0].float().T).relu()
    torch.testing.assert_close(actual_scores, reference_scores, rtol=0, atol=0)
    assert torch.equal(codes, before[0]) and torch.equal(scales, before[1])
