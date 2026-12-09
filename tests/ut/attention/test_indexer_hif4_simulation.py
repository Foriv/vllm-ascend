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
    fake_quant_hif4_activation,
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
    return (torch.zeros(pages, page_size, 1, 128, dtype=torch.bfloat16),)


def _scatter_reference(destination, indices, updates):
    # ACLNN ignores negative/out-of-range coordinates; PyTorch indexing wraps
    # negatives instead. Mirror the operator contract, not Python indexing.
    for row, coordinates in enumerate(indices.tolist()):
        if all(0 <= value < destination.shape[axis] for axis, value in enumerate(coordinates)):
            destination[tuple(coordinates)] = updates[row]


@pytest.fixture(autouse=True)
def _mock_simulated_cache_scatter(monkeypatch):
    monkeypatch.setattr(torch_npu, "npu_scatter_nd_update_", _scatter_reference, raising=False)


def test_offload_bf16_selector_reuses_cache_and_page_table(monkeypatch):
    physical = torch.randn(4, 128, 1, 128, dtype=torch.bfloat16)
    indexer = _backend()
    indexer.k_cache = SimpleNamespace(kv_cache=(fake_quant_hif4_activation(physical),))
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
        dummy_scales, cached, passed_table = op.call_args.args[3:6]
        assert cached.data_ptr() == indexer.k_cache.kv_cache[0].data_ptr()
        assert dummy_scales.shape == cached.shape[:3]
        assert passed_table.data_ptr() == table.data_ptr()
        torch.testing.assert_close(cached, fake_quant_hif4_activation(physical), rtol=0, atol=0)
    assert table.tolist() == [[3, 1, -1]]


def test_simulated_q_and_k_match_original_roundtrip():
    backend = _backend()
    x = _values()
    weights = torch.tensor([[1.0], [2.0]])
    backend._project_q = Mock(return_value=x)
    backend._project_k = Mock(return_value=(x, weights))
    q, q_scale, q_shape = backend._forward_q(x, x, x, x)
    k, k_scale, returned_weights = backend.forward_k(x, x, x)
    torch.testing.assert_close(q, fake_quant_hif4_activation(x), rtol=0, atol=0)
    torch.testing.assert_close(k, q, rtol=0, atol=0)
    assert q[0, 0, 9] == 3.125 and q[0, 0, 12] == -2.5
    assert q_scale is q_shape is None
    assert k.dtype == torch.bfloat16 and k_scale is None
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

    metadata = SimpleNamespace(
        cos=x,
        sin=x,
        slot_mapping=torch.tensor([0, 3]),
        cache_scatter_indices=None,
        num_actual_tokens=2,
    )
    assert backend.forward(x, x, x, metadata, compute_topk=False) is None
    decoded = cache[0]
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


def test_simulation_cache_spec_is_bf16_independent_of_main_fp8(monkeypatch):
    backend = _backend()
    backend.customize_spec = Mock(side_effect=lambda source, **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(indexer_module, "enable_sfa_dcp_replicated_indexer", lambda _: False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
    )
    spec = backend._build_cache_spec(object(), config)
    assert spec.dtype == torch.bfloat16 and spec.head_size == 128
    assert spec.scale_dim == 0 and backend.num_cache_tensors == 1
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
    torch.testing.assert_close(k, expected, rtol=0, atol=0)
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

    def lightning_indexer(**kwargs):
        # CPU reference for one request, including the paged read and causal mask.
        captured.append(
            {
                **kwargs,
                "query": kwargs["query"].clone(),
                "key": kwargs["key"].clone(),
                "cache_address": kwargs["key"].data_ptr(),
            }
        )
        length = int(kwargs["actual_seq_lengths_key"][0])
        pages = (length + kwargs["key"].size(1) - 1) // kwargs["key"].size(1)
        key = kwargs["key"][kwargs["block_table"][0, :pages].long()].reshape(-1, 128)[:length]
        scores = (kwargs["query"].float() @ key.float().T).relu()
        scores = (scores * kwargs["weights"].float().unsqueeze(-1)).sum(1)
        scores = scores.masked_fill(
            torch.ones_like(scores, dtype=torch.bool).triu(length - scores.size(0) + 1), -torch.inf
        )
        return scores.topk(kwargs["sparse_count"]).indices.int().unsqueeze(1), None

    monkeypatch.setattr(
        indexer_module.DeviceOperator,
        "indexer_select_post_process",
        staticmethod(A5DeviceAdaptor.indexer_select_post_process),
    )
    monkeypatch.setattr(torch_npu, "npu_lightning_indexer", lightning_indexer, raising=False)

    prefill_k = _values()
    decode_k = _values()[:1] * 2
    history = []
    backend._simulate_hif4_tensor = Mock(wraps=backend._simulate_hif4_tensor)
    for step, (keys, slots, key_len) in enumerate(((prefill_k, [6, 7], 2), (decode_k, [2], 3), (decode_k * 2, [3], 4))):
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
        pages = (key_len + cache[0].size(1) - 1) // cache[0].size(1)
        logical = captured[-1]["key"][captured[-1]["block_table"][0, :pages].long()].reshape(-1, 1, 128)[:key_len]
        assert captured[-1]["block_table"] is metadata.block_table
        assert captured[-1]["cache_address"] == cache[0].data_ptr()
        assert backend._simulate_hif4_tensor.call_count == 2 * (step + 1)
        reference = torch.cat(history)
        torch.testing.assert_close(logical, reference, rtol=0, atol=0)
        torch.testing.assert_close(metadata.block_table, torch.tensor([[3, 1, -1]], dtype=torch.int32))
        if tokens == 1:
            scores = (fake_quant_hif4_activation(query).float() @ reference[:, 0].float().T).relu().sum(1)
            torch.testing.assert_close(indices[:, 0], scores.topk(2).indices.int())


def test_strided_bf16_page_write_skips_padding(monkeypatch):
    backend = _backend()
    backing = torch.zeros(3, 272, dtype=torch.bfloat16)
    data = backing[:, :256].view(3, 2, 1, 128)
    backend.k_cache = SimpleNamespace(kv_cache=(data,))

    keys = _values()
    backend.write_cache(fake_quant_hif4_activation(keys), None, torch.tensor([2, -1]), torch.tensor([[1, 0], [-1, 1]]))
    torch.testing.assert_close(data[1, :1], fake_quant_hif4_activation(keys[:1]))
    assert torch.count_nonzero(backing[[0, 2]]) == 0


@pytest.mark.parametrize("strided", [False, True])
def test_bf16_cache_slot_reuse_preserves_other_tokens(monkeypatch, strided):
    backend = _backend()
    if strided:
        backing = torch.full((3, 272), 17, dtype=torch.bfloat16)
        cache = (backing[:, :256].view(3, 2, 1, 128),)
    else:
        cache = _cache(3, 2)
    backend.k_cache = SimpleNamespace(kv_cache=cache)

    generator = torch.Generator().manual_seed(61)
    keys = torch.randn(2, 1, 128, generator=generator).bfloat16()
    for step, amplitude in enumerate((1, 64, 0.03125)):
        before = tuple(component.clone() for component in cache)
        values = keys * amplitude
        slots = torch.tensor([2, -1 if step else 5])
        scatter_ids = torch.stack((slots // 2, slots % 2), dim=-1) if strided else None
        restored = fake_quant_hif4_activation(values)
        backend.write_cache(restored, None, slots, scatter_ids)
        for plane, update, previous in zip(cache, (restored,), before):
            expected = previous.clone()
            for token, slot in enumerate(slots.tolist()):
                if slot >= 0:
                    expected[slot // 2, slot % 2] = update[token]
            assert torch.equal(plane, expected)
        torch.testing.assert_close(
            cache[0][1, :1],
            fake_quant_hif4_activation(values[:1]),
            rtol=0,
            atol=0,
        )


def test_all_padding_slots_preserve_cache_without_dynamic_filtering(monkeypatch):
    backend = _backend()
    cache = _cache(2, 2)
    backend.k_cache = SimpleNamespace(kv_cache=cache)
    restored = fake_quant_hif4_activation(_values())
    forbidden = Mock(side_effect=AssertionError("Cache writes must keep a static shape"))
    monkeypatch.setattr(torch.Tensor, "nonzero", forbidden)
    scatter = Mock(side_effect=_scatter_reference)
    monkeypatch.setattr(torch_npu, "npu_scatter_nd_update_", scatter)
    backend.write_cache(restored, None, torch.tensor([-1, -1]))
    scatter.assert_called_once()
    assert scatter.call_args.args[1].shape == (2, 1)
    assert all(torch.count_nonzero(plane) == 0 for plane in cache)


def test_strided_padding_coordinates_cannot_alias_live_slot_zero(monkeypatch):
    backend = _backend()
    backing = torch.full((3, 272), 17, dtype=torch.bfloat16)
    cache = backing[:, :256].view(3, 2, 1, 128)
    backend.k_cache = SimpleNamespace(kv_cache=(cache,))
    restored = fake_quant_hif4_activation(_values())
    # Even stale coordinates for a padding row must be masked by slot_mapping.
    scatter = Mock(side_effect=_scatter_reference)
    monkeypatch.setattr(torch_npu, "npu_scatter_nd_update_", scatter)
    backend.write_cache(restored, None, torch.tensor([0, -1]), torch.tensor([[0, 0], [0, 0]]))
    assert scatter.call_args.args[1].tolist() == [[0, 0], [-1, -1]]
    torch.testing.assert_close(cache[0, :1], restored[:1], rtol=0, atol=0)
    assert torch.all(backing[:, 256:] == 17)
    assert torch.all(cache[1:] == 17) and torch.all(cache[0, 1] == 17)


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
    restored_k, scale, _ = backend.forward_k(k_input, k_input, k_input)
    expected_q = fake_quant_hif4_activation(q_input @ backend.q_hadamard)
    expected_k = fake_quant_hif4_activation(k_input @ backend.q_hadamard)
    torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
    torch.testing.assert_close(restored_k, expected_k, rtol=0, atol=0)
    assert not torch.equal(expected_q, fake_quant_hif4_activation(q_input) @ backend.q_hadamard)
    assert scale is None
    cache = restored_k.unsqueeze(0)
    before = cache.clone()
    actual_scores = (q.float() @ cache[0].reshape(3, 128).float().T).relu()
    reference_scores = (expected_q.float() @ expected_k[:, 0].float().T).relu()
    torch.testing.assert_close(actual_scores, reference_scores, rtol=0, atol=0)
    assert torch.equal(cache, before)
