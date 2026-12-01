# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch_npu

from vllm_ascend.attention import indexer as indexer_module
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.device.device_op import A5DeviceAdaptor
from vllm_ascend.quantization.hif4_activation import fake_quant_hif4_activation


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


def test_simulated_q_and_k_keep_bf16_and_weights():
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
    assert q_scale is k_scale is q_shape is None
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
    cache = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
    backend.k_cache = SimpleNamespace(kv_cache=(cache,))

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
    torch.testing.assert_close(cache.view(4, 128)[[0, 3]], fake_quant_hif4_activation(x).view(2, 128))
    assert torch.count_nonzero(cache.view(4, 128)[[1, 2]]) == 0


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
    k, _, _ = backend.forward_k(x, x, x)
    torch.testing.assert_close(q, expected, rtol=0, atol=0)
    torch.testing.assert_close(k, expected, rtol=0, atol=0)
    assert not torch.equal(expected, fake_quant_hif4_activation(x))


def test_prefill_and_decode_reach_bf16_li_with_simulated_history(monkeypatch):
    backend = _backend()
    backend.topk_tokens = 2048
    backend._sharded_dcp = False
    backend.use_torch_npu_lightning_indexer = True
    backend.wk_weights_proj = Mock()
    backend.wq_b = Mock()
    cache = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
    backend.k_cache = SimpleNamespace(kv_cache=(cache,))
    captured = []

    def scatter(destination, slots, updates):
        destination[slots.flatten().long()] = updates

    def lightning_indexer(**kwargs):
        # Only this NPU entry is mocked. The production forward and the A5
        # adapter must pass already rounded BF16 Q and the real BF16 cache.
        captured.append({**kwargs, "query": kwargs["query"].clone(), "key": kwargs["key"].clone()})
        indices = torch.zeros(kwargs["query"].shape[0], 1, kwargs["sparse_count"], dtype=torch.int32)
        return indices, None

    monkeypatch.setattr(indexer_module.DeviceOperator, "scatter_cache", staticmethod(scatter))
    monkeypatch.setattr(
        indexer_module.DeviceOperator,
        "indexer_select_post_process",
        staticmethod(A5DeviceAdaptor.indexer_select_post_process),
    )
    monkeypatch.setattr(torch_npu, "npu_lightning_indexer", lightning_indexer, raising=False)

    prefill_k = _values()
    decode_k = _values()[:1] * 2
    for keys, slots, key_len in ((prefill_k, [0, 1], 2), (decode_k, [2], 3)):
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
            block_table=torch.tensor([[0]], dtype=torch.int32),
        )
        indices = backend.forward(hidden, hidden, hidden, metadata)
        assert indices.shape == (tokens, 1, 2048) and indices.dtype == torch.int32
        torch.testing.assert_close(captured[-1]["query"], fake_quant_hif4_activation(query), rtol=0, atol=0)
        assert captured[-1]["query"].dtype == captured[-1]["key"].dtype == torch.bfloat16
        assert captured[-1]["layout_query"] == "TND" and captured[-1]["layout_key"] == "PA_BSND"
        assert captured[-1]["sparse_mode"] == 3

    expected_history = torch.cat([fake_quant_hif4_activation(prefill_k), fake_quant_hif4_activation(decode_k)])
    torch.testing.assert_close(captured[1]["key"].view(4, 1, 128)[:3], expected_history, rtol=0, atol=0)
    torch.testing.assert_close(captured[0]["key"].view(4, 1, 128)[:2], expected_history[:2], rtol=0, atol=0)
