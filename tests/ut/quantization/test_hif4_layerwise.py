# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.quantization import hif4_active, hif4_format
from vllm_ascend.quantization.hif4_format import (
    dequantize_hif4_linear_into,
    dequantize_hif4_weight,
    dequantize_hif4_weight_stack,
)
from vllm_ascend.quantization.hif4_workspace import HiF4Workspace, get_hif4_workspace
from vllm_ascend.quantization.methods.w4a4 import w4a4_hifp4 as schemes


def _param(tensor):
    return torch.nn.Parameter(tensor, requires_grad=False)


def _packed(shape, seed):
    return torch.randint(0, 256, shape, generator=torch.Generator().manual_seed(seed), dtype=torch.uint8)


def _scales(shape):
    # Includes valid NaN scale bit containers; never normalize these floats.
    return torch.full(shape, 0x7FFF5FC0, dtype=torch.int32).view(torch.float32)


@pytest.fixture
def runtime(monkeypatch):
    pools = {}
    state = SimpleNamespace(locked=False)
    monkeypatch.setattr(
        schemes,
        "get_ascend_config",
        lambda: SimpleNamespace(quantization_simulation_config=SimpleNamespace(hif4_weights=True)),
    )

    def workspace(device, role):
        key = (device, role)
        if key not in pools:
            pools[key] = HiF4Workspace(device)
        return pools[key], state.locked

    monkeypatch.setattr(schemes, "get_hif4_workspace", workspace)
    return pools, state


def _linear(rows=5, seed=13):
    layer = torch.nn.Module()
    layer.weight = _param(_packed((rows, 64), seed))
    layer.weight_scale = _param(_scales((rows, 2)))
    return layer


@pytest.mark.parametrize("projection", ["gate_up_proj", "down_proj"])
def test_a3_shared_projection_decodes_once(runtime, monkeypatch, projection):
    pools, state = runtime
    config = SimpleNamespace(hif4_weights=True, mxfp8_linear=True)
    monkeypatch.setattr(schemes, "get_ascend_config", lambda: SimpleNamespace(quantization_simulation_config=config))
    scheme = schemes.AscendW4A4HiF4PseudoQuantLinearMethod()
    layer = _linear()
    layer.prefix = f"language_model.model.layers.1.block_sparse_moe.shared_experts.{projection}"
    expected = dequantize_hif4_weight(layer.weight, layer.weight_scale)
    calls = []

    decode = hif4_active._A3TileDecoder.__call__

    def record(self, weight, scale, **kwargs):
        calls.append((id(self), weight.shape[0]))
        return decode(self, weight, scale, **kwargs)

    monkeypatch.setattr(hif4_format, "HIF4_DECODE_TILE_ELEMENTS", 2 * 128)
    monkeypatch.setattr(hif4_active._A3TileDecoder, "__call__", record)
    scheme.process_weights_after_loading(layer)
    first = layer.weight
    assert first.dtype == torch.bfloat16 and not first.requires_grad
    assert set(dict(layer.named_parameters())) == {"weight"}
    assert not hasattr(layer, "weight_scale")
    assert torch.equal(first.view(torch.int16), expected.view(torch.int16))
    state.locked = True
    scheme.process_weights_after_loading(layer)
    for tokens in (0, 1, 22, 1):
        x = torch.randn(tokens, 128).bfloat16()
        bias = torch.randn(5).bfloat16() if tokens == 1 else None
        actual = scheme.apply(layer, x, bias)
        assert torch.equal(actual.view(torch.int16), F.linear(x, expected, bias).view(torch.int16))
    assert layer.weight is first and not pools
    assert [rows for _, rows in calls] == [2, 2, 1]
    assert len({decoder for decoder, _ in calls}) == 1


@pytest.mark.parametrize(
    "a3, suffix",
    [
        (False, "block_sparse_moe.shared_experts.gate_up_proj"),
        (False, "block_sparse_moe.shared_experts.down_proj"),
        (True, "block_sparse_moe.experts.0.down_proj"),
        (True, "block_sparse_moe.shared_experts.down_proj_extra"),
        (True, "mlp.gate_up_proj"),
    ],
)
def test_only_a3_shared_projections_leave_packed_path(runtime, monkeypatch, a3, suffix):
    pools, _ = runtime

    def forbidden(*args, **kwargs):
        raise AssertionError("Only A3 resident shared projections may construct lookup tables")

    monkeypatch.setattr(hif4_active, "_A3TileDecoder", forbidden)
    config = SimpleNamespace(hif4_weights=True, mxfp8_linear=a3)
    monkeypatch.setattr(schemes, "get_ascend_config", lambda: SimpleNamespace(quantization_simulation_config=config))
    scheme = schemes.AscendW4A4HiF4PseudoQuantLinearMethod()
    layer = _linear()
    layer.prefix = "language_model.model.layers.1." + suffix
    weight, scale = layer.weight, layer.weight_scale
    scheme.process_weights_after_loading(layer)
    x = torch.randn(1, 128).bfloat16()
    actual = scheme.apply(layer, x)
    assert layer.weight is weight and layer.weight_scale is scale
    assert pools[(weight.device, "linear")].buffers
    assert torch.equal(actual, F.linear(x, dequantize_hif4_weight(weight, scale)))


def test_a3_shared_decode_failure_keeps_original_parameters(runtime, monkeypatch):
    config = SimpleNamespace(hif4_weights=True, mxfp8_linear=True)
    monkeypatch.setattr(schemes, "get_ascend_config", lambda: SimpleNamespace(quantization_simulation_config=config))
    scheme = schemes.AscendW4A4HiF4PseudoQuantLinearMethod()
    layer = _linear()
    layer.prefix = "model.layers.1.block_sparse_moe.shared_experts.down_proj"
    weight, scale = layer.weight, layer.weight_scale

    decode = hif4_active._A3TileDecoder.__call__

    def fail_second_tile(self, tile, fields, **kwargs):
        if tile.storage_offset() != 0:
            raise RuntimeError("injected shared decode failure")
        return decode(self, tile, fields, **kwargs)

    monkeypatch.setattr(hif4_format, "HIF4_DECODE_TILE_ELEMENTS", 2 * 128)
    monkeypatch.setattr(hif4_active._A3TileDecoder, "__call__", fail_second_tile)
    with pytest.raises(RuntimeError, match="injected shared"):
        scheme.process_weights_after_loading(layer)
    assert layer.weight is weight and layer.weight_scale is scale


def _moe(seed=17):
    layer = torch.nn.Module()
    layer.w13_weight = _param(_packed((2, 128, 32), seed))
    layer.w2_weight = _param(_packed((2, 64, 32), seed + 1))
    layer.w13_weight_scale = _param(_scales((2, 128, 1)))
    layer.w2_weight_scale = _param(_scales((2, 64, 1)))
    layer.layer_marker = object()
    return layer


class _ReferenceMoE:
    def __init__(self):
        self.pointers = []
        self.fail = False

    def apply(self, *, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.bfloat16
        assert layer.w13_weight.is_contiguous() and layer.w2_weight.is_contiguous()
        self.pointers.append((layer.w13_weight.data_ptr(), layer.w2_weight.data_ptr()))
        if self.fail:
            raise RuntimeError("injected MoE failure")
        result = torch.zeros_like(x)
        for token in range(x.shape[0]):
            for slot in range(topk_ids.shape[1]):
                expert = int(topk_ids[token, slot])
                gate, up = (x[token] @ layer.w13_weight[expert]).chunk(2)
                result[token] += ((F.silu(gate) * up) @ layer.w2_weight[expert]) * topk_weights[token, slot]
        if shared_experts is not None:
            result += shared_experts(shared_experts_input)
        return result


def _eager_reference(layer, x, ids, weights):
    # Independent layout/use: original [out,in] matrices via F.linear.
    w13 = torch.stack([dequantize_hif4_weight(w, s) for w, s in zip(layer.w13_weight, layer.w13_weight_scale)])
    w2 = torch.stack([dequantize_hif4_weight(w, s) for w, s in zip(layer.w2_weight, layer.w2_weight_scale)])
    result = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            gate, up = F.linear(x[t], w13[e]).chunk(2)
            result[t] += F.linear(F.silu(gate) * up, w2[e]) * weights[t, j]
    return result


def test_linear_reuses_storage_across_layers_and_keeps_packed_parameters(runtime):
    pools, state = runtime
    scheme = schemes.AscendW4A4HiF4PseudoQuantLinearMethod()
    layers = [_linear(5, 1), _linear(260, 2)]
    originals = [(layer.weight, layer.weight.clone(), layer.weight_scale.view(torch.int32).clone()) for layer in layers]
    for layer in layers:
        scheme.process_weights_after_loading(layer)
    assert all(not pool.buffers for pool in pools.values())  # no BF16 allocation while loading
    x = torch.randn(3, 128, generator=torch.Generator().manual_seed(5)).bfloat16() / 32
    pointer = None
    for i in [0, 1, 0, 1]:
        layer = layers[i]
        expected = F.linear(x, dequantize_hif4_weight(layer.weight, layer.weight_scale))
        torch.testing.assert_close(scheme.apply(layer, x), expected, rtol=0, atol=0)
        pool = pools[(x.device, "linear")]
        pointer = pointer or pool.buffers[0].data_ptr()
        assert pool.buffers[0].data_ptr() == pointer
        state.locked = True
        original, packed, bits = originals[i]
        assert layer.weight is original and torch.equal(layer.weight, packed)
        assert torch.equal(layer.weight_scale.view(torch.int32), bits)
    assert pool.buffers[0].numel() == 260 * 128  # max layer, not sum of layers


@pytest.mark.parametrize("tokens", [0, 1, 4])
def test_moe_matches_resident_decode_reuses_buffers_and_recovers_after_exception(runtime, tokens):
    pools, state = runtime
    scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
    delegate = _ReferenceMoE()
    scheme._bf16_method = delegate
    layers = [_moe(3), _moe(11)]
    snapshots = [
        {
            k: (p, p.detach().view(torch.int32).clone() if "scale" in k else p.clone())
            for k, p in layer.named_parameters()
        }
        for layer in layers
    ]
    for layer in layers:
        scheme.process_weights_after_loading(layer)
    assert all(not pool.buffers for pool in pools.values())
    x = (torch.randn(tokens, 64, generator=torch.Generator().manual_seed(19)) / 64).bfloat16()
    ids = torch.tensor([[0, 1]]).repeat(tokens, 1)
    weights = torch.full((tokens, 2), 0.5)
    for layer in [layers[0], layers[1], layers[0]]:
        result = scheme.apply(layer, x, weights, ids, None, None)
        torch.testing.assert_close(result, _eager_reference(layer, x, ids, weights), rtol=0, atol=0)
        state.locked = True
    delegate.fail = True
    with pytest.raises(RuntimeError, match="injected"):
        scheme.apply(layers[1], x, weights, ids, None, None)
    delegate.fail = False
    torch.testing.assert_close(
        scheme.apply(layers[0], x, weights, ids, None, None),
        _eager_reference(layers[0], x, ids, weights),
        rtol=0,
        atol=0,
    )
    assert len(set(delegate.pointers)) == 1
    for layer, snapshot in zip(layers, snapshots):
        assert set(dict(layer.named_parameters())) == set(snapshot)
        for key, (parameter, data) in snapshot.items():
            assert getattr(layer, key) is parameter
            actual = parameter.view(torch.int32) if "scale" in key else parameter
            assert torch.equal(actual, data)


def test_shared_linear_nested_in_moe_uses_independent_scratch(runtime):
    scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
    scheme._bf16_method = _ReferenceMoE()
    layer = _moe()
    linear = schemes.AscendW4A4HiF4PseudoQuantLinearMethod()
    shared = torch.nn.Module()
    shared.weight = _param(_packed((64, 32), 29))
    shared.weight_scale = _param(_scales((64, 1)))
    scheme.process_weights_after_loading(layer)
    linear.process_weights_after_loading(shared)
    x = torch.full((1, 64), 0.015625, dtype=torch.bfloat16)
    ids, weights = torch.zeros((1, 1), dtype=torch.int64), torch.ones((1, 1))
    result = scheme.apply(layer, x, weights, ids, lambda t: linear.apply(shared, t), x)
    expected = _eager_reference(layer, x, ids, weights) + F.linear(
        x, dequantize_hif4_weight(shared.weight, shared.weight_scale)
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    pools, _ = runtime
    assert pools[(x.device, "moe")].buffers[0].data_ptr() != pools[(x.device, "linear")].buffers[0].data_ptr()


def test_workspace_bounds_lock_and_exception_release():
    pool = HiF4Workspace(torch.device("cpu"))
    pool.reserve(((8, 16),), locked=False)
    with pytest.raises(RuntimeError, match="warmed up"), pool.lease(((8, 16),), locked=True):
        pass
    with (
        pool.lease(((8, 16),), locked=False),
        pytest.raises(RuntimeError, match="Overlapping"),
        pool.lease(((1, 16),), locked=False),
    ):
        pass
    with pytest.raises(RuntimeError, match="cannot grow"):
        pool.reserve(((16, 16),), locked=False)
    with pytest.raises(RuntimeError, match="exceeds"), pool.lease(((16, 16),), locked=False):
        pass
    with pool.lease(((1, 16),), locked=True) as (small,):
        assert small.shape == (1, 16)


def test_stream_event_orders_reuse_without_host_synchronization(monkeypatch):
    calls: list[tuple[object, ...]] = []

    class Event:
        def record(self, stream):
            calls.append(("record", stream, self))

    class Stream:
        def wait_event(self, event):
            calls.append(("wait", self, event))

    stream = Stream()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_stream=lambda device: stream, Event=Event, is_current_stream_capturing=lambda: False),
        raising=False,
    )
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: calls.append(("lifetime", stream)))
    pool = HiF4Workspace(torch.device("cpu"))
    pool.reserve(((8,),), locked=False)
    pool.buffers = (torch.empty(8, dtype=torch.bfloat16),)
    pool.device = SimpleNamespace(type="npu")
    with pool.lease(((8,),), locked=True):
        calls.append(("compute", stream))
    previous = pool._last_use
    stream = Stream()
    with pytest.raises(RuntimeError, match="compute failed"), pool.lease(((8,),), locked=True):
        calls.append(("compute", stream))
        raise RuntimeError("compute failed")
    assert calls[3] == ("wait", stream, previous)
    assert calls[-1][0] == "record" and pool._last_use is not previous


def test_decode_into_uses_destination_and_rejects_wrong_layout():
    packed, scales = _packed((2, 3, 32), 31), _scales((2, 3, 1))
    out = torch.empty((2, 64, 3), dtype=torch.bfloat16)
    result = dequantize_hif4_weight_stack(packed, scales, out=out)
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(result, dequantize_hif4_weight_stack(packed, scales), rtol=0, atol=0)
    with pytest.raises(ValueError, match="output buffer"):
        dequantize_hif4_weight_stack(packed, scales, out=out.float())
    with pytest.raises(ValueError, match="output buffer"):
        dequantize_hif4_linear_into(packed[0], scales[0], torch.empty(3, 64))


def test_pool_is_owned_by_the_real_worker_workspace_manager(monkeypatch):
    from vllm.v1.worker import workspace as worker_workspace

    manager = worker_workspace.WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(worker_workspace, "_manager", manager)
    pool, locked = get_hif4_workspace(torch.device("cpu"), "moe")
    pool.reserve(((2, 64, 128), (2, 64, 64)), locked=locked)
    with pool.lease(((2, 64, 128), (2, 64, 64)), locked=locked):
        pass
    manager.lock()
    same, locked = get_hif4_workspace(torch.device("cpu"), "moe")
    assert same is pool and locked
    with same.lease(((1, 64, 128), (1, 64, 64)), locked=locked) as buffers:
        assert buffers[0].data_ptr() == pool.buffers[0].data_ptr()
    monkeypatch.setattr(worker_workspace, "_manager", worker_workspace.WorkspaceManager(torch.device("cpu")))
    fresh, _ = get_hif4_workspace(torch.device("cpu"), "moe")
    assert fresh is not pool and not fresh.buffers


@pytest.mark.parametrize("failure", ["record", "wait"])
def test_event_failure_prevents_unsafe_reuse(monkeypatch, failure):
    def wait_event(event):
        raise RuntimeError("event waiting failed")

    stream = SimpleNamespace(wait_event=wait_event)

    class BadEvent:
        def record(self, stream):
            raise RuntimeError("event recording failed")

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_stream=lambda d: stream, Event=BadEvent, is_current_stream_capturing=lambda: False),
        raising=False,
    )
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)
    pool = HiF4Workspace(torch.device("cpu"))
    pool.reserve(((4,),), locked=False)
    pool.buffers = (torch.empty(4, dtype=torch.bfloat16),)
    pool.device = SimpleNamespace(type="npu")
    if failure == "wait":
        pool._last_use = object()
    with pytest.raises(RuntimeError, match="event (recording|waiting)"), pool.lease(((4,),), locked=True):
        pass
    with pytest.raises(RuntimeError, match="synchronization previously failed"), pool.lease(((4,),), locked=True):
        pass


def test_actual_bf16_delegate_reads_transient_nd_weights(runtime, monkeypatch):
    from vllm_ascend.ops.fused_moe import routed_experts

    # Exercise the production delegate's apply -> payload -> GMM hooks. Only
    # device communication/GMM are replaced by CPU implementations here.
    delegate = object.__new__(routed_experts.AscendUnquantizedFusedMoEMethod)
    delegate.moe = SimpleNamespace(has_bias=False)
    delegate._lora_routing = None
    layer = _moe(43)
    layer.ascend_expert_map = None
    layer.global_redundant_expert_num = 0
    layer.ascend_mc2_mask = None
    layer.apply_router_weight_on_input = False
    layer.ascend_pertoken_scale = None
    scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
    scheme._bf16_method = delegate
    scheme.process_weights_after_loading(layer)
    x = (torch.randn(2, 64, generator=torch.Generator().manual_seed(47)) / 32).bfloat16()
    ids, weights = torch.tensor([[0], [1]]), torch.ones(2, 1)

    def grouped_matmul(*, x, weight, **kwargs):
        assert weight[0].dtype == torch.bfloat16 and weight[0].is_contiguous()
        return [torch.stack([x[0][i] @ weight[0][i] for i in range(2)])]

    def fused_experts(*, fused_experts_input, quant_method):
        payload = fused_experts_input
        assert payload.topk_ids is ids and payload.topk_weights is weights
        assert payload.layer.layer_marker is layer.layer_marker
        assert layer.w13_weight.dtype == torch.uint8  # real module never swapped
        mlp = SimpleNamespace(
            layer=payload.layer,
            hidden_states=payload.hidden_states,
            need_trans=False,
            group_list=torch.tensor([1, 2]),
            group_list_type=0,
            lora_context=None,
            topk_scales=None,
        )
        gate, up = quant_method.apply_gmm1(mlp).chunk(2, dim=-1)
        activations, scales = quant_method.apply_act_quant(mlp, F.silu(gate) * up)
        return quant_method.apply_gmm2(mlp, activations, scales)

    monkeypatch.setattr(routed_experts.torch_npu, "npu_grouped_matmul", grouped_matmul, raising=False)
    monkeypatch.setattr(
        routed_experts, "_EXTRA_CTX", SimpleNamespace(moe_comm_method=SimpleNamespace(fused_experts=fused_experts))
    )
    actual = scheme.apply(layer, x, weights, ids, None, None)
    torch.testing.assert_close(actual, _eager_reference(layer, x, ids, weights), rtol=0, atol=0)
