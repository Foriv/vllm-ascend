# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from vllm_ascend.quantization import hif4_active as active
from vllm_ascend.quantization.hif4_format import dequantize_hif4_weight_stack
from vllm_ascend.quantization.hif4_workspace import HiF4Workspace
from vllm_ascend.quantization.methods.w4a4 import w4a4_hifp4 as schemes


def _layer(experts=37):
    generator = torch.Generator().manual_seed(293)
    layer = SimpleNamespace(moe_config=SimpleNamespace(has_bias=False, ep_size=1))
    for name, shape in (("w13_weight", (experts, 256, 32)), ("w2_weight", (experts, 64, 64))):
        packed = torch.randint(256, shape, generator=generator, dtype=torch.uint8)
        bits = torch.randint(-(2**31), 2**31, (*shape[:2], shape[2] // 32), generator=generator, dtype=torch.int32)
        bits[::2, 0] = 0x7FFF5FC0  # NaN bit containers are legal scales.
        setattr(layer, name, packed)
        setattr(layer, name + "_scale", bits.view(torch.float32))
    return layer


@pytest.fixture
def simulation(monkeypatch):
    pools = {}
    config = SimpleNamespace(hif4_weights=True, hif4_active_experts=True)

    def get_pool(device, role):
        if role not in pools:
            pools[role] = HiF4Workspace(device)
        return pools[role], False

    monkeypatch.setattr(schemes, "get_ascend_config", lambda: SimpleNamespace(quantization_simulation_config=config))
    monkeypatch.setattr(schemes, "get_hif4_workspace", get_pool)
    monkeypatch.setattr(active, "get_hif4_workspace", get_pool)
    return config, pools


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("case", ["one", "repeated", "chunks", "all", "empty"])
def test_active_gmm_matches_routed_reference(simulation, monkeypatch, kind, case):
    _, pools = simulation
    layer = _layer()
    scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
    delegate = object.__new__(active.ActiveHiF4MoEMethod)
    delegate.decoder = active._HiF4TileDecoder(torch.device("cpu"), layer.w13_weight.shape[0])
    scheme._bf16_method = delegate
    scheme.process_weights_after_loading(layer)
    assert set(pools) == {"moe_active"}
    counts = torch.zeros(37, dtype=torch.int64)
    if case == "one":
        counts[36] = 1
    elif case == "repeated":
        counts[[0, 9, 36]] = torch.tensor([2, 4, 1])
    elif case == "chunks":
        counts[::2] = 1
    elif case == "all":
        counts[:] = 1
    inputs = SimpleNamespace(
        layer=layer, group_list=counts if kind else counts.cumsum(0), group_list_type=kind, need_trans=False
    )
    active_ids = counts.nonzero().flatten()
    calls = []
    pointers = []
    decode = active.dequantize_hif4_weight_stack

    def record(packed, scale, out, **kwargs):
        calls.append(packed.shape[0])
        return decode(packed, scale, out=out, **kwargs)

    def grouped(*, x, weight, group_list, group_list_type, split_item, group_type):
        assert (group_list_type, split_item, group_type) == (1, 2, 0)
        assert torch.equal(group_list, counts[active_ids])
        assert weight[0].shape[0] == len(active_ids) and weight[0].is_contiguous()
        pointers.append(weight[0].data_ptr())
        return [torch.cat([a @ w for a, w in zip(x[0].split(group_list.tolist()), weight[0])])]

    monkeypatch.setattr(active, "dequantize_hif4_weight_stack", record)
    monkeypatch.setattr(active.torch_npu, "npu_grouped_matmul", grouped, raising=False)
    for name, width in [("w13_weight", 64), ("w2_weight", 128)]:
        calls.clear()
        x = torch.randn(int(counts.sum()), width, generator=torch.Generator().manual_seed(97)).bfloat16()
        inputs.hidden_states = x
        out = delegate.apply_gmm1(inputs) if width == 64 else delegate.apply_gmm2(inputs, x, None)
        full = dequantize_hif4_weight_stack(getattr(layer, name), getattr(layer, name + "_scale"))
        ref = torch.cat([a @ w.T for a, w in zip(x.split(counts.tolist()), full)])
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        assert sum(calls) == len(active_ids)
    assert len(set(pointers)) == int(case != "empty")


@pytest.mark.parametrize("enabled,bias,ep", [(False, False, 1), (True, True, 1), (True, False, 2)])
def test_other_paths_keep_full_workspace(simulation, enabled, bias, ep):
    config, pools = simulation
    config.hif4_active_experts = enabled
    layer = _layer(2)
    layer.moe_config.has_bias = bias
    layer.moe_config.ep_size = ep
    scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
    scheme._bf16_method = object()
    scheme.process_weights_after_loading(layer)
    assert set(pools) == {"moe"} and not scheme._active_only


def test_reject_unknown_grouping():
    with pytest.raises(ValueError, match="group_list_type"):
        active._active_groups(torch.ones(4), 2, torch.arange(4), static_rows=None)
    with pytest.raises(ValueError, match="per local expert"):
        active._active_groups(torch.ones(4), 1, torch.arange(5), static_rows=3)


def test_byte_tables_keep_every_bit_pattern_and_signed_zero():
    # Exhaust each byte position including E6M2 extrema and NaN payloads.
    decoder = active._HiF4TileDecoder(torch.device("cpu"), 1)
    byte = torch.arange(256, dtype=torch.int32)
    raw = torch.stack((byte, byte.roll(17), byte.roll(61), byte.roll(131)), dim=-1).to(torch.uint8)
    scales = raw.view(torch.float32).expand(256, 3).contiguous()
    packed = torch.arange(256 * 96).reshape(256, 96).to(torch.uint8)
    for dtype in (torch.float32, torch.bfloat16):
        expected = dequantize_hif4_weight_stack(packed.unsqueeze(0), scales.unsqueeze(0), dtype=dtype)[0]
        actual = decoder(packed, scales, block_size=64, dtype=dtype)
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def test_pair_table_against_all_mantissas_and_e6m2_scales():
    decoder = active._HiF4TileDecoder(torch.device("cpu"), 1)
    assert decoder.pairs.dtype == torch.int32 and decoder.pairs.shape == (256,)
    byte = torch.arange(256, dtype=torch.int32)
    # Cross all 256 mantissa pairs with every exponent/mantissa combination.
    # Alternate flags so each row includes all four L2/L3 bit combinations.
    packed = byte.to(torch.uint8).reshape(1, -1).expand(256, -1)
    scales = ((byte | 0x5555AA00)[:, None]).expand(256, 8)
    assert not packed.is_contiguous() and not scales.is_contiguous()
    scales = scales.view(torch.float32)
    ref = dequantize_hif4_weight_stack(packed[None], scales[None], dtype=torch.float32)[0]
    decoded = decoder(packed, scales, block_size=64, dtype=torch.bfloat16)
    assert torch.equal(decoded.float().view(torch.int32), ref.view(torch.int32))


@pytest.mark.parametrize("ids", [[0, 1, 2, 3], [1, 3]])
def test_active_tile_budget_leaves_default_decoder_unchanged(monkeypatch, ids):
    layer = _layer(4)
    packed, scales = layer.w13_weight, layer.w13_weight_scale
    decoder = active._HiF4TileDecoder(torch.device("cpu"), 1)
    selected = torch.tensor(ids)
    out = torch.empty(len(ids), 64, 256, dtype=torch.bfloat16)
    seen = []

    def record(w, s, **kwargs):
        seen.append(w.numel() * 2)
        return decoder(w, s, **kwargs)

    # Force a non-aligned last tile in both the gathered and full stacks.
    monkeypatch.setattr(active, "_ACTIVE_TILE_ELEMENTS", 65 * 64)
    active._decode_active(packed, scales, selected if len(ids) < 4 else None, out, record)
    assert seen == [65 * 64, 65 * 64, 65 * 64, 61 * 64] * len(ids)
    seen.clear()
    ref = dequantize_hif4_weight_stack(packed, scales, decode_tile=record)
    assert seen == [packed.numel() * 2]
    assert torch.equal(out.view(torch.int16), ref[ids].transpose(1, 2).view(torch.int16))


def test_reject_invalid_tile_size():
    layer = _layer(1)
    with pytest.raises(ValueError, match="tile_elements"):
        dequantize_hif4_weight_stack(layer.w13_weight, layer.w13_weight_scale, tile_elements=0)


def test_eager_dispatch_keeps_router_metadata_and_packed_parameters(simulation, monkeypatch):
    _, pools = simulation
    layer = _layer(3)
    scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
    ids = torch.tensor([[2, 0], [0, 2]])
    probs = torch.tensor([[0.25, 0.75], [0.6, 0.4]])
    x = torch.ones((2, 64), dtype=torch.bfloat16)
    packed = layer.w13_weight
    seen = []

    class Delegate:
        def __init__(self, moe, device, experts):
            assert experts == 3
            assert moe is layer.moe_config and device == packed.device

        def apply(self, **kw):
            seen.append(kw)
            return kw["x"]

    monkeypatch.setattr(active, "ActiveHiF4MoEMethod", Delegate)
    scheme.process_weights_after_loading(layer)
    assert scheme.apply(layer, x, probs, ids, None, None) is x
    assert seen[0]["topk_weights"] is probs and seen[0]["topk_ids"] is ids
    assert seen[0]["layer"] is layer and layer.w13_weight is packed
    assert not pools["moe_active"].buffers


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("experts,rows", [(37, 16), (37, 32), (37, 37), (37, 49)])
def test_fixed_capacity_routing_reuses_scratch_and_preserves_group_order(simulation, monkeypatch, kind, experts, rows):
    """Changing expert IDs and counts must not change captured GMM shapes."""
    _, pools = simulation
    layer = _layer(experts)
    delegate = object.__new__(active.ActiveHiF4MoEMethod)
    delegate.decoder = active._HiF4TileDecoder(torch.device("cpu"), experts)
    scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
    scheme._bf16_method = delegate
    scheme.process_weights_after_loading(layer)
    pool = pools["moe_active"]
    capacity = min(rows, experts)
    assert pool.capacity == (experts * 256 * 64,)
    with pool.lease(((1, 64, 256),), locked=False) as (buffer,):
        pointer = buffer.data_ptr()

    # Keep the actual workspace and lease, substitute only the capture signal.
    monkeypatch.setattr(HiF4Workspace, "in_graph_execution", property(lambda self: True))

    def reject_nonzero(*args, **kwargs):
        raise AssertionError("dynamic selection during capture")

    monkeypatch.setattr(torch, "nonzero", reject_nonzero)
    generator = torch.Generator().manual_seed(71)
    for name, width in (("w13_weight", 64), ("w2_weight", 128)):
        ref = dequantize_hif4_weight_stack(getattr(layer, name), getattr(layer, name + "_scale"))
        for n in (1, capacity, capacity // 2, 3):
            chosen = torch.randperm(experts, generator=generator)[:n]
            counts = torch.zeros(experts, dtype=torch.int64)
            counts[chosen] = 1
            counts[chosen[0]] += rows - n
            x = torch.randn(rows, width, generator=generator).bfloat16()
            inputs = SimpleNamespace(
                hidden_states=x,
                layer=layer,
                group_list=counts if kind else counts.cumsum(0),
                group_list_type=kind,
                need_trans=False,
            )

            def grouped(*, x, weight, group_list, group_list_type, counts=counts, ref=ref, **kwargs):
                assert group_list_type == 1 and group_list.shape == (capacity,)
                assert weight[0].shape[0] == capacity and weight[0].data_ptr() == pointer
                live = group_list > 0
                assert torch.equal(group_list[live], counts[counts > 0])
                expected = ref[counts > 0].transpose(1, 2)
                assert torch.equal(weight[0][live].view(torch.int16), expected.view(torch.int16))
                return [torch.cat([a @ w for a, w in zip(x[0].split(group_list.tolist()), weight[0])])]

            monkeypatch.setattr(active.torch_npu, "npu_grouped_matmul", grouped, raising=False)
            result = active._active_gmm(inputs, x, name, delegate.decoder)
            expected = torch.cat([a @ w.T for a, w in zip(x.split(counts.tolist()), ref)])
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", [0, 1])
def test_one_traced_selection_handles_new_top16_routes(kind):
    """CPU tensor trace only. The same graph must read new counts on every call."""
    layer = _layer(256)
    w, scales = layer.w13_weight, layer.w13_weight_scale
    decoder = active._HiF4TileDecoder(torch.device("cpu"), 256)
    reference = dequantize_hif4_weight_stack(w, scales).transpose(1, 2)

    def route(groups):
        ids, compact = active._active_groups(groups, kind, decoder.priority, static_rows=32)
        out = w.new_empty((32, 64, 256), dtype=torch.bfloat16)
        active._decode_active(w, scales, ids, out, decoder)
        return ids, compact, out

    example = torch.zeros(256, dtype=torch.int64)
    example[:32] = 1
    traced = make_fx(route)(example if kind else example.cumsum(0))
    targets = {str(node.target) for node in traced.graph.nodes}
    assert not any("nonzero" in op or "_local_scalar_dense" in op for op in targets)
    for shift, overlap in ((128, 0), (240, 8), (17, 16), (0, 1)):
        first = (torch.arange(16) + shift) % 256
        second = (first + 16 - overlap) % 256
        counts = torch.bincount(torch.cat([first, second]), minlength=256)
        ids, compact, decoded = traced(counts if kind else counts.cumsum(0))
        assert torch.equal(decoded.view(torch.int16), reference[ids].view(torch.int16))
        assert ids.numel() == compact.numel() == 32
        assert torch.equal(ids[compact > 0], counts.nonzero().flatten())
        assert torch.equal(compact, counts[ids])
        assert int(compact.sum()) == 32
