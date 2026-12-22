# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.quantization import hif4_active as active
from vllm_ascend.quantization.hif4_format import dequantize_hif4_weight_stack
from vllm_ascend.quantization.hif4_workspace import HiF4Workspace
from vllm_ascend.quantization.methods.w4a4 import w4a4_hifp4 as schemes


def _layer(experts=37, intermediate=128):
    generator = torch.Generator().manual_seed(293)
    layer = SimpleNamespace(moe_config=SimpleNamespace(has_bias=False, ep_size=1))
    for name, shape in (
        ("w13_weight", (experts, 2 * intermediate, 32)),
        ("w2_weight", (experts, 64, intermediate // 2)),
    ):
        packed = torch.randint(256, shape, generator=generator, dtype=torch.uint8)
        bits = torch.randint(-(2**31), 2**31, (*shape[:2], shape[2] // 32), generator=generator, dtype=torch.int32)
        bits[::2, 0] = 0x7FFF5FC0  # NaN bit containers are legal scales.
        setattr(layer, name, packed)
        setattr(layer, name + "_scale", bits.view(torch.float32))
    return layer


@pytest.fixture
def simulation(monkeypatch):
    pools = {}
    config = SimpleNamespace(hif4_weights=True, mxfp8_linear=True)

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
    delegate.decoder = active._A3TileDecoder(torch.device("cpu"))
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


@pytest.mark.parametrize("a3,bias,ep", [(False, False, 1), (True, True, 1), (True, False, 2)])
def test_other_paths_keep_full_workspace(simulation, a3, bias, ep):
    config, pools = simulation
    config.mxfp8_linear = a3
    layer = _layer(2)
    layer.moe_config.has_bias = bias
    layer.moe_config.ep_size = ep
    scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
    scheme._bf16_method = object()
    scheme.process_weights_after_loading(layer)
    assert set(pools) == {"moe"} and not scheme._active_only


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize(
    "selected",
    [list(range(32)), list(range(192, 256)), [255, 0, 89, 124] * 32, [12] * 48, list(range(256)), [15] * 512],
)
def test_decode_groups_keep_dispatch_order_without_dynamic_nonzero(monkeypatch, kind, selected):
    counts = torch.bincount(torch.tensor(selected), minlength=256)
    groups = counts if kind else counts.cumsum(0)
    expected = torch.tensor(sorted(selected))
    monkeypatch.setattr(torch, "nonzero", lambda *a, **kw: pytest.fail("dynamic nonzero during capture"))
    ids, sizes = active._active_groups(groups, kind, 256, decode_rows=len(selected))
    assert ids.shape == sizes.shape == (min(len(selected), 256),)
    assert torch.equal(sizes, counts.index_select(0, ids))
    assert torch.equal(torch.repeat_interleave(ids, sizes), expected)


@pytest.mark.parametrize("batch,capacity", [(2, 2), (3, 4), (4, 4), (8, 8), (16, 16)])
def test_padded_decode_tracks_changed_routes_and_preserves_weight_bits(batch, capacity):
    layer = _layer(256)
    decoder = active._A3TileDecoder(torch.device("cpu"))
    packed, scale = layer.w2_weight, layer.w2_weight_scale
    weights = torch.empty((capacity * 16, 128, 64), dtype=torch.bfloat16)
    full = dequantize_hif4_weight_stack(packed, scale).transpose(1, 2)
    rng = torch.Generator().manual_seed(17)
    for routes in (
        torch.arange(240, 256).repeat(batch),
        torch.randperm(256, generator=rng)[: batch * 16],
        torch.cat([torch.randperm(256, generator=rng)[:16] for _ in range(batch)]),
    ):
        counts = torch.bincount(routes, minlength=256)
        ids, sizes = active._active_groups(counts, 1, 256, decode_rows=capacity * 16)
        active._decode_active(packed, scale, ids, weights, decoder)
        used = sizes > 0
        expected = counts.nonzero().flatten()
        assert torch.equal(ids[used], expected)
        assert torch.equal(sizes[used], counts[expected])
        assert torch.equal(weights[used].view(torch.int16), full[expected].view(torch.int16))


@pytest.mark.parametrize("kind", [0, 1])
def test_both_expert_projections_reuse_scratch_across_padded_batches(simulation, monkeypatch, kind):
    """Check full-stack vs compact weights, including a three-request tail in a four-request slot."""
    _, pools = simulation
    layer = _layer(256)
    reference = {}
    for name in ("w13_weight", "w2_weight"):
        scale = getattr(layer, name + "_scale")
        scale.view(torch.int32).bitwise_and_(-256).bitwise_or_(184)
        reference[name] = dequantize_hif4_weight_stack(getattr(layer, name), scale).transpose(1, 2).contiguous()
    scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
    method = object.__new__(active.ActiveHiF4MoEMethod)
    method.decoder = active._A3TileDecoder(torch.device("cpu"))
    scheme._bf16_method = method
    scheme.process_weights_after_loading(layer)
    select = active._active_groups
    rng = torch.Generator().manual_seed(17)
    buffers = set()

    def grouped(*, x, weight, group_list, **kwargs):
        buffers.add(weight[0].data_ptr())
        return [multiply(x[0], weight[0], group_list)]

    def multiply(x, weight, sizes):
        return torch.cat([a @ w for a, w in zip(x.split(sizes.tolist()), weight) if a.shape[0]])

    monkeypatch.setattr(active.torch_npu, "npu_grouped_matmul", grouped, raising=False)
    for batch, capacity in [(2, 2), (8, 8), (3, 4), (4, 4), (3, 4), (2, 2)]:
        routes = torch.stack([torch.randperm(256, generator=rng)[:16] for _ in range(batch)])
        sizes = torch.bincount(routes.flatten(), minlength=256)
        padded = sizes.clone()
        padded[-1] += (capacity - batch) * 16
        x = torch.randn((batch * 16, 64), generator=rng).bfloat16()
        inputs = SimpleNamespace(
            layer=layer,
            group_list=padded if kind else padded.cumsum(0),
            group_list_type=kind,
            hidden_states=torch.nn.functional.pad(x, (0, 0, 0, (capacity - batch) * 16)),
            need_trans=False,
        )

        # Exercise the fixed-size branch on CPU without pretending to capture a device graph.
        def fixed(groups, group_type, experts, *, decode_rows=None, limit=capacity * 16):
            return select(groups, group_type, experts, decode_rows=limit)

        monkeypatch.setattr(active, "_active_groups", fixed)
        gate_up = method.apply_gmm1(inputs)
        expected = multiply(x, reference["w13_weight"], sizes)
        torch.testing.assert_close(gate_up[: len(x)], expected, rtol=0, atol=0)
        gate, up = gate_up.chunk(2, dim=-1)
        actual = method.apply_gmm2(inputs, torch.nn.functional.silu(gate) * up, None)
        ref_gate, ref_up = expected.chunk(2, dim=-1)
        down = multiply(torch.nn.functional.silu(ref_gate) * ref_up, reference["w2_weight"], sizes)
        torch.testing.assert_close(actual[: len(x)], down, rtol=0, atol=0)
        assert not actual[len(x) :].count_nonzero()
    assert buffers == {pools["moe_active"].buffers[0].data_ptr()}


def _tp_shard(layer, rank, tp):
    """Keep expert IDs, splitting gate and up separately and down along its packed input."""
    shard = SimpleNamespace(moe_config=layer.moe_config)
    for suffix in ("weight", "weight_scale"):
        gate, up = getattr(layer, "w13_" + suffix).chunk(2, dim=1)
        local = torch.cat([part.chunk(tp, dim=1)[rank] for part in (gate, up)], dim=1)
        setattr(shard, "w13_" + suffix, local)
        setattr(shard, "w2_" + suffix, getattr(layer, "w2_" + suffix).chunk(tp, dim=2)[rank].contiguous())
    return shard


def test_tp16_active_experts_match_full_gate_up_and_down():
    # Use K3.1's actual intermediate dimension with a reduced hidden dimension.
    layer = _layer(5, intermediate=3072)
    ids = torch.tensor([0, 2, 4])
    decoder = active._A3TileDecoder(torch.device("cpu"))
    gate, up = dequantize_hif4_weight_stack(layer.w13_weight, layer.w13_weight_scale)[ids].chunk(2, dim=1)
    down = dequantize_hif4_weight_stack(layer.w2_weight, layer.w2_weight_scale)[ids]
    for rank in range(16):
        shard = _tp_shard(layer, rank, 16)
        assert shard.w2_weight_scale.shape == (5, 64, 3)
        local = slice(rank * 192, (rank + 1) * 192)
        w13 = torch.empty((len(ids), 64, 384), dtype=torch.bfloat16)
        w2 = torch.empty((len(ids), 192, 64), dtype=torch.bfloat16)
        active._decode_active(shard.w13_weight, shard.w13_weight_scale, ids, w13, decoder)
        active._decode_active(shard.w2_weight, shard.w2_weight_scale, ids, w2, decoder)
        assert torch.equal(w13.transpose(1, 2), torch.cat((gate[:, local], up[:, local]), dim=1))
        assert torch.equal(w2.transpose(1, 2), down[:, :, local])


@pytest.mark.parametrize("kind", [0, 1])
def test_tp2_fixed_decode_matches_decoded_shards_with_changing_routes(simulation, monkeypatch, kind):
    """CPU oracle for the two local GMMs and BF16 partial sum. No HCCL or ACL capture."""
    _, pools = simulation
    layer = _layer(256)
    full = {}
    for name in ("w13_weight", "w2_weight"):
        scale = getattr(layer, name + "_scale")
        scale.view(torch.int32).bitwise_and_(-256).bitwise_or_(184)
        full[name] = dequantize_hif4_weight_stack(getattr(layer, name), scale).transpose(1, 2).contiguous()

    select = active._active_groups
    rng = torch.Generator().manual_seed(512)
    requests = []
    for batch, capacity in ((2, 2), (3, 4), (8, 8), (4, 4), (3, 4)):
        # Padding enters dispatch like a real row. Include overlapping routes
        # and pad-only experts, then ignore the padding at the output.
        routes = torch.stack([torch.randperm(256, generator=rng)[:16] for _ in range(capacity)])
        routes[1, :] = routes[0, :]
        order = routes.flatten().argsort()
        sizes = torch.bincount(routes.flatten(), minlength=256)
        hidden = torch.randn((capacity, 64), generator=rng).bfloat16()
        # A padded token ID can still produce a nonzero activation.
        dispatched = hidden.repeat_interleave(16, dim=0)[order]
        requests.append((sizes, dispatched, order.argsort(), batch))

    def multiply(x, weight, sizes):
        return torch.cat([a @ w for a, w in zip(x.split(sizes.tolist()), weight, strict=True) if a.shape[0]])

    def grouped(*, x, weight, group_list, **kwargs):
        assert len(group_list) == x[0].shape[0]
        return [multiply(x[0], weight[0], group_list)]

    monkeypatch.setattr(active.torch_npu, "npu_grouped_matmul", grouped, raising=False)
    actual = [[], []]
    reference = [[], []]
    for rank in range(2):
        # Each worker has an independent workspace in production.
        pools.clear()
        shard = _tp_shard(layer, rank, 2)
        scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
        method = object.__new__(active.ActiveHiF4MoEMethod)
        method.decoder = active._A3TileDecoder(torch.device("cpu"))
        scheme._bf16_method = method
        scheme.process_weights_after_loading(shard)
        assert pools["moe_active"].capacity == (256 * 64 * 128,)
        pointers = set()
        for sizes, x, inverse, batch in requests:
            rows = len(x)

            def fixed(groups, group_type, experts, *, decode_rows=None, limit=rows):
                return select(groups, group_type, experts, decode_rows=limit)

            monkeypatch.setattr(active, "_active_groups", fixed)
            inputs = SimpleNamespace(
                layer=shard,
                hidden_states=x,
                need_trans=False,
                group_list_type=kind,
                group_list=sizes if kind else sizes.cumsum(0),
            )
            gate, up = method.apply_gmm1(inputs).chunk(2, dim=-1)
            local = method.apply_gmm2(inputs, torch.nn.functional.silu(gate) * up, None)
            pointers.add(pools["moe_active"].buffers[0].data_ptr())

            # Split the full decoded projection at a different point than the packed path.
            g, u = multiply(x, full["w13_weight"], sizes).chunk(2, dim=-1)
            dense_mid = (torch.nn.functional.silu(g) * u).chunk(2, dim=-1)[rank]
            expect = multiply(dense_mid, full["w2_weight"].chunk(2, dim=1)[rank], sizes)
            torch.testing.assert_close(local, expect, rtol=0, atol=0)
            if batch * 16 < len(x):
                assert local[inverse][batch * 16 :].count_nonzero()
            actual[rank].append(local[inverse][: batch * 16])
            reference[rank].append(expect[inverse][: batch * 16])
        assert len(pointers) == 1
    for a, b, ref_a, ref_b in zip(*actual, *reference, strict=True):
        torch.testing.assert_close(a + b, ref_a + ref_b, rtol=0, atol=0)


def test_reject_unknown_grouping():
    with pytest.raises(ValueError, match="group_list_type"):
        active._active_groups(torch.ones(4), 2, 4)
    with pytest.raises(ValueError, match="per local expert"):
        active._active_groups(torch.ones(4), 1, 5)


def test_byte_tables_keep_every_bit_pattern_and_signed_zero():
    # Exhaust each byte position including E6M2 extrema and NaN payloads.
    decoder = active._A3TileDecoder(torch.device("cpu"))
    byte = torch.arange(256, dtype=torch.int32)
    raw = torch.stack((byte, byte.roll(17), byte.roll(61), byte.roll(131)), dim=-1).to(torch.uint8)
    scales = raw.view(torch.float32).expand(256, 3).contiguous()
    packed = torch.arange(256 * 96).reshape(256, 96).to(torch.uint8)
    for dtype in (torch.float32, torch.bfloat16):
        expected = dequantize_hif4_weight_stack(packed.unsqueeze(0), scales.unsqueeze(0), dtype=dtype)[0]
        actual = decoder(packed, scales, block_size=64, dtype=dtype)
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def test_pair_table_against_all_mantissas_and_e6m2_scales():
    decoder = active._A3TileDecoder(torch.device("cpu"))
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
def test_a3_tile_budget_leaves_default_decoder_unchanged(monkeypatch, ids):
    layer = _layer(4)
    packed, scales = layer.w13_weight, layer.w13_weight_scale
    decoder = active._A3TileDecoder(torch.device("cpu"))
    selected = torch.tensor(ids)
    out = torch.empty(len(ids), 64, 256, dtype=torch.bfloat16)
    seen = []

    def record(w, s, **kwargs):
        seen.append(w.numel() * 2)
        return decoder(w, s, **kwargs)

    # Force a non-aligned last tile in both the gathered and full stacks.
    monkeypatch.setattr(active, "_A3_TILE_ELEMENTS", 65 * 64)
    active._decode_active(packed, scales, selected, out, record)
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
        def __init__(self, moe, device):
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


@pytest.mark.parametrize("tile_rows", [7, 32])
def test_direct_tiles_write_only_their_workspace_and_preserve_lut(tile_rows):
    decoder = active._A3TileDecoder(torch.device("cpu"))
    tables = [decoder.pairs, decoder.l1, decoder.factors]
    packed = torch.arange(3 * 16 * 64).byte().view(3, 16, 64)
    scales = torch.arange(3 * 16 * 2, dtype=torch.int32).view(3, 16, 2) | 0x7FC0FF00
    inputs = [*tables, packed, scales]
    before = [x.clone() for x in inputs]
    workspace = torch.full((5, 128, 16), 99, dtype=torch.bfloat16)
    ref = dequantize_hif4_weight_stack(packed, scales.view(torch.float32))
    actual = dequantize_hif4_weight_stack(
        packed, scales.view(torch.float32), out=workspace[1:4], decode_into=decoder, tile_elements=tile_rows * 128
    )
    assert actual.data_ptr() == workspace[1].data_ptr()
    assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
    assert torch.all(workspace[[0, 4]] == 99)
    assert all(torch.equal(x, y) for x, y in zip(inputs, before))
