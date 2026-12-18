# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.quantization import hif4_active as active
from vllm_ascend.quantization.hif4_format import dequantize_hif4_weight_stack
from vllm_ascend.quantization.hif4_workspace import HiF4Workspace
from vllm_ascend.quantization.hiflatquant import HiFlatQuantLoader, flat_parameters, transform_input
from vllm_ascend.quantization.methods.w4a4 import w4a4_hifp4 as schemes

_ROOT = "layers.1.block_sparse_moe"
_ROUTED = _ROOT + ".experts.routed_experts"
_SHARED = _ROOT + ".shared_experts"


@pytest.fixture
def runtime(monkeypatch):
    pc = SimpleNamespace(
        tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1, enable_expert_parallel=False
    )
    vc = SimpleNamespace(parallel_config=pc, model_config=SimpleNamespace(enforce_eager=True))
    sim = SimpleNamespace(hif4_weights=True, mxfp8_linear=True)
    pool = HiF4Workspace(torch.device("cpu"))
    monkeypatch.setattr(schemes, "get_current_vllm_config", lambda: vc)
    monkeypatch.setattr(schemes, "get_ascend_config", lambda: SimpleNamespace(quantization_simulation_config=sim))
    for module in (schemes, active):
        monkeypatch.setattr(module, "get_hif4_workspace", lambda device, role: (pool, False))
    return vc


def _factors(left, right, seed):
    rng = torch.Generator().manual_seed(seed)
    return {
        "left_trans": torch.eye(left) + torch.randn(left, left, generator=rng) * 0.1,
        "right_trans": torch.eye(right) + torch.randn(right, right, generator=rng) * 0.1,
        "input_scale": torch.rand(left * right, generator=rng) + 0.5,
    }


def _reference(x, factors):
    # Scalar expert selection and flattened RHS multiplication as in FlatQuantOnlineWrapper.
    left = factors["left_trans"].to(x)
    right = factors["right_trans"].to(x)
    scaled = x * factors["input_scale"].to(x)
    right_out = scaled.reshape(-1, len(right)) @ right
    return (left.T @ right_out.reshape(-1, len(left), len(right))).reshape_as(x)


@pytest.mark.parametrize("width,shape", [(3584, (56, 64)), (3072, (48, 64)), (6144, (64, 96)), (7168, (64, 112))])
def test_deployed_order(width, shape):
    factors = _factors(*shape, seed=53)
    layer = SimpleNamespace(**flat_parameters("w1", width))
    for key, value in factors.items():
        getattr(layer, f"hiflat_w1_{key}").copy_(value)
    x = torch.randn(2, 3, width).bfloat16()
    out = transform_input(layer, "w1", x)
    assert torch.equal(out, _reference(x, factors))
    assert not torch.equal(out, x)
    with pytest.raises(ValueError, match="calibrated width"):
        transform_input(layer, "w1", x[..., :-1])


@pytest.mark.parametrize("failure", ["duplicate", "missing", "wrong_dtype", "shape", "negative", "nan", "out_of_range"])
def test_invalid_checkpoint(failure):
    params = {f"{_ROUTED}.{k}": v for k, v in flat_parameters("w1", 64, 1).items()}
    loader = HiFlatQuantLoader(params)
    key = _ROOT + ".experts.0.w1."
    data = _factors(8, 8, 0)
    if failure == "wrong_dtype":
        data["input_scale"] = data["input_scale"].int()
    elif failure == "shape":
        data["left_trans"] = data["left_trans"].flatten()
    elif failure == "negative":
        data["input_scale"][0] = -1
    elif failure == "nan":
        data["right_trans"][0, 1] = float("nan")
    elif failure == "missing":
        del data["right_trans"]
    elif failure == "out_of_range":
        key = _ROOT + ".experts.1.w1."
    with pytest.raises(ValueError, match="HiFlatQuant"):
        for k, value in data.items():
            assert loader.consume(key + k, value)
        if failure == "duplicate":
            loader.consume(key + "left_trans", data["left_trans"])
        loader.finish()


def test_missing_registered_factors_cannot_fall_back_to_direct_hif4(runtime):
    with pytest.raises(ValueError, match="Missing HiFlatQuant parameter"):
        schemes.HiFlatQuantRoutedMoE().process_weights_after_loading(torch.nn.Module())
    scheme = schemes.HiFlatQuantSharedLinear()
    shared = SimpleNamespace(prefix=_SHARED + ".gate_up_proj", **flat_parameters("w1", 64))
    scheme.validate_weight_shapes(shared, 64, 128, 64, [64, 64])
    with pytest.raises(ValueError, match="hiflat_w3"):
        scheme.process_weights_after_loading(shared)


def test_unregistered_transform_is_rejected():
    with pytest.raises(ValueError, match="unexpected HiFlatQuant"):
        HiFlatQuantLoader({}).consume(_ROOT + ".experts.1.w1.left_trans", torch.eye(8))


def test_ordinary_checkpoint_does_not_intercept_scales():
    loader = HiFlatQuantLoader({})
    assert not loader.consume(_ROOT + ".experts.1.w1.input_scale", torch.ones(4))
    assert loader.finish() == set()


def test_checkpoint_with_interrupted_text_prefix():
    prefix = "language_model.model."
    params = {f"{prefix}{_ROUTED}.{k}": v for k, v in flat_parameters("w1", 64, 2).items()}
    loader = HiFlatQuantLoader(params)
    separator = ("vision_tower.weight", torch.ones(1))
    data = [_factors(8, 8, i) for i in range(2)]
    first = [(f"{prefix}{_ROOT}.experts.0.w1.{key}", t) for key, t in data[0].items()]
    last = [(f"language_model.{_ROOT}.experts.1.w1.{key}", t) for key, t in data[1].items()]
    stream = loader.filter_weights(iter([*first, separator, *last]))
    assert next(stream) is separator
    assert len(loader.pending) == 3
    assert list(stream) == []
    assert loader.finish() == set(params)
    for key in data[0]:
        assert torch.equal(params[f"{prefix}{_ROUTED}.hiflat_w1_{key}"], torch.stack([d[key] for d in data]).bfloat16())


@pytest.mark.parametrize("mode", ["tp", "pp", "dp", "ep", "graph"])
def test_unsupported_modes_rejected(runtime, mode):
    if mode == "graph":
        runtime.model_config.enforce_eager = False
    elif mode == "ep":
        runtime.parallel_config.enable_expert_parallel = True
    else:
        key = {"tp": "tensor_parallel_size", "pp": "pipeline_parallel_size", "dp": "data_parallel_size"}[mode]
        setattr(runtime.parallel_config, key, 2)
    for cls in (schemes.HiFlatQuantSharedLinear, schemes.HiFlatQuantRoutedMoE):
        with pytest.raises(ValueError, match="eager"):
            cls()


@pytest.mark.parametrize("gate_up", [True, False])
def test_shared_projection(runtime, gate_up):
    scheme = schemes.HiFlatQuantSharedLinear()
    prefix = _SHARED + (".gate_up_proj" if gate_up else ".down_proj")
    width, parts = (64, [128, 128]) if gate_up else (128, [64])
    names = ("gate_proj", "up_proj") if gate_up else ("down_proj",)
    layer = SimpleNamespace(prefix=prefix, weight=torch.randn(sum(parts), width).bfloat16())
    scheme.validate_weight_shapes(layer, width, sum(parts), width, parts)
    params = scheme.get_pergroup_param(width, sum(parts), torch.bfloat16)
    dest = {prefix + "." + k: v for k, v in params.items() if k.startswith("hiflat_")}
    vars(layer).update(params)
    loader = HiFlatQuantLoader(dest)
    x = torch.randn(4, width).bfloat16()
    bias = torch.randn(sum(parts)).bfloat16()
    expected = []
    for i, name in enumerate(names):
        factors = _factors(8, width // 8, i + 1)
        for key, tensor in factors.items():
            assert loader.consume(f"{_SHARED}.{name}.{key}", tensor)
        expected.append(F.linear(_reference(x, factors), layer.weight.split(parts)[i], bias.split(parts)[i]))
    assert loader.finish() == set(dest)
    assert torch.equal(scheme.apply(layer, x, bias), torch.cat(expected, dim=-1))


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("counts", [[0, 3, 0, 2], [1, 2, 1, 1], [0, 0, 0, 0]])
def test_routed_projection(runtime, monkeypatch, kind, counts):
    n = len(counts)
    scheme = schemes.HiFlatQuantRoutedMoE()
    params = scheme.get_dynamic_quant_param(n, 128, 64, torch.bfloat16)
    dest = {_ROUTED + "." + k: v for k, v in params.items() if k.startswith("hiflat_")}
    loader = HiFlatQuantLoader(dest)
    factors = {}
    for expert in reversed(range(n)):
        for i, branch in enumerate(("w1", "w3", "w2")):
            data = _factors(8, 16 if branch == "w2" else 8, 3 * expert + i)
            factors[expert, branch] = data
            for key, tensor in data.items():
                assert loader.consume(f"{_ROOT}.experts.{expert}.{branch}.{key}", tensor)
    assert loader.finish() == set(dest)
    layer = SimpleNamespace(**params, moe_config=SimpleNamespace(has_bias=False, ep_size=1))
    layer.w13_weight = torch.randint(256, (n, 256, 32), dtype=torch.uint8)
    layer.w2_weight = torch.randint(256, (n, 64, 64), dtype=torch.uint8)
    layer.w13_weight_scale.view(torch.int32).fill_(120)
    layer.w2_weight_scale.view(torch.int32).fill_(120)
    delegate = object.__new__(active.ActiveHiF4MoEMethod)
    delegate.decoder = active._A3TileDecoder(torch.device("cpu"))
    scheme._bf16_method = delegate
    scheme.process_weights_after_loading(layer)
    groups = torch.tensor(counts)
    inputs = SimpleNamespace(
        layer=layer, group_list=groups if kind else groups.cumsum(0), group_list_type=kind, need_trans=False
    )

    def grouped(*, x, weight, group_list, **kwargs):
        assert weight[0].is_contiguous()
        assert group_list.tolist() == [k for k in counts if k]
        return [torch.cat([a @ w for a, w in zip(x[0].split(group_list.tolist()), weight[0])])]

    monkeypatch.setattr(active.torch_npu, "npu_grouped_matmul", grouped, raising=False)
    for name, width, branches in (("w13_weight", 64, ("w1", "w3")), ("w2_weight", 128, ("w2",))):
        x = torch.randn(sum(counts), width).bfloat16()
        inputs.hidden_states = x
        actual = delegate.apply_gmm1(inputs) if width == 64 else delegate.apply_gmm2(inputs, x, None)
        packed = getattr(layer, name)
        full = dequantize_hif4_weight_stack(packed, getattr(layer, name + "_scale"))
        expected = []
        for expert, batch in enumerate(x.split(counts)):
            if not batch.numel():
                continue
            weights = full[expert].chunk(len(branches))
            ys = [F.linear(_reference(batch, factors[expert, b]), w) for b, w in zip(branches, weights)]
            expected.append(torch.cat(ys, dim=-1))
        reference = torch.cat(expected) if expected else x.new_empty((0, packed.shape[1]))
        assert torch.equal(actual, reference)
