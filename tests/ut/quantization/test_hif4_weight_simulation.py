# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported

from vllm_ascend.quantization.hif4_workspace import HiF4Workspace
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod, AscendLinearMethod
from vllm_ascend.quantization.methods.w4a4 import w4a4_hifp4 as schemes


def _enable(monkeypatch, enabled=True):
    monkeypatch.setattr(
        schemes,
        "get_ascend_config",
        lambda: SimpleNamespace(quantization_simulation_config=SimpleNamespace(hif4_weights=enabled)),
    )


def _parameter(tensor):
    return torch.nn.Parameter(tensor, requires_grad=False)


@pytest.fixture(autouse=True)
def workspace(monkeypatch):
    pools = {}

    def get(device, role):
        key = (device, role)
        if key not in pools:
            pools[key] = HiF4Workspace(device)
        return pools[key], False

    monkeypatch.setattr(schemes, "get_hif4_workspace", get)


def test_hif4_loader_requires_explicit_weight_only_opt_in(monkeypatch):
    _enable(monkeypatch, False)
    with pytest.raises(ValueError, match="hif4_weights=true"):
        schemes.AscendW4A4HiF4PseudoQuantLinearMethod()
    with pytest.raises(ValueError, match="hif4_weights=true"):
        schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()


def test_linear_loader_keeps_packed_weight_and_forward_preserves_activation(monkeypatch):
    _enable(monkeypatch)
    scheme = schemes.AscendW4A4HiF4PseudoQuantLinearMethod()
    layer = torch.nn.Module()
    layer.weight = _parameter(torch.full((2, 32), 0xA3, dtype=torch.uint8))
    # EA=1, EB=EC=0. Global MXFP group_size=32 must not affect allocation.
    layer.weight_scale = _parameter(torch.full((2, 1), 0xC0, dtype=torch.int32).view(torch.float32))
    scheme.process_weights_after_loading(layer)
    expected = torch.tensor([0.75, -0.5], dtype=torch.bfloat16).repeat(2, 32)
    assert layer.weight.dtype == torch.uint8
    x = torch.full((1, 64), 0.375, dtype=torch.bfloat16)
    torch.testing.assert_close(scheme.apply(layer, x), torch.nn.functional.linear(x, expected), rtol=0, atol=0)
    assert hasattr(layer, "weight_scale")
    assert scheme.get_pergroup_param(128, 2, torch.bfloat16)["weight_scale"].shape == (2, 2)


def test_moe_loader_delegates_layout_and_bf16_forward(monkeypatch):
    _enable(monkeypatch)
    scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
    layer = torch.nn.Module()
    layer.w13_weight = _parameter(torch.full((2, 128, 32), 0x11, dtype=torch.uint8))
    layer.w2_weight = _parameter(torch.full((2, 64, 32), 0x11, dtype=torch.uint8))
    layer.w13_weight_scale = _parameter(torch.full((2, 128, 1), 0xC0, dtype=torch.int32).view(torch.float32))
    layer.w2_weight_scale = _parameter(torch.full((2, 64, 1), 0xC0, dtype=torch.int32).view(torch.float32))
    delegate = Mock()

    def check_decoded_weights(**kwargs):
        module = kwargs["layer"]
        assert module.w13_weight.shape == (2, 64, 128)
        assert module.w2_weight.shape == (2, 64, 64)
        assert module.w13_weight.dtype == module.w2_weight.dtype == torch.bfloat16
        assert (module.w13_weight == 0.25).all() and (module.w2_weight == 0.25).all()

    delegate.apply.side_effect = check_decoded_weights
    scheme._bf16_method = delegate
    scheme.process_weights_after_loading(layer)
    x = torch.randn(2, 64).bfloat16()
    topk_weights, topk_ids = torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int32)
    scheme.apply(layer, x, topk_weights, topk_ids, None, None)
    assert delegate.apply.call_args.kwargs["x"] is x
    assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.uint8
    assert hasattr(layer, "w13_weight_scale") and hasattr(layer, "w2_weight_scale")
    delegate.process_weights_after_loading.assert_not_called()


@pytest.mark.parametrize("size", [32, 65, 0])
def test_hif4_rejects_tp_shards_that_split_scale_blocks(monkeypatch, size):
    _enable(monkeypatch)
    scheme = schemes.AscendW4A4HiF4PseudoQuantLinearMethod()
    with pytest.raises(ValueError, match="divisible by 64"):
        scheme.get_weight(size, 8, torch.bfloat16)


def test_main_linear_adapter_registers_hif4_packing_and_scale_axes(monkeypatch):
    _enable(monkeypatch)
    method = AscendLinearMethod(schemes.AscendW4A4HiF4PseudoQuantLinearMethod())
    layer = torch.nn.Module()
    loader = Mock()
    method.create_weights(
        layer,
        input_size_per_partition=128,
        output_partition_sizes=[64, 64],
        input_size=256,
        output_size=128,
        params_dtype=torch.bfloat16,
        weight_loader=loader,
    )
    assert layer.weight.shape == (128, 64) and layer.weight.dtype == torch.uint8
    assert layer.weight.packed_dim == 1 and layer.weight.packed_factor == 2
    assert layer.weight_scale.shape == (128, 2) and layer.weight_scale.dtype == torch.float32
    assert layer.weight_scale.input_dim == 1 and layer.weight_scale.output_dim == 0
    assert layer.weight_scale.weight_loader is loader


def test_main_moe_adapter_registers_group_scales_and_bf16_delegate(monkeypatch):
    _enable(monkeypatch)
    scheme = schemes.AscendW4A4HiF4PseudoQuantFusedMoEMethod()
    method = AscendFusedMoEMethod(scheme, MagicMock())
    layer = torch.nn.Module()
    loader = Mock()
    method.create_weights(layer, 2, 128, 64, torch.bfloat16, weight_loader=loader)
    assert layer.w13_weight.shape == (2, 128, 64)
    assert layer.w2_weight.shape == (2, 128, 32)
    assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.uint8
    assert layer.w13_weight_scale.shape == (2, 128, 2)
    assert layer.w2_weight_scale.shape == (2, 128, 1)
    assert layer.w13_weight_scale.dtype == layer.w2_weight_scale.dtype == torch.float32
    assert layer.w13_weight_scale.quant_method == FusedMoeWeightScaleSupported.GROUP.value
    assert layer.w2_weight_scale.quant_method == FusedMoeWeightScaleSupported.GROUP.value
    assert layer.w13_weight.weight_loader is loader and not method.supports_eplb
