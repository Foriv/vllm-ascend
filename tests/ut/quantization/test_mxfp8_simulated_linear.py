# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.layers.linear import LinearBase

from vllm_ascend import ascend_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import WeightFormat, get_hardware_profile
from vllm_ascend.quantization.configs import modelslim_config
from vllm_ascend.quantization.methods.w8a8.mxfp8_simulated_linear import SimulatedMXFP8LinearMethod
from vllm_ascend.quantization.mxfp8_simulation import dequantize_mxfp8_weight, fake_quant_mxfp8_activation


def test_load_merged_projection_then_reuse_bf16_weight():
    method = SimulatedMXFP8LinearMethod()
    layer = torch.nn.Module()

    def loader(param, shard, shard_id):
        assert shard.dtype == torch.uint8
        param.data[shard_id : shard_id + 1].copy_(shard)

    method.create_weights(layer, 64, [1, 1], 64, 2, torch.bfloat16, weight_loader=loader)
    for i, value in enumerate([-2.5, 1.25]):
        w = torch.full((1, 64), value).to(torch.float8_e4m3fn)
        layer.weight.weight_loader(layer.weight, w, i)
        layer.weight_scale.weight_loader(layer.weight_scale, torch.tensor([[126, 128]], dtype=torch.uint8), shard_id=i)
    method.process_weights_after_loading(layer)
    weight = layer.weight
    expected = torch.tensor([[-1.25, -5.0], [0.625, 2.5]], dtype=torch.bfloat16).repeat_interleave(32, 1)
    assert torch.equal(weight, expected) and weight.dtype == torch.bfloat16
    assert not weight.requires_grad and not hasattr(layer, "weight_scale")
    method.process_weights_after_loading(layer)
    for value in (1.0625, -1.1875):
        x = torch.full((2, 3, 64), value, dtype=torch.bfloat16)
        bias = torch.tensor([1.0, -2.0])
        rounded = torch.full_like(x, 1.0 if value > 0 else -1.25)
        y = method.apply(layer, x, bias)
        assert torch.equal(y, torch.nn.functional.linear(rounded, expected, bias.bfloat16()))
        assert layer.weight is weight


@pytest.mark.parametrize(
    "tp,local_k,full_k,has_loader",
    [
        (2, 48, 96, True),
        (2, 32, 128, True),
        (2, 64, 128, False),
        (16, 48, 768, True),
        (16, 2112, 33791, True),
        (16, 2112, 33792, False),
        (16, 0, 33792, True),
    ],
)
def test_row_shard_requires_aligned_tp_loader(tp, local_k, full_k, has_loader):
    method = SimulatedMXFP8LinearMethod()
    layer = torch.nn.Module()
    layer.tp_size = tp
    with pytest.raises(ValueError, match="TP loader"):
        method.create_weights(
            layer,
            local_k,
            [2],
            full_k,
            2,
            torch.bfloat16,
            weight_loader=MagicMock() if has_loader else None,
        )


def test_tp2_row_weight_scale_and_activation_boundaries():
    # Different bytes per group expose a scale offset accidentally measured in channels.
    weight = torch.tensor([[1.0, -2.0, 0.5, 4.0], [-1.0, 2.0, -0.5, 1.0]]).repeat_interleave(32, dim=1)
    scale = torch.tensor([[126, 127, 128, 129], [130, 129, 128, 127]], dtype=torch.uint8)
    x = torch.tensor([[1.0625, -1.1875, 1.0625, -1.1875]]).repeat_interleave(32, 1).bfloat16()
    decoded = (weight * torch.exp2(scale.float() - 127).repeat_interleave(32, 1)).bfloat16()
    rounded = torch.tensor([[1.0, -1.25, 1.0, -1.25]]).repeat_interleave(32, 1).bfloat16()
    partials = []
    for rank in range(2):

        def row_loader(param, data, rank=rank):
            assert param.input_dim == 1 and data.dtype == torch.uint8
            size = param.shape[1]
            param.data.copy_(data.narrow(1, rank * size, size))

        method = SimulatedMXFP8LinearMethod()
        layer = torch.nn.Module()
        layer.tp_size = 2
        method.create_weights(layer, 64, [2], 128, 2, torch.bfloat16, weight_loader=row_loader)
        layer.weight.weight_loader(layer.weight, weight.to(torch.float8_e4m3fn))
        layer.weight_scale.weight_loader(layer.weight_scale, scale)
        method.process_weights_after_loading(layer)
        assert torch.equal(layer.weight, decoded.chunk(2, dim=1)[rank])
        partials.append(method.apply(layer, x.chunk(2, dim=1)[rank]))
    assert torch.equal(partials[0] + partials[1], torch.nn.functional.linear(rounded, decoded))


def test_tp16_dense_down_all_shards_match_unpartitioned_weight_and_qdq():
    # Kimi K3.1 dense down. Check the actual reduction width with just two output rows.
    tp, width = 16, 33792
    local_k = width // tp
    generator = torch.Generator().manual_seed(42)
    weight = torch.randn(2, width, generator=generator).to(torch.float8_e4m3fn)
    scales = torch.randint(120, 132, (2, width // 32), dtype=torch.uint8, generator=generator)
    x = torch.randn(3, width, generator=generator).bfloat16()
    decoded = dequantize_mxfp8_weight(weight, scales)
    rounded = fake_quant_mxfp8_activation(x)
    for rank in range(tp):
        layer = torch.nn.Module()
        layer.tp_size = tp

        def row_loader(param, data, rank=rank):
            assert param.input_dim == 1 and data.dtype == torch.uint8
            param.data.copy_(data.chunk(tp, dim=1)[rank])

        method = SimulatedMXFP8LinearMethod()
        method.create_weights(layer, local_k, [2], width, 2, torch.bfloat16, weight_loader=row_loader)
        assert layer.weight_scale.shape == (2, 66)
        layer.weight.weight_loader(layer.weight, weight)
        layer.weight_scale.weight_loader(layer.weight_scale, scales)
        method.process_weights_after_loading(layer)
        channels = slice(rank * local_k, (rank + 1) * local_k)
        assert torch.equal(layer.weight, decoded[:, channels])
        local_x = x[:, channels].contiguous()
        assert torch.equal(fake_quant_mxfp8_activation(local_x), rounded[:, channels])
        expected = torch.nn.functional.linear(rounded[:, channels].contiguous(), decoded[:, channels].contiguous())
        assert torch.equal(method.apply(layer, local_x), expected)


def test_missing_scale_and_bad_input_rejected():
    method = SimulatedMXFP8LinearMethod()
    layer = torch.nn.Module()
    method.create_weights(layer, 64, [2], 64, 2, torch.bfloat16)
    with pytest.raises(ValueError, match="E4M3"):
        layer.weight.weight_loader(layer.weight, torch.ones(2, 64))
    layer.weight.weight_loader(layer.weight, torch.zeros_like(layer.weight))
    with pytest.raises(ValueError, match="E8M0"):
        layer.weight_scale.weight_loader(layer.weight_scale, torch.ones(2, 2))
    with pytest.raises(ValueError, match="Incomplete"):
        method.process_weights_after_loading(layer)


@pytest.mark.parametrize("device", [AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("recipe", ["W8A8_MXFP8", "W8A8_DYNAMIC"])
def test_only_opted_in_a3_mxfp8_uses_simulation(monkeypatch, device, enabled, recipe):
    profile = get_hardware_profile(device)
    assert profile.supports_weight_format(WeightFormat.MXFP8) == (device == AscendDeviceType.A5)
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31")))
    options = ascend_config.QuantizationSimulationConfig(mxfp8_linear=enabled)
    monkeypatch.setattr(
        ascend_config, "get_ascend_config", lambda: SimpleNamespace(quantization_simulation_config=options)
    )
    monkeypatch.setattr(modelslim_config, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config", lambda: config)
    native = MagicMock()
    monkeypatch.setattr(modelslim_config, "create_scheme_for_layer", native)
    prefix = "model.layers.0.mlp.down_proj"
    quant = modelslim_config.AscendModelSlimConfig({prefix + ".weight": recipe})
    method = quant.get_quant_method(MagicMock(spec=LinearBase), prefix)
    if device == AscendDeviceType.A3 and enabled and recipe == "W8A8_MXFP8":
        assert isinstance(method, SimulatedMXFP8LinearMethod)
        native.assert_not_called()
    else:
        native.assert_called_once_with(recipe, prefix, "linear")
        assert method is not None and method.quant_method is native.return_value


def test_nested_kimi_text_kda_uses_software_linear(monkeypatch):
    # The multimodal root is kimi_k31. The effective config inside KDA
    # construction belongs to its text model.
    runtime = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_linear")))
    options = ascend_config.QuantizationSimulationConfig(mxfp8_linear=True, hif4_weights=True, indexer_hif4=True)
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(
        modelslim_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    monkeypatch.setattr(
        ascend_config, "get_ascend_config", lambda: SimpleNamespace(quantization_simulation_config=options)
    )
    prefix = "model.layers.0.self_attn"
    shards = ["q_proj", "k_proj", "v_proj"]
    config = modelslim_config.AscendModelSlimConfig({f"{prefix}.{key}.weight": "W8A8_MXFP8" for key in shards})
    config.packed_modules_mapping = {"in_proj_qkv": shards}
    monkeypatch.setattr(config, "_update_packed_modules_mapping", lambda model_type: None)
    method = config.get_quant_method(MagicMock(spec=LinearBase), f"{prefix}.in_proj_qkv")
    assert isinstance(method, SimulatedMXFP8LinearMethod)
