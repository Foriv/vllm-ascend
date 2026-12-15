# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-device eager Linear check. Run with exactly one assigned A3 visible."""

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.quantization.methods.w8a8.mxfp8_simulated_linear import SimulatedMXFP8LinearMethod
from vllm_ascend.quantization.mxfp8_simulation import fake_quant_mxfp8_activation


@torch.inference_mode()
def check_linear(device: torch.device, width: int) -> None:
    gen = torch.Generator().manual_seed(width)
    rows = 256
    # CPU sources resemble the two ModelSlim safetensors for a single Linear.
    codes = torch.randn(rows, width, generator=gen).mul_(32).to(torch.float8_e4m3fn)
    scales = torch.randint(113, 128, (rows, width // 32), dtype=torch.uint8, generator=gen)
    weight = (codes.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, 1)).bfloat16()
    method = SimulatedMXFP8LinearMethod()
    layer = torch.nn.Module()
    with torch.device(device):
        method.create_weights(layer, width, [rows], width, rows, torch.bfloat16)
    layer.weight.weight_loader(layer.weight, codes)
    layer.weight_scale.weight_loader(layer.weight_scale, scales)
    method.process_weights_after_loading(layer)
    assert layer.weight.device == device
    torch.testing.assert_close(layer.weight.cpu(), weight, rtol=0, atol=0)
    ptr = layer.weight.data_ptr()
    for tokens in (1, 8, 2):
        x = torch.randn(tokens, width * 2, generator=gen).bfloat16()
        view = x[:, ::2]
        view[0, :32] = 0
        view[0, 32:36] = torch.tensor([496.0, -480.0, 1.0625, 1.1875])
        blocks = view.float().unflatten(-1, (-1, 32))
        _, exponent = torch.frexp(blocks.abs().amax(-1, keepdim=True))
        scale = torch.exp2((exponent - 9).clamp_min(-127).float())
        q = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        restored = (q.float() * scale).flatten(-2).bfloat16()
        inputs = x.to(device)[:, ::2]
        torch.testing.assert_close(fake_quant_mxfp8_activation(inputs).cpu(), restored, atol=0, rtol=0)
        # Use the same device GEMM for both sides to isolate the codec.
        expected = F.linear(restored.to(device), weight.to(device))
        actual = method.apply(layer, inputs)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert layer.weight.data_ptr() == ptr


if __name__ == "__main__":
    if not get_current_hardware_profile().supports(HardwareCapability.MXFP8_LINEAR_SIMULATION):
        raise RuntimeError("Requires the A3 build")
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expose exactly one allocated NPU")
    for width in (128, 3072, 7168):
        check_linear(torch.device("npu:0"), width)
        print(f"MXFP8 eager Linear passed: K={width}")
