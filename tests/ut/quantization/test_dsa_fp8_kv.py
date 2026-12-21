# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.quantization.mxfp8_simulation import fake_quant_dsa_fp8_kv


def reference(x):
    blocks = x.float().reshape(-1, 128)
    scale = blocks.abs().max(dim=-1, keepdim=True).values / 448
    scale[scale == 0] = 1
    codes = (blocks / scale).to(torch.float8_e4m3fn)
    return (codes.float() * scale).reshape(x.shape).bfloat16()


@pytest.mark.parametrize("tokens", [0, 1, 37, 257])
def test_real_fp8_round_trip(tokens):
    x = torch.randn(tokens, 576, generator=torch.Generator().manual_seed(tokens)).bfloat16()
    original = x.clone()
    actual = fake_quant_dsa_fp8_kv(x[:, :512], 128)
    torch.testing.assert_close(actual, reference(x[:, :512]), rtol=0, atol=0)
    assert torch.equal(x, original)


def test_dsa_fp8_bf16_mantissa_ratios_across_rounding_boundaries():
    # Include the 186/248 ratio where an approximate FP32 divide changes
    # which side of an E4M3FN midpoint is selected on A3.
    mantissas = torch.arange(128, 256).float()
    values = mantissas[None, None, :] * torch.exp2(-torch.arange(20).float()[:, None, None])
    blocks = torch.minimum(values, mantissas[None, :, None])
    for column in (0, -1):
        x = blocks.clone()
        x[:, :, column] = mantissas
        x = x.bfloat16()
        x[..., 1::2].neg_()
        torch.testing.assert_close(fake_quant_dsa_fp8_kv(x, 128), reference(x), rtol=0, atol=0)


def test_fp8_halfway_rounding_and_independent_blocks():
    positive = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    ties = (positive[1:] + positive[:-1]) / 2
    row = torch.cat((ties, torch.tensor([0.0, 448.0])))
    x = torch.stack((row, -row, row * 0.375, torch.zeros_like(row))).reshape(1, 1, 512).bfloat16()
    actual = fake_quant_dsa_fp8_kv(x, 128)
    torch.testing.assert_close(actual, reference(x), rtol=0, atol=0)
    assert not torch.equal(actual, x)
    assert torch.equal(actual[..., :128], fake_quant_dsa_fp8_kv(x[..., :128], 128))


@pytest.mark.parametrize("x", [torch.zeros(512), torch.zeros(129).bfloat16(), torch.zeros(2, 0).bfloat16()])
def test_invalid_latent(x):
    with pytest.raises(ValueError, match="BF16"):
        fake_quant_dsa_fp8_kv(x, 128)
