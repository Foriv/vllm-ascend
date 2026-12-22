# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.quantization import mxfp8_simulation as mx


def reference_activation(x):
    # Independent CPU reference: extract block exponents via frexp, round by
    # casting to actual E4M3FN, then undo the scale in double precision.
    blocks = F.pad(x.double(), (0, -x.size(-1) % 32)).unflatten(-1, (-1, 32))
    _, exponents = torch.frexp(blocks.abs().amax(-1, keepdim=True))
    scale = torch.exp2((exponents - 1 - 8).clamp_min(-127).double())
    codes = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (codes.double() * scale).flatten(-2)[..., : x.size(-1)].bfloat16()


def test_decode_all_weight_and_scale_bytes(monkeypatch):
    monkeypatch.setattr(mx, "_DECODE_TILE_ELEMENTS", 1024)
    raw = torch.arange(256).byte().repeat(256, 1)
    scale = torch.arange(256).byte().view(-1, 1).expand(-1, 8)
    expected = raw.view(torch.float8_e4m3fn).double() * torch.exp2(scale[:, :1].double() - 127)
    expected[-1] = torch.nan
    actual = mx.dequantize_mxfp8_weight(raw, scale)
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0, equal_nan=True)
    assert actual[127, 128].signbit()


def test_decode_strided_partial_groups():
    raw = torch.arange(132).byte().view(2, 66)[:, ::2].view(torch.float8_e4m3fn)
    scales = torch.tensor([[127, 122], [125, 129]], dtype=torch.uint8)
    expected = raw.float() * torch.tensor([[1.0, 1 / 32], [0.25, 4.0]]).repeat_interleave(32, 1)[:, :33]
    torch.testing.assert_close(
        mx.dequantize_mxfp8_weight(raw, scales), expected.bfloat16(), rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.parametrize("width", [1, 31, 32, 33, 64, 128, 3072, 7168])
def test_activation_strided_and_partial_groups(width):
    x = torch.randn(2, 3, width * 2, generator=torch.Generator().manual_seed(17)).bfloat16()[..., ::2]
    before = x.clone()
    torch.testing.assert_close(mx.fake_quant_mxfp8_activation(x), reference_activation(x), rtol=0, atol=0)
    assert torch.equal(x, before)


def test_all_finite_bf16_codes_and_saturation():
    x = torch.arange(65536).short().view(torch.bfloat16)
    x = x[x.isfinite()].view(-1, 1)
    # Every finite value as a block maximum and relative to a fixed maximum.
    for anchor in (torch.zeros_like(x), torch.full_like(x, 496.0)):
        blocks = torch.cat((x, anchor), dim=1)
        actual = mx.fake_quant_mxfp8_activation(blocks)
        torch.testing.assert_close(actual, reference_activation(blocks), rtol=0, atol=0)


def test_activation_ties_subnormals_and_saturation():
    x = torch.tensor([496, -480, 1.0625, 1.1875, 2**-10, -3 * 2**-10, -0.0], dtype=torch.bfloat16)
    expected = torch.tensor([448, -448, 1, 1.25, 0, -(2**-8), -0.0], dtype=torch.bfloat16)
    assert torch.equal(mx.fake_quant_mxfp8_activation(x).view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_activation_only_invalidates_one_group(bad):
    x = torch.ones((2, 64), dtype=torch.bfloat16)
    x[0, 31] = bad
    y = mx.fake_quant_mxfp8_activation(x)
    assert y[0, :32].isnan().all()
    assert torch.equal(y[0, 32:], x[0, 32:])
    assert torch.equal(y[1], x[1])


def test_empty_and_invalid_inputs():
    x = torch.empty(0, 32, dtype=torch.bfloat16)
    assert mx.fake_quant_mxfp8_activation(x).shape == x.shape
    with pytest.raises(ValueError, match="BF16"):
        mx.fake_quant_mxfp8_activation(x.float())
    with pytest.raises(ValueError, match="E8M0"):
        mx.dequantize_mxfp8_weight(torch.zeros(2, 33, dtype=torch.uint8), torch.zeros(2, 1, dtype=torch.uint8))
    with pytest.raises(ValueError, match="E4M3"):
        mx.dequantize_mxfp8_weight(torch.zeros(2, 32), torch.ones(2, 1, dtype=torch.uint8))


def test_weight_lookup_and_checkpoint_do_not_alias_results():
    raw = torch.arange(256).byte().reshape(4, 64)
    scale = torch.tensor([[0, 127], [128, 255], [254, 0], [127, 1]], dtype=torch.uint8)
    saved = raw.clone(), scale.clone()
    table = mx._weight_lookup(raw.device)
    first = mx.dequantize_mxfp8_weight(raw, scale)
    expected = first.view(torch.int16).clone()
    first.zero_()
    second = mx.dequantize_mxfp8_weight(raw, scale)
    assert torch.equal(second.view(torch.int16), expected)
    assert table is mx._weight_lookup(raw.device)
    assert torch.equal(raw, saved[0]) and torch.equal(scale, saved[1])
