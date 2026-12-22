# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.quantization.hif4_activation import fake_quant_hif4, fake_quant_hif4_activation
from vllm_ascend.quantization.hif4_format import dequantize_hif4_weight, dequantize_hif4_weight_stack


def _example_block():
    x = torch.zeros(64, dtype=torch.bfloat16)
    x[[3, 9, 12, 13, 57, 62]] = torch.tensor([-2.5, 3, -2.375, -5, 4.5, 8.75], dtype=x.dtype)
    return x


def test_hif4_activation_known_example_block():
    # EA=1.25, with independently specified EB/EC decisions for this block.
    result = fake_quant_hif4_activation(_example_block().view(1, 64))
    expected = torch.zeros_like(result)
    expected[0, [3, 9, 12, 13, 57, 62]] = torch.tensor([-2.5, 3.125, -2.5, -5, 4.375, 8.75], dtype=expected.dtype)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def _scalar_reference(row):
    # An exhaustive E6M2 codebook and scalar subblocks provide an independent
    # reference for the reused example's scale and element rounding rules.
    codes = torch.arange(255)  # 0xff is the E6M2 NaN encoding, not a finite scale.
    table = (1 + codes.remainder(4).float() / 4) * torch.exp2((codes // 4 - 48).float())
    nominal = (row.float().abs().max() * 0.142578125).bfloat16().float()
    distances = (table - nominal).abs()
    candidates = torch.where(distances == distances.min())[0].tolist()
    code = min(candidates, key=lambda i: (i % 2, i))
    ea = table[code]
    inv = ea.reciprocal().bfloat16()
    result = torch.empty_like(row)
    for start8 in range(0, 64, 8):
        eb = int(row[start8 : start8 + 8].float().abs().max() * inv.float() >= 4)
        for start4 in (start8, start8 + 4):
            chunk = row[start4 : start4 + 4].float()
            ec = int(chunk.abs().max() * inv.float() / (2**eb) >= 2)
            units = chunk.abs() * inv.float() / (2**eb) / (2**ec) * 4
            mantissa = torch.floor(units + 0.5).clamp(max=7) * 0.25
            restored = chunk.sign() * mantissa * ea * (2**eb) * (2**ec)
            result[start4 : start4 + 4] = restored.to(row.dtype)
    return result


@pytest.mark.parametrize("factor", [0.0001, 0.25, 1, 32, 1000])
def test_hif4_multiple_blocks_match_independent_scalar_reference(factor):
    generator = torch.Generator().manual_seed(17)
    x = (torch.randn((2, 3, 128), generator=generator) * factor).bfloat16()
    # Noncontiguous leading axes must retain the token/head boundaries.
    x = x.transpose(0, 1)
    result = fake_quant_hif4_activation(x)
    expected = torch.stack([_scalar_reference(row) for row in x.reshape(-1, 64)]).reshape(x.shape)
    assert result.shape == x.shape and result.dtype == x.dtype
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(1, 128), (0, 128), (3, 0, 128)])
def test_hif4_zero_and_empty_inputs(shape):
    x = torch.zeros(shape, dtype=torch.bfloat16)
    torch.testing.assert_close(fake_quant_hif4_activation(x), x, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(64,), (2, 63), (2, 0)])
def test_hif4_rejects_invalid_groups(shape):
    with pytest.raises(ValueError, match="divisible by 64"):
        fake_quant_hif4_activation(torch.zeros(shape, dtype=torch.bfloat16))


def test_hif4_rejects_non_bf16_input():
    with pytest.raises(ValueError, match="requires BF16"):
        fake_quant_hif4_activation(torch.zeros(1, 64))


def test_activation_e6m2_saturates_below_reserved_nan_code():
    x = torch.full((1, 64), 400000.0, dtype=torch.bfloat16)
    # Max finite EA=1.5*2^15; both local exponents=1; max S1P2=1.75.
    expected = torch.full_like(x, (1.5 * 2.0**15) * 4 * 1.75)
    torch.testing.assert_close(fake_quant_hif4_activation(x), expected, rtol=0, atol=0)


def test_activation_uses_reused_examples_half_away_rounding():
    x = torch.zeros(1, 64, dtype=torch.bfloat16)
    x[0, :4] = torch.tensor([0.125, -0.125, 0.625, -0.625], dtype=x.dtype)
    x[0, -1] = 7.0  # EA=1.0; the first subblocks have EB=EC=0.
    expected = torch.tensor([0.25, -0.25, 0.75, -0.75], dtype=x.dtype)
    torch.testing.assert_close(fake_quant_hif4_activation(x)[0, :4], expected, rtol=0, atol=0)


def test_weight_scale_nan_bit_container_is_preserved():
    packed = torch.tensor([[0x7FFF5FC0]], dtype=torch.int32).view(torch.float32)
    assert torch.isnan(packed).all()
    weight = torch.full((1, 32), 0x11, dtype=torch.uint8)
    result = dequantize_hif4_weight(weight, packed)
    assert torch.isfinite(result).all() and (result != 0).all()
    # First value: code .25, EA=1, EB=EC=1.
    assert result[0, 0] == 1


@pytest.mark.parametrize("level,bit", [(2, i) for i in range(8)] + [(3, i) for i in range(16)])
def test_modelslim_little_endian_scale_subblock_order(level, bit):
    # ModelSlim e8e24e72 packs EA into the low byte, then EB, then EC.
    # Set one local scale bit, independently identifying the affected values.
    shift = (8 if level == 2 else 16) + bit
    packed = torch.tensor([[0xC0 | (1 << shift)]], dtype=torch.int64).to(torch.int32).view(torch.float32)
    result = dequantize_hif4_weight(torch.full((1, 32), 0x11, dtype=torch.uint8), packed)
    expected = torch.full((1, 64), 0.25, dtype=torch.bfloat16)
    span = 8 if level == 2 else 4
    expected[0, bit * span : (bit + 1) * span] *= 2
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_weight_expert_stack_preserves_nibble_order_and_sign():
    # EA=1 (E6M2 code 0xc0), EB=EC=0.
    scale = torch.tensor([[0xC0]], dtype=torch.int32).view(torch.float32)
    weight = torch.full((1, 32), 0xA3, dtype=torch.uint8)
    result = dequantize_hif4_weight_stack(weight.unsqueeze(0).repeat(2, 1, 1), scale.unsqueeze(0).repeat(2, 1, 1))
    expected = torch.tensor([0.75, -0.5], dtype=torch.bfloat16).repeat(2, 1, 32)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_expert_stack_reuses_storage_for_bf16_moe_transpose():
    weight = torch.randint(0, 256, (2, 3, 32), generator=torch.Generator().manual_seed(41), dtype=torch.uint8)
    scale = torch.full((2, 3, 1), 0xC0, dtype=torch.int32).view(torch.float32)
    expected = torch.stack([dequantize_hif4_weight(weight[i], scale[i]) for i in range(2)])
    decoded = dequantize_hif4_weight_stack(weight, scale)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
    # This is the actual layout preparation used by the BF16 MoE delegate.
    prepared = decoded.transpose(1, 2).contiguous()
    assert prepared.data_ptr() == decoded.data_ptr()
    torch.testing.assert_close(prepared, expected.transpose(1, 2), rtol=0, atol=0)


def test_weight_scale_shape_mismatch_fails_before_forward():
    with pytest.raises(ValueError, match="does not match weight"):
        dequantize_hif4_weight(torch.zeros(2, 32, dtype=torch.uint8), torch.zeros(2, 2))


def test_modelslim_weight_decoder_preserves_subblock_order():
    expected = torch.full((1, 64), 0.9375, dtype=torch.bfloat16)
    expected[:, :8] = 1.875
    expected[:, 28:36] = 1.875
    expected[:, 56:] = 1.875
    # ModelSlim e8e24e72 layout: EA=0xc1; EB=0x81; EC=0x0180.
    weight = torch.full((1, 32), 0x33, dtype=torch.uint8)
    # Use explicit hexadecimal assembly so endian order is visible.
    bits = torch.tensor([[(0x0180 << 16) | (0x81 << 8) | 0xC1]], dtype=torch.int64).int().view(torch.float32)
    torch.testing.assert_close(dequantize_hif4_weight(weight, bits), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [1, 63, 64, 65, 128])
def test_reused_function_preserves_padding_shape_and_dtype(dtype, width):
    x = torch.randn(2, 3, width, generator=torch.Generator().manual_seed(9)).to(dtype).transpose(0, 1)
    result = fake_quant_hif4(x)
    assert result.shape == x.shape and result.dtype == x.dtype and result.device == x.device
    padded = torch.nn.functional.pad(x, (0, (-width) % 64))
    torch.testing.assert_close(result, fake_quant_hif4(padded)[..., :width], rtol=0, atol=0)


@pytest.mark.parametrize("width", [64, 128, 256])
def test_a3_scratch_preserves_activation_bits_and_input(width):
    raw = torch.arange(65536).short().reshape(width, -1).T
    x = raw.view(torch.bfloat16)
    before = raw.clone()
    expected = fake_quant_hif4_activation(x)
    actual = fake_quant_hif4_activation(x, reuse_scratch=True)
    assert torch.equal(raw, before)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
