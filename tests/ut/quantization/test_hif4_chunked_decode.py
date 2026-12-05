# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.quantization import hif4_format as fmt


def _reference(packed, scales, dtype):
    # Independent CPU position-based unpacking; no production decoder calls.
    width = packed.shape[-1] * 2
    positions = torch.arange(width)
    code = (packed.to(torch.int64)[..., positions // 2] >> ((positions % 2) * 4)) & 15
    bits = scales.contiguous().view(torch.int32).to(torch.int64)[..., positions // 64]
    l1_code = bits & 255
    scale = (1 + (l1_code & 3).float() / 4) * torch.exp2(((l1_code >> 2) - 48).float())
    scale *= 1 + ((bits >> (8 + (positions % 64) // 8)) & 1).float()
    scale *= 1 + ((bits >> (16 + (positions % 64) // 4)) & 1).float()
    magnitude = (code & 7).float() / 4
    return (torch.where((code & 8) != 0, -magnitude, magnitude) * scale).to(dtype)


@pytest.mark.parametrize("flags", [0, 0xFFFFFF00, 0xAAAAAA00, 0x55555500])
def test_all_scale_codes_and_signed_nibbles_remain_finite_and_bit_exact(flags):
    scales = (torch.arange(256, dtype=torch.int64) | flags).to(torch.int32).view(torch.float32).view(256, 1)
    packed = torch.tensor([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], dtype=torch.uint8).repeat(256, 4)
    before = scales.view(torch.int32).clone()
    actual = fmt.dequantize_hif4_weight(packed, scales)
    expected = _reference(packed, scales, torch.bfloat16)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))  # includes negative zero
    assert torch.equal(scales.view(torch.int32), before)


@pytest.mark.parametrize("budget", [64, 384, 1024, 4096])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_tiles_match_independent_reference_and_bound_intermediates(monkeypatch, budget, strided, dtype):
    generator = torch.Generator().manual_seed(53)
    weight = torch.randint(0, 256, (7, 5, 128 if strided else 64), generator=generator, dtype=torch.uint8)
    scales = torch.randint(-(1 << 31), 1 << 31, (7, 5, 4 if strided else 2), generator=generator, dtype=torch.int64)
    scales = scales.to(torch.int32).view(torch.float32)
    if strided:
        weight, scales = weight[..., ::2], scales[..., ::2]
    expected = _reference(weight, scales, dtype)
    monkeypatch.setattr(fmt, "HIF4_DECODE_TILE_ELEMENTS", budget)
    decode = fmt.dequantize_hif4_weight
    seen = []

    def bounded(packed, scale, **kwargs):
        seen.append(packed.numel() * 2)
        return decode(packed, scale, **kwargs)

    monkeypatch.setattr(fmt, "dequantize_hif4_weight", bounded)
    output = torch.empty((7, 128, 5), dtype=dtype)
    actual = fmt.dequantize_hif4_weight_stack(weight, scales, dtype=dtype, out=output)
    assert actual.data_ptr() == output.data_ptr()
    assert max(seen) <= max(budget, 128)  # a single row is the minimum tile
    if budget == 4096:
        assert len(seen) < weight.shape[0]  # exercises batching across experts
    view_dtype = torch.int16 if dtype == torch.bfloat16 else torch.int32
    assert torch.equal(actual.contiguous().view(view_dtype), expected.contiguous().view(view_dtype))


def test_decoder_does_not_extract_device_scalars(monkeypatch):
    weight = torch.full((3, 9, 32), 0x98, dtype=torch.uint8)
    scales = torch.full((3, 9, 1), -1, dtype=torch.int32).view(torch.float32)
    expected = _reference(weight, scales, torch.bfloat16)

    def forbidden(*args, **kwargs):
        raise AssertionError("decoder must not extract device values on the host")

    with monkeypatch.context() as patch:
        for name in ("__bool__", "item", "tolist", "cpu"):
            patch.setattr(torch.Tensor, name, forbidden)
        patch.setattr(fmt, "HIF4_DECODE_TILE_ELEMENTS", 1024)
        actual = fmt.dequantize_hif4_weight_stack(weight, scales)
        linear = torch.empty((9, 64), dtype=torch.bfloat16)
        fmt.dequantize_hif4_linear_into(weight[0], scales[0], linear)
    assert torch.equal(actual.contiguous().view(torch.int16), expected.view(torch.int16))
    assert torch.equal(linear.view(torch.int16), expected[0].view(torch.int16))


def test_empty_expert_stack_and_invalid_block_size():
    result = fmt.dequantize_hif4_weight_stack(torch.empty(0, 3, 32, dtype=torch.uint8), torch.empty(0, 3, 1))
    assert result.shape == (0, 3, 64)
    with pytest.raises(ValueError, match="block_size"):
        fmt.dequantize_hif4_weight_stack(torch.empty(0, 3, 32, dtype=torch.uint8), torch.empty(0, 3, 1), block_size=0)
