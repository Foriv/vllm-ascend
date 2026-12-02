# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Checkpoint weight contracts, independent of a full model load."""

import math

import pytest
import torch

from vllm_ascend.quantization.hif4_format import (
    dequantize_hif4_weight,
    dequantize_hif4_weight_stack,
    unpack_hif4_scales,
)


@pytest.mark.parametrize("case", ["all_ea", "single_bits", "strided", "empty", "scalar"])
def test_scale_unpack_exact_scalar_reference(case):
    if case == "all_ea":
        words = (torch.arange(256, dtype=torch.int64) | (0xFFFF5F << 8)).int().reshape(16, 16)
    elif case == "single_bits":
        words = torch.tensor([1 << i for i in range(32)], dtype=torch.int64).int().reshape(4, 8)
    elif case == "strided":
        words = torch.randint(-(1 << 31), 1 << 31, (7, 18), generator=torch.Generator().manual_seed(103)).int()[:, ::2]
    elif case == "empty":
        words = torch.empty((0, 3), dtype=torch.int32)
    else:
        words = torch.tensor(0x7FFF5FC1, dtype=torch.int32)
    before = words.clone()
    l1, l2, l3 = unpack_hif4_scales(words.view(torch.float32))
    values = [int(x) & 0xFFFFFFFF for x in words.flatten().tolist()]
    expected = torch.tensor([math.ldexp(1 + (x & 3) / 4, ((x & 255) >> 2) - 48) for x in values])
    torch.testing.assert_close(l1, expected.reshape(words.shape), rtol=0, atol=0)
    for actual, start, width in [(l2, 8, 8), (l3, 16, 16)]:
        flags = torch.tensor(
            [[(x >> bit) & 1 for bit in range(start, start + width)] for x in values], dtype=torch.int8
        )
        assert torch.equal(actual, flags.reshape(*words.shape, width))
    assert torch.equal(words, before)


def _scalar_weight_reference(packed, scale_bits):
    # Scalar oracle from ModelSlim's exported bit fields, not the decoder's
    # helpers. In particular, never convert the F32 scale container numerically.
    rows = []
    for row, scales in zip(packed.tolist(), scale_bits.tolist()):
        values = []
        for i in range(len(row) * 2):
            code = (row[i // 2] >> (4 * (i % 2))) & 15
            bits = scales[i // 64] & 0xFFFFFFFF
            ea = bits & 255
            base = math.ldexp(1 + (ea & 3) / 4, (ea >> 2) - 48)
            exponent = ((bits >> (8 + i % 64 // 8)) & 1) + ((bits >> (16 + i % 64 // 4)) & 1)
            values.append((-1 if code & 8 else 1) * (code & 7) / 4 * base * (2**exponent))
        rows.append(values)
    return torch.tensor(rows, dtype=torch.bfloat16)


@pytest.mark.parametrize("scale_word", [0xC0, 0x018081C1, 0x7FFF5FC0, 0xFFFF00BE])
def test_all_packed_bytes_against_scalar_export_format(scale_word):
    packed = torch.arange(256, dtype=torch.int64).to(torch.uint8).reshape(1, 256)
    bits = torch.full((1, 8), scale_word, dtype=torch.int64).int()
    scales = bits.view(torch.float32)
    before = scales.view(torch.int32).clone()
    actual = dequantize_hif4_weight(packed, scales)
    torch.testing.assert_close(actual, _scalar_weight_reference(packed, bits), rtol=0, atol=0)
    assert torch.equal(scales.view(torch.int32), before)


@pytest.mark.parametrize("parts", [2, 4])
@pytest.mark.parametrize("axis", [0, 1])
def test_tp_aligned_shards_reconstruct_the_same_weight(parts, axis):
    generator = torch.Generator().manual_seed(47)
    packed = torch.randint(0, 256, (8, 128), generator=generator, dtype=torch.uint8)
    bits = torch.randint(0, 1 << 24, (8, 4), generator=generator, dtype=torch.int64) * 256 + 0xC1
    bits = bits.int()
    scales = bits.view(torch.float32)
    expected = _scalar_weight_reference(packed, bits)
    shards = [dequantize_hif4_weight(w, s) for w, s in zip(packed.chunk(parts, axis), scales.chunk(parts, axis))]
    torch.testing.assert_close(torch.cat(shards, axis), expected, rtol=0, atol=0)


@pytest.mark.parametrize("experts,outputs,width", [(1, 1, 64), (3, 5, 128), (4, 7, 256)])
def test_expert_layout_with_distinct_scales_and_strided_input(experts, outputs, width):
    generator = torch.Generator().manual_seed(53)
    packed = torch.randint(0, 256, (experts, outputs, width), generator=generator, dtype=torch.uint8)[..., ::2]
    bits = torch.randint(0, 1 << 24, (experts, outputs, width // 32), generator=generator) * 256 + 0xBD
    bits = bits.int()[..., ::2]
    scales = bits.view(torch.float32)
    before = packed.clone(), bits.clone()
    expected = torch.stack([_scalar_weight_reference(w, s) for w, s in zip(packed, bits)])
    actual = dequantize_hif4_weight_stack(packed, scales)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.transpose(1, 2).contiguous().data_ptr() == actual.data_ptr()
    assert torch.equal(packed, before[0]) and torch.equal(scales.view(torch.int32), before[1])
