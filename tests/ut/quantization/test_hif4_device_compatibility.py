# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.quantization.hif4_activation import (
    _e6m2_rounding_step,
    fake_quant_hif4_activation,
    pack_hif4_key,
    unpack_hif4_key,
)


def test_scale_step_matches_frexp_for_every_clamped_bf16_value():
    # Production bases are BF16-rounded, then clamped. Enumerate every input
    # bit pattern, including zero/subnormals/infinities before that clamp.
    bits = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
    base = bits.view(torch.bfloat16).float().abs().clamp(2.0**-48, 1.5 * 2.0**15)
    base = torch.unique(base[~base.isnan()])
    base = torch.stack((base, base)).T  # Also exercise noncontiguous input.
    _, exponent = torch.frexp(base)
    expected = torch.exp2(exponent.float() - 3)
    torch.testing.assert_close(_e6m2_rounding_step(base), expected, rtol=0, atol=0)


def test_scale_step_matches_frexp_next_to_power_of_two_boundaries():
    powers = torch.exp2(torch.arange(-48, 16, dtype=torch.float32))
    base = torch.cat(
        (
            torch.nextafter(powers, torch.zeros_like(powers)),
            powers,
            torch.nextafter(powers, torch.full_like(powers, float("inf"))),
        )
    ).clamp(2.0**-48, 1.5 * 2.0**15)
    _, exponent = torch.frexp(base)
    torch.testing.assert_close(_e6m2_rounding_step(base), torch.exp2(exponent.float() - 3), rtol=0, atol=0)


def test_packed_nan_scale_keeps_reserved_byte_and_block_scope():
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    x[0, 0] = float("nan")
    packed, scales = pack_hif4_key(x)
    assert scales.dtype == torch.uint8
    assert scales[0, 0] == 255
    assert scales[0, 4] != 255
    decoded = unpack_hif4_key(packed, scales)
    assert decoded[0, :64].isnan().all()
    assert decoded[0, 64:].isfinite().all()
    assert decoded[1].isfinite().all()


@pytest.mark.parametrize(
    "offset,value,expected_code,expected_ec", [(1, 30, 0x37, 1), (4, 30, 0x06, 1), (4, 50, 0x05, 3)]
)
def test_packed_local_scales_and_nibble_order(offset, value, expected_code, expected_ec):
    x = torch.zeros(1, 64, dtype=torch.bfloat16)
    x[0, 0], x[0, offset] = 70, value
    packed, scales = pack_hif4_key(x)
    assert packed[0, offset // 2] == expected_code
    assert scales.tolist() == [[0xCD, 1, expected_ec, 0]]
    torch.testing.assert_close(unpack_hif4_key(packed, scales), x, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(0, 128), (2, 0, 128), (2, 3, 128)])
def test_packed_round_trip_matches_fake_quant(shape):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(19)).bfloat16()
    if x.ndim > 2:
        x = x.transpose(0, 1)
    packed, scales = pack_hif4_key(x)
    torch.testing.assert_close(unpack_hif4_key(packed, scales), fake_quant_hif4_activation(x), rtol=0, atol=0)
