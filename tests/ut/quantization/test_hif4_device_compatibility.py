# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.quantization.hif4_activation import (
    _e6m2_rounding_step,
    fake_quant_hif4_activation,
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


def test_fake_quant_nan_keeps_block_scope():
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    x[0, 0] = float("nan")
    decoded = fake_quant_hif4_activation(x)
    assert decoded[0, :64].isnan().all()
    assert decoded[0, 64:].isfinite().all()
    assert decoded[1].isfinite().all()


@pytest.mark.parametrize("offset,value", [(1, 30), (4, 30), (4, 50)])
def test_fake_quant_exactly_representable_local_scales(offset, value):
    x = torch.zeros(1, 64, dtype=torch.bfloat16)
    x[0, 0], x[0, offset] = 70, value
    torch.testing.assert_close(fake_quant_hif4_activation(x), x, rtol=0, atol=0)
