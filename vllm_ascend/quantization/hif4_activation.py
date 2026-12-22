"""HiF4 fake quantization reused from JustQJ/fakequant-intro.

Source: https://github.com/JustQJ/fakequant-intro/blob/
18f99d7f774fbb4bf5d45cef046ab254badff7cf/fakequant-imp.md#hif4
Source document Git blob: a1de6dafc6b88d57457387f0e2ff47377663d9f6

fake_quant_hif4 preserves the Q reference's rounding rules with device-native
scale exponent extraction. Both Q and each new K use the same round trip;
the indexer cache stores restored BF16 values.
This example is not claimed to match a native A6 kernel bit for bit.
"""

import torch
import torch.nn.functional as F

from .hif4_bitwise import hif4_shift_amount
from .hif4_format import HIF4_BLOCK_SIZE, HIF4_SCALE_MANTISSA_BITS

_FLOAT32_MANTISSA_BITS = 23
_FLOAT32_EXPONENT_MASK = 0xFF


def _e6m2_rounding_step(base: torch.Tensor) -> torch.Tensor:
    """Return the E6M2 step for clamped positive, normal FP32 base values.

    For base = significand * 2**e, the step is 2**(e - 2).
    Subtracting two from the biased FP32 exponent constructs that power of
    two exactly, without frexp's NPU-to-CPU fallback. The caller clamps finite
    base values to [2**-48, 1.5 * 2**15], so the step stays normal. NaN bases
    remain NaN in the subsequent arithmetic, irrespective of their step.
    """
    bits = base.contiguous().view(torch.int32)
    shift = hif4_shift_amount(bits, _FLOAT32_MANTISSA_BITS)
    exponent_bits = (bits >> shift) & _FLOAT32_EXPONENT_MASK
    step_bits = (exponent_bits - HIF4_SCALE_MANTISSA_BITS) << shift
    return step_bits.view(torch.float32)


def fake_quant_hif4(x, *, reuse_scratch: bool = False):
    pad = (-x.shape[-1]) % 64
    values = x.float() if reuse_scratch and not pad else F.pad(x.float(), (0, pad))
    blocks = values.unflatten(-1, (-1, 64))
    blocks = blocks.unflatten(-1, (8, 2, 4))
    magnitude = blocks.abs() if reuse_scratch else None
    peak4 = (magnitude if magnitude is not None else blocks.abs()).amax(dim=-1, keepdim=True)
    peak8 = peak4.amax(dim=-2, keepdim=True)
    peak64 = peak8.amax(dim=-3, keepdim=True)

    # 模拟 BF16 下使用 1/7 倒数乘法。
    div7 = torch.full_like(peak64, 1.0 / 7, dtype=torch.bfloat16).float()
    base = (peak64 * div7).to(torch.bfloat16).float()
    base = base.clamp(2.0**-48, 1.5 * 2.0**15)
    step = _e6m2_rounding_step(base)
    base = (torch.round(base / step) * step).clamp(max=1.5 * 2.0**15)
    reciprocal = base.reciprocal().to(torch.bfloat16).float()

    scale8 = torch.where(peak8 * reciprocal >= 4.0, 2.0, 1.0)
    scale4 = torch.where(peak4 * reciprocal / scale8 >= 2.0, 2.0, 1.0)
    if magnitude is not None:
        # The two flags are powers of two. Combine them once per four
        # values, preserving the original reciprocal and half-up rounding.
        flags = scale8 * scale4
        units = magnitude.mul_(reciprocal).div_(flags).mul_(4.0)
        mantissa = units.add_(0.5).floor_().clamp_(max=7.0).mul_(0.25)
        restored = mantissa.mul_(blocks.sign()).mul_(base).mul_(flags)
        return restored.flatten(-4)[..., : x.shape[-1]].to(x.dtype)
    units = blocks.abs() * reciprocal / scale8 / scale4 * 4.0
    mantissa = torch.floor(units + 0.5).clamp(max=7.0) * 0.25
    restored = blocks.sign() * mantissa * base * scale8 * scale4
    return restored.flatten(-4)[..., : x.shape[-1]].to(x.dtype)


def _check_activation(x: torch.Tensor) -> None:
    if x.dtype != torch.bfloat16:
        raise ValueError(f"HiF4 activation simulation requires BF16, got {x.dtype}")
    if x.ndim < 2 or x.shape[-1] == 0 or x.shape[-1] % HIF4_BLOCK_SIZE:
        raise ValueError("HiF4 activation simulation requires rank >= 2 and last dimension divisible by 64")


def fake_quant_hif4_activation(x: torch.Tensor, *, reuse_scratch: bool = False) -> torch.Tensor:
    _check_activation(x)
    if x.numel() == 0:
        return x
    return fake_quant_hif4(x, reuse_scratch=reuse_scratch)
