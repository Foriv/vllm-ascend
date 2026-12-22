# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Torch-only E4M3FN arithmetic for A3 MXFP8 Linear and DSA KV simulation."""

from functools import lru_cache

import torch
import torch.nn.functional as F

from .hif4_bitwise import hif4_shift_amount

MXFP8_GROUP_SIZE = 32
_E8M0_BIAS = 127
_E8M0_NAN = 255
_E4M3_MAX_EXP = 8
_E4M3_MANTISSA_BITS = 3
_E4M3_MIN_STEP_EXP = -9
_E4M3_MAX = 448.0
_FP32_MANTISSA_BITS = 23
_FP32_EXPONENT_MASK = 0x7F800000
_E4M3_STEP_OFFSET = _E4M3_MANTISSA_BITS << _FP32_MANTISSA_BITS
_E4M3_MIN_STEP_BITS = (_E8M0_BIAS + _E4M3_MIN_STEP_EXP) << _FP32_MANTISSA_BITS
# Bound temporary FP32 values and gather indices when decoding wide projections.
_DECODE_TILE_ELEMENTS = 1 << 20


def _power_of_two(exponent: torch.Tensor, shift: int | torch.Tensor = _FP32_MANTISSA_BITS) -> torch.Tensor:
    """Construct exact normal FP32 powers of two for exponents in [-126, 127]."""
    return ((exponent + _E8M0_BIAS) << shift).view(torch.float32)


@lru_cache(maxsize=1)
def _weight_lookup(device: torch.device) -> torch.Tensor:
    """One read-only FP32 table for the worker's current loading device."""
    raw = torch.arange(256, device="cpu", dtype=torch.uint8)
    return raw.view(torch.float8_e4m3fn).float().to(device, non_blocking=False)


def dequantize_mxfp8_weight(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode [out, in] E4M3FN bytes with one biased E8M0 byte per row and K block."""
    if weight.ndim != 2 or weight.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError("Expected a matrix of E4M3FN weights or raw uint8 bytes")
    rows, width = weight.shape
    groups = (width + MXFP8_GROUP_SIZE - 1) // MXFP8_GROUP_SIZE
    if width == 0 or scale.shape != (rows, groups) or scale.dtype != torch.uint8 or scale.device != weight.device:
        raise ValueError("Expected uint8 E8M0 scales [out, ceil(in / 32)] on the weight device")

    # Only the 256-entry table uses the CPU FP8 codec. On A3 the checkpoint
    # travels as bytes, including signed zero and negative E4M3FN values.
    table = _weight_lookup(weight.device)
    result = torch.empty_like(weight, dtype=torch.bfloat16, memory_format=torch.contiguous_format)
    tile_rows = max(1, _DECODE_TILE_ELEMENTS // width)
    for start in range(0, rows, tile_rows):
        tile = slice(start, start + tile_rows)
        raw = weight[tile].view(torch.uint8)
        values = table.index_select(0, raw.flatten().int()).view(raw.shape)
        codes = scale[tile].int()
        # Avoid materializing a subnormal FP32 scale for code 0 by
        # applying half of the factor to the significand first.
        factors = _power_of_two((codes - _E8M0_BIAS).clamp(-126, 127))
        factors = factors.masked_fill(codes == _E8M0_NAN, float("nan"))
        if width % MXFP8_GROUP_SIZE:
            values = F.pad(values, (0, groups * MXFP8_GROUP_SIZE - width))
        blocks = values.unflatten(-1, (groups, MXFP8_GROUP_SIZE))
        # Keep the half-step separate for code zero (2**-127). Both
        # multipliers are per group and only the private lookup is mutated.
        half_step = torch.where(codes == 0, 0.5, 1.0)
        blocks.mul_(half_step.unsqueeze(-1)).mul_(factors.unsqueeze(-1))
        result[tile].copy_(blocks.flatten(-2)[:, :width])
    return result


def _round_e4m3fn(normalized: torch.Tensor) -> torch.Tensor:
    """Round normalized FP32 values to the E4M3FN grid, including subnormals."""
    # Keep biased exponents in place. Subtracting three exponent units
    # constructs the spacing directly, including the minimum subnormal step.
    bits = normalized.view(torch.int32) & _FP32_EXPONENT_MASK
    step = bits.sub_(_E4M3_STEP_OFFSET).clamp_min_(_E4M3_MIN_STEP_BITS).view(torch.float32)
    # Both callers pass a private FP32 temporary, never the input or cache.
    return normalized.div_(step).round_().mul_(step).clamp_(-_E4M3_MAX, _E4M3_MAX)


def fake_quant_dsa_fp8_kv(x: torch.Tensor, tile_size: int) -> torch.Tensor:
    """Simulate A5 dynamic block quantization on normalized latent KV only.

    Each token and column tile has its own continuous FP32 dequantization
    scale. No E8M0 rounding, query quantization or physical FP8 cache.
    """
    if x.dtype != torch.bfloat16 or x.ndim == 0 or not x.shape[-1] or tile_size <= 0 or x.shape[-1] % tile_size:
        raise ValueError("DSA FP8 KV requires BF16 with a positive whole number of tiles per row")
    if x.numel() == 0:
        return x
    blocks = x.float().unflatten(-1, (-1, tile_size))
    scale = blocks.abs().amax(dim=-1, keepdim=True) / _E4M3_MAX
    scale = torch.where(scale == 0, 1.0, scale)
    # A3 FP32 division may miss by one ULP at an E4M3FN midpoint (e.g.
    # 186 / (248 / 448) becomes 336 instead of 336.0000305175781).
    # Refine around a BF16 estimate. Splitting the scale into 8 and <=16
    # significant bits makes both products with the estimate exact in FP32
    # near rounding boundaries, before the final FP32 addition.
    estimate = (blocks / scale).bfloat16().float()
    scale_hi = scale.bfloat16().float()
    residual = (blocks - estimate * scale_hi) - estimate * (scale - scale_hi)
    normalized = estimate + residual / scale
    return _round_e4m3fn(normalized).mul_(scale).flatten(-2).bfloat16()


def fake_quant_mxfp8_activation(x: torch.Tensor) -> torch.Tensor:
    """Kimi scale_alg=0, E4M3FN round-to-nearest-even, saturated, then BF16."""
    if x.dtype != torch.bfloat16 or x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("MXFP8 activation requires BF16 with a nonempty last dimension")
    if x.numel() == 0:
        return x
    width = x.shape[-1]
    values = x.float()
    if width % MXFP8_GROUP_SIZE:
        values = F.pad(values, (0, -width % MXFP8_GROUP_SIZE))
    blocks = values.unflatten(-1, (-1, MXFP8_GROUP_SIZE))
    # Zero and subnormal block maxima both use the minimum shared exponent.
    maximum = blocks.abs().amax(dim=-1, keepdim=True)
    # Capturing the scalar shift overload can retain a temporary host address.
    # Weight loading has already warmed the worker's immutable NPU operands.
    bits = maximum.view(torch.int32)
    shift: int | torch.Tensor = _FP32_MANTISSA_BITS
    if bits.device.type == "npu" and torch.npu.is_current_stream_capturing():
        shift = hif4_shift_amount(bits, _FP32_MANTISSA_BITS)
    max_exp = (bits >> shift) - _E8M0_BIAS
    shared = (max_exp - _E4M3_MAX_EXP).clamp_min(-_E8M0_BIAS)
    inverse = _power_of_two(-shared, shift)
    # Compute spacing *after* normalization: a BF16 subnormal can be a
    # normal E4M3FN value when scaled by 2**127.
    normalized = blocks.mul_(inverse)
    restored = _round_e4m3fn(normalized).div_(inverse)
    # A nonfinite maximum invalidates its shared scale only.
    restored.masked_fill_(max_exp == _E8M0_NAN - _E8M0_BIAS, float("nan"))
    return restored.flatten(-2)[..., :width].to(torch.bfloat16)
