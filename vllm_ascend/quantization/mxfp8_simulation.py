# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Torch-only ModelSlim MXFP8 Linear arithmetic. No device FP8 casts."""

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
# Bound temporary FP32 values and gather indices when decoding wide projections.
_DECODE_TILE_ELEMENTS = 1 << 20


def _power_of_two(exponent: torch.Tensor, shift: int | torch.Tensor = _FP32_MANTISSA_BITS) -> torch.Tensor:
    """Construct exact normal FP32 powers of two for exponents in [-126, 127]."""
    return ((exponent + _E8M0_BIAS) << shift).view(torch.float32)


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
    table = torch.arange(256, device="cpu", dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(weight.device)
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
        decoded = torch.where((codes == 0).unsqueeze(-1), blocks * 0.5, blocks) * factors.unsqueeze(-1)
        result[tile].copy_(decoded.flatten(-2)[:, :width])
    return result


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
    normalized = blocks * inverse
    exponent = ((normalized.view(torch.int32) >> shift) & 0xFF) - _E8M0_BIAS
    step = _power_of_two((exponent - _E4M3_MANTISSA_BITS).clamp_min(_E4M3_MIN_STEP_EXP), shift)
    rounded = torch.round(normalized / step) * step
    restored = rounded.clamp(-_E4M3_MAX, _E4M3_MAX) / inverse
    # A nonfinite maximum invalidates its shared scale only.
    restored = restored.masked_fill(max_exp == _E8M0_NAN - _E8M0_BIAS, float("nan"))
    return restored.flatten(-2)[..., :width].to(torch.bfloat16)
