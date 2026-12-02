"""HiF4 fake quantization reused from JustQJ/fakequant-intro.

Source: https://github.com/JustQJ/fakequant-intro/blob/
18f99d7f774fbb4bf5d45cef046ab254badff7cf/fakequant-imp.md#hif4
Source document Git blob: a1de6dafc6b88d57457387f0e2ff47377663d9f6

fake_quant_hif4 preserves the Q reference's rounding rules with device-native
scale exponent extraction. The K encoder separates the same rounding steps
from restoration so cache pages retain codes and scales.
This example is not claimed to match a native A6 kernel bit for bit.
"""

import torch
import torch.nn.functional as F

from .hif4_format import HIF4_BLOCK_SIZE, HIF4_SCALE_BIAS, HIF4_SCALE_MANTISSA_BITS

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
    exponent_bits = (base.contiguous().view(torch.int32) >> _FLOAT32_MANTISSA_BITS) & _FLOAT32_EXPONENT_MASK
    step_bits = (exponent_bits - HIF4_SCALE_MANTISSA_BITS) << _FLOAT32_MANTISSA_BITS
    return step_bits.view(torch.float32)


def _quantize_blocks(blocks: torch.Tensor):
    """Expose the reference's rounding intermediates for the packed cache."""
    peak4 = blocks.abs().amax(dim=-1, keepdim=True)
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
    units = blocks.abs() * reciprocal / scale8 / scale4 * 4.0
    magnitude = torch.floor(units + 0.5).clamp(max=7.0)
    return magnitude, base, scale8, scale4


def fake_quant_hif4(x):
    pad = (-x.shape[-1]) % 64
    blocks = F.pad(x.float(), (0, pad)).unflatten(-1, (-1, 64))
    blocks = blocks.unflatten(-1, (8, 2, 4))
    peak4 = blocks.abs().amax(dim=-1, keepdim=True)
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
    units = blocks.abs() * reciprocal / scale8 / scale4 * 4.0
    mantissa = torch.floor(units + 0.5).clamp(max=7.0) * 0.25
    restored = blocks.sign() * mantissa * base * scale8 * scale4
    return restored.flatten(-4)[..., : x.shape[-1]].to(x.dtype)


def _check_activation(x: torch.Tensor) -> None:
    if x.dtype != torch.bfloat16:
        raise ValueError(f"HiF4 activation simulation requires BF16, got {x.dtype}")
    if x.ndim < 2 or x.shape[-1] == 0 or x.shape[-1] % HIF4_BLOCK_SIZE:
        raise ValueError("HiF4 activation simulation requires rank >= 2 and last dimension divisible by 64")


def fake_quant_hif4_activation(x: torch.Tensor) -> torch.Tensor:
    _check_activation(x)
    if x.numel() == 0:
        return x
    return fake_quant_hif4(x)


def _flag_byte(flags: torch.Tensor) -> torch.Tensor:
    """Pack eight consecutive subblock flags, earliest in the low bit."""
    pairs = flags[..., ::2] | (flags[..., 1::2] << 1)
    quads = pairs[..., ::2] | (pairs[..., 1::2] << 2)
    return quads[..., 0] | (quads[..., 1] << 4)


def pack_hif4_key(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """32 code bytes and four scale bytes (EA, EB, EC-low, EC-high) per 64 values."""
    _check_activation(x)
    groups = x.size(-1) // HIF4_BLOCK_SIZE
    blocks = x.float().unflatten(-1, (groups, 8, 2, 4))
    magnitude, base, scale8, scale4 = _quantize_blocks(blocks)
    codes = (magnitude.to(torch.uint8) | ((blocks < 0).to(torch.uint8) << 3)).flatten(-4)
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)

    base = base.flatten(-4)
    # base already lies on the E6M2 grid. Keep its exponent and top two
    # mantissa bits, rebiasing the float32 exponent from 127 to 48.
    ea = (base.contiguous().view(torch.int32) >> 21) - 4 * (127 - HIF4_SCALE_BIAS)
    # NPU masked_fill does not support uint8; preserve the NaN code in int32
    # before converting to the byte used by the cache layout.
    ea = ea.masked_fill(base.isnan(), 255).to(torch.uint8)
    eb = (scale8.squeeze(-1).squeeze(-1) == 2).to(torch.uint8)
    ec = (scale4.squeeze(-1).flatten(-2) == 2).to(torch.uint8)
    scales = torch.stack((ea, _flag_byte(eb), _flag_byte(ec[..., :8]), _flag_byte(ec[..., 8:])), dim=-1)
    return packed, scales.flatten(-2)


def unpack_hif4_key(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode cached K on its device. No checkpoint-scale or MXFP4 conversion."""
    fields = scales.unflatten(-1, (scales.size(-1) // 4, 4)).int()
    ea, eb, ec_low, ec_high = fields.unbind(-1)
    base = (1 + (ea & 3).float() * 0.25) * torch.exp2(((ea >> 2) - HIF4_SCALE_BIAS).float())
    base = base.masked_fill(ea == 255, float("nan"))
    # Use scalar shifts: tensor-by-tensor shifts are unsupported on some NPUs.
    flags = torch.stack((eb, ec_low, ec_high), dim=-1)
    bits = torch.stack([(flags >> bit) & 1 for bit in range(8)], dim=-1)
    scale8 = 1 + bits[..., 0, :, None, None]
    scale4 = 1 + bits[..., 1:, :].flatten(-2).unflatten(-1, (8, 2)).unsqueeze(-1)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    codes = codes.unflatten(-1, (base.size(-1), 8, 2, 4))
    magnitude = (codes & 7).float() * 0.25
    signed = torch.where((codes & 8) != 0, -magnitude, magnitude)
    return (signed * base[..., None, None, None] * scale8 * scale4).flatten(-4).bfloat16()


def decode_hif4_pages(
    packed: torch.Tensor, scales: torch.Tensor, table: torch.Tensor, seq_lens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode only referenced physical pages, preserving each logical page's address."""
    page_size = packed.size(1)
    starts = torch.arange(table.size(1), device=table.device) * page_size
    valid = starts < seq_lens[:, None]
    pages, inverse = torch.unique(table[valid], return_inverse=True)
    compact_table = torch.zeros_like(table)
    compact_table[valid] = inverse.to(table.dtype)
    # LI requires a nonempty key tensor even if no row has a visible page.
    decoded = packed.new_zeros((max(1, pages.numel()), *packed.shape[1:-1], packed.size(-1) * 2), dtype=torch.bfloat16)
    # Bound transient unpacking tensors independently of prompt length.
    pages_per_chunk = max(1, 4096 // page_size)
    for start in range(0, pages.numel(), pages_per_chunk):
        ids = pages[start : start + pages_per_chunk].long()
        decoded[start : start + ids.numel()] = unpack_hif4_key(packed.index_select(0, ids), scales.index_select(0, ids))
    return decoded, compact_table
