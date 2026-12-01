"""HiF4 fake quantization reused from JustQJ/fakequant-intro.

Source: https://github.com/JustQJ/fakequant-intro/blob/
18f99d7f774fbb4bf5d45cef046ab254badff7cf/fakequant-imp.md#hif4
Source document Git blob: a1de6dafc6b88d57457387f0e2ff47377663d9f6

The fake_quant_hif4 function below is copied from that example; only formatting
is changed. It includes both dynamic quantization and restoration, uses
half-away-from-zero element rounding, and returns the input dtype.
The local wrapper adds the runtime BF16/shape checks and empty-batch handling.
This example is not claimed to match a native A6 kernel bit for bit.
"""

import torch
import torch.nn.functional as F

from .hif4_format import HIF4_BLOCK_SIZE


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
    _, exponent = torch.frexp(base)
    step = torch.exp2(exponent.float() - 3)
    base = (torch.round(base / step) * step).clamp(max=1.5 * 2.0**15)
    reciprocal = base.reciprocal().to(torch.bfloat16).float()

    scale8 = torch.where(peak8 * reciprocal >= 4.0, 2.0, 1.0)
    scale4 = torch.where(peak4 * reciprocal / scale8 >= 2.0, 2.0, 1.0)
    units = blocks.abs() * reciprocal / scale8 / scale4 * 4.0
    mantissa = torch.floor(units + 0.5).clamp(max=7.0) * 0.25
    restored = blocks.sign() * mantissa * base * scale8 * scale4
    return restored.flatten(-4)[..., : x.shape[-1]].to(x.dtype)


def fake_quant_hif4_activation(x: torch.Tensor) -> torch.Tensor:
    """Apply the reused example to an Indexer BF16 tensor."""
    if x.dtype != torch.bfloat16:
        raise ValueError(f"HiF4 activation simulation requires BF16, got {x.dtype}")
    if x.ndim < 2 or x.shape[-1] == 0 or x.shape[-1] % HIF4_BLOCK_SIZE:
        raise ValueError("HiF4 activation simulation requires rank >= 2 and last dimension divisible by 64")
    if x.numel() == 0:
        return x
    return fake_quant_hif4(x)
