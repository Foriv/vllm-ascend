#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""HiF4（Ascend HiFloat4）权重解包与反量化，纯 torch 实现。

对应 msModelSlim 侧 ``pack_hif4_weight_to_uint8`` / ``pack_hif4_scale_to_fp32``
的逆运算（``msmodelslim/core/quant_service/modelslim_v1/save/utils/pack.py``）：

- 权重：每个值 4bit（bit3 符号 + 3bit 尾数索引），尾数表 [0, .25, .5, .75, 1, 1.25, 1.5, 1.75]；
  每字节存 2 个值，**低 nibble 在前**；
- scale：每个 (输出通道, 64 值块) 一个 fp32，内部是 32bit 位域：
    bit7..0    L1 = E6M2（exponent 6bit，bias 48；mantissa 2bit）
    bit15..8   L2 = 8 × 1bit，低位对应靠前的 8 值子块
    bit31..16  L3 = 16 × 1bit，低位对应靠前的 4 值子块
- 反量化：``w = code * L1 * 2**L2 * 2**L3``，块内第 v 个值用 ``l2=v//8``、``l3=v//4``。

注意：packed scale 的 fp32 只是**位容器**。合法位组合
（高位 L3 字节的特定位组合）会让 float32 数值视图呈现 NaN，
这是打包的必然结果、**不是产物缺陷**；解码必须按位域做，不能按数值过滤，
否则会把这类有效 scale 清零。

这里匹配 ModelSlim br_hif_support_271120 的 e8e24e72 导出布局；
私仓旧版的 scale 字节与位序不同，不能把两种布局的产物混用。

本模块只负责「把产物还原成等价的高精度权重」，用于精度验证（伪量化路径）：
不需要任何 NPU 算子，真实 4bit 计算 kernel 属于后续工作。
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from .hif4_bitwise import hif4_shift_amount

HIF4_MANTISSA_STEP = 0.25
HIF4_MANTISSA_MAX = 1.75
HIF4_BLOCK_SIZE = 64
HIF4_L2_GROUPS = 8
HIF4_L3_GROUPS = 16
HIF4_SCALE_BIAS = 48
HIF4_SCALE_MANTISSA_BITS = 2
# 每个 uint8 里塞两个 4bit 尾数
HIF4_MANTISSA_PER_BYTE = 2
# Bound decoded elements per tile, not bytes or total workspace allocation.
# Temporaries scale with this limit (or one row for a very wide matrix).
HIF4_DECODE_TILE_ELEMENTS = 1 << 24


def unpack_hif4_weight_indices(packed_weight: torch.Tensor) -> torch.Tensor:
    """把 packed uint8 权重拆成 4bit 索引（int8，取值 0..15）。

    低 nibble 是偶数下标，高 nibble 是奇数下标。
    """
    if packed_weight.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32):
        raise ValueError(f"packed weight must be integer, got {packed_weight.dtype}")
    packed = packed_weight.to(torch.int64) & 0xFF
    low = packed & 0x0F
    high = (packed >> hif4_shift_amount(packed, 4)) & 0x0F
    out = torch.empty(
        (*packed.shape[:-1], packed.shape[-1] * 2),
        dtype=torch.int64,
        device=packed_weight.device,
    )
    out[..., 0::2] = low
    out[..., 1::2] = high
    return out.to(torch.int8)


def decode_hif4_weight(packed_weight: torch.Tensor) -> torch.Tensor:
    """把 4bit 索引解码成 [-1.75, 1.75] 的浮点尾数（未乘 scale）。"""
    indices = unpack_hif4_weight_indices(packed_weight).to(torch.int64)
    magnitude = (indices & 0x07).to(torch.float32) * HIF4_MANTISSA_STEP
    negative = (indices & 0x08) != 0
    return torch.where(negative, -magnitude, magnitude)


def _e6m2_to_float(bits: torch.Tensor) -> torch.Tensor:
    """直接构造 FP32 位型，避免设备 exp2 的近似误差。"""
    exp = (bits >> hif4_shift_amount(bits, HIF4_SCALE_MANTISSA_BITS)) & 0x3F
    mant = bits & 0x03
    # E6M2 的全部 256 个值都位于 FP32 正常数范围。
    fp32_exponent_bias, fp32_mantissa_bits = 127, 23
    fp32_bits = ((exp + fp32_exponent_bias - HIF4_SCALE_BIAS) << hif4_shift_amount(exp, fp32_mantissa_bits)) | (
        mant << hif4_shift_amount(mant, fp32_mantissa_bits - HIF4_SCALE_MANTISSA_BITS)
    )
    return fp32_bits.view(torch.float32)


def unpack_hif4_scales(
    packed_scale: torch.Tensor, block_size: int = HIF4_BLOCK_SIZE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """拆解 packed fp32 scale，返回 ``(L1, L2, L3)``。

    ``packed_scale`` 形状 ``[out, in // block_size]``（fp32，位域存储）。
    ``L1``: ``[out, groups]`` 浮点；``L2``: ``[out, groups, 8]`` int（指数 0/1）；
    ``L3``: ``[out, groups, 16]`` int（指数 0/1）。
    全部操作留在输入设备；CPU 输入也保持支持，不进行 CPU/NPU 往返。
    """
    # HiF4 的三级缩放布局是块内固定的 [8, 2, 4]，只对 64 值块有定义
    if block_size != HIF4_BLOCK_SIZE:
        raise ValueError(f"HiF4 block_size must be {HIF4_BLOCK_SIZE}, got {block_size}")
    if packed_scale.dtype != torch.float32:
        raise ValueError(f"packed scale must be float32 bit pattern, got {packed_scale.dtype}")

    # NPU shift amounts are immutable device tensors owned by the worker.
    # Tensor/Tensor shifts capture no temporary pinned-host scalar copies.
    bits = packed_scale.detach().contiguous().view(torch.int32)
    l1 = _e6m2_to_float(bits & 0xFF)
    fields = torch.stack([(bits >> hif4_shift_amount(bits, shift)) & 0xFF for shift in (8, 16, 24)], dim=-1)
    flags = torch.stack([(fields >> hif4_shift_amount(fields, bit)) & 1 for bit in range(HIF4_L2_GROUPS)], dim=-1).to(
        torch.int8
    )
    return l1, flags[..., 0, :], flags[..., 1:, :].flatten(-2)


def dequantize_hif4_weight(
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    block_size: int = HIF4_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """还原等价的高精度权重 ``[out, in]``（伪量化路径的加载结果）。

    Args:
        packed_weight: ``[out, in // 2]`` uint8，每字节 2 个 4bit 尾数。
        packed_scale: ``[out, in // block_size]`` fp32，三级 scale 的位域打包。
        block_size: 缩放块大小，默认 64（HiF4 原生块）。
        dtype: 输出 dtype，默认 bf16（与推理精度一致）。
    """
    indices = decode_hif4_weight(packed_weight)
    out_features, in_features = indices.shape
    if in_features % block_size != 0:
        raise ValueError(f"in_features {in_features} must be divisible by block_size {block_size}")

    groups = in_features // block_size
    l1, l2, l3 = unpack_hif4_scales(packed_scale, block_size=block_size)

    if l1.shape != (out_features, groups):
        raise ValueError(
            f"packed scale shape {tuple(packed_scale.shape)} does not match weight "
            f"[{out_features}, {in_features}] with block {block_size}"
        )

    # 块内索引：l2 = v // span_l2，l3 = v // span_l3
    span_l2 = block_size // HIF4_L2_GROUPS
    span_l3 = block_size // HIF4_L3_GROUPS
    l2_expanded = l2.to(torch.float32).repeat_interleave(span_l2, dim=-1)
    l3_expanded = l3.to(torch.float32).repeat_interleave(span_l3, dim=-1)

    scale = l1.unsqueeze(-1) * torch.exp2(l2_expanded) * torch.exp2(l3_expanded)
    scale = scale.reshape(out_features, in_features)
    # No device-to-host finite check: masked decoding constructs finite L1
    # in [2**-48, 1.75*2**15]; L2/L3 each multiply it by 1 or 2. Thus scale
    # <= 229376 for every packed bit pattern, including FP32 NaN containers.
    # This preserves the previous decoder's 0xff-code behavior.

    weight = indices.to(torch.float32) * scale
    return weight.to(dtype)


def dequantize_hif4_weight_stack(
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    block_size: int = HIF4_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
    out: torch.Tensor | None = None,
    *,
    decode_tile: Callable[..., torch.Tensor] | None = None,
    decode_into: Callable[..., torch.Tensor] | None = None,
    tile_elements: int | None = None,
) -> torch.Tensor:
    """逐专家还原 MoE 的 fused 权重栈 ``[E, out, in // 2] -> [E, out, in]``。

    按专家逐个还原，避免持有整栈 FP32 中间量。物理存储预先使用 BF16 MoE
    后处理所需的 [E, in, out] 布局，再返回逻辑 [E, out, in] 视图；后续转置
    为连续张量时复用这块存储，避免额外分配整栈 BF16 副本。
    ``out``可提供连续的物理布局[E,in,out]缓冲，用于跨层复用；返回值仍为
    逻辑[E,out,in]视图，不改变压缩权重或scale的位模式。
    """
    if block_size != HIF4_BLOCK_SIZE:
        raise ValueError(f"HiF4 block_size must be {HIF4_BLOCK_SIZE}, got {block_size}")
    if packed_weight.dim() != 3:
        raise ValueError(f"packed MoE weight must be 3-D [E, out, in//2], got shape {tuple(packed_weight.shape)}")
    if packed_scale.dim() != 3:
        raise ValueError(f"packed MoE scale must be 3-D [E, out, in//block], got shape {tuple(packed_scale.shape)}")
    num_experts, out_features, packed_in = packed_weight.shape
    if packed_scale.shape[0] != num_experts or packed_scale.shape[1] != out_features:
        raise ValueError(
            f"packed MoE scale shape {tuple(packed_scale.shape)} does not match weight {tuple(packed_weight.shape)}"
        )

    in_features = packed_in * HIF4_MANTISSA_PER_BYTE
    target_device = packed_weight.device if device is None else torch.device(device)
    shape = (num_experts, in_features, out_features)
    if out is None:
        resolved = torch.empty(shape, dtype=dtype, device=target_device)
    else:
        if (
            out.shape != shape
            or out.dtype != dtype
            or out.device != torch.device(target_device)
            or not out.is_contiguous()
        ):
            raise ValueError("HiF4 output buffer must match the contiguous [experts, in, out] layout, device and dtype")
        resolved = out
    if in_features <= 0 or in_features % block_size or packed_scale.shape[2] != in_features // block_size:
        raise ValueError("HiF4 MoE reduction dimension/scale groups do not match")
    # Batch small experts; split a large expert into row tiles. Never flatten
    # a whole noncontiguous stack (which could allocate a full-sized copy).
    # Private decoders can budget their own temporaries. Default callers
    # (including Ascend 950 graph capture) keep the original tile shapes.
    if tile_elements is None:
        tile_elements = HIF4_DECODE_TILE_ELEMENTS
    elif tile_elements <= 0:
        raise ValueError("HiF4 tile_elements must be positive")
    rows_per_tile = max(1, tile_elements // in_features)
    if decode_into is not None and decode_tile is not None:
        raise ValueError("Specify only one tile decoder")
    if decode_tile is None:
        decode_tile = dequantize_hif4_weight
    experts_per_tile = max(1, rows_per_tile // max(1, out_features))
    for expert in range(0, num_experts, experts_per_tile):
        stop_expert = min(expert + experts_per_tile, num_experts)
        for row in range(0, out_features, rows_per_tile):
            stop_row = min(row + rows_per_tile, out_features)
            weight_tile = packed_weight[expert:stop_expert, row:stop_row].to(target_device)
            scale_tile = packed_scale[expert:stop_expert, row:stop_row].to(target_device)
            if decode_into is not None:
                decode_into(
                    weight_tile.reshape(-1, packed_in),
                    scale_tile.reshape(-1, packed_scale.shape[2]),
                    block_size=block_size,
                    dtype=dtype,
                    out=resolved[expert:stop_expert, :, row:stop_row].transpose(1, 2),
                )
                continue
            decoded = decode_tile(
                weight_tile.reshape(-1, packed_in),
                scale_tile.reshape(-1, packed_scale.shape[2]),
                block_size=block_size,
                dtype=dtype,
            )
            resolved[expert:stop_expert, :, row:stop_row].copy_(
                decoded.view(stop_expert - expert, stop_row - row, in_features).transpose(1, 2)
            )
    return resolved.transpose(1, 2)


def dequantize_hif4_linear_into(
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    out: torch.Tensor,
    *,
    decode_tile: Callable[..., torch.Tensor] | None = None,
) -> None:
    """Fill reusable [out, in] BF16 storage with bounded row intermediates."""
    if packed_weight.ndim != 2 or packed_scale.ndim != 2:
        raise ValueError("HiF4 linear weights and scales must be matrices")
    shape = (packed_weight.shape[0], packed_weight.shape[1] * HIF4_MANTISSA_PER_BYTE)
    if (
        out.shape != shape
        or out.dtype != torch.bfloat16
        or out.device != packed_weight.device
        or not out.is_contiguous()
    ):
        raise ValueError("HiF4 linear output buffer has an incompatible shape, dtype, device or layout")
    if packed_scale.shape != (shape[0], shape[1] // HIF4_BLOCK_SIZE) or packed_scale.device != out.device:
        raise ValueError("HiF4 linear scale shape/device does not match its weight")
    # Bound temporary FP32 tensors even for large shared-expert projections.
    if decode_tile is None:
        decode_tile = dequantize_hif4_weight
    rows_per_chunk = max(1, HIF4_DECODE_TILE_ELEMENTS // max(1, shape[1]))
    for start in range(0, shape[0], rows_per_chunk):
        stop = min(start + rows_per_chunk, shape[0])
        out[start:stop].copy_(
            decode_tile(
                packed_weight[start:stop], packed_scale[start:stop], block_size=HIF4_BLOCK_SIZE, dtype=out.dtype
            )
        )


__all__ = [
    "HIF4_MANTISSA_STEP",
    "HIF4_MANTISSA_MAX",
    "HIF4_BLOCK_SIZE",
    "HIF4_L2_GROUPS",
    "HIF4_L3_GROUPS",
    "HIF4_MANTISSA_PER_BYTE",
    "unpack_hif4_weight_indices",
    "decode_hif4_weight",
    "unpack_hif4_scales",
    "dequantize_hif4_weight",
    "dequantize_hif4_weight_stack",
    "dequantize_hif4_linear_into",
]
