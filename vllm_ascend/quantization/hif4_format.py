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
    bit31..24  L1 = E6M2（exponent 6bit，bias 48；mantissa 2bit）
    bit23..16  L2 = 8 × 1bit（大端序），bit j 对应第 j 个 8 值子块
    bit15..0   L3 = 16 × 1bit（大端序），高字节对应后半块（l2 索引 1）
- 反量化：``w = code * L1 * 2**L2 * 2**L3``，块内第 v 个值用 ``l2=v//8``、``l3=v//4``。

注意：packed scale 的 fp32 只是**位容器**。合法位组合
（``L1 字节 == 0x7F`` 且 L2 最高位为 1）会让 float32 数值视图呈现 NaN，
这是打包的必然结果、**不是产物缺陷**；解码必须按位域做，不能按数值过滤，
否则会把这类有效 scale 清零（K3 v11 实测约 8093 个块命中该位组合）。

本模块只负责「把产物还原成等价的高精度权重」，用于精度验证（伪量化路径）：
不需要任何 NPU 算子，真实 4bit 计算 kernel 属于后续工作。
"""

from __future__ import annotations

import warnings

import torch

HIF4_MANTISSA_STEP = 0.25
HIF4_MANTISSA_MAX = 1.75
HIF4_BLOCK_SIZE = 64
HIF4_L2_GROUPS = 8
HIF4_L3_GROUPS = 16
HIF4_SCALE_BIAS = 48
HIF4_SCALE_MANTISSA_BITS = 2
# 每个 uint8 里塞两个 4bit 尾数
HIF4_MANTISSA_PER_BYTE = 2


def unpack_hif4_weight_indices(packed_weight: torch.Tensor) -> torch.Tensor:
    """把 packed uint8 权重拆成 4bit 索引（int8，取值 0..15）。

    低 nibble 是偶数下标，高 nibble 是奇数下标。
    """
    if packed_weight.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32):
        raise ValueError(f"packed weight must be integer, got {packed_weight.dtype}")
    packed = packed_weight.to(torch.int64) & 0xFF
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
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
    """E6M2 位域 → 浮点（exponent bias 48，mantissa 2bit）。"""
    exp = (bits >> HIF4_SCALE_MANTISSA_BITS) & 0x3F
    mant = bits & 0x03
    return (1.0 + mant.to(torch.float32) / 4.0) * torch.exp2((exp - HIF4_SCALE_BIAS).to(torch.float32))


def _unpack_e1_bits(byte_value: torch.Tensor, count: int, offset: int = 0) -> torch.Tensor:
    """把打包成整数的大端 1bit 序列拆成 (..., count) 的指数（0/1）。

    注意：这里的实现依赖"张量位移张量"。NPU 后端不支持该形式（会报
    ``aclnnRightShift 161002``），因此调用方必须传入 CPU 张量；标量位移在 NPU
    上是正常的，但为了统一，这个函数只用于 CPU 上的 scale 解包。
    """
    shifts = torch.arange(offset + count - 1, offset - 1, -1, device=byte_value.device, dtype=torch.int64)
    return ((byte_value.unsqueeze(-1) >> shifts) & 0x01).to(torch.int8)


def unpack_hif4_scales(
    packed_scale: torch.Tensor, block_size: int = HIF4_BLOCK_SIZE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """拆解 packed fp32 scale，返回 ``(L1, L2, L3)``。

    ``packed_scale`` 形状 ``[out, in // block_size]``（fp32，位域存储）。
    ``L1``: ``[out, groups]`` 浮点；``L2``: ``[out, groups, 8]`` int（指数 0/1）；
    ``L3``: ``[out, groups, 16]`` int（指数 0/1）。
    """
    # HiF4 的三级缩放布局是块内固定的 [8, 2, 4]，只对 64 值块有定义
    if block_size != HIF4_BLOCK_SIZE:
        raise ValueError(f"HiF4 block_size must be {HIF4_BLOCK_SIZE}, got {block_size}")
    if packed_scale.dtype != torch.float32:
        raise ValueError(f"packed scale must be float32 bit pattern, got {packed_scale.dtype}")

    # 位域解包放在 CPU：NPU 后端对"张量位移张量"不支持（aclnnRightShift 161002），
    # 而 scale 体积很小（[out, in/64]），CPU 解完再搬回原 device，开销可忽略。
    device = packed_scale.device
    bits = packed_scale.detach().to("cpu").contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    l1 = _e6m2_to_float((bits >> 24) & 0xFF)
    l2_byte = (bits >> 16) & 0xFF
    l3_u16 = bits & 0xFFFF
    l2 = _unpack_e1_bits(l2_byte, HIF4_L2_GROUPS)
    l3_low = _unpack_e1_bits(l3_u16 & 0xFF, HIF4_L2_GROUPS)
    l3_high = _unpack_e1_bits((l3_u16 >> 8) & 0xFF, HIF4_L2_GROUPS)
    l3 = torch.cat([l3_low, l3_high], dim=-1)
    return l1.to(device), l2.to(device), l3.to(device)


def _check_decoded_scale(scale: torch.Tensor) -> torch.Tensor:
    """校验**解码后**的 scale 是否有限（兜底，正常产物不会触发）。

    注意：``packed_scale`` 是 fp32 **位容器**，数值视图里出现 NaN 是打包的必然结果
    （E6M2 最高桶 ``f_u8=0x7F`` 且 L2 最高位为 1 时，bit30..23 恰好构成 0xFF 指数域），
    **不能**在位域解码前清理，否则会把有效 scale 清零、把权重破坏掉。
    这里只对解码结果做有限性兜底。
    """
    finite = torch.isfinite(scale)
    if bool(finite.all()):
        return scale
    warnings.warn(
        f"HiF4 解码后的 scale 含 {int((~finite).sum())} 个非有限值（非正常产物），已按 0 处理",
        RuntimeWarning,
        stacklevel=3,
    )
    return torch.nan_to_num(scale, nan=0.0)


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
    scale = _check_decoded_scale(scale)

    weight = indices.to(torch.float32) * scale
    return weight.to(dtype)


def dequantize_hif4_weight_stack(
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    block_size: int = HIF4_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """逐专家还原 MoE 的 fused 权重栈 ``[E, out, in // 2] -> [E, out, in]``。

    与 :func:`dequantize_hif4_weight` 的区别只是多了一个 expert 维；按专家逐个
    还原，避免在 bf16 结果之外再额外持有一份整栈的 FP32 中间量。
    """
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
    resolved = torch.empty((num_experts, out_features, in_features), dtype=dtype, device=packed_weight.device)
    for expert in range(num_experts):
        resolved[expert] = dequantize_hif4_weight(
            packed_weight[expert],
            packed_scale[expert],
            block_size=block_size,
            dtype=dtype,
        )
    return resolved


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
]
