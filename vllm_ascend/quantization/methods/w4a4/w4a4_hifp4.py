# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelSlim HiF4 weight-only simulation, adapted from the K3 private loader.

W4A4_HIFP4 and W4A8_HIFP4_MXFP8 describe checkpoint formats. This opt-in
implementation simulates only their W4 weights: activations remain BF16.
It does not provide A4/A8 activation rounding or 4-bit compute/memory savings.
"""

from typing import Any

import torch
import torch.nn.functional as F
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.quantization.hif4_format import (
    HIF4_BLOCK_SIZE,
    dequantize_hif4_weight,
    dequantize_hif4_weight_stack,
)

from ..base import AscendLinearScheme, AscendMoEScheme, QuantType
from ..registry import register_scheme


def _require_weight_simulation() -> None:
    if not get_ascend_config().quantization_simulation_config.hif4_weights:
        raise ValueError(
            "HiF4 weight-only simulation requires "
            "additional_config.quantization_simulation_config.hif4_weights=true. "
            "MoE activations remain BF16; this does not simulate the full W4A4/W4A8 recipe."
        )


def _scale_columns(size: int) -> int:
    if size <= 0 or size % HIF4_BLOCK_SIZE:
        raise ValueError(f"HiF4 reduction dimension must be positive and divisible by 64, got {size}")
    return size // HIF4_BLOCK_SIZE


@register_scheme("W4A4_HIFP4", "linear")
@register_scheme("W4A8_HIFP4_MXFP8", "linear")
class AscendW4A4HiF4PseudoQuantLinearMethod(AscendLinearScheme):
    def __init__(self) -> None:
        _require_weight_simulation()
        # The checkpoint's global group_size=32 belongs to MXFP, not HiF4.
        self.group_size = HIF4_BLOCK_SIZE

    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        _scale_columns(input_size)
        return {
            "weight": torch.empty(output_size, input_size // 2, dtype=torch.uint8),
            "_packed_dim": 1,
            "_packed_factor": 2,
        }

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        return {
            # FP32 is a bit container, including valid NaN bit patterns.
            "weight_scale": torch.empty(output_size, _scale_columns(input_size), dtype=torch.float32),
            "_input_dim": 1,
        }

    def apply(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None, tp_rank: int | None = 0
    ) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight.data = dequantize_hif4_weight(layer.weight.data, layer.weight_scale.data)
        # Online checkpoint reload/weight switching is outside this simulation.
        del layer.weight_scale


@register_scheme("W4A4_HIFP4", "moe")
@register_scheme("W4A8_HIFP4_MXFP8", "moe")
class AscendW4A4HiF4PseudoQuantFusedMoEMethod(AscendMoEScheme):
    quant_type: QuantType = QuantType.NONE
    supports_eplb = False

    def __init__(self) -> None:
        _require_weight_simulation()
        self.group_size = HIF4_BLOCK_SIZE
        self._bf16_method: Any = None

    @staticmethod
    def get_weight(
        num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        _scale_columns(hidden_sizes)
        _scale_columns(intermediate_size_per_partition)
        return {
            "w13_weight": torch.empty(
                num_experts, 2 * intermediate_size_per_partition, hidden_sizes // 2, dtype=torch.uint8
            ),
            "w2_weight": torch.empty(
                num_experts, hidden_sizes, intermediate_size_per_partition // 2, dtype=torch.uint8
            ),
        }

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        return {
            "w13_weight_scale": torch.empty(
                num_experts, 2 * intermediate_size_per_partition, _scale_columns(hidden_sizes), dtype=torch.float32
            ),
            "w2_weight_scale": torch.empty(
                num_experts, hidden_sizes, _scale_columns(intermediate_size_per_partition), dtype=torch.float32
            ),
        }

    def _bf16_experts(self, layer: torch.nn.Module) -> Any:
        if self._bf16_method is None:
            # Delay import until all schemes have registered (import cycle).
            from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

            self._bf16_method = AscendUnquantizedFusedMoEMethod(layer.moe_config)
        return self._bf16_method

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        for name in ("w13_weight", "w2_weight"):
            scale_name = f"{name}_scale"
            decoded = dequantize_hif4_weight_stack(getattr(layer, name).data, getattr(layer, scale_name).data)
            replace_parameter(layer, name, decoded)
            delattr(layer, scale_name)
        # Reuse current main's transpose, NZ and MoE communication preparation.
        self._bf16_experts(layer).process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        return self._bf16_experts(layer).apply(
            layer=layer,
            x=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )
