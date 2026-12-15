# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelSlim HiF4 weight-only simulation, adapted from the K3 private loader.

W4A4_HIFP4 and W4A8_HIFP4_MXFP8 describe checkpoint formats. This opt-in
implementation simulates only their W4 weights: activations remain BF16.
It does not provide A4/A8 activation rounding or native 4-bit compute.
Routed weights stay packed. A3 eager keeps decoded shared projections in
BF16; Ascend 950 continues to borrow scratch for both types of expert.
"""

from typing import Any

import torch
import torch.nn.functional as F

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.quantization.hif4_format import (
    HIF4_BLOCK_SIZE,
    dequantize_hif4_linear_into,
    dequantize_hif4_weight_stack,
)
from vllm_ascend.quantization.hif4_workspace import get_hif4_workspace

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


def _validate_packed(weight: torch.Tensor, scale: torch.Tensor) -> None:
    if weight.dtype != torch.uint8 or scale.dtype != torch.float32:
        raise ValueError("Layerwise HiF4 requires packed uint8 weights and FP32 scale bit containers")
    columns = _scale_columns(weight.shape[-1] * 2)
    if scale.shape != (*weight.shape[:-1], columns) or weight.device != scale.device:
        raise ValueError("Layerwise HiF4 weight/scale shapes or devices do not match")


class _BF16LayerView:
    """A call-scoped weight view; never register scratch on the real module."""

    def __init__(self, layer, w13: torch.Tensor, w2: torch.Tensor) -> None:
        self._layer = layer
        self.w13_weight = w13
        self.w2_weight = w2
        self.w13_weight_list = None
        self.w2_weight_list = None

    def __getattr__(self, name):
        return getattr(self._layer, name)


@register_scheme("W4A4_HIFP4", "linear")
@register_scheme("W4A8_HIFP4_MXFP8", "linear")
class AscendW4A4HiF4PseudoQuantLinearMethod(AscendLinearScheme):
    def __init__(self) -> None:
        _require_weight_simulation()
        # validate_runtime restricts this option to Kimi K3.1 on A3, TP1 eager.
        config = get_ascend_config().quantization_simulation_config
        self._a3_eager = getattr(config, "mxfp8_linear", False) is True
        # The checkpoint's global group_size=32 belongs to MXFP, not HiF4.
        self.group_size = HIF4_BLOCK_SIZE

    def _is_resident_shared(self, layer: torch.nn.Module) -> bool:
        return self._a3_eager and getattr(layer, "prefix", "").endswith(
            (".block_sparse_moe.shared_experts.gate_up_proj", ".block_sparse_moe.shared_experts.down_proj")
        )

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
        if self._is_resident_shared(layer):
            with torch.no_grad():
                return F.linear(x, layer.weight, bias)
        shape = (layer.weight.shape[0], layer.weight.shape[1] * 2)
        workspace, locked = get_hif4_workspace(layer.weight.device, "linear")
        with workspace.lease((shape,), locked=locked) as (weight,), torch.no_grad():
            dequantize_hif4_linear_into(layer.weight, layer.weight_scale, weight)
            return F.linear(x, weight, bias)

    @torch.no_grad()
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        shared = self._is_resident_shared(layer)
        if shared and layer.weight.dtype == torch.bfloat16 and not hasattr(layer, "weight_scale"):
            return
        _validate_packed(layer.weight, layer.weight_scale)
        shape = (layer.weight.shape[0], layer.weight.shape[1] * 2)
        if shared:
            # Use the same bounded decoder as the scratch path. Replace the
            # packed pair only once the entire projection has been decoded.
            weight = layer.weight.new_empty(shape, dtype=torch.bfloat16)
            dequantize_hif4_linear_into(layer.weight, layer.weight_scale, weight)
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            del layer.weight_scale
            return
        workspace, locked = get_hif4_workspace(layer.weight.device, "linear")
        workspace.reserve((shape,), locked=locked)


@register_scheme("W4A4_HIFP4", "moe")
@register_scheme("W4A8_HIFP4_MXFP8", "moe")
class AscendW4A4HiF4PseudoQuantFusedMoEMethod(AscendMoEScheme):
    quant_type: QuantType = QuantType.NONE
    supports_eplb = False

    def __init__(self) -> None:
        _require_weight_simulation()
        self.group_size = HIF4_BLOCK_SIZE
        self._bf16_method: Any = None
        self._active_only = False

    @staticmethod
    def _buffer_shapes(layer) -> tuple[tuple[int, ...], ...]:
        # Same transposed ND layout as the existing BF16 MoE postprocessor.
        return tuple((w.shape[0], w.shape[2] * 2, w.shape[1]) for w in (layer.w13_weight, layer.w2_weight))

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

            if self._active_only:
                from vllm_ascend.quantization.hif4_active import ActiveHiF4MoEMethod

                self._bf16_method = ActiveHiF4MoEMethod(layer.moe_config, layer.w13_weight.device)
            else:
                self._bf16_method = AscendUnquantizedFusedMoEMethod(layer.moe_config)
        return self._bf16_method

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        for name in ("w13_weight", "w2_weight"):
            _validate_packed(getattr(layer, name), getattr(layer, f"{name}_scale"))
        if layer.w13_weight.device != layer.w2_weight.device:
            raise ValueError("HiF4 MoE matrices must reside on the same device")
        # Only the validated A3 TP1 eager recipe enables mxfp8_linear. Keep
        # the full-stack delegate and its capture contract on Ascend 950.
        config = get_ascend_config().quantization_simulation_config
        moe = getattr(layer, "moe_config", None)
        self._active_only = (
            getattr(config, "mxfp8_linear", False) is True
            and moe is not None
            and not moe.has_bias
            and getattr(moe, "ep_size", 1) == 1
        )
        shapes = self._buffer_shapes(layer)
        if self._active_only:
            # The two GMM stages run sequentially. Reserve the larger stack
            # once and lease only the populated prefix at each stage.
            workspace, locked = get_hif4_workspace(layer.w13_weight.device, "moe_active")
            for shape in shapes:
                workspace.reserve((shape,), locked=locked)
        else:
            workspace, locked = get_hif4_workspace(layer.w13_weight.device, "moe")
            workspace.reserve(shapes, locked=locked)
        # The current Ascend delegate prepares ND by transposing each stack;
        # decoding directly into [E,in,out] supplies that layout without a copy.
        # Fused/NZ execution is rejected by the runtime config validator.
        self._bf16_experts(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if self._active_only:
            # Dispatch on the original IDs. The GMM hooks receive the row
            # counts in dispatch order and decode just the non-empty groups.
            return self._bf16_experts(layer).apply(
                layer=layer,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )
        workspace, locked = get_hif4_workspace(layer.w13_weight.device, "moe")
        with workspace.lease(self._buffer_shapes(layer), locked=locked) as buffers, torch.no_grad():
            for name, buffer in zip(("w13_weight", "w2_weight"), buffers):
                dequantize_hif4_weight_stack(getattr(layer, name), getattr(layer, f"{name}_scale"), out=buffer)
            view = _BF16LayerView(layer, *buffers)
            return self._bf16_experts(layer).apply(
                layer=view,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )
