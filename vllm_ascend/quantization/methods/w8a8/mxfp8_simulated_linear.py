# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in ModelSlim simulation, separate from native MXFP8 QMM/GMM schemes."""

from typing import Any

import torch
import torch.nn.functional as F

from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.base import AscendLinearScheme
from vllm_ascend.quantization.mxfp8_simulation import (
    MXFP8_GROUP_SIZE,
    dequantize_mxfp8_weight,
    fake_quant_mxfp8_activation,
)


class _SimulatedMXFP8Scheme(AscendLinearScheme):
    # NaN sentinels also catch a missing shard of a merged projection.
    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        return {"weight": torch.full((output_size, input_size), 0x7F, dtype=torch.uint8)}

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        groups = (input_size + MXFP8_GROUP_SIZE - 1) // MXFP8_GROUP_SIZE
        return {"weight_scale": torch.full((output_size, groups), 0xFF, dtype=torch.uint8), "_input_dim": 1}

    @torch.no_grad()
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.weight.dtype == torch.bfloat16:
            return
        decoded = dequantize_mxfp8_weight(layer.weight, layer.weight_scale)
        # Synchronize only at load time. Never let missing/invalid bytes enter inference.
        if not torch.isfinite(decoded).all():
            raise ValueError("Incomplete or nonfinite ModelSlim MXFP8 weight/scale")
        layer.weight = torch.nn.Parameter(decoded, requires_grad=False)
        del layer.weight_scale

    def apply(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None, tp_rank: int | None = 0
    ) -> torch.Tensor:
        if not isinstance(x, torch.Tensor) or layer.weight.dtype != torch.bfloat16:
            raise ValueError("MXFP8 simulation requires original activations and a decoded BF16 weight")
        if bias is not None and bias.dtype != torch.bfloat16:
            bias = bias.to(torch.bfloat16)
        return F.linear(fake_quant_mxfp8_activation(x), layer.weight, bias)


class SimulatedMXFP8LinearMethod(AscendLinearMethod):
    """Keep the standard ModelSlim shard loaders, passing raw bytes before H2D."""

    def __init__(self) -> None:
        super().__init__(_SimulatedMXFP8Scheme())

    def get_computed_params(self) -> set[str]:
        # Both tensors are mandatory checkpoint data.
        return set()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if params_dtype != torch.bfloat16:
            raise ValueError("MXFP8 simulation requires BF16")
        # RowParallelLinear narrows both byte tensors along input_dim=1,
        # using local K for the weight and K / 32 for its scales. Local
        # activation rounding is equivalent only at complete group boundaries.
        if input_size_per_partition != input_size:
            # Use the group that owns this projection. Replicated and column
            # projections keep the full input even when the model uses TP.
            tp_size = getattr(layer, "tp_size", 1)
            if (
                input_size_per_partition <= 0
                or input_size_per_partition * tp_size != input_size
                or input_size_per_partition % MXFP8_GROUP_SIZE
                or not callable(extra_weight_attrs.get("weight_loader"))
            ):
                raise ValueError(
                    "MXFP8 row sharding requires a TP loader and equal, 32-aligned input shards "
                    f"(TP={tp_size}, local={input_size_per_partition}, global={input_size})"
                )
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        loader = extra_weight_attrs.get("weight_loader")

        def load_bytes(param, loaded_weight, *args, **kwargs):
            if param is layer.weight:
                if loaded_weight.dtype not in (torch.float8_e4m3fn, torch.uint8):
                    raise ValueError("Expected ModelSlim MXFP8 E4M3FN weights")
                loaded_weight = loaded_weight.view(torch.uint8)
            elif loaded_weight.dtype != torch.uint8:
                raise ValueError("Expected ModelSlim MXFP8 uint8 E8M0 scales")
            if loader is None:
                if args or kwargs or param.shape != loaded_weight.shape:
                    raise ValueError("MXFP8 shards require a weight loader")
                param.data.copy_(loaded_weight)
                return
            return loader(param, loaded_weight, *args, **kwargs)

        layer.weight.weight_loader = load_bytes
        layer.weight_scale.weight_loader = load_bytes
