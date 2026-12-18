# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-projection Kimi HiFlatQuant factors, independent of HiF4 packing."""

import math
from collections.abc import Iterable, Iterator, Mapping

import torch

_FACTORS = ("left_trans", "right_trans", "input_scale")
_SHARED = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}


def flat_parameters(projection: str, width: int, experts: int | None = None) -> dict[str, torch.Tensor]:
    """Mirror the two near-square factors chosen by ModelSlim, with no dense Kronecker product."""
    if width <= 0:
        raise ValueError("HiFlatQuant requires a positive input width")
    left = math.isqrt(width)
    while width % left:
        left -= 1
    right = width // left
    leading = () if experts is None else (experts,)
    shapes = ((left, left), (right, right), (width,))
    return {
        f"hiflat_{projection}_{key}": torch.empty((*leading, *shape), dtype=torch.bfloat16)
        for key, shape in zip(_FACTORS, shapes)
    }


def require_flat_parameters(layer: torch.nn.Module, projections: tuple[str, ...]) -> None:
    for projection in projections:
        for factor in _FACTORS:
            key = f"hiflat_{projection}_{factor}"
            if not isinstance(getattr(layer, key, None), torch.Tensor):
                raise ValueError(f"Missing HiFlatQuant parameter {key}")


class HiFlatQuantLoader:
    """Map separate checkpoint entries before the Kimi loader merges gate and up weights.

    Each routed parameter has one slice per original expert. A loaded-parameter
    set alone cannot detect missing slices, so account for every source key.
    """

    def __init__(self, parameters: Mapping[str, torch.Tensor]) -> None:
        self.targets: dict[str, torch.Tensor] = {}
        self.pending: dict[str, tuple[str, int | None]] = {}
        for name, param in parameters.items():
            prefix, sep, tail = name.rpartition(".hiflat_")
            if not sep:
                continue
            projection, factor = tail.split("_", 1)
            self.targets[name] = param
            if prefix.endswith((".experts.routed_experts", ".experts")):
                prefix = prefix.removesuffix(".routed_experts")
                for expert in range(param.shape[0]):
                    self.pending[f"{prefix}.{expert}.{projection}.{factor}"] = name, expert
            elif prefix.endswith((".shared_experts.gate_up_proj", ".shared_experts.down_proj")):
                root = prefix.rsplit(".", 1)[0]
                self.pending[f"{root}.{_SHARED[projection]}.{factor}"] = name, None
            else:
                raise ValueError(f"Unexpected HiFlatQuant parameter {name}")

    def filter_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        for item in weights:
            name, value = item[:2]
            if name.startswith("language_model.layers."):
                name = "language_model.model." + name.removeprefix("language_model.")
            if not self.consume(name, value):
                yield item

    @torch.no_grad()
    def consume(self, name: str, value: torch.Tensor) -> bool:
        if ".block_sparse_moe." not in name or not name.endswith((".left_trans", ".right_trans", ".input_scale")):
            return False
        if ".experts." not in name and ".shared_experts." not in name:
            return False
        if not self.targets and name.endswith(".input_scale"):
            # Other quantization schemes can also have an input_scale.
            return False
        entry = self.pending.pop(name, None)
        if entry is None:
            raise ValueError(f"Duplicate or unexpected HiFlatQuant factor {name}")
        target, expert = entry
        dest = self.targets[target]
        if expert is not None:
            dest = dest[expert]
        if value.shape != dest.shape or value.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(
                f"Invalid HiFlatQuant factor {name}: expected {dest.shape}, got {value.shape} {value.dtype}"
            )
        # FlatQuantOnlineWrapper casts to the BF16 activation dtype before use.
        dest.copy_(value)
        return True

    def finish(self) -> set[str]:
        if self.pending:
            raise ValueError(f"Missing {len(self.pending)} HiFlatQuant factors, including {next(iter(self.pending))}")
        for name, param in self.targets.items():
            if not torch.isfinite(param).all() or (name.endswith("_input_scale") and not (param > 0).all()):
                raise ValueError(f"Invalid values in HiFlatQuant factor {name}")
        return set(self.targets)


def transform_input(
    layer: torch.nn.Module,
    projection: str,
    x: torch.Tensor,
    row_experts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the BF16 deployment order: scale channels, right multiply, left multiply."""
    prefix = f"hiflat_{projection}_"
    left, right, scale = (getattr(layer, prefix + key) for key in _FACTORS)
    if x.dtype != torch.bfloat16 or x.shape[-1] != scale.shape[-1]:
        raise ValueError("HiFlatQuant requires BF16 input with the calibrated width")
    if row_experts is not None:
        left, right, scale = (t.index_select(0, row_experts) for t in (left, right, scale))
    grouped = (x * scale).reshape(-1, left.shape[-1], right.shape[-1])
    return (left.transpose(-1, -2) @ (grouped @ right)).reshape_as(x)
