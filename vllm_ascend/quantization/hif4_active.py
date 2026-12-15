# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiF4 decoding after dispatch, with bounded shapes for ACL Graph."""

import torch
import torch_npu

from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod
from vllm_ascend.quantization.hif4_format import (
    HIF4_BLOCK_SIZE,
    HIF4_MANTISSA_PER_BYTE,
    _e6m2_to_float,
    decode_hif4_weight,
    dequantize_hif4_weight_stack,
)
from vllm_ascend.quantization.hif4_workspace import get_hif4_workspace

# Bound *packed* gather scratch independently of the decoder's row tiling.
_GATHER_EXPERTS = 16
# Fit one 6144 x 3584 gate/up or two 3584 x 3072 down matrices per
# tile. Pair lookup needs much less temporary storage than the old decoder.
_ACTIVE_TILE_ELEMENTS = 24 * 1024 * 1024


class _HiF4TileDecoder:
    """Immutable byte tables per layer, constructed once during loading."""

    def __init__(self, device: torch.device, experts: int) -> None:
        # Prepare all tables before capture. Distinct positive priorities keep
        # nonempty groups in dispatch order even as their counts change.
        self.priority = torch.arange(experts, 0, -1, dtype=torch.float32, device="cpu").to(device)
        byte = torch.arange(256, dtype=torch.int32, device="cpu")
        # Each byte codes two consecutive mantissas, low nibble first.
        # Gather one int32 per byte, then reinterpret both BF16 bit patterns
        # without a copy. This also preserves the sign bit of negative zero.
        self.pairs = decode_hif4_weight(byte).bfloat16().view(torch.int32).to(device)
        self.l1 = _e6m2_to_float(byte).to(device)
        bits = torch.arange(8, dtype=torch.int32, device="cpu")
        self.factors = (1 + ((byte[:, None] >> bits) & 1).float()).to(device)

    def __call__(
        self, weight: torch.Tensor, scale: torch.Tensor, *, block_size: int, dtype: torch.dtype
    ) -> torch.Tensor:
        if block_size != HIF4_BLOCK_SIZE or weight.dtype != torch.uint8 or scale.dtype != torch.float32:
            raise ValueError("HiF4 expects packed bytes and FP32 metadata for 64-value blocks")
        pairs = self.pairs.index_select(0, weight.flatten().to(torch.int32))
        signed = pairs.view(torch.bfloat16).reshape(-1, 16, 4)

        # Ascend's little-endian bytes are L1, L2, L3-low, L3-high.
        # Each L2 flag covers two L3 groups; each L3 group covers four values.
        # The factors are exactly 1 or 2, including for NaN bit containers.
        raw = scale.contiguous().view(torch.uint8).reshape(-1, 4).to(torch.int32)
        l1 = self.l1.index_select(0, raw[:, 0].contiguous())
        l2 = self.factors.index_select(0, raw[:, 1].contiguous())
        l3 = self.factors.index_select(0, raw[:, 2:].flatten())
        factors = l1.reshape(-1, 1, 1) * l2.reshape(-1, 8, 1) * l3.reshape(-1, 8, 2)
        # E6M2 and the powers of two are exact in BF16. Multiplying by
        # n/4 (n <= 7) needs at most six significant bits (7 * 7 <= 49).
        decoded = signed * factors.reshape(-1, 16, 1).bfloat16()
        return decoded.reshape(weight.shape[0], weight.shape[1] * HIF4_MANTISSA_PER_BYTE).to(dtype)


def _active_groups(
    groups: torch.Tensor, group_type: int, priority: torch.Tensor, *, static_rows: int | None
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Return local expert IDs and counts. None selects the entire ordered stack."""
    experts = priority.numel()
    if groups.ndim != 1 or groups.numel() != experts:
        raise ValueError("HiF4 requires one routing group per local expert")
    if group_type == 1:
        counts = groups
    elif group_type == 0:
        counts = torch.cat((groups[:1], groups[1:] - groups[:-1]))
    else:
        raise ValueError(f"Unsupported HiF4 group_list_type {group_type}")
    if static_rows is None:
        # Eager can pay for a dynamic shape to avoid decoding any unused weight.
        ids = torch.nonzero(counts > 0, as_tuple=False).flatten()
        if ids.numel() == experts:
            return None, counts
    else:
        # With no EP, every nonempty group owns at least one dispatched
        # row. Capture min(rows, E) slots instead of a data-dependent nonzero.
        # Trailing ties all have count 0, so they consume no input or output.
        if static_rows >= experts:
            return None, counts
        scores = priority * counts.bool().to(priority.dtype)
        ids = torch.topk(scores, static_rows, sorted=True).indices

    return ids, counts.index_select(0, ids)


def _decode_active(
    packed: torch.Tensor, scales: torch.Tensor, ids: torch.Tensor | None, out: torch.Tensor, decoder: _HiF4TileDecoder
) -> None:
    if ids is None:
        dequantize_hif4_weight_stack(packed, scales, out=out, decode_tile=decoder, tile_elements=_ACTIVE_TILE_ELEMENTS)
        return
    # View metadata as integers before gathering. Valid bit containers can
    # look like NaNs, and their payload must survive expert selection.
    bits = scales.view(torch.int32)
    for start in range(0, ids.numel(), _GATHER_EXPERTS):
        selected = ids[start : start + _GATHER_EXPERTS]
        dequantize_hif4_weight_stack(
            packed.index_select(0, selected),
            bits.index_select(0, selected).view(torch.float32),
            out=out[start : start + selected.numel()],
            decode_tile=decoder,
            tile_elements=_ACTIVE_TILE_ELEMENTS,
        )


def _active_gmm(inputs: MoEMlpComputeInput, x: torch.Tensor, name: str, decoder: _HiF4TileDecoder) -> torch.Tensor:
    layer = inputs.layer
    assert layer is not None
    packed = getattr(layer, name)
    scales = getattr(layer, f"{name}_scale")
    if inputs.need_trans or x.shape[-1] != packed.shape[2] * HIF4_MANTISSA_PER_BYTE:
        raise ValueError("HiF4 requires dispatched rows and ND [experts, in, out] weights")
    if x.shape[0] == 0:
        return x.new_empty((0, packed.shape[1]))
    workspace, locked = get_hif4_workspace(packed.device, "moe_active")
    ids, counts = _active_groups(
        inputs.group_list,
        inputs.group_list_type,
        decoder.priority,
        static_rows=x.shape[0] if workspace.in_graph_execution else None,
    )
    if not counts.numel():
        raise ValueError("Non-empty routed rows require at least one active expert")
    shape = (counts.numel(), x.shape[-1], packed.shape[1])
    with workspace.lease((shape,), locked=locked) as (weight,), torch.no_grad():
        _decode_active(packed, scales, ids, weight, decoder)
        return torch_npu.npu_grouped_matmul(
            x=[x], weight=[weight], split_item=2, group_list_type=1, group_type=0, group_list=counts
        )[0]


class ActiveHiF4MoEMethod(AscendUnquantizedFusedMoEMethod):
    """Use the BF16 delegate's dispatch, activation, routing weights and combine."""

    def __init__(self, moe, device: torch.device, experts: int) -> None:
        super().__init__(moe)
        self.decoder = _HiF4TileDecoder(device, experts)

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        return _active_gmm(mlp_compute_input, mlp_compute_input.hidden_states, "w13_weight", self.decoder)

    def apply_gmm2(
        self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor, act_out_scale
    ) -> torch.Tensor:
        return _active_gmm(mlp_compute_input, hidden_states, "w2_weight", self.decoder)
