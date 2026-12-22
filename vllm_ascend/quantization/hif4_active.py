# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 HiF4 decoding after dispatch, in the original expert order."""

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
from vllm_ascend.quantization.hiflatquant import transform_input

# Bound *packed* gather scratch independently of the decoder's row tiling.
_GATHER_EXPERTS = 16
# Fit one 6144 x 3584 gate/up or two 3584 x 3072 down matrices per
# tile. Pair lookup needs much less temporary storage than the old decoder.
_A3_TILE_ELEMENTS = 24 * 1024 * 1024


class _A3TileDecoder:
    """Immutable byte tables per layer, constructed once during loading."""

    def __init__(self, device: torch.device) -> None:
        byte = torch.arange(256, dtype=torch.int32, device="cpu")
        # Each byte codes two consecutive mantissas, low nibble first.
        # Gather one int32 per byte, then reinterpret both BF16 bit patterns
        # without a copy. This also preserves the sign bit of negative zero.
        self.pairs = decode_hif4_weight(byte).bfloat16().view(torch.int32).to(device)
        self.l1 = _e6m2_to_float(byte).to(device)
        bits = torch.arange(8, dtype=torch.int32, device="cpu")
        self.factors = (1 + ((byte[:, None] >> bits) & 1).float()).to(device)

    def __call__(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        *,
        block_size: int,
        dtype: torch.dtype,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if block_size != HIF4_BLOCK_SIZE or weight.dtype != torch.uint8 or scale.dtype != torch.float32:
            raise ValueError("A3 HiF4 expects packed bytes and FP32 metadata for 64-value blocks")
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
        scales = factors.reshape(-1, 16, 1).bfloat16()
        if out is not None:
            # Split K without flattening the transposed expert/row strides.
            # view guarantees we write the caller's storage, even for partial tiles.
            target = out.view(*out.shape[:2], -1, 16, 4)
            torch.mul(signed.view_as(target), scales.view(*target.shape[:-1], 1), out=target)
            return out
        # index_select owns a fresh buffer, independent of both LUT and checkpoint.
        signed.mul_(scales)
        return signed.reshape(weight.shape[0], weight.shape[1] * HIF4_MANTISSA_PER_BYTE).to(dtype)


def _active_groups(
    groups: torch.Tensor, group_type: int, experts: int, *, decode_rows: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    if groups.ndim != 1 or groups.numel() != experts:
        raise ValueError("HiF4 requires one routing group per local expert")
    if group_type == 1:
        counts = groups
    elif group_type == 0:
        counts = torch.cat((groups[:1], groups[1:] - groups[:-1]))
    else:
        raise ValueError(f"Unsupported HiF4 group_list_type {group_type}")
    if decode_rows is None:
        # Eager prefill may dispatch many rows to a small subset of experts.
        ids = torch.nonzero(counts > 0, as_tuple=False).flatten()
    else:
        # Each dispatched row can add at most one expert. The bound scales
        # with the captured batch, including padding. Positive scores put
        # active experts first, in dispatch order, then zero-count groups.
        capacity = min(decode_rows, experts)
        if capacity == experts:
            return torch.arange(experts, device=counts.device), counts
        priority = torch.arange(experts, 0, -1, device=counts.device, dtype=torch.float32)
        ids = torch.topk(priority * (counts > 0), capacity).indices
    return ids, counts.index_select(0, ids)


def _decode_active(
    packed: torch.Tensor,
    scales: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    decoder: _A3TileDecoder,
    *,
    outputs: slice | None = None,
) -> None:
    if ids.numel() == packed.shape[0]:
        if outputs is not None:
            packed, scales = packed[:, outputs], scales[:, outputs]
        dequantize_hif4_weight_stack(packed, scales, out=out, decode_into=decoder, tile_elements=_A3_TILE_ELEMENTS)
        return
    # View metadata as integers before gathering. Valid bit containers can
    # look like NaNs, and their payload must survive expert selection.
    bits = scales.view(torch.int32)
    for start in range(0, ids.numel(), _GATHER_EXPERTS):
        selected = ids[start : start + _GATHER_EXPERTS]
        codes = packed.index_select(0, selected)
        fields = bits.index_select(0, selected).view(torch.float32)
        if outputs is not None:
            # Slice after the bounded gather to avoid materializing a strided full stack.
            codes, fields = codes[:, outputs], fields[:, outputs]
        dequantize_hif4_weight_stack(
            codes,
            fields,
            out=out[start : start + selected.numel()],
            decode_into=decoder,
            tile_elements=_A3_TILE_ELEMENTS,
        )


def _active_gmm(inputs: MoEMlpComputeInput, x: torch.Tensor, name: str, decoder: _A3TileDecoder) -> torch.Tensor:
    layer = inputs.layer
    assert layer is not None
    packed = getattr(layer, name)
    scales = getattr(layer, f"{name}_scale")
    if inputs.need_trans or x.shape[-1] != packed.shape[2] * HIF4_MANTISSA_PER_BYTE:
        raise ValueError("HiF4 requires dispatched rows and ND [experts, in, out] weights")
    if x.shape[0] == 0:
        return x.new_empty((0, packed.shape[1]))
    capturing = x.device.type == "npu" and torch.npu.is_current_stream_capturing()
    ids, counts = _active_groups(
        inputs.group_list, inputs.group_list_type, packed.shape[0], decode_rows=x.shape[0] if capturing else None
    )
    if not ids.numel():
        raise ValueError("Non-empty routed rows require at least one active expert")
    if getattr(layer, "hiflat_enabled", False) is True:
        if capturing:
            raise ValueError("HiFlatQuant routing requires eager execution")
        # Dispatch has already grouped the rows. Select factors by the original
        # expert ID for every row, including repeated assignments to one expert.
        rows = torch.repeat_interleave(ids, counts, output_size=x.shape[0])
        if name == "w13_weight":
            middle = packed.shape[1] // 2
            gate = _project(
                packed, scales, ids, counts, transform_input(layer, "w1", x, rows), decoder, slice(0, middle)
            )
            up = _project(
                packed, scales, ids, counts, transform_input(layer, "w3", x, rows), decoder, slice(middle, None)
            )
            return torch.cat((gate, up), dim=-1)
        x = transform_input(layer, "w2", x, rows)
    return _project(packed, scales, ids, counts, x, decoder)


def _project(
    packed: torch.Tensor,
    scales: torch.Tensor,
    ids: torch.Tensor,
    counts: torch.Tensor,
    x: torch.Tensor,
    decoder: _A3TileDecoder,
    outputs: slice | None = None,
) -> torch.Tensor:
    width = packed.shape[1] if outputs is None else packed.shape[1] // 2
    shape = (ids.numel(), x.shape[-1], width)
    workspace, locked = get_hif4_workspace(packed.device, "moe_active")
    with workspace.lease((shape,), locked=locked) as (weight,), torch.no_grad():
        _decode_active(packed, scales, ids, weight, decoder, outputs=outputs)
        return torch_npu.npu_grouped_matmul(
            x=[x], weight=[weight], split_item=2, group_list_type=1, group_type=0, group_list=counts
        )[0]


class ActiveHiF4MoEMethod(AscendUnquantizedFusedMoEMethod):
    """Use the BF16 delegate's dispatch, activation, routing weights and combine."""

    def __init__(self, moe, device: torch.device) -> None:
        super().__init__(moe)
        self.decoder = _A3TileDecoder(device)

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        return _active_gmm(mlp_compute_input, mlp_compute_input.hidden_states, "w13_weight", self.decoder)

    def apply_gmm2(
        self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor, act_out_scale
    ) -> torch.Tensor:
        return _active_gmm(mlp_compute_input, hidden_states, "w2_weight", self.decoder)
