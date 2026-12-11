# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Immutable shift operands owned by the worker's workspace manager.

The NPU Scalar overload creates a temporary pinned-host copy of the shift
amount. Capturing that H2D can leave replay referring to recycled host storage.
Use Tensor/Tensor shifts instead, with all operands prepared before capture.
The manager must outlive its graphs, just as for the HiF4 BF16 workspace.
"""

import torch

_MAX_HIF4_SHIFT = 24


class HiF4ShiftConstants:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        if device.type == "npu" and torch.npu.is_current_stream_capturing():
            raise RuntimeError("HiF4 shift constants must be warmed up before ACL Graph capture")
        # Fixed, bounded storage: no per-value lazy allocation during capture.
        # Retain the zero-dimensional views too; callers only read these values.
        self._values = {
            dtype: tuple(torch.tensor(tuple(range(_MAX_HIF4_SHIFT + 1)), dtype=dtype, device=device).unbind())
            for dtype in (torch.int32, torch.int64)
        }
        if device.type == "npu":
            # Publish only fully initialized constants, also for another stream
            # or graph. Synchronize this creation stream, never the whole device.
            torch.npu.current_stream(device).synchronize()

    def get(self, dtype: torch.dtype, value: int) -> torch.Tensor:
        if dtype not in self._values or not 0 <= value <= _MAX_HIF4_SHIFT:
            raise ValueError("HiF4 shifts require int32/int64 operands and an amount in [0, 24]")
        return self._values[dtype][value]


def hif4_shift_amount(tensor: torch.Tensor, value: int) -> int | torch.Tensor:
    if tensor.device.type != "npu":
        return value
    # Lazy worker dependency: pure CPU codec callers need no vLLM runtime.
    from vllm.v1.worker.workspace import current_workspace_manager

    constants = current_workspace_manager().get_persistent_resource(
        (HiF4ShiftConstants, tensor.device), lambda: HiF4ShiftConstants(tensor.device)
    )
    return constants.get(tensor.dtype, value)
