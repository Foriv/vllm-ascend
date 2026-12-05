# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-owned, bounded BF16 scratch for eager HiF4 weight simulation.

Packed parameters stay on their modules. Scratch belongs to vLLM's workspace
manager (per worker/ubatch/lane), never to an individual model layer. Linear
and MoE leases are separate so a shared expert may run inside a routed call.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from math import prod
from threading import Lock

import torch


class HiF4Workspace:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.capacity: tuple[int, ...] = ()
        self.buffers: tuple[torch.Tensor, ...] = ()
        self._lock = Lock()
        self._last_use = None
        self._poisoned = False

    def reserve(self, shapes: Sequence[tuple[int, ...]], *, locked: bool) -> None:
        """Register maximum local layer sizes before profiling/manager lock."""
        sizes = tuple(prod(shape) for shape in shapes)
        if any(dim < 0 for shape in shapes for dim in shape) or (self.capacity and len(sizes) != len(self.capacity)):
            raise ValueError("Invalid HiF4 workspace dimensions")
        capacity = tuple(max(a, b) for a, b in zip(sizes, self.capacity or (0,) * len(sizes)))
        if capacity != self.capacity:
            if locked or self.buffers:
                raise RuntimeError("HiF4 workspace cannot grow after first use; register all layers before warmup")
            self.capacity = capacity

    @contextmanager
    def lease(self, shapes: Sequence[tuple[int, ...]], *, locked: bool) -> Iterator[tuple[torch.Tensor, ...]]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Overlapping HiF4 calls cannot reuse the same workspace")
        stream = None
        try:
            if self._poisoned:
                raise RuntimeError("HiF4 workspace synchronization previously failed; restart the worker")
            sizes = tuple(prod(shape) for shape in shapes)
            if len(sizes) != len(self.capacity) or any(n > c for n, c in zip(sizes, self.capacity)):
                raise RuntimeError("HiF4 layer exceeds the workspace reserved during loading")
            if self.device.type == "npu":
                stream = torch.npu.current_stream(self.device)
                if self._last_use is not None:
                    # Device-side ordering: never overwrite pending GEMM inputs,
                    # including when the next invocation uses another stream.
                    try:
                        stream.wait_event(self._last_use)
                    except Exception:
                        self._poisoned = True
                        stream = None
                        raise
            if not self.buffers:
                if locked:
                    raise RuntimeError("HiF4 workspace must be warmed up before the workspace manager is locked")
                self.buffers = tuple(torch.empty(c, dtype=torch.bfloat16, device=self.device) for c in self.capacity)
            yield tuple(buf[:n].view(shape) for buf, n, shape in zip(self.buffers, sizes, shapes))
        finally:
            try:
                if stream is not None and self.buffers:
                    for buffer in self.buffers:
                        buffer.record_stream(stream)
                    event = torch.npu.Event()
                    event.record(stream)
                    self._last_use = event
            except Exception:
                # A failed event/stream lifetime operation leaves completion
                # unknown. Do not allow a later call to overwrite the buffers.
                self._poisoned = True
                raise
            finally:
                self._lock.release()


def get_hif4_workspace(device: torch.device, role: str):
    # Lazy worker dependency: format/CPU tests do not need a vLLM runtime.
    from vllm.v1.worker.workspace import current_workspace_manager

    manager = current_workspace_manager()
    workspace = manager.get_persistent_resource(("ascend_hif4_bf16", device, role), lambda: HiF4Workspace(device))
    return workspace, manager.is_locked()
