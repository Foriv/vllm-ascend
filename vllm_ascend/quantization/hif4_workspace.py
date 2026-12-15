# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-owned, bounded BF16 scratch for HiF4 weight simulation.

Packed parameters stay on their modules. Scratch belongs to vLLM's workspace
manager (per worker/ubatch/lane), never to an individual model layer. Linear
and MoE leases are separate so a shared expert may run inside a routed call.
"""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from math import prod
from threading import Lock, get_ident

import torch


class HiF4Workspace:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.capacity: tuple[int, ...] = ()
        self.buffers: tuple[torch.Tensor, ...] = ()
        self._lock = Lock()
        self._last_use = None
        self._poisoned = False
        self._graph_owner: int | None = None
        self._graph_lease_active = False
        self._graph_compute_stream = None

    @property
    def in_graph_execution(self) -> bool:
        """Cover the outer guard's warmup as well as the captured calls."""
        return self._graph_owner is not None

    def _wait_for_previous(self, stream) -> None:
        if self._last_use is not None:
            stream.wait_event(self._last_use)

    def _record_completion(self, stream) -> None:
        for buffer in self.buffers:
            buffer.record_stream(stream)
        event = torch.npu.Event()
        event.record(stream)
        self._last_use = event

    @contextmanager
    def graph_execution(self) -> Iterator[None]:
        """Fence the entire capture/replay, including replay with no Python leases.

        The caller must wrap torch.npu.graph's context itself, not only the
        captured callable. Per-layer events must not be captured and reused by
        a later eager call. All captured layers execute on one capture stream.
        """
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Overlapping HiF4 calls cannot reuse the same workspace")
        stream = None
        try:
            if self._poisoned:
                raise RuntimeError("HiF4 workspace synchronization previously failed; restart the worker")
            if not self.buffers:
                raise RuntimeError("HiF4 workspace must be warmed up before ACL Graph capture")
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("HiF4 graph execution guard must be outside capture")
            stream = torch.npu.current_stream(self.device)
            self._wait_for_previous(stream)
            self._graph_owner = get_ident()
            self._graph_compute_stream = None
            yield
            if self._graph_compute_stream is not None and self._graph_compute_stream != stream:
                stream.wait_stream(self._graph_compute_stream)
            self._record_completion(stream)
        except BaseException:
            # Capture/replay failure leaves graph and scratch ownership unknown.
            self._poisoned = True
            raise
        finally:
            self._graph_owner = None
            self._graph_compute_stream = None
            self._lock.release()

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
        if self._graph_owner is not None:
            if self._graph_owner != get_ident() or self._graph_lease_active:
                raise RuntimeError("Overlapping HiF4 graph leases cannot reuse the same workspace")
            sizes = tuple(prod(shape) for shape in shapes)
            if len(sizes) != len(self.capacity) or any(n > c for n, c in zip(sizes, self.capacity)):
                raise RuntimeError("HiF4 layer exceeds the workspace reserved during loading")
            stream = torch.npu.current_stream(self.device)
            if self._graph_compute_stream is not None and stream != self._graph_compute_stream:
                raise RuntimeError("HiF4 graph layers must execute on one capture stream")
            self._graph_compute_stream = stream
            self._graph_lease_active = True
            try:
                yield tuple(buf[:n].view(shape) for buf, n, shape in zip(self.buffers, sizes, shapes))
            finally:
                self._graph_lease_active = False
            return
        if self.device.type == "npu" and torch.npu.is_current_stream_capturing():
            raise RuntimeError("HiF4 ACL Graph requires the graph execution guard")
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
    pools = manager.get_persistent_resource(("ascend_hif4_graph_pools",), dict)
    pools[(device, role)] = workspace
    return workspace, manager.is_locked()


@contextmanager
def hif4_graph_execution() -> Iterator[None]:
    """Guard the current worker/ubatch/lane's already-warmed model workspaces."""
    from vllm.v1.worker.workspace import current_workspace_manager

    pools = current_workspace_manager().get_persistent_resource(("ascend_hif4_graph_pools",), dict)
    if not pools:
        raise RuntimeError("HiF4 graph workspaces were not registered during model loading")
    with ExitStack() as stack:
        for workspace in pools.values():
            stack.enter_context(workspace.graph_execution())
        yield
