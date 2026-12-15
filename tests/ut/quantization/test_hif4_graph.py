# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.quantization.hif4_workspace import HiF4Workspace


@pytest.fixture
def graph_runtime(monkeypatch):
    calls: list[tuple[object, ...]] = []

    class Stream:
        def wait_event(self, event):
            calls.append(("wait_event", self, event))

        def wait_stream(self, stream):
            calls.append(("wait_stream", self, stream))

    class Event:
        def record(self, stream):
            calls.append(("record", stream, self))

    state = SimpleNamespace(stream=Stream(), capturing=False)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            current_stream=lambda device: state.stream, is_current_stream_capturing=lambda: state.capturing, Event=Event
        ),
        raising=False,
    )
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: calls.append(("lifetime", stream)))
    pool = HiF4Workspace(torch.device("cpu"))
    pool.reserve(((8,),), locked=False)
    with pool.lease(((8,),), locked=False):
        pass
    pool.device = torch.device("npu")
    return pool, state, calls, Stream


def test_capture_leases_do_not_capture_events_and_replay_updates_fence(graph_runtime):
    pool, state, calls, Stream = graph_runtime
    outer = state.stream
    capture = Stream()
    assert not pool.in_graph_execution
    with pool.graph_execution():
        assert pool.in_graph_execution
        state.stream, state.capturing = capture, True
        for _ in range(2):
            with pool.lease(((8,),), locked=True) as (buffer,):
                buffer.fill_(2)
        assert not calls
        state.stream, state.capturing = outer, False
    assert not pool.in_graph_execution
    first = pool._last_use
    assert calls[0] == ("wait_stream", outer, capture)
    # Replay runs no Python layer leases, but still fences scratch reuse.
    state.stream = Stream()
    with pool.graph_execution():
        assert calls[-1] == ("wait_event", state.stream, first)
    replay = pool._last_use
    assert replay is not first
    state.stream = Stream()
    with pool.lease(((8,),), locked=True):
        assert calls[-1] == ("wait_event", state.stream, replay)


def test_capture_without_outer_guard_rejected(graph_runtime):
    pool, state, _, _ = graph_runtime
    state.capturing = True
    with pytest.raises(RuntimeError, match="execution guard"), pool.lease(((8,),), locked=True):
        pass


def test_nested_lease_and_stream_change_rejected(graph_runtime):
    pool, state, _, Stream = graph_runtime
    with pool.graph_execution():
        with (
            pool.lease(((8,),), locked=True),
            pytest.raises(RuntimeError, match="Overlapping"),
            pool.lease(((8,),), locked=True),
        ):
            pass
        state.stream = Stream()
        with pytest.raises(RuntimeError, match="one capture stream"), pool.lease(((8,),), locked=True):
            pass


def test_graph_failure_poisoned_and_lock_released(graph_runtime):
    pool, _, _, _ = graph_runtime
    with pytest.raises(ValueError, match="capture failed"), pool.graph_execution():
        raise ValueError("capture failed")
    with pytest.raises(RuntimeError, match="synchronization previously failed"), pool.lease(((8,),), locked=True):
        pass
    assert not pool.in_graph_execution
    assert not pool._lock.locked()


def test_graph_cannot_allocate_initial_buffers(graph_runtime):
    pool, _, _, _ = graph_runtime
    pool.buffers = ()
    with pytest.raises(RuntimeError, match="warmed up"), pool.graph_execution():
        pass


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("operation", ["capture", "replay"])
def test_v2_manager_guards_capture_and_replay(monkeypatch, enabled, operation):
    from vllm_ascend.worker.v2 import aclgraph_utils as module

    active = []

    @contextmanager
    def guard():
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    manager = module.ModelAclGraphManager.__new__(module.ModelAclGraphManager)
    manager._hif4_weights = enabled
    monkeypatch.setattr(module, "hif4_graph_execution", guard)
    monkeypatch.setattr(module, "communicator_switch", nullcontext)

    def execute(*args, **kwargs):
        assert bool(active) == enabled
        return "executed"

    if operation == "capture":
        monkeypatch.setattr(module.ModelCudaGraphManager, "capture", execute)
        assert (
            manager.capture(torch.nn.Identity(), SimpleNamespace(device_metadata=None), None, None, None, [], None)
            == "executed"
        )
    else:
        manager._run_fullgraph = execute
        assert manager.run_fullgraph(object()) == "executed"
    assert not active
