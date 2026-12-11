# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.quantization import hif4_bitwise as bitwise


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_constants_have_stable_storage_and_exact_signed_shift_semantics(dtype):
    constants = bitwise.HiF4ShiftConstants(torch.device("cpu"))
    x = torch.tensor([-(1 << 31), -1, 0, 1, (1 << 31) - 1], dtype=dtype)
    for amount in range(25):
        scalar = constants.get(dtype, amount)
        assert scalar is constants.get(dtype, amount)
        assert scalar.shape == () and scalar.dtype == dtype
        assert scalar.item() == amount
        assert torch.equal(x >> scalar, x >> amount)
        assert torch.equal(x << scalar, x << amount)


@pytest.mark.parametrize("dtype,amount", [(torch.float32, 4), (torch.int32, -1), (torch.int64, 25)])
def test_constants_reject_unsupported_dtype_or_amount(dtype, amount):
    constants = bitwise.HiF4ShiftConstants(torch.device("cpu"))
    with pytest.raises(ValueError, match="int32/int64"):
        constants.get(dtype, amount)


def test_cold_capture_rejected_before_allocating(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: True), raising=False)
    with pytest.raises(RuntimeError, match="warmed up before"):
        bitwise.HiF4ShiftConstants(torch.device("npu:0"))


def test_cpu_call_needs_no_worker_manager():
    assert bitwise.hif4_shift_amount(torch.zeros(1, dtype=torch.int32), 4) == 4


def test_constants_belong_to_worker_lane_and_survive_lock(monkeypatch):
    from vllm.v1.worker import workspace

    manager = workspace.WorkspaceManager(torch.device("cpu"), num_lanes=2)
    monkeypatch.setattr(workspace, "_manager", manager)
    original = bitwise.HiF4ShiftConstants
    monkeypatch.setattr(bitwise, "HiF4ShiftConstants", lambda device: original(torch.device("cpu")))
    x = SimpleNamespace(device=torch.device("npu:0"), dtype=torch.int32)
    first = bitwise.hif4_shift_amount(x, 23)
    with workspace.use_workspace_lane(1):
        other = bitwise.hif4_shift_amount(x, 23)
    manager.lock()
    assert bitwise.hif4_shift_amount(x, 23) is first
    with workspace.use_workspace_lane(1):
        assert bitwise.hif4_shift_amount(x, 23) is other
    assert first.data_ptr() != other.data_ptr()
    monkeypatch.setattr(workspace, "_manager", workspace.WorkspaceManager(torch.device("cpu")))
    assert bitwise.hif4_shift_amount(x, 23).data_ptr() != first.data_ptr()
