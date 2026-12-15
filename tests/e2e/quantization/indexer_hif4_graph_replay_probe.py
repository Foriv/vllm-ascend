# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single allocated NPU: HiF4 Q/K round trip and paged cache capture/replay.

Uses production methods and an independent CPU exponent oracle. This does not
replace full-model or multi-card validation. No distributed group is created.
"""

import json
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.quantization.hif4_activation import _e6m2_rounding_step, fake_quant_hif4_activation


def check_steps(*, capture=True):
    bits = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
    base = bits.view(torch.bfloat16).float().abs().clamp(2.0**-48, 1.5 * 2.0**15)
    base = torch.unique(base[~base.isnan()])
    _, exponent = torch.frexp(base)
    expected = torch.exp2(exponent.float() - 3)
    device_base = base.npu()
    torch.testing.assert_close(_e6m2_rounding_step(device_base).cpu(), expected, rtol=0, atol=0)
    if not capture:
        return base.numel()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = _e6m2_rounding_step(device_base)
    for _ in range(3):
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    return base.numel()


def check_cache(strided, *, capture=True):
    backend = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    torch.nn.Module.__init__(backend)
    backend.simulate_hif4 = True
    backend.enable_sparse_li_c8 = False
    backend.enable_sparse_li_c4 = False
    hadamard = torch.ones(1, 1)
    for _ in range(7):
        hadamard = torch.cat((torch.cat((hadamard, hadamard), 1), torch.cat((hadamard, -hadamard), 1)), 0)
    backend.q_hadamard = (hadamard / 128**0.5).bfloat16().npu()
    backing = torch.full((3, 272 if strided else 256), 17, dtype=torch.bfloat16, device="npu")
    cache = backing[:, :256].view(3, 2, 1, 128)
    backend.k_cache = SimpleNamespace(kv_cache=(cache,))
    generator = torch.Generator().manual_seed(42)
    query = torch.randn(2, 32, 128, generator=generator).bfloat16().npu()
    keys = torch.randn(2, 1, 128, generator=generator).bfloat16().npu()
    slots = torch.tensor([0, -1], device="npu", dtype=torch.int64)
    coordinates = torch.tensor([[0, 0], [-1, 1]], device="npu", dtype=torch.int64)
    backend.write_cache(keys[:0], None, slots[:0], coordinates[:0] if strided else None)
    torch.testing.assert_close(backing.cpu(), torch.full_like(backing.cpu(), 17), rtol=0, atol=0)

    def run():
        q = backend._simulate_hif4_tensor(query)
        k = backend._simulate_hif4_tensor(keys)
        backend.write_cache(k, None, slots, coordinates if strided else None)
        return q, k

    for _ in range(2):
        run()
    torch.npu.synchronize()
    if capture:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs = run()
    expected = torch.full_like(backing.cpu(), 17)
    cases = ([0, -1], [5, 2], [-1, -1], [-1, 0], [3, 1], [0, -1])
    changed_by_qdq = False
    for step, mapping in enumerate(cases):
        q = (torch.randn(2, 32, 128, generator=generator) * (step + 1)).bfloat16().npu()
        k = (torch.randn(2, 1, 128, generator=generator) * (step + 1)).bfloat16().npu()
        query.copy_(q)
        keys.copy_(k)
        slots.copy_(torch.tensor(mapping, device="npu"))
        # Stale padded coordinates must not overwrite a live cache entry.
        coordinates.copy_(torch.tensor([[s // 2, s % 2] if s >= 0 else [0, 0] for s in mapping], device="npu"))
        rotated = (query @ backend.q_hadamard, keys @ backend.q_hadamard)
        eager = tuple(fake_quant_hif4_activation(value) for value in rotated)
        cpu = tuple(fake_quant_hif4_activation(value.cpu()) for value in rotated)
        for actual, reference in zip(eager, cpu):
            torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
        changed_by_qdq |= not torch.equal(rotated[0].cpu(), eager[0].cpu())
        if capture:
            graph.replay()
        else:
            outputs = run()
        torch.npu.synchronize()
        for actual, reference in zip(outputs, cpu):
            torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
        for row, slot in enumerate(mapping):
            if slot >= 0:
                expected[slot // 2, (slot % 2) * 128 : (slot % 2 + 1) * 128] = cpu[1][row].flatten()
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)
    assert changed_by_qdq
    return {
        "strided": strided,
        "replays" if capture else "calls": len(cases),
        "q_k_and_history_exact": True,
        "qdq_changes_values": True,
    }


def check_topk_history(*, capture=True):
    """Exercise actual sparse selection, with more cached tokens than TopK."""
    backend = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    torch.nn.Module.__init__(backend)
    backend.simulate_hif4 = True
    backend.q_hadamard = torch.eye(128, dtype=torch.bfloat16, device="npu")
    generator = torch.Generator().manual_seed(91)
    cache = fake_quant_hif4_activation(torch.randn(10, 512, 1, 128, generator=generator).bfloat16().npu())
    backend.k_cache = SimpleNamespace(kv_cache=(cache,))
    query = torch.randn(1, 32, 128, generator=generator).bfloat16().npu()
    keys = torch.randn(1, 1, 128, generator=generator).bfloat16().npu()
    weights = torch.rand(1, 32, generator=generator).bfloat16().npu()
    pages = [3, 1, 7, 2, 0, 5, 4, 6, 8, 9]
    metadata = SimpleNamespace(block_table=torch.tensor([pages], dtype=torch.int32, device="npu"))
    query_lengths = torch.tensor([1], dtype=torch.int32, device="npu")
    key_lengths = torch.tensor([4096], dtype=torch.int32, device="npu")
    slots = torch.tensor([pages[7] * 512 + 511], dtype=torch.int64, device="npu")

    def run():
        q = backend._simulate_hif4_tensor(query)
        k = backend._simulate_hif4_tensor(keys)
        backend.write_cache(k, None, slots)
        return DeviceOperator.indexer_select_post_process(
            q,
            None,
            q.shape,
            weights,
            (cache,),
            0,
            1,
            metadata,
            query_lengths,
            key_lengths,
            False,
            False,
            True,
            topk=2048,
        )

    for _ in range(2):
        run()
    torch.npu.synchronize()
    if capture:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = run()
    for length in (4096, 4097, 4098):
        query.copy_(torch.randn(1, 32, 128, generator=generator).bfloat16().npu())
        # Make the appended token score highly so a stale length/cache read
        # cannot pass merely because the new row was outside the selected set.
        keys.copy_((query.float().mean(dim=1, keepdim=True) * 256).bfloat16())
        slot = pages[(length - 1) // 512] * 512 + (length - 1) % 512
        slots.fill_(slot)
        key_lengths.fill_(length)
        before = cache.cpu()
        expected = before.clone()
        expected[slot // 512, slot % 512] = fake_quant_hif4_activation(keys.cpu())[0]
        if capture:
            graph.replay()
        else:
            output = run()
        torch.npu.synchronize()
        captured = output.cpu()
        torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)
        eager = run().cpu()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)
        assert captured.numel() == 2048 and captured.min() >= 0 and captured.max() < length
        assert torch.unique(captured).numel() == 2048
        assert (captured == length - 1).any()
    return {
        "history_lengths": [4096, 4097, 4098],
        "topk": 2048,
        "native_graph_eager_exact" if capture else "eager_repeat_exact": True,
    }


if __name__ == "__main__":
    torch.npu.set_device(0)
    init_workspace_manager(torch.device("npu:0"))
    print(json.dumps({"scale_values": check_steps(), "cache": [check_cache(False), check_cache(True)]}), flush=True)
    print(json.dumps({"topk_history": check_topk_history()}), flush=True)
