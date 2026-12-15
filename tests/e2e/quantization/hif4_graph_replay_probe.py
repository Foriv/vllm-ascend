# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone single-NPU capture/replay probe; no HCCL or model service.

Run on an explicitly allocated device with the target checkout on PYTHONPATH.
Tests real packed decoding and BF16 compute, not complete-model Graph support.
"""

import argparse
import json
from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from vllm.v1.worker.workspace import init_workspace_manager

import vllm_ascend.quantization.hif4_format as hif4_format
from vllm_ascend.quantization.hif4_format import (
    dequantize_hif4_linear_into,
    dequantize_hif4_weight_stack,
    unpack_hif4_scales,
)
from vllm_ascend.quantization.hif4_workspace import HiF4Workspace


def check_scale_bits(device, generator, *, capture=True):
    # Independent CPU bit-shift oracle: all 256 E6M2 codes, signed int32
    # extremes, NaN payloads and random L2/L3 patterns. No approximate tolerance.
    bits = torch.randint(-(1 << 31), 1 << 31, (4096, 1), generator=generator, dtype=torch.int32)
    bits[:256, 0] = (bits[:256, 0] & -256) | torch.arange(256, dtype=torch.int32)
    bits[256:260, 0] = torch.tensor([-(1 << 31), (1 << 31) - 1, -1, 0], dtype=torch.int32)
    low = bits & 255
    l1 = (((((low >> 2) & 63) + 79) << 23) | ((low & 3) << 21)).view(torch.float32)
    l2 = torch.stack([(bits >> (8 + i)) & 1 for i in range(8)], dim=-1).to(torch.int8)
    l3 = torch.stack([(bits >> (16 + i)) & 1 for i in range(16)], dim=-1).to(torch.int8)
    reference = (l1, l2, l3)
    packed = bits.view(torch.float32).to(device)
    eager = unpack_hif4_scales(packed)
    for actual, expected in zip(eager, reference):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    if not capture:
        return
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = unpack_hif4_scales(packed)
    for _ in range(3):
        graph.replay()
        torch.npu.synchronize()
        for actual, expected in zip(output, reference):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    print(
        json.dumps(
            {
                "scale_patterns": 4096,
                "all_e6m2_codes": 256,
                "oracle": "CPU integer bit shifts",
                "eager_and_graph_bitwise_equal": True,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experts", type=int, default=2)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--tile-elements", type=int, default=hif4_format.HIF4_DECODE_TILE_ELEMENTS)
    args = parser.parse_args()
    experts, width = args.experts, args.width
    if experts <= 0 or width <= 0 or width % 64 or args.tile_elements <= 0:
        parser.error("positive expert/tile counts and a width divisible by 64 are required")
    hif4_format.HIF4_DECODE_TILE_ELEMENTS = args.tile_elements
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    init_workspace_manager(device)
    generator = torch.Generator().manual_seed(42)
    check_scale_bits(device, generator)
    packed = [
        torch.randint(0, 256, (experts, width, width // 2), generator=generator, dtype=torch.uint8).to(device)
        for _ in range(2)
    ]
    scales = [
        torch.full((experts, width, width // 64), 0x7FFF5FC0, dtype=torch.int32).view(torch.float32).to(device)
        for _ in range(2)
    ]
    linear = torch.randint(0, 256, (width, width // 2), generator=generator, dtype=torch.uint8).to(device)
    linear_scale = torch.full((width, width // 64), 0x7FFF5FC0, dtype=torch.int32).view(torch.float32).to(device)
    moe_pool, linear_pool = HiF4Workspace(device), HiF4Workspace(device)
    moe_pool.reserve(((experts, width, width),), locked=False)
    linear_pool.reserve(((width, width),), locked=False)

    def run(x):
        for weight, scale in zip(packed, scales):
            with moe_pool.lease(((experts, width, width),), locked=bool(moe_pool.buffers)) as (buffer,):
                dequantize_hif4_weight_stack(weight, scale, out=buffer)
                routed = torch.bmm(x, buffer)
                with linear_pool.lease(((width, width),), locked=bool(linear_pool.buffers)) as (shared,):
                    dequantize_hif4_linear_into(linear, linear_scale, shared)
                    x = (routed + F.linear(x, shared)) * 0.01
        return x

    @contextmanager
    def guard():
        with ExitStack() as stack:
            stack.enter_context(moe_pool.graph_execution())
            stack.enter_context(linear_pool.graph_execution())
            yield

    # Two shapes, alternating graphs and eager, with persistent scratch addresses.
    inputs = [torch.randn((experts, n, width), generator=generator, dtype=torch.bfloat16).to(device) for n in (1, 3)]
    for x in inputs:
        run(x)
    torch.npu.synchronize()
    pointers = [b.data_ptr() for pool in (moe_pool, linear_pool) for b in pool.buffers]
    graphs, outputs = [], []
    for x in inputs:
        graph = torch.npu.NPUGraph()
        with guard(), torch.npu.graph(graph):
            output = run(x)
        graphs.append(graph)
        outputs.append(output)
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    checks = 0
    for iteration in range(8):
        index = iteration % 2
        x = inputs[index]
        new_input = torch.randn(tuple(x.shape), generator=generator, dtype=torch.bfloat16).to(device)
        expected = run(new_input).cpu()
        torch.npu.synchronize()
        with torch.npu.stream(streams[index]):
            x.copy_(new_input)
            with guard():
                graphs[index].replay()
            actual = outputs[index].cpu()
        assert torch.isfinite(actual).all()
        print(
            json.dumps(
                {
                    "iteration": iteration,
                    "actual_absmax": actual.abs().max().item(),
                    "expected_absmax": expected.abs().max().item(),
                    "actual_nonzero": actual.count_nonzero().item(),
                    "max_error": (actual - expected).abs().max().item(),
                }
            ),
            flush=True,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        checks += 1
    # Queue a replay and an eager decode on different streams without a host
    # synchronization between them; only the workspace completion fence orders
    # their shared BF16 scratch. Retain each result until both have finished.
    references = [run(x).cpu() for x in inputs]
    torch.npu.synchronize()
    with torch.npu.stream(streams[0]), guard():
        graphs[0].replay()
    with torch.npu.stream(streams[1]):
        eager_after_replay = run(inputs[1])
    torch.npu.synchronize()
    torch.testing.assert_close(outputs[0].cpu(), references[0], rtol=0, atol=0)
    torch.testing.assert_close(eager_after_replay.cpu(), references[1], rtol=0, atol=0)
    torch.npu.synchronize()
    assert pointers == [b.data_ptr() for pool in (moe_pool, linear_pool) for b in pool.buffers]
    print(
        json.dumps(
            {
                "captures": 2,
                "replay_checks": checks,
                "bitwise_equal_to_eager": True,
                "cross_stream_replay_then_eager": True,
                "experts": experts,
                "width": width,
                "tile_elements": args.tile_elements,
                "scratch_pointers_stable": True,
                "peak_allocated_bytes": torch.npu.max_memory_allocated(),
                "scope": "synthetic two-layer HiF4 decode + shared Linear, no HCCL or model attention",
            }
        )
    )


if __name__ == "__main__":
    main()
