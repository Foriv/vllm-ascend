# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-NPU regression for immutable Tensor/Tensor shift operands.

No model, distributed group, environment installation or custom kernel.
Exercises signed overflow, host allocator churn, shared-pool graphs, input
changes, another replay stream, and graph reset/recreation.
"""

import json

import torch
import torch_npu  # noqa: F401
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.v1.worker.workspace import current_workspace_manager, init_workspace_manager

from vllm_ascend.quantization.hif4_activation import fake_quant_hif4_activation
from vllm_ascend.quantization.hif4_bitwise import hif4_shift_amount
from vllm_ascend.quantization.hif4_format import dequantize_hif4_weight


class _TensorShiftAudit(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.shifts = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if "shift" in func._schema.name:
            assert isinstance(args[1], torch.Tensor), "temporary Scalar shift overload"
            assert args[1].device == args[0].device and args[1].dtype == args[0].dtype
            self.shifts += 1
        if func == torch.ops.aten._to_copy.default and isinstance(args[0], torch.Tensor):
            assert args[0].device.type != "cpu", "unexpected host copy in the prepared codec"
        return func(*args, **(kwargs or {}))


def main():
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    init_workspace_manager(device)
    generator = torch.Generator().manual_seed(61)
    checks = 0
    for dtype in (torch.int32, torch.int64):
        cpu = torch.tensor([-(1 << 31), -1, 0, 192, 0x7FFF5FC0, (1 << 31) - 1], dtype=dtype).repeat(8, 1)
        inputs = [cpu.to(device), cpu[:3].to(device)]
        amounts = [hif4_shift_amount(inputs[0], value) for value in range(25)]
        pointers = [value.data_ptr() for value in amounts]

        def run(x, amounts=tuple(amounts)):
            return tuple(value for shift in amounts for value in (x >> shift, x << shift))

        def compare(outputs, reference):
            expected = tuple(value for shift in range(25) for value in (reference >> shift, reference << shift))
            for actual, wanted in zip(outputs, expected):
                assert actual.dtype == wanted.dtype
                assert torch.equal(actual.cpu(), wanted)

        graphs: list[torch.npu.NPUGraph] = []
        outputs: list[tuple[torch.Tensor, ...]] = []
        for x in inputs:
            compare(run(x), x.cpu())
            graph = torch.npu.NPUGraph()
            options = {"pool": graphs[0].pool()} if graphs else {}
            with torch.npu.graph(graph, **options):
                output = run(x)
            graphs.append(graph)
            outputs.append(output)
        # Poison only this process's own pinned allocator. No host source is
        # captured by the new shift path, so its contents cannot affect replay.
        churn = [torch.tensor(7, dtype=dtype).pin_memory() for _ in range(128)]
        stream = torch.npu.Stream()
        for iteration in range(4):
            for x, graph, output in zip(inputs, graphs, outputs):
                updated = torch.randint(-(1 << 31), 1 << 31, x.shape, dtype=dtype, generator=generator)
                with torch.npu.stream(stream):
                    x.copy_(updated.to(device))
                    graph.replay()
                    compare(output, updated)
                checks += 1
        assert [hif4_shift_amount(inputs[0], k).data_ptr() for k in range(25)] == pointers
        for graph in graphs:
            graph.reset()
        # Recreate a graph while the same worker-owned operands remain alive.
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = run(inputs[0])
        graph.replay()
        compare(output, inputs[0].cpu())
        graph.reset()
        del churn, outputs, graphs

    weight = torch.randint(0, 256, (256, 32), dtype=torch.uint8, generator=generator).to(device)
    scales = torch.full((256, 1), 0x7FFF5FC0, dtype=torch.int32).view(torch.float32).to(device)
    activation = torch.randn(2, 128, dtype=torch.bfloat16, generator=generator).to(device)
    # Prewarm the same production entry points used during loading/Indexer.
    dequantize_hif4_weight(weight, scales)
    fake_quant_hif4_activation(activation)
    current_workspace_manager().lock()
    with _TensorShiftAudit() as audit:
        expected = (dequantize_hif4_weight(weight, scales), fake_quant_hif4_activation(activation))
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = (dequantize_hif4_weight(weight, scales), fake_quant_hif4_activation(activation))
    assert audit.shifts > 0
    churn = [torch.tensor(7, dtype=dtype).pin_memory() for dtype in (torch.int32, torch.int64) for _ in range(128)]
    for _ in range(8):
        graph.replay()
        for actual, wanted in zip(output, expected):
            # Compare the actual BF16 bits, including signed zero.
            assert torch.equal(actual.cpu().view(torch.int16), wanted.cpu().view(torch.int16))
    graph.reset()
    del churn
    print(
        json.dumps(
            {
                "integer_dtypes": ["int32", "int64"],
                "shift_amounts": [0, 24],
                "directions": ["left", "right"],
                "raw_graph_checks": checks + 2,
                "shared_pool_and_cross_stream": True,
                "graph_reset_and_recreation": True,
                "pinned_allocator_churn": True,
                "production_shift_dispatches_audited": audit.shifts,
                "production_bitwise_replays": 8,
                "peak_allocated_bytes": torch.npu.max_memory_allocated(),
                "status": "passed",
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
