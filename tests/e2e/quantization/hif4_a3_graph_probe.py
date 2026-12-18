# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolate one A3 operation per process on a dedicated diagnostic device.

On one A3 stack a driver alarm followed correct replay and slow teardown.
Check process exit AND device health externally before any further testing.
No case starts by default. The add controls use only PyTorch and torch-npu.
"""

import argparse
import json
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import torch

_BATCHES = (2, 4, 8, 16)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("add-eager", "add-graph", "mxfp8", "moe", "combined"))
    parser.add_argument("--batch", type=int, choices=_BATCHES, help="Restrict to a single batch size")
    return parser.parse_args(argv)


@contextmanager
def _capture(npu, run, guard=nullcontext):
    """Release only this graph after its work finishes, before local buffers go away."""
    run()
    npu.synchronize()
    graph = npu.NPUGraph()
    with guard(), npu.graph(graph):
        actual = run()
    try:
        yield actual, graph
    finally:
        npu.synchronize()
        graph.reset()
        npu.synchronize()


def _projection_control(case, batch, device, rng):
    if case == "mxfp8":
        from vllm_ascend.quantization.mxfp8_simulation import fake_quant_mxfp8_activation as op
    else:

        def op(t):
            return t + t

    x = torch.ones((batch, 128), device=device, dtype=torch.bfloat16)
    capture = nullcontext((None, None)) if case == "add-eager" else _capture(torch.npu, lambda: op(x))
    with capture as (actual, graph):
        for _ in range(4):
            data = torch.randn(x.shape, generator=rng).bfloat16()
            x.copy_(data)
            if graph is None:
                expected, result = data + data, op(x)
            else:
                expected = op(x)
                graph.replay()
                result = actual
            torch.testing.assert_close(result.cpu().view(torch.int16), expected.cpu().view(torch.int16), rtol=0, atol=0)
    torch.npu.synchronize()
    print(json.dumps(dict(case=case, batch=batch, replays=0 if graph is None else 4, bitwise=True)), flush=True)


@torch.inference_mode()
def main():
    args = _parse_args()
    import torch_npu

    if torch.npu.device_count() != 1:
        raise RuntimeError("Expose exactly one allocated NPU")
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    rng = torch.Generator().manual_seed(42)
    batches = (args.batch,) if args.batch else _BATCHES
    if args.case in ("add-eager", "add-graph"):
        for batch in batches:
            _projection_control(args.case, batch, device, rng)
        return

    from vllm.v1.worker.workspace import init_workspace_manager

    from vllm_ascend.quantization.hif4_bitwise import hif4_shift_amount

    init_workspace_manager(device)
    hif4_shift_amount(torch.zeros((), device=device, dtype=torch.int32), 23)
    if args.case == "mxfp8":
        for batch in batches:
            _projection_control(args.case, batch, device, rng)
        return

    from vllm_ascend.quantization.hif4_active import _A3TileDecoder, _active_gmm
    from vllm_ascend.quantization.hif4_workspace import get_hif4_workspace, hif4_graph_execution
    from vllm_ascend.quantization.mxfp8_simulation import fake_quant_mxfp8_activation

    experts, width, top_k = 256, 128, 16
    layer = SimpleNamespace()
    for name, outputs in (("w13_weight", 2 * width), ("w2_weight", width)):
        packed = torch.randint(256, (experts, outputs, width // 2), generator=rng, dtype=torch.uint8)
        bits = torch.randint(-(2**31), 2**31, (experts, outputs, width // 64), generator=rng, dtype=torch.int32)
        setattr(layer, name, packed.to(device))
        setattr(layer, name + "_scale", ((bits & -256) | 184).view(torch.float32).to(device))
    decoder = _A3TileDecoder(device)
    workspace, locked = get_hif4_workspace(device, "moe_active")
    workspace.reserve(((experts, width, 2 * width),), locked=locked)
    for batch in batches:
        for kind in (0, 1):
            rows = batch * top_k
            x = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
            groups = torch.empty(experts, device=device, dtype=torch.int64)
            inputs = SimpleNamespace(layer=layer, group_list=groups, group_list_type=kind, need_trans=False)

            def run(x=x, inputs=inputs):
                # The MXFP8 projection check is independent. Both expert inputs
                # stay BF16 and the two GMMs reuse the same decoded workspace.
                projected = (fake_quant_mxfp8_activation(x),) if args.case == "combined" else ()
                gate_up = _active_gmm(inputs, x, "w13_weight", decoder)
                down = _active_gmm(inputs, torch_npu.npu_swiglu(gate_up), "w2_weight", decoder)
                return *projected, gate_up, down

            def update(routes, x=x, groups=groups, kind=kind):
                counts = torch.bincount(routes, minlength=experts)
                data = torch.randn(x.shape, generator=rng).bfloat16()
                if routes.numel() < x.shape[0]:
                    # Synthetic tail rows dispatch to the highest expert, so
                    # the zero rows follow real rows in dispatch order.
                    data[routes.numel() :].zero_()
                    counts[-1] += x.shape[0] - routes.numel()
                groups.copy_(counts if kind else counts.cumsum(0))
                x.copy_(data)

            update(torch.arange(rows))
            routes = [
                torch.arange(experts - top_k, experts).repeat(batch),
                torch.randperm(experts, generator=rng)[:rows],
                torch.cat([torch.randperm(experts, generator=rng)[:top_k] for _ in range(batch)]),
                torch.arange(top_k).repeat(batch),
            ]
            if batch == 4:
                routes.append(torch.randperm(experts - 1, generator=rng)[: 3 * top_k])
            with _capture(torch.npu, run, hif4_graph_execution) as (actual, graph):
                for route in routes:
                    update(route)
                    expected = run()
                    with hif4_graph_execution():
                        graph.replay()
                    for result, ref in zip(actual, expected, strict=True):
                        torch.testing.assert_close(
                            result.cpu().view(torch.int16), ref.cpu().view(torch.int16), rtol=0, atol=0
                        )
                        if route.numel() < rows:
                            assert not result[route.numel() :].cpu().count_nonzero()
            print(
                json.dumps(dict(case=args.case, batch=batch, group_type=kind, replays=len(routes), bitwise=True)),
                flush=True,
            )


if __name__ == "__main__":
    main()
