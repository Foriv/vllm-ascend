# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run on one allocated A3 device. Check changing routes in batched decode graphs."""

import json
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_ascend.quantization.hif4_active import _A3TileDecoder, _active_gmm
from vllm_ascend.quantization.hif4_bitwise import hif4_shift_amount
from vllm_ascend.quantization.hif4_workspace import get_hif4_workspace, hif4_graph_execution
from vllm_ascend.quantization.mxfp8_simulation import fake_quant_mxfp8_activation


@torch.inference_mode()
def main():
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expose exactly one allocated NPU")
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    init_workspace_manager(device)
    hif4_shift_amount(torch.zeros((), device=device, dtype=torch.int32), 23)
    rng = torch.Generator().manual_seed(42)
    experts, width, top_k = 256, 128, 16
    packed = torch.randint(256, (experts, width, width // 2), generator=rng, dtype=torch.uint8)
    bits = torch.randint(-(2**31), 2**31, (experts, width, width // 64), generator=rng, dtype=torch.int32)
    layer = SimpleNamespace(
        w13_weight=packed.to(device), w13_weight_scale=((bits & -256) | 184).view(torch.float32).to(device)
    )
    decoder = _A3TileDecoder(device)
    workspace, locked = get_hif4_workspace(device, "moe_active")
    workspace.reserve(((experts, width, width),), locked=locked)
    for batch in (2, 4, 8, 16):
        for kind in (0, 1):
            rows = batch * top_k
            x = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
            groups = torch.empty(experts, device=device, dtype=torch.int64)
            inputs = SimpleNamespace(layer=layer, group_list=groups, group_list_type=kind, need_trans=False)

            def run(x=x, inputs=inputs):
                activation = fake_quant_mxfp8_activation(x)
                return activation, _active_gmm(inputs, activation, "w13_weight", decoder)

            def update(routes, x=x, groups=groups, kind=kind):
                counts = torch.bincount(routes, minlength=experts)
                groups.copy_(counts if kind else counts.cumsum(0))
                x.copy_(torch.randn(x.shape, generator=rng).bfloat16())

            update(torch.arange(rows))
            run()
            graph = torch.npu.NPUGraph()
            with hif4_graph_execution(), torch.npu.graph(graph):
                actual = run()
            routes = [
                torch.arange(experts - top_k, experts).repeat(batch),
                torch.randperm(experts, generator=rng)[:rows],
                torch.cat([torch.randperm(experts, generator=rng)[:top_k] for _ in range(batch)]),
                torch.arange(top_k).repeat(batch),
            ]
            for route in routes:
                update(route)
                expected = run()
                with hif4_graph_execution():
                    graph.replay()
                for result, ref in zip(actual, expected):
                    torch.testing.assert_close(
                        result.cpu().view(torch.int16), ref.cpu().view(torch.int16), rtol=0, atol=0
                    )
            print(json.dumps(dict(batch=batch, group_type=kind, replays=len(routes), bitwise=True)), flush=True)


if __name__ == "__main__":
    main()
