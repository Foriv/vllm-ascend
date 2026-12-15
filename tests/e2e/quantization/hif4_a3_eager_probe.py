# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run by file path on one allocated A3 device. No graph or distributed group."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
import torch_npu
from hif4_graph_replay_probe import check_scale_bits
from indexer_hif4_graph_replay_probe import check_cache, check_steps, check_topk_history
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_ascend.quantization.hif4_active import _A3TileDecoder, _active_gmm
from vllm_ascend.quantization.hif4_format import (
    dequantize_hif4_linear_into,
    dequantize_hif4_weight,
    dequantize_hif4_weight_stack,
)
from vllm_ascend.quantization.hif4_workspace import get_hif4_workspace


def check_experts(device, generator):
    shape = (3, 128, 256)
    moe, locked = get_hif4_workspace(device, "moe")
    linear, linear_locked = get_hif4_workspace(device, "linear")
    moe.reserve((shape,), locked=locked)
    linear.reserve(((256, 128),), locked=linear_locked)
    ends = torch.tensor([2, 5, 6], device=device, dtype=torch.int64)
    pointers = set()
    for _ in range(3):
        codes = torch.randint(256, (3, 256, 64), dtype=torch.uint8, generator=generator)
        bits = torch.randint(-(1 << 31), 1 << 31, (3, 256, 2), dtype=torch.int32, generator=generator)
        scale = ((bits & -256) | 172).view(torch.float32)
        ref = torch.stack([dequantize_hif4_weight(w, s) for w, s in zip(codes, scale)])
        x = torch.randn(6, 128, generator=generator).bfloat16().to(device)
        w, s = codes.to(device), scale.to(device)
        with (
            moe.lease((shape,), locked=locked) as (stack,),
            linear.lease(((256, 128),), locked=linear_locked) as (shared,),
        ):
            pointers.add((stack.data_ptr(), shared.data_ptr()))
            decoded = dequantize_hif4_weight_stack(w, s, out=stack)
            dequantize_hif4_linear_into(w[0], s[0], shared)
            torch.testing.assert_close(decoded.cpu(), ref, rtol=0, atol=0)
            torch.testing.assert_close(shared.cpu(), ref[0], rtol=0, atol=0)
            actual = torch_npu.npu_grouped_matmul(
                [x],
                [stack],
                group_list=ends,
                split_item=3,
                group_type=0,
                group_list_type=0,
                output_dtype=torch.bfloat16,
            )[0]
            expected = torch.cat([F.linear(a, b.to(device)) for a, b in zip(x.split([2, 3, 1]), ref)])
            torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
            torch.testing.assert_close(F.linear(x, shared).cpu(), F.linear(x, ref[0].to(device)).cpu(), rtol=0, atol=0)
    assert len(pointers) == 1 and stack.data_ptr() != shared.data_ptr()


def check_active_groups(device, generator):
    """Compare compact groups with the original full-stack GMM, including empty experts."""
    experts, width, outputs = 37, 128, 256
    packed = torch.randint(256, (experts, outputs, width // 2), generator=generator, dtype=torch.uint8)
    bits = torch.randint(-(1 << 31), 1 << 31, (experts, outputs, width // 64), generator=generator, dtype=torch.int32)
    bits[:, 0] = 0x7FFF5FC0
    scales = bits.view(torch.float32)
    full = dequantize_hif4_weight_stack(packed, scales).transpose(1, 2).to(device)
    layer = SimpleNamespace(w13_weight=packed.to(device), w13_weight_scale=scales.to(device))
    workspace, locked = get_hif4_workspace(device, "moe_active")
    workspace.reserve((tuple(full.shape),), locked=locked)
    decoder = _A3TileDecoder(device)
    for n in (1, 16, 19, experts, 0):
        counts = torch.zeros(experts, dtype=torch.int64)
        counts[torch.randperm(experts, generator=generator)[:n]] = torch.arange(n) % 4 + 1
        x = torch.randn(int(counts.sum()), width, generator=generator).bfloat16().to(device)
        ref = x.new_empty((0, outputs))
        if n:
            ref = torch_npu.npu_grouped_matmul(
                x=[x], weight=[full], group_list=counts.to(device), group_list_type=1, group_type=0, split_item=2
            )[0]
        for kind in (0, 1):
            groups = counts if kind else counts.cumsum(0)
            inputs = SimpleNamespace(layer=layer, group_list=groups.to(device), group_list_type=kind, need_trans=False)
            actual = _active_gmm(inputs, x, "w13_weight", decoder)
            torch.testing.assert_close(actual.cpu().view(torch.int16), ref.cpu().view(torch.int16), rtol=0, atol=0)


if __name__ == "__main__":
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    init_workspace_manager(device)
    generator = torch.Generator().manual_seed(43)
    check_scale_bits(device, generator, capture=False)
    print("4096 scale patterns passed")
    check_experts(device, generator)
    print("BF16 GMM, Linear and workspace reuse passed")
    print("steps", check_steps(capture=False))
    for strided in (False, True):
        print(check_cache(strided, capture=False))
    print(check_topk_history(capture=False))
    check_active_groups(device, generator)
    print("Active HiF4 expert groups match the full-stack BF16 GMM")
