# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Small Ascend 950 checks of HiF4 codecs and the real BF16 Indexer operator."""

import pytest
import torch
import torch_npu
from torch.utils._python_dispatch import TorchDispatchMode

from vllm_ascend.quantization.hif4_activation import (
    decode_hif4_pages,
    fake_quant_hif4_activation,
    pack_hif4_key,
    unpack_hif4_key,
)
from vllm_ascend.quantization.hif4_format import dequantize_hif4_weight_stack, unpack_hif4_scales


class _NoHostScaleTransfer(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.aten._to_copy.default:
            device = kwargs.get("device")
            assert device is None or torch.device(device).type != "cpu", "scale copied to host"
        assert func != torch.ops.aten._local_scalar_dense.default, "scale synchronized to a host scalar"
        return func(*args, **kwargs)


@pytest.mark.parametrize("case", ["all_ea", "single_bits", "strided", "empty", "scalar"])
@torch.inference_mode()
def test_scale_unpack_stays_on_npu_and_matches_cpu(case):
    if case == "all_ea":
        words = (torch.arange(256, dtype=torch.int64) | (0xFFFF5F << 8)).int().reshape(16, 16)
    elif case == "single_bits":
        words = torch.tensor([1 << i for i in range(32)], dtype=torch.int64).int().reshape(4, 8)
    elif case == "strided":
        words = torch.randint(-(1 << 31), 1 << 31, (7, 18), generator=torch.Generator().manual_seed(103)).int()
    elif case == "empty":
        words = torch.empty((0, 3), dtype=torch.int32)
    else:
        words = torch.tensor(0x7FFF5FC1, dtype=torch.int32)
    device_scale = words.view(torch.float32).npu()
    if case == "strided":
        words, device_scale = words[:, ::2], device_scale[:, ::2]
    expected = unpack_hif4_scales(words.view(torch.float32))
    with _NoHostScaleTransfer():
        actual = unpack_hif4_scales(device_scale)
    for left, right in zip(expected, actual):
        assert right.device.type == "npu"
        torch.testing.assert_close(right.cpu(), left, rtol=0, atol=0)
    assert torch.equal(device_scale.cpu().view(torch.int32), words)


@pytest.fixture(autouse=True)
def require_950():
    if not torch.npu.is_available():
        pytest.skip("requires Ascend NPU")
    if "950" not in torch.npu.get_device_name(0):
        pytest.skip("HiF4 simulation currently targets Ascend 950")
    torch.npu.set_device(0)
    yield
    torch.npu.synchronize()


def _hadamard():
    result = torch.ones(1, 1)
    for _ in range(7):
        result = torch.cat((torch.cat((result, result), 1), torch.cat((result, -result), 1)), 0)
    return (result / 128**0.5).bfloat16()


@pytest.mark.parametrize("factor", [2.0**-30, 1.0, 2.0**16])
@torch.inference_mode()
def test_npu_packed_bytes_match_cpu_with_strided_heads(factor):
    x = (torch.randn(3, 32, 128, generator=torch.Generator().manual_seed(71)) * factor).bfloat16()
    x = x.transpose(0, 1)
    cpu_codes, cpu_scales = pack_hif4_key(x)
    codes, scales = pack_hif4_key(x.npu())
    assert codes.device.type == scales.device.type == "npu"
    assert torch.equal(codes.cpu(), cpu_codes) and torch.equal(scales.cpu(), cpu_scales)
    torch.testing.assert_close(unpack_hif4_key(codes, scales).cpu(), fake_quant_hif4_activation(x), rtol=0, atol=0)


@torch.inference_mode()
def test_npu_expert_layout_preserves_nan_scale_bits_and_reuses_storage():
    packed = torch.full((2, 3, 64), 0xA3, dtype=torch.uint8)
    words = torch.tensor([0x7FFF5FC0, 0x018081C1], dtype=torch.int32).repeat(2, 3, 1)
    scales = words.view(torch.float32)
    expected = dequantize_hif4_weight_stack(packed, scales)
    npu_scales = scales.npu()
    actual = dequantize_hif4_weight_stack(packed.npu(), npu_scales)
    assert actual.device.type == "npu" and actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert torch.equal(npu_scales.cpu().view(torch.int32), words)
    assert actual.transpose(1, 2).contiguous().data_ptr() == actual.data_ptr()


@pytest.mark.parametrize("length", [0, 1, 512, 513, 5121])
@torch.inference_mode()
def test_npu_visible_page_mapping_and_shared_prefix(length):
    keys = torch.randn(12, 512, 1, 128, generator=torch.Generator().manual_seed(73)).bfloat16()
    packed, scales = pack_hif4_key(keys.npu())
    # Reverse order, shared first page, and padding that must not be dereferenced.
    table = torch.arange(10, -1, -1, dtype=torch.int32).repeat(2, 1)
    lengths = torch.tensor([length, min(length, 512)], dtype=torch.int32)
    for row, tokens in enumerate(lengths.tolist()):
        table[row, (tokens + 511) // 512 :] = -1
    original = table.clone()
    decoded, compact = decode_hif4_pages(packed, scales, table.npu(), lengths.npu())
    expected = fake_quant_hif4_activation(keys)
    decoded, compact = decoded.cpu(), compact.cpu()
    for row, tokens in enumerate(lengths.tolist()):
        count = (tokens + 511) // 512
        if count:
            torch.testing.assert_close(
                decoded[compact[row, :count].long()], expected[table[row, :count].long()], rtol=0, atol=0
            )
    assert torch.equal(table, original)
    assert decoded.shape[0] == max(1, (length + 511) // 512)


@pytest.mark.parametrize("key_length", [33, 2057])
@torch.inference_mode()
def test_real_bf16_indexer_causal_topk_after_hif4_rotation(key_length):
    generator = torch.Generator().manual_seed(79)
    query_tokens, heads, page_size, sparse_count = 3, 32, 512, 2048
    pages = (key_length + page_size - 1) // page_size
    q = torch.randn(query_tokens, heads, 128, generator=generator).bfloat16().npu()
    keys = torch.randn(pages, page_size, 1, 128, generator=generator).bfloat16().npu()
    rotation = _hadamard().npu()
    q = fake_quant_hif4_activation(q @ rotation)
    packed, scales = pack_hif4_key(keys @ rotation)
    physical_table = torch.arange(pages - 1, -1, -1, dtype=torch.int32).reshape(1, -1).npu()
    key_lengths = torch.tensor([key_length], dtype=torch.int32).npu()
    decoded, compact = decode_hif4_pages(packed, scales, physical_table, key_lengths)
    weights = torch.rand(query_tokens, heads, generator=generator).bfloat16().npu()
    indices, _ = torch_npu.npu_lightning_indexer(
        query=q,
        key=decoded,
        weights=weights,
        actual_seq_lengths_query=torch.tensor([query_tokens], dtype=torch.int32).npu(),
        actual_seq_lengths_key=key_lengths,
        block_table=compact,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=sparse_count,
        sparse_mode=3,
    )
    logical = decoded.cpu()[compact.cpu()[0].long()].reshape(-1, 128)[:key_length].float()
    reference = (q.cpu().float() @ logical.T).relu()
    reference = (reference * weights.cpu().float().unsqueeze(-1)).sum(1)
    rows = indices.cpu().reshape(query_tokens, -1)
    for token, row in enumerate(rows):
        visible = key_length - query_tokens + token + 1
        selected = row[row >= 0].long()
        count = min(sparse_count, visible)
        assert selected.numel() == selected.unique().numel() == count
        assert selected.max() < visible
        if visible <= sparse_count:
            assert torch.equal(selected.sort().values, torch.arange(visible))
        else:
            # Compare membership by score to allow legitimate ties and small
            # BF16 kernel/FP32 reference accumulation differences, not order.
            threshold = reference[token, :visible].topk(count).values[-1]
            tolerance = reference[token, :visible].abs().max() * 2e-3 + 1e-3
            assert reference[token, selected].min() >= threshold - tolerance
