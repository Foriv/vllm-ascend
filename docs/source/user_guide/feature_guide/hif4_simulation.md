# HiF4 numerical simulation on Ascend 950

This experimental path evaluates HiF4 rounding using BF16 computation. It
does not execute native HiF4 matrix multiplication and does not provide A6
memory or performance behavior. It is disabled by default.

## Scope

| Component | Implementation |
| --------- | -------------- |
| Routed experts | Decode ModelSlim HiF4 weights at load time; delegate layout preparation and execution to main's unquantized MoE implementation. |
| Shared experts | Decode HiF4 weights at load time; execute BF16 Linear. |
| Indexer | Apply Hadamard once to Q and K. Round Q to HiF4 and restore BF16 immediately. Store packed HiF4 K with its scales and decode the requested pages to BF16 before ordinary Lightning Indexer. |
| Main DSA | Existing main implementation; main KV cache dtype is independently configured. |

The checkpoint labels `W4A4_HIFP4` and `W4A8_HIFP4_MXFP8` identify the weight
formats accepted by the loader. **MoE simulation covers W4 weight error only**;
it does not simulate the A4/A8 activation error in those labels. Other schemes,
including existing W8A8 MXFP8 projections, retain their original behavior.

## Enable

Add these options to an otherwise compatible Kimi K3.1 launch command:

```bash
--dtype bfloat16 \
--enforce-eager \
--kv-cache-dtype fp8 \
--attention_config.indexer_kv_dtype auto \
--additional-config '{"quantization_simulation_config":{"hif4_weights":true,"indexer_hif4":true}}'
```

This is a configuration example, not an end-to-end validated launch command.
The two switches can be enabled independently. A HiF4 checkpoint requires
`hif4_weights=true`; an ordinary MXFP checkpoint can exercise Indexer simulation
alone. `indexer_hif4=true` requires `indexer_kv_dtype=auto` and allocates packed
HiF4 Indexer storage. Keeping `fp8`, `int8` or `mxfp4` for that argument raises an
error instead of silently replacing a requested native cache format. The main
`--kv-cache-dtype fp8` is unaffected.

## Numerical and execution boundaries

- Weight decoding reuses the K3 private loader at
  `41e48796c38d7fbff580d0716a01389e312c29b5`, with scale byte/bit ordering
  adapted to ModelSlim `br_hif_support_271120` at
  `e8e24e72e885a1799cb95418133cda87dcfb9df4`. This layout stores E6M2 in
  bits 0–7, eight L2 bits in bits 8–15, and sixteen L3 bits in bits 16–31;
  local subblock bits run from low to high. Legacy private checkpoints use
  a different layout and must not be mixed with this loader.
  Two signed S1P2 codes occupy
  each byte, low nibble first. ModelSlim weight scales are FP32 bit containers
  with one scale per 64 reduction elements. Their float views can legitimately
  contain NaNs; casting or sanitizing these packed values corrupts the weights.
- The global MXFP group size of 32 does not control HiF4 allocation. Tensor
  parallel shards must align to complete 64-element HiF4 blocks.
- Activation rounding follows `fake_quant_hif4` from
  [JustQJ/fakequant-intro](https://github.com/JustQJ/fakequant-intro/blob/18f99d7f774fbb4bf5d45cef046ab254badff7cf/fakequant-imp.md#hif4),
  fixed at commit `18f99d7f774fbb4bf5d45cef046ab254badff7cf`
  (document Git blob `a1de6dafc6b88d57457387f0e2ff47377663d9f6`).
  Q preserves the reference's numerical rules. K exposes the same rounding intermediates
  for packing and is tested against the original Q round trip. Both use E6M2 base-scale
  rounding, a BF16 reciprocal, thresholds 4/2 and half-away-from-zero element
  rounding. It clamps the base scale to `[2**-48, 1.5 * 2**15]`.
  Q restoration and page decoding return BF16. No native HiF4 operator is required.
  The E6M2 rounding step is constructed from the clamped FP32 base exponent
  bits instead of `torch.frexp`, which falls back to CPU on the tested A5
  backend. The packed EA NaN marker is filled in int32 before converting to
  uint8, because that backend does not support uint8 `masked_fill`.
- The reused example replaces the first draft's round-to-nearest-even
  activation algorithm and its additional BF16 intermediate boundaries.
  Midpoints can therefore change (for EA=1 and no local scaling,
  `0.125 -> 0.25` and `0.625 -> 0.75`). This implements the chosen example's
  numerical behavior, not a claim of bitwise agreement with a native A6 kernel.
  The private weight decoder remains separate: it reads ModelSlim packed
  metadata, while the example directly returns dequantized floating values.
- Every 64 K components occupy 32 code bytes (even element in the low nibble)
  and four scale bytes: E6M2 base, eight group-of-eight flags, and sixteen
  group-of-four flags in two bytes. Earlier groups use the low bits. For a
  128-dimensional K this is 64 + 8 bytes per token before allocator padding.
  These buffers use the simulation's layout, independent of the native C4 ABI.
- On each LI call, valid sequence lengths select pages from the request block
  table. Shared pages decode once for that call into temporary BF16 storage,
  and a compact page table preserves logical positions. No K is rotated or
  quantized again on read. Account for this BF16 workspace separately from
  the persistent cache. Restart with fresh pages when switching formats.
- Native quant-cache fusion, quantized cache store and Q/K stream overlap are
  bypassed in Indexer simulation so every write/scoring call sees the simulated
  values. This intentionally changes performance.
- The initial scope is the base Kimi K3.1 Indexer with 128-dimensional heads,
  Ascend 950, BF16, eager mode, no context parallelism and no LoRA. Online weight
  reload/switching, expert offload and dynamic EPLB are outside the weight
  simulation scope. Do not reuse the decoded parameters as a packed checkpoint.

## Validation status

CPU tests cover known rounding examples, independent scalar-reference
comparisons, empty/noncontiguous inputs, packed-weight sign/nibble layout and
valid NaN scale bit patterns. Mocked integration tests check weight delegation,
Indexer Q/K processing, packed cache persistence, page remapping and fast-path selection.

Targeted Ascend 950PR checks with torch-npu 2.10.0.post7 also exercise actual
NPU Q rounding, K packing/unpacking, and referenced-page decoding. They compare
against the pre-change CPU reference, including all 65,280 finite BF16 bit
patterns used as block peaks, 8,129 distinct clamped scale values, rounding
boundaries, NaN markers, empty inputs, and noncontiguous inputs. The profiled
Q/pack/unpack region no longer contains frexp or reports CPU fallback; ordinary
host-side dispatch and scalar argument handling still occur.

These targeted checks do not establish native A6 bitwise agreement,
checkpoint-loading completeness, full backend/model execution, model accuracy,
throughput or ACL Graph support. Native-kernel comparison and real A5 prefill
plus continuous decode remain required for model-level validation.
