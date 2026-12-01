# HiF4 numerical simulation on Ascend 950

This experimental path evaluates HiF4 rounding using BF16 computation. It
does not execute native HiF4 matrix multiplication and does not provide A6
memory or performance behavior. It is disabled by default.

## Scope

| Component | Implementation |
| --------- | -------------- |
| Routed experts | Decode ModelSlim HiF4 weights at load time; delegate layout preparation and execution to main's unquantized MoE implementation. |
| Shared experts | Decode HiF4 weights at load time; execute BF16 Linear. |
| Indexer | Apply Hadamard once to projected/normalized/rotated Q and K, then simulate last-axis HiF4 rounding in groups of 64. Use the restored BF16 Q and BF16 K cache for ordinary Lightning Indexer. |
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
alone. `indexer_hif4=true` requires `indexer_kv_dtype=auto` and allocates BF16
Indexer storage. Keeping `fp8`, `int8` or `mxfp4` for that argument raises an
error instead of silently replacing a requested native cache format. The main
`--kv-cache-dtype fp8` is unaffected.

## Numerical and execution boundaries

- Weight decoding is copied unchanged from the K3 private loader at
  `41e48796c38d7fbff580d0716a01389e312c29b5`. Two signed S1P2 codes occupy
  each byte, low nibble first. ModelSlim weight scales are FP32 bit containers
  with one scale per 64 reduction elements. Their float views can legitimately
  contain NaNs; casting or sanitizing these packed values corrupts the weights.
- The global MXFP group size of 32 does not control HiF4 allocation. Tensor
  parallel shards must align to complete 64-element HiF4 blocks.
- Activation simulation directly reuses `fake_quant_hif4` from
  [JustQJ/fakequant-intro](https://github.com/JustQJ/fakequant-intro/blob/18f99d7f774fbb4bf5d45cef046ab254badff7cf/fakequant-imp.md#hif4),
  fixed at commit `18f99d7f774fbb4bf5d45cef046ab254badff7cf`
  (document Git blob `a1de6dafc6b88d57457387f0e2ff47377663d9f6`).
  The numerical function is unchanged except formatting. It computes dynamic
  scales and restores the values in one function, using E6M2 base-scale
  rounding, a BF16 reciprocal, thresholds 4/2 and half-away-from-zero element
  rounding. It clamps the base scale to `[2**-48, 1.5 * 2**15]`.
  The local `fake_quant_hif4_activation` wrapper only adds BF16/shape validation
  and an empty-batch return. No native HiF4 operator is required.
- The reused example replaces the first draft's round-to-nearest-even
  activation algorithm and its additional BF16 intermediate boundaries.
  Midpoints can therefore change (for EA=1 and no local scaling,
  `0.125 -> 0.25` and `0.625 -> 0.75`). This implements the chosen example's
  numerical behavior, not a claim of bitwise agreement with a native A6 kernel.
  The private weight decoder remains separate: it reads ModelSlim packed
  metadata, while the example directly returns dequantized floating values.
- Indexer scales are temporary numerical intermediates. There is no stored
  HiF4 scale tensor in the BF16 simulation cache. K is rounded once before
  writing, including layers that reuse top-k; history is not requantized on read.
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
Indexer Q/K processing, BF16 cache persistence and fast-path selection.

These tests do not establish native A6 bitwise agreement, A5 execution,
checkpoint-loading completeness, model accuracy, throughput or ACL Graph
support. Native-kernel comparison and real A5 prefill plus continuous decode
remain required before claiming hardware validation.
