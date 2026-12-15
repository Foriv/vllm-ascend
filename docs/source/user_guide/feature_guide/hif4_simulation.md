# HiF4 numerical simulation on Ascend 950

This experimental path evaluates HiF4 rounding using BF16 computation. It
does not execute native HiF4 matrix multiplication and does not provide A6
memory or performance behavior. It is disabled by default.

## Scope

| Component | Default simulation implementation |
| --------- | -------------- |
| Routed experts | Retain packed ModelSlim weights/scales; decode the executing layer into reusable BF16 ND workspace and delegate execution to main's unquantized MoE implementation. |
| Shared experts | Retain packed weights/scales; decode each executing Linear into reusable BF16 workspace. |
| Indexer | Apply Hadamard once to Q and each new K, then quantize to HiF4 and restore BF16. Write restored K to the ordinary BF16 cache and use BF16 Lightning Indexer. |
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

For weight and Indexer simulation, the experimental decode graph configuration is:

```bash
--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
--attention_config.indexer_kv_dtype auto \
--additional-config '{"quantization_simulation_config":{"hif4_weights":true,"indexer_hif4":true}}'
```

Do not combine this with `--enforce-eager`. Prefill remains eager. Piecewise
graphs and compiler modes other than `NONE` are rejected. Either simulation
option can also be used independently. This configuration is not a claim that every model/backend or
capture size has passed end-to-end validation.

## Optional expert optimizations

With `hif4_weights=true`, the following two options can be enabled
independently. Both default to `false`. The Indexer setting is independent.

```json
{
  "quantization_simulation_config": {
    "hif4_weights": true,
    "hif4_active_experts": true,
    "hif4_resident_shared": true,
    "indexer_hif4": true
  }
}
```

- `hif4_resident_shared` decodes Kimi `block_sparse_moe.shared_experts`
  gate/up and down projections once at load time. Resident BF16 parameters
  replace packed weights and scales for these projections. This trades
  additional resident memory for fewer repeated decodes.
- `hif4_active_experts` keeps routed weights packed and uses the original
  routing and dispatch. In eager mode it decodes only local experts with
  nonzero row counts, in expert order. Dynamic selection may synchronize
  the device. Expert parallelism and layers with bias use the original
  full-stack path.

The active decoder looks up two BF16 values per packed byte. It gathers
at most 16 selected experts at a time and tiles decoding at 25,165,824
output elements (at least one row). Gate/up and down reuse one BF16 buffer
in sequence. Its capacity covers the larger full local projection so a
later batch can use every expert. Decoded routed weights are temporary.

Decode graphs use a fixed number of slots, `min(dispatched rows, local
experts)`. Every replay selects experts from the current counts. Zero-count
slots still decode weights but consume no rows. For example, two tokens with
16 routes each and eight overlapping experts use 24 experts in eager mode
and 32 slots in a graph with 256 local experts. At 256 or more dispatched
rows the graph decodes the full stack.

The optional paths have CPU coverage only. Ascend 950 graph replay, memory
usage and performance with these options remain unverified. The historical
measurements below refer to the default paths.

## Default weight workspace lifetime

With both expert optimizations disabled, `hif4_weights=true` uses layerwise
decoding. Loading validates the packed parameters and registers
maximum local layer sizes without expanding all layers to BF16. The worker's
workspace manager owns one routed-expert workspace (w13/w2) and a separate
Linear workspace, shared across layers and forward calls. The separate Linear
workspace allows a shared expert to run inside a routed-expert call.

Each call fills those buffers using the existing torch decoder and small ops.
Expert matrices are decoded in tiles of at most 16,777,216 output elements
(or one row for a wider matrix). Small experts share a tile; large experts
are split by rows. Linear weights use the same element budget. This bounds
temporary tensor sizes without decoding the entire model at once. The decoder
does not extract a per-tile finite predicate on the host: its masked scale
arithmetic is finite for every bit pattern under the existing format mapping.
Packed FP32 NaN containers are still interpreted as bits, never sanitized.
The routed buffers already have the `[experts, in, out]` ND layout consumed by
the BF16 delegate. A call-scoped layer view supplies them without replacing the
real module's uint8 weights or FP32 scale bit containers. No decoded weights
remain attached to individual layers. Buffers themselves stay allocated for
reuse; they are not cleared with `empty_cache()` after every layer. Warmup must
allocate them before the workspace manager is locked.

Device events order reuse after previously queued compute, including a change
of execution stream. Overlapping host calls to the same workspace fail rather
than overwrite a live buffer. Eager and weight-only full decode graphs require
non-fused ND execution: use `enable_fused_mc2=0` and `weight_nz_mode=0` or `1` (the defaults
already satisfy this). Shared-expert stream overlap, DBO, context parallelism,
EPLB/force-EPLB, mix placement, CPU/expert offload, online RL weight updates,
sleep mode and speculative decoding are rejected. They need separate lifetime
and layout integration before use with this path.

For full decode graphs, the wrapper owns all registered HiF4 workspaces for
the entire capture/replay. Replay does not execute Python layer leases, so it
records a fresh completion event outside the graph. Captured layers reuse the
already-warmed buffers on one stream without per-layer captured events. A
failed capture/replay poisons those workspaces and requires restarting the worker.
The decoder and Indexer use Tensor/Tensor bit shifts with immutable NPU shift
operands. The worker workspace manager owns bounded int32/int64 tables for
amounts 0-24, separately for each device and execution lane. Warmup creates
them before capture or manager lock; initialization waits only for the creation
stream. Keep that manager alive until its graphs and pending replays finish.
Do not modify or replace the operands while those graphs can replay.

On the tested torch-npu stack, the Python-scalar shift overload creates a
temporary pinned-host source for an H2D copy. Captured copies can replay from
recycled host storage. Preinitialized device operands avoid that path; keeping
only a Python integer does not retain the internal host allocation. Cold
creation during capture is rejected. Standalone NPU codec probes initialize
the workspace manager explicitly; CPU callers still use ordinary scalar
shifts. Packed formats, rounding, BF16 computation and activation coverage
are unchanged. This is a local caller fix, not a replacement of torch-npu.

Memory includes all packed weights/scales, other resident weights, the largest
local routed buffers plus the largest Linear buffer, decoder temporaries and
normal inference/KV/communication allocations. This does not make a checkpoint
fit on devices whose total memory cannot hold even the packed resident weights.
Every forward decodes weights again; lower resident memory does not imply
native 4-bit throughput. CPU checks do not establish the real NPU peak or speed.

## Measured shift update (2026-12-11)

An Ascend 950DT single-device comparison used CANN 9.3.0.P257, Torch
2.10.0+cpu and torch-npu 2.10.0.post7. The baseline was the powers-of-two
integer division/multiplication implementation at `361eea4`; the device-shift
implementation is `e3cf46d`. Only the two codec modules differed between the
model runs; both were loaded from fixed, hash-checked snapshots. No installed
framework or checkpoint was replaced.

The model had four text layers and 256 routed experts, with HiF4 weight
simulation and Indexer A4C4 enabled. Both runs used TP1, BF16, compilation
`NONE`, `FULL_DECODE_ONLY`, capture sizes 1/2, prefix caching disabled,
`max_model_len=128`, `max_num_batched_tokens=128`, `max_num_seqs=2`, a 128 MiB
KV budget, seed 0 and greedy sampling. Each request generated eight tokens.
Each batch size was warmed up, then measured three times. Loading, compilation,
capture and warmup were excluded. These are median offline `LLM.generate`
wall times including prefill and result return, not pure decode or HTTP rates.

| Batch | Integer baseline (s) | Device shifts (s) | Baseline output tok/s | Shift output tok/s | Throughput change |
| ----- | -------------------- | ----------------- | --------------------- | ------------------ | ----------------- |
| 1 | 26.50956 | 24.40510 | 0.30178 | 0.32780 | +8.62% |
| 2 | 29.83697 | 27.49268 | 0.53625 | 0.58197 | +8.53% |

Each version produced 72 timed output tokens across nine requests, with
identical token IDs. The baseline ran before the shift version; other devices
on the host were busy. This does not eliminate all shared-host or order effects
or establish model accuracy, long-context or full-model performance.

In paired, alternating microbenchmarks, Graph decoding of a `[2048, 8192]`
weight matrix decreased from 2.11737 to 1.96567 ms per call (7.16% lower latency),
and scale unpacking of `[2048, 128]` decreased from 0.15473 to 0.10654 ms.
Indexer QDQ was approximately unchanged. Small-input eager scale unpacking
was about 6% slower. All compared microbenchmark outputs were bitwise equal;
using shifts is not a claim that every shape or execution mode is faster.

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
  Q and each new K use the same round-trip function. Both use E6M2 base-scale
  rounding, a BF16 reciprocal, thresholds 4/2 and half-away-from-zero element
  rounding. It clamps the base scale to `[2**-48, 1.5 * 2**15]`.
  The round trip returns BF16. No native HiF4 operator is required.
  The E6M2 rounding step is constructed from the clamped FP32 base exponent
  bits instead of `torch.frexp`, which falls back to CPU on the tested A5
  backend.
- The reused example replaces the first draft's round-to-nearest-even
  activation algorithm and its additional BF16 intermediate boundaries.
  Midpoints can therefore change (for EA=1 and no local scaling,
  `0.125 -> 0.25` and `0.625 -> 0.75`). This implements the chosen example's
  numerical behavior, not a claim of bitwise agreement with a native A6 kernel.
  The private weight decoder remains separate: it reads ModelSlim packed
  metadata, while the example directly returns dequantized floating values.
- Each new K is rounded once before writing, including layers that reuse top-k.
  Its restored BF16 values retain the HiF4 quantization error in the ordinary
  paged cache. A 128-dimensional K occupies 256 bytes before allocator padding.
  Dynamic scales are consumed during the round trip.
- Scoring reads historical K directly through the original block table.
  History is not rotated or quantized again on read. This simulates numerical
  error using BF16 storage and compute. Restart with fresh caches when switching
  from the previous packed-cache implementation.
- Native quant-cache fusion, quantized cache store and Q/K stream overlap are
  bypassed in Indexer simulation so every write/scoring call sees the simulated
  values. This intentionally changes performance.
- The initial scope is the base Kimi K3.1 Indexer with 128-dimensional heads,
  Ascend 950, BF16, eager or `NONE` + `FULL_DECODE_ONLY`, no context parallelism and no LoRA. Online weight
  reload/switching, expert offload and dynamic EPLB are outside the weight
  simulation scope.

## Validation status

CPU tests cover known rounding examples, independent scalar-reference
comparisons, empty/noncontiguous inputs, packed-weight sign/nibble layout and
valid NaN scale bit patterns. Mocked integration tests check weight delegation,
Indexer Q/K processing, BF16 cache persistence, original page-table reuse and fast-path selection.

Layerwise weight tests compare outputs with a fully decoded CPU reference,
verify unchanged packed parameters/NaN scale bits, reuse across different
layers and forward calls, nested shared experts, the production BF16 delegate's
GMM hooks with CPU device mocks, workspace-manager ownership/locking, exception
recovery and stream-event ordering. Tiled decoding tests cover bounded tiles,
noncontiguous inputs, all L1 codes and signed nibbles, bitwise equality against
an independent CPU reference, and the absence of host scalar extraction.

A targeted four-layer, 256-expert Kimi K3.1 run on four Ascend 950DT devices
(TP4, eager, text only, maximum length 256, KV budget 128 MiB) completed four
requests with 16 tokens each. Token IDs matched the prior layerwise decoder
for these requests. Real-weight NPU samples also matched the CPU decoder
bitwise. The second single request took 12.70 seconds versus 27.16 seconds
before tiling/sync removal; the two-request batch took 14.28 versus 28.81
seconds. Per-worker peak torch allocation increased from 10.24 to 10.52 GiB;
the 3.98 GiB BF16 workspace was unchanged and reused. These are targeted
observations, not a throughput benchmark or model accuracy assessment.
Long-running service behavior, larger models, multimodal inputs, other
parallel layouts and cross-stream stress remain unverified. Shutdown used
the framework's forced child-process cleanup after its grace period and
reported a shared-memory cleanup warning, despite the driver exiting zero.

A standalone single-950DT graph probe validates 4,096 scale bit patterns
against an independent CPU bit-shift reference, including all 256 E6M2 codes
and signed/NaN containers. Two-layer synthetic routed/shared computations
capture two input shapes and match eager bitwise through eight changed-input
replays, including tiled decoding and cross-stream replay followed by eager.
Scratch addresses remain stable. This probe has no model attention or HCCL;
it does not establish full-model graph correctness, accuracy or throughput.

A subsequent single-950DT, TP1 check loaded the four-layer, 256-expert HiF4
checkpoint with Indexer simulation disabled and both cache dtypes set to
`auto`. `FULL_DECODE_ONLY`, compilation mode `NONE`, capture size 1, maximum
length 128 and a 128 MiB KV budget completed capture and actual V2 replay.
Two sequential requests generated eight tokens each; all token IDs matched
an eager run of the same patched code and configuration. Both processes
exited zero, with the framework's forced own-worker cleanup and semaphore
warning at shutdown. This checks short text generation only: no speedup,
full-logit equivalence, TP8, 93-layer or long-context acceptance is claimed.

A joint weight + Indexer HiF4 check on the same four-layer checkpoint used
TP1, `NONE` + `FULL_DECODE_ONLY`, capture sizes 1 and 2, maximum length 128,
and a 128 MiB KV budget. Both simulation flags were confirmed in the worker;
the Indexer used BF16 cache storage with native C8/C4 disabled. Five requests
(40 generated tokens per mode, including batch 2 and a repeated request)
completed real graph replay and matched eager token IDs. Torch peak allocated
memory was 38.36 GiB. This is not a throughput or full-model accuracy result.

`tests/e2e/quantization/indexer_hif4_graph_replay_probe.py` separately checks
8,129 scale values against a CPU frexp oracle, changed Q/K inputs, padded and
empty writes, slot reuse, and contiguous/page-strided cache storage. Twelve
replays preserve exact Q/K values and cache history. Native Lightning Indexer
also matches eager TopK=2,048 over histories of 4,096–4,098 tokens, including
new high-scoring K entries that must appear in the selected set. These checks
do not establish 93-layer TP8, long-context capacity, multimodal behavior or
native A6 kernel equivalence.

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
