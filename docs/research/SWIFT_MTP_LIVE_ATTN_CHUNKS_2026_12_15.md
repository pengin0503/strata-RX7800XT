# Reuse the query tile in the native MTP rollout

Target: native Swift MTP on gfx1101, Linux; baseline `fc902d6b50ee1da7f896dda8b787819f1fbd66c3`.
The earlier measurements isolate 0.664 ms/round in the draft head and
0.914 ms/round in the target head, not the cost of draft attention alone.
This addresses repeated work in draft **attention**, not those head
projections. It does not depend on a suffix hit or a wider verifier.

## Work eliminated

The single-query MTP layer currently runs attention's first pass over its
whole reservation: `ceil(cap/64)` workgroups per KV head. Workgroups
outside the active window write empty max/sum values that gfx1101's stock
bounded merge never reads. At full context each active group, by design,
reloads and restages the same query tile for its KV head. The query is
read-only throughout the entire pass.

The candidate launches at most 240 workgroups (with at least one per KV
head), and gives each a strided set of **live** logical chunks. It fills
its workgroup's query tile on the first chunk and reuses it thereafter.
All chunks keep the same K/V cells, page lookup, per-chunk arithmetic and
scratch slots as stock. A barrier protects mutable LDS before reuse.
Stock aliases its per-chunk probability and V-scale arrays onto Q
after scoring. That is invalid once Q has a second reader at width 7,681
with the Swift grid; the candidate specifically gives those arrays
separate LDS slices, tested through the same array accessors as the
kernel. The bounded merge is the same kernel in the same chunk order;
it does
not read dead or stale partials. Inputs are still captured by reference:
a change in active context, including a smaller width after a reset,
needs no recapture. Weights, draft chain, probabilities, accepted
positions, and commit/rollback are not changed by this scheduling code.

For the Swift 16-query-head / 2-KV-head geometry with a 32,768-cell draft
reservation:

| Live cells | Stock vs candidate workgroups | Useful logical chunks (both) | Stock vs candidate Q-tile stages |
|---:|---:|---:|---:|
| 1,024 | 1,024 vs 240 | 32 | 32 vs 32 |
| 8,192 | 1,024 vs 240 | 256 | 256 vs 240 |
| 32,768 | 1,024 vs 240 | 1,024 | 1,024 vs 240 |

At 32K this omits 784 × 8 KiB = 6.125 MiB of **logical** Q loads and
the same LDS stores per draft step, not 6.125 MiB of physical VRAM
traffic. K/V traffic, the partials of useful chunks, and allocated
scratch are unchanged. Serially processing successive chunks adds a
barrier and makes CTA ordering different, so especially a saturated
long run needs a real A/B, not a throughput extrapolation.

LLVM 19 gfx1101 codegen (q4_lite) for the INT8 chunk: 63 → 68 VGPR,
34 → 51 SGPR and 10,784 → 13,856 B LDS, with zero scratch in both.
Compiler-reported register occupancy remains 16 waves/EU; this is
not realized occupancy. On a 64 KiB LDS budget, LDS alone reduces
the theoretical bound from six to four workgroups per CU. All five
KV modes with and without NT hints enabled have 60–69 VGPR, 47–51
SGPR, 13,088–14,880 B LDS, zero scratch and the same 16-wave estimate. The first loop draft emitted 123
VGPR for INT8 because LDS addresses were carried across iterations;
that version was not retained. The candidate is compiled in a separate
HIP translation unit, using the same chunk arithmetic source as the
stock pass. All 116 existing gfx1101 executable sections are byte-for-byte
identical to the pinned baseline (SHA-256 over the concatenated section
bodies in sorted name order: `563d4be05b22394f486db2f84cb3f4f51743c46d98c9e94897b5fc0ca093d1a9`).

## Reproduce

- The opt-in is `STRATA_MTP_ATTN_LIVE_CHUNKS=1`. Unset is stock.
  gfx1101 Wave32, padded capacity, ordinary single-query MTP chunks
  and the existing bounded merge are required. Explicit PRE75/DPP,
  lane-cell, legacy merge, small reservations, CUDA and slot batches
  continue along their existing paths.
- In a separate reachability run, set
  `STRATA_MTP_ATTN_LIVE_CHUNKS_TRACE=1` and require
  `strata mtp: live attention chunks active grid=120 heads=2 cap=32768`
  with stock geometry/capacity, followed by successful MTP round and
  output-ID evidence. The marker itself identifies dispatch/graph
  capture; it is not proof of completed GPU work or speed.
- Host CTest `mtp_attn_live_chunks_test`: 720 capacity/geometry/width
  cases over steps up to 1,048,576 cells; checks exactly one writer of
  each live partial, no writes to dead tails, shrinking/regrowing
  replays, ragged tails, and Q reuse counts. Twelve lifetime cases cover
  7,680/7,681/8,192/32,768 cells and FP16/INT8/Q4 scale layouts; a mutation
  restoring the old Q alias fails the lifetime check.
- gfx1101 HIP full build with tests: run
  `ctest -R '^qsa_mtp_live_chunks_parity_' --output-on-failure`.
  Both the stock production function and candidate receive the same Q,
  K/V, and ordered IDs. These tests replay one captured graph at
  changing widths over poisoned/stale partials, check bitwise output
  and fallback with the unbounded merge, including the 7,680/7,681
  boundary, 8K and 32K, for FP16, INT8,
  Q4_0, K8V4 and TQ4 V. They require reaching the candidate or skip if
  there is no gfx1101; they do not compare baseline to itself.
- Run native Swift short Japanese/code and long non-copy thinking with
  matched artifact, sampler, seed and workload. For this comparison
  pin `STRATA_ATTN_MERGE_V2=1` and
  `STRATA_ATTN_PRE75=0 STRATA_ATTN_RDNA3_DPP=0 STRATA_ATTN_LANECELL=0`
  in both arms; measure those independent attention variants separately.
  Verify generated IDs
  and accepted lengths, measure draft/verify time, report total and
  1K-bin committed tok/s, and keep the existing quality/stability/zero
  spill gates. This is not a measurement of the 1,000 committed tok/s
  target. No RX 7800 XT was attached for this change.
