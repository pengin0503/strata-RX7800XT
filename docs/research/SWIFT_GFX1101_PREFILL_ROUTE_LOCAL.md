# Swift gfx1101: CTA-local route placement for streamed prefill

**Candidate, default off:** `STRATA_PF_ROUTE_LOCAL=1` changes only the existing
GPU grouping on gfx1101, from 32,768 routed entries (4,096 Swift tokens) and up to 512
experts. It does not turn on fused MoE, replace the host-staged
`group_bounds` path or MMQ's identity fast paths, or change any gate/up,
down or rank-ordered accumulate arithmetic.

A CTA counts its own entries in LDS, then stores one count per expert.
A single scan writes the same expert offsets and 64-row GEMM tiles and
prefixes the CTAs' counts in place. Each CTA now owns disjoint expert row
ranges, so insertion cursors can live in LDS. The expert and source token of
every pair remain the same; the original rank indexes the same expert output
through `slot`. Physical order inside an expert was arbitrary to begin with.

For a complete 8,192-token prefill piece on Swift (8 routes/token, 256
experts), the grouping of each **participating** layer removes 65,536
global placement atomics, up to 16,384 global histogram-merge atomics and
one counter clear. The candidate instead uses 64 KiB of workspace for 64
CTA histograms, two dense writes and additional reads of that workspace,
plus one LDS insertion atomic per route. This changes contention and
traffic, not the number of expert products. A dense scan on one CTA is a
cost to measure, especially for evenly distributed routing.

## Validation and physical A/B

- Host CTest: `ctest --test-dir <host-build> -R '^prefill_route_tiles_test$' --output-on-failure`.
  The test compares exact routed-rank sums and verifies every expert range,
  token and slot against serial grouping with shuffled placements. It includes
  the 8K Swift shape and a capped grid processing more than one tile per CTA.
- HIP CTest: `ctest --test-dir <hip-build> -R '^hip_prefill_route_tiles_[01]$' --output-on-failure`.
  Each arm launches the production kernels. It checks dispatch, expert
  counts/offsets, GEMM tiles and sentinels, slot/source bijection and a scratch
  canary, across 108 cases. Exit 77 is a skip, not GPU evidence.
- Clang 19.1.7 emitted and assembled actual Wave32 gfx1101 code from
  `moe_fused.cu` with q4_lite geometry: zero global atomic instructions in
  the three candidate kernels, compared with one static global atomic in
  each of legacy count and placement. The K=8 placement uses an integer
  shift. Candidate VGPRs 7/14/12 (histogram/scan/K=8 placement), with zero
  spills and zero private scratch. Device execution, throughput and native
  output/logit parity have **not** been measured.
- For a manual inference A/B, use the same gfx1101 binary, native Swift
  assets, prompt IDs, cache and chunk plan. Set `STRATA_PF_FUSED=1` and
  `STRATA_PF_MOE_FUSED_DEQUANT=1` on **both** sides to exercise eligible
  native layers, then vary only `STRATA_PF_ROUTE_LOCAL=0/1`. The streamed
  walk needs an expert source and a ring larger than 8. A model with an
  unsupported layer retains full fallback buffers; supported layers can
  still take the fused kernels. Neither whole-model coverage nor the
  actual chunk length is implied by the flags. The matched candidate
  launch must log `strata prefill: CTA-local fused MoE routing` with the
  expected number of routes for the timed chunk; without it the result is
  not a comparison. Environment-cleaning runners must not strip the flags.
  Time prefill/TTFT separately on full uncached pieces (including at least
  8,193 prompt IDs for an 8,192-token prefill piece), and check matched
  outputs/logits and the short JA/code controls before considering adoption.
