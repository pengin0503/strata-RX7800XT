# Swift GGUF R41: repeated work on hot and validation paths

Base `77089643ab4c0b98c4c9b23164dd1afa8b0a83e4`. The earlier 40 reductions
are accounted for in [R40](SWIFT_R40_WASTE_REDUCTIONS_2026_12_17.md), not
counted again. New GPU routes require matched physical RX 7800 XT runs;
array byte counts and instruction deltas below are not speed measurements.

## Prompt and tokenizer

- Query the empty-turn environment switch once, allocate a filtered history
  only if an entry is actually omitted, and avoid allocating stripped
  versions of assistant text solely to test whether it is blank. The final
  message, tool calls, images and Unicode whitespace behavior are preserved.
- Avoid the third full Jinja render for effort-at-end when the parsed
  template proves its only generation-switch reference is a final literal
  suffix with the known boolean thinking predicate. Both the reference
  history and the requested render still run (including template validation).
  Other templates and absent suffixes retain the three-render check.
- Byte-level tokenizer: bypass remapping for a single ASCII byte or
  identity-mapped visible ASCII; avoid special-token regex work when a
  proven shared initial character is absent and no plain spans were passed;
  perform the inverse byte map in one native codec operation with the same
  invalid-token exception and literal handling. This does not change BPE
  merges, token IDs, or UTF-8 boundaries.

## Streamed KV and snapshot verification

- `STRATA_SWIFT_KV_CLOCK=1` opts in to the strict Swift gfx1101/Wave32
  streamed-KV kernel for both single and grouped cases. Replace the two
  dynamic CLOCK wrap operations with bounded add/compare/subtract; specialize
  the four-cell hot-window quotient; skip writing a victim's stamp for the
  second time. Do not alter hit/miss ordering, evictions or counters. Grouped
  requests retain the reference if any member is ineligible.
- Resident MTP snapshot validation visits at most two physical spans per
  plane instead of one span per page, retaining the host-side comparison and
  fingerprint. On a mocked 4,096-cell INT8 ring the D2H submission count was
  4,096 → 66–70 (four unsegmented planes; actual segmented counts vary).
- ASan/UBSan: 180,000 wrap draws and 8,000 ring schedules compared. Six
  gfx1101 opt-in kernel variants remove their 4–7 static reciprocal
  instructions used in division lowering and one stamp store each; 19–27
  VGPR, 140 B LDS and no private spill/scratch. Run
  `STRATA_SWIFT_KV_CLOCK_PARITY=1 ctest -R '^kv_stream_parity$'` with a
  physical board; the fixture verifies the actual path rather than accepting
  a fallback. The probe `STRATA_SWIFT_KV_CLOCK_PROBE=1` is enqueue evidence
  only, and the candidate stays off by default.

## Measurement loop

- Prepare an immutable baseline's normalizer and top-five token IDs just
  once across KLD arms; every candidate, row grade, nonfinite check, shape
  match and threshold still applies.
- Calculate ROCm category union and solo durations on occupancy transitions
  rather than adding each interval to every active category. Exact integer
  times and event counts unchanged; paired synthetic 320,000 intervals
  1,341.663 → 674.251 ms.
- Aggregate long per-window trace bins with less Python work; the full
  evidence remains subject to width, context, per-round timing/probability
  and total-duration checks. Paired synthetic 216,000 rounds with 552,001
  output evidence entries: 990.911 → 925.319 ms. These are CPU analysis
  times, not model runtime.

## Speculative generation

- `STRATA_DF2_FINAL_WRITES=1`, default OFF: on the eligible native Swift
  DFlash2 block, the final norm still produces its final state, but no longer
  writes the unused residual. When the selector already uses independent
  compact input, also omit the unused final planar Q8 conversion/store.
  At eight rows: 64 KiB of logical residual stores, plus 18 KiB of planar
  stores and 512 Wave quantizing reductions on the independent-selector arm.
  The selector-reuse arm retains the planar output it reads. The previous 94
  compiled gfx1101 kernel bodies were instruction-identical; the four new
  bodies have zero spills. No physical output comparison has been run.

## Verification detail

- Prompt comparison against the exact base: 12,800 tokenizer cases, 700
  rendered histories and 900 effort-at-end prompts matched. Synthetic CPU
  long-history effort-at-end render 554.3 → 391.2 ms (4,000 messages); cold
  token byte decoding 11.05 → 6.03 ms (4,096 tokens). The ordinary one-render
  route had noisy timings; no speed claim for that route. Repeated env
  lookups, allocations and copies there are counted from the code.
- Five KLD arms × three 248,320-vocabulary rows: paired CPU median
  3.407 → 2.524 s, each baseline projection 15 → 3 executions; all candidate
  rows still evaluated, full reports identical. Related checks 266/266,
  KLD self-test 13/13.
- Separately, legacy prefill query/gate fallback now uses the build's actual
  attention geometry. The host tests include Swift's 16-head and
  Flash-Next's 24-head builds. This is a correctness fix, not one of the
  optimizations.

## Verification / I/O

- [Resident router plans](SWIFT_RESIDENT_ROUTER_R41_2026_12_17.md):
  `STRATA_SWIFT_T1_ROUTER_PLAN=1` merges the existing Wave32 router and plan
  for eligible fully resident T1 graphs, one fewer launch per MoE layer
  (40 per eligible token). `STRATA_SWIFT_RESIDENT_PLAN_MASK=1` replaces
  repeated expert scans with ordered membership masks on eligible 4–8-row
  groups and device-hits subsets. Both are OFF by default. 49,152 simulated
  plans across residency modes preserved the exact group and row order.
- `STRATA_SWIFT_VERIFY_PLE_Q8=1`, default OFF: a native single-GPU Swift
  Direct-Q8 T1–8 verifier passes original packed rows rather than host
  FP32 images (8,192 → 2,176 B of logical mapped input per verification row).
  Existing device Q8 expansion replaces the copy. No extra mapped allocation,
  no change to dtype or storage, no use on split, batch, CP2 or diagnostic
  paths. Host linked Direct-AIO fixtures covered complete, partial and no
  prefetch; GPU parity is required before promotion.
- Two-shard native loader validates duplicate tensor names against existing
  shard indexes instead of allocating a second union index, and resolves the
  one-tensor lookup directly. Preserve index lookup results and duplicate
  errors. This is a loader/startup change, not decode acceleration.
- Adaptive-width guesses reuse a single cost-bucket aggregate without
  changing floating-point evaluation order. Skip trailing forbidden widths
  while retaining the original hybrid admission based on requested width;
  the sparse two-row case is explicitly tested. The final patch matched
  324,000 old/new decision sequences. Empty-pending suffix lookup uses the
  existing fast path directly.

## Accounting and hardware gate

28 independent work removals in R41: prompt/tokenizer 7, streamed
KV/snapshot 5, measurement 3, speculation 5, resident router 2, PLE/load 2,
and [long prefill 4](SWIFT_LM_QSA_PREFILL_R41_2026_12_17.md). Across the last
two passes this is 68. Do not count branch guards, new regression fixtures,
only-relocated code, logging, or the legacy QSA correctness repair.

First run each physical fixture on gfx1101 with the matching pinned model,
draft, prompt and kernel controls; skip is not a pass. For PLE isolate the
packed-input switch with `STRATA_PLE_FUSED_WAIT_COPY=0` on both arms.
For resident routing use the registered `hip_swift_resident_plans` captured
graph fixture. Confirm each experimental path actually ran, then run
separate warm short/8K/32K+continuation A/B with identical IDs, exact
or predefined quality checks, and zero unintended swap/spill. No new
route is promoted here.

Integrated check: HOST CTest 129/129; targeted Python 352 passed, 13
skipped, including 5,311 subtests. The integrated q4_lite gfx1101 compiler
accepted the changed host/device translation units and discovered the
on-board fixtures. The physical fixtures that were invoked in the Dot
environment returned skip 77. No board throughput, end-to-end GPU token
parity or changed default is claimed.
