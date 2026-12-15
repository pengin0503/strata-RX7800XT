# Swift Q4-Lite: INT8 hot-page placement and fixed Q4_64 cold prompt (T2-5)

Stage 1 is an **opt-in eviction policy** for the main QSA stream in `strata`. It does not
preload pages, reserve new memory, change attention, or compress the host copy. It is
not the mixed INT8/Q4_0 store proposed in
[the Swift design](STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md), § T2-5.

## Stage 1: placement only

Keep the Swift model, PLE placement, MTP, vocabulary, prompt, seed, and memory
budgets identical across runs. Use a context larger than the existing streaming
pool (for example `--max-context 262144 --kv int8 --kv-resident 32768` if memory
permits). Run each variant in a new process:

| Environment | Policy |
| --- | --- |
| Both variables unset | Existing CLOCK (control) |
| `STRATA_KV_HOT_RECENT=8192` | Prefer first 16 and latest 8,192 cells |
| `STRATA_KV_HOT_RECENT=16384 STRATA_KV_HOT_SINK=0` | Prefer latest 16,384 cells only |

Values are decimal cell counts (0 through 2147483647). Invalid input or a missing
or zero recent count disables the policy. The config is read at state creation.
Fully resident KV, the MTP ring, and FP16, Q4_0 and K8V4 streams are unchanged.
A short fully resident run is **not** a test of this feature.

## Placement invariants

- The QSA-selected IDs always have priority. No extra pages are read to warm a window.
  Unselected sink and recent pages already in VRAM get two CLOCK passes of protection.
  The first clears references; the second can reclaim every unselected cold page.
  A third can take every unselected hot page. The threshold uses the **lane offset**
  in the scan, so the last pass is complete even for 1,025 slots and 1,024 lanes.
  The existing requirement that the selected page union fit in the slots still applies.
- The live end is the maximum device `kStepNKv` in this sequence's current verify
  rows, not the largest selected ID, another sequence's length, or a persistent high
  water mark. A shorter replay after a rejected draft therefore stops protecting
  future pages. Boundary pages are kept whole. Host writes, resident mirroring,
  page-table reset on snapshot restore and prefix handling retain the existing contracts.
- With only stage 1, the pinned host pool still stores **all** INT8 pages, 1,056 bytes/cell/layer for
  two 256-wide heads, and a miss still reads 4,224 bytes. This can reduce traffic
  only through fewer misses, not by shrinking pages. An oversized window may add
  scan time or displace useful older pages. No new file, spill path or allocation
  of KV data is involved.

## Verification and adoption

Run `kv_hot_window_test` with the HOST checks. On gfx1101, build and run
`kv_stream_parity` and `kv_window_parity`. The former compares streamed attention
bitwise against resident KV and probes single and grouped eviction, rollback, and
a fully hot cache with a disjoint replacement set. Also test actual prefix reuse,
save/restore, speculative rejection and multiple simultaneous sequences. Reject
any mismatch or overflow. Compare the serve log's cumulative KV hit rate and RAM
reads, tail latency and throughput at equal loads. Require repeatable hardware gains,
KLD ≤ 0.006, Needle 3/3, budget compliance and zero unintended spill; keep
`STRATA_DRIVE_TEMP` unset. Deliberate PLE SSD placement is tracked separately.

## Stage 2: opt-in compressed cold prompt

For single-device, one-shot native Swift generate, add
`STRATA_KV_COLD_Q4=1 STRATA_KV_HOT_RECENT=8192 STRATA_KV_HOT_SINK=16`
to the streamed INT8 setup. Keep the launch flags, including `--kv int8`,
`--kv-resident`, model, PLE and MTP, identical to the stage 1 control.
Look for `KV cold Q4_64` with exact bytes saved per layer. Requests without an
eligible cold page or an active main stream fail rather than silently benchmarking
dense KV. No saved state, server mode, peer device, or split stages are supported.

The table is frozen **before** allocating the mapped host pool. For a prompt of
P tokens the cacheable history is [0, P−1), excluding the final decode seed.
Whole four-cell pages completely inside [sink, P−1−recent) use Q4_64. The rest
of the prompt, every generated token and the MTP ring retain INT8. No attempted
or rejected speculation can move the cutoff or make a stale page hot. The
eviction preference itself still tracks the live window. This is not a rolling
demotion policy for long generation or an implementation of GGML Q4_0.

Q4_64 uses 15 symmetric code levels including zero and both extrema. Each pair
of adjacent codes shares a byte. The existing FP16 scale per 64 elements is
unchanged. Thus a cold layer-cell takes 544 rather than 1,056 bytes (2,176
instead of 4,224 bytes per page). For 262,144 cacheable prompt cells and the
above defaults, 253,936 cold cells save 130,015,232 bytes per layer before
alignment. VRAM slots, prefill staging and indexer memory are **not** reduced.

Prefill and single- and multi-token append round a cold code exactly once,
writing its canonical expansion to any live slot or staging entry. Refill on
a miss and staging the next chunk both unpack directly from the same host
bytes. In particular, dense D2H DMA is disabled for packed appends, including
a partially filled page. The ordinary INT8 snapshot layout rejects this store.

Run `kv_cold_q4_test` for host format/offset checks and `kv_stream_parity`
for the GPU code/scale round trip, single-token overwrite, restaging and
grouped miss check. On hardware compare against stage 1 on long prompts at
different chunk boundaries and with repeated history retrieval. The 9-code-step
bound is a **local quantizer error**, not a quality guarantee. This is a lossy
experiment: apply all the above adoption gates before considering it for use.
Unsetting `STRATA_KV_COLD_Q4` restores dense host storage on the next run.

**Remaining design work:** adaptive demotion as generation advances, compatible
state and prefix restore, and evaluation against rotated GGML Q4_0 (576 bytes
per layer-cell). K8V4, which mixes keys and values rather than ages, is separate.

## Selected-page prompt attention on gfx1101

Implementation at the 2026-12-15 architecture revision (control `ab3bbb6`).
`STRATA_PF_KV_PAGED=1` is an **opt-in** alternative for Linux gfx1101,
single-device, streamed dense INT8 QSA KV. It retains the same logical
context, selected IDs, KV codes/scales, attention arithmetic choice and PLE.
It does not require cold Q4, change KV precision, or turn on swap. Packed
cold Q4_64, FP16, hybrid and non-streamed paths keep their original staging
policy. Explicit `STRATA_KV_STAGE_OWN` retains the original path.

The old route DMA-stages the entire historical prefix for each QSA layer and
each prefill chunk. The replacement appends to authoritative pinned RAM and
to any already-resident slot, resolves only the selected pages, consumes
them, then allows the next group to evict them. Dense early rows resolve
only their last row's containing prefix. Sparse groups are bounded by
resident slots divided by the conservative per-row page bound; a valid
worst-case selection across all rows fits even without overlap. Both
chunk-major and layer-major prompt walks use the same helper. The
original logical chunk size still determines the WMMA arithmetic variant.
A request with a residency overflow or unreadable counter is rejected.

With `STRATA_KV_HOST_DMA=1` on **both** arms, the new route keeps at most
one chunk of staging for **new** complete KV pages. Partial edge pages are
updated cell-by-cell so neighbouring old cells are never overwritten.
Without host DMA the experimental route needs no separate staging image.

| Context capacity | Old full-layer stage | New append-only stage (8K chunk) |
|---:|---:|---:|
| 32,768 | 33 MiB | 8.25 MiB |
| 131,072 | 132 MiB | 8.25 MiB |
| 1,048,576 | 1,056 MiB | 8.25 MiB |

These are arena payloads derived from 4,224 B per four-cell INT8 page,
not peak measured VRAM. At 1M in 8K chunks and ten QSA layers the old
historical-prefix copies total **654.84 GiB logical input** (324.84 GiB
with 16K chunks), not including new writes or other traffic. The candidate
removes those prefix DMA copies, but replacements on cache misses still
cross PCIe. If every 513-page query were cold, it could cost *more*
traffic than the old path; locality and/or enough residency are required.
For comparison, the 8K-chunk baseline at 1M transfers an average 15.875
historical pages per query and layer; with a 513-page sparse selection,
fewer transferred pages would mean about **96.9% hits** at that density.
At the first 1M prefill objective (6,000 tok/s), even dedicating all 31.51 GB/s
PCIe to K/V permits about **124 pages per query/layer** (about 75.8% hits);
other traffic tightens that necessary bound. These are conditional byte
budgets, not cache-hit measurements. More dispatches are expected at
small slot counts.
This does not solve the remaining indexer, host backing, VRAM placement,
attention or full-model speed constraints of 1M.

Verification:

- Hardware-free `prefill_paged_kv_test` checks residency bounds and page
  coverage across 11,388 scheduled spans, up to position 1,048,576, and
  exhaustive alignment for append lengths 1–257 at short and long offsets.
  The default gfx1101 append instruction stream (582 normalized instructions)
  matches the control; only chunk-local writes use the added offset arithmetic.
- Target fixture (on physical gfx1101, no model needed):
  `STRATA_PF_KV_PARITY=1 STRATA_HIP_WMMA=1 STRATA_PA_FAST=1 STRATA_PF_SWITCH_MIN_T=16 build-swift-gfx1101/kv_stream_parity`.
  It compares mapped KV DMA/partial boundaries and FP32, WMMA, and the
  padded fused gate with a fully resident reference. Compiling the fixture
  is not executing it.
- Use `--arm kv-paged-prefill --kv-resident 8192 --expert-cache-slots N` in the
  [Swift A/B runner](../SWIFT_Q4LITE_AB.md); provide input longer than the
  resident window. Test 32K first for bring-up, then 128K–1M at the same
  frozen capacity/placement, leave output room, separate 8K nonpaged
  short-input control, and compare three or more interleaved pairs.
  Choose N divisible by 40 and low enough to fit both arms. Both disable expert
  slot borrowing during the prompt. The arm rejects a silent no-op, unequal
  actual expert placement or different prompt chunks. If the control doesn't
  fit at a given context, report feasibility separately, not a speedup there.
  The marker's miss/lookup values are
  cumulative for this session; a fresh one-shot process isolates prefill.
  Collect physical PCIe/VRAM/RAM and separate prefill/TTFT/decode; compare
  exact IDs, logits/KLD and independent needles. No RX 7800 XT runtime
  result is claimed by this change.

### Exact page-candidate resolve on the paged path

`STRATA_PF_KV_PAGE_CANDIDATES=1` is a separate, default-off experiment
inside the existing Linux/gfx1101 INT8 paged prompt route. Unstreamed,
hybrid/cold KV, layer-split, and decode callers still use their existing
paths. No new VRAM/RAM allocation, host-device copy, approximation or
shortened context. Indexer scores, the emitted chronological cell IDs,
and the cell order used by attention do not change.

The chronological block top-k emits aligned groups of four cells, except
for at most one truncated complete block at the weighted tie boundary
and an optional truncation/short page at the end. Starting at output
rank a multiple of four, a four-ID segment can therefore meet at most
two pages. Before the truncation, boundaries are aligned; afterwards,
successive complete block starts remain four ranks apart. The segment
endpoints name both pages. Emit the first only if its cell is at offset
zero, and emit the last's page if it differs from the first. Dense
identity selection resolves the exact page range from the live step
without reading any IDs. The regular CLOCK/copy implementations still
resolve and copy only pages requested by the selector. Physical slot
assignment and cache replacement order are not part of the parity
promise.

The planner also permits up to 32 adjacent sparse rows in one resolve
when even their entire causal page domain fits. It otherwise retains the
original disjoint-union bound, including in the deep-context tail; it
does not prefetch unselected pages just because they fit. WMMA's
precision/eligibility policy still sees the original logical chunk size,
not the shorter group size; fallback FP32/PAttn and gating process the
same per-row reductions. The dynamic `STRATA_UNIVERSAL_KV_MALL_HINT`
selects cached vs non-temporal attention code from batch size, so that
combination keeps the original group boundaries and only changes the
resolver's ID probes.

| Work count at Swift width 2051 | Original paged | Exact page candidates |
|---|---:|---:|
| Sparse logical ID/predecessor probes per full selection | 4,101 | 1,026 |
| Dense resolve's logical probes at the same width | 4,101 | 0 |
| Resolver rounds/layer, first 8K prompt chunk and 8K resident cells | 2,048 | 193 |
| Resolver rounds/layer, second 8K chunk with the same 8K resident cells | 2,731 | 2,731 |

Each round launches the same resolve+copy kernel pair; these are planner
counts and logical GPU ID accesses, not physical memory traffic, cache
hit rates, or GPU timing. The reduction in per-round ID probes also
applies past the causal-domain frontier. The optional default-off
resolver costs 25 VGPR vs 21 (with hot window) / 22 (without); gfx1101
LLVM 19.1.7 reports 57/52 SGPR, 140 B LDS, Wave32 and zero static scratch
on both arms. The original stock cell walk stays inline. All nine
pre-existing gfx1101 kernel text sections in `kv_stream.cu` match
the baseline byte for byte, including standalone/grouped and hot/cold
resolvers (renamed template symbols accounted for).

The host fixture verifies 2,402 rows, exact page order/deduplication,
16,839 capacity/coverage spans and both 8K schedules. The gfx1101
`STRATA_PF_KV_PARITY=1` fixture above now uses the real block top-k on
synthetic scores (dense identity, weighted ties, optional tails) and
compares both resolver arms with fully resident FP32/WMMA/padded gate
output, including around the cache frontier. It was compiled, **not run**
without a physical RX 7800 XT. For real Swift comparisons, use
`--arm kv-page-candidates --kv-resident 8192 --expert-cache-slots N` in
the same [standalone Swift runner](../SWIFT_Q4LITE_AB.md). Both sides
use paged INT8 and append DMA; the candidate must exhibit its real
resolver and an expanded causal group, in addition to the existing
placement, IDs, KLD/needle and SSD gates. Measure short, 32K and deeper
cases separately before considering a default or speed claim.
