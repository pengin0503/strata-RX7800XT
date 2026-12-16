# Swift Decode wiring and further work removal

Base: `6ed10f6bc8b2b3925d508adbc698af17025fd7d3`.
Scope: native Swift GGUF, Q4_K/Q4_K drafter where applicable, Linux ROCm,
single RX 7800 XT (`gfx1101`, Wave32). Host tests, selected GPU routes,
and compiled GPU code do not establish hardware throughput or output
parity. No GPU candidate here changes its shipping default.

## Controlled Decode A/B, not ambient flags

Use the existing [Swift A/B runner](../SWIFT_Q4LITE_AB.md) with real
`--binary`, `--pack`, `--native`, `--ple`, `--profile`, `--mtp`, `--vocab`,
`--tokens` and `--out` paths. Supply local `--inplace-receipt` and
`--receipt-root` whose hashes pin those artifacts, an explicit
`--expert-cache-slots` matching both runs, and `--decode-wall-receipt`.
Start with `--max-new 256 --repeats 4 --scratch-dir /dev/shm` (temporary
quality LOGS stay in RAM; the compact result and diagnostics are retained).
Use an idle board, the same safe VRAM cap, and enough context for the full
prompt plus generation (including at least two additional verifier cells
for T3). `--dry-run` is a setup check, not a physical run.

| `--arm` | Only difference | What the runner requires |
|---|---|---|
| `q6-head-wide` | `STRATA_RDNA3_Q6K_HEAD_WIDE=0/1` | Raw Q6_K output head, true plain T1 with no drafter; at least one successfully replayed ordinary full-logit projection of 248,320 rows. The marker is not a count of all timed tokens. |
| `q6-head-wide-pair` | `STRATA_RDNA3_Q6K_HEAD_WIDE=0/2` | Same control, a separate paired-row projection contrast, not a stacked option. |
| `mtp-compact-bind` | `STRATA_MTP_COMPACT_BIND=0/1` | Native T3 `--mtp-expert-layout q4-k`, 95,324 draft rows, actual per-drafter logits allocation 2,979,840 or 1,143,888 bytes. Coupled sampling is disabled: inverse borrowing is deliberately **not** credited. |
| `mtp-share-q81` | `STRATA_MTP_SHARE_Q81=0/1` | Native T3; no direct-residual/early side-stream paths, and an equal nonzero count of eligible **completed** neural drafts in A/B, with no ineligible neural tails. Drafts offered to the verifier must also be nonzero in each timed run. |
| `mtp-retain-tail` | `STRATA_MTP_RETAIN_SERIAL_TAIL=0/1` | Same native T3, no direct-residual path. At least one completed eligible fused token-and-confidence publication in B, none in A. |
| `qsa-page-wave` | `STRATA_VERIFY_QSA_PAGE_WAVE=0/1` | Resident INT8, plain T1, prompt ≥2,052 IDs, actual ten-layer sparse replay. |
| `qsa-page-wave-dense` | Same toggle, independently | Plain T1, resident INT8, prompt + continuation ≤2,051 IDs, actual ten-layer dense replay. |


Plain T1 and MTP arms are separate; never stack candidate switches. The MTP
arms hold suffix/lookup drafts off, do not explicitly request the old
`--session3-controls` with its auto-slot policy, and match the actual
draft/acceptance histogram. A completed neural draft and an offered
draft need not be universally one-to-one near a context boundary.
Q6_K route evidence is for the verifier's executed graph, not an
eager-captured/draft-head-only marker. There is no vocabulary pruning.
Compact and Q8_1 sharing probes do not certify batch/peer/coupled serving.

The runner fails if an expected receipt is absent, ambiguous, or malformed,
or if the device, placement, token IDs, committed logits or whole
quality-window logs differ. For H11P tail, the route marker does not count
actual skipped pads; measure a workload with non-multiple-of-16 expert rows. Run short Japanese and code first; run separate
long workloads without truncating text or thinking budget. Validate
retrieval, sustained throughput and stability separately; neither a
dry plan nor an 8-token logit probe certifies those.

## New removals and tradeoffs

- **Prefill GDN:** optional `gdn-factors-once` reuses exact FP32
  prefix/suffix exponentials and beta. Gram and decay are explicitly
  selected and verified on **both** sides; only
  `STRATA_PF_GDN_FACTORS_ONCE` varies. Pack 48 FP32 values into
  guaranteed-dead upper-triangle P words and reconstruct logical +0
  in the original WMMA path. Delete duplicated prefix stages and
  reduce logical read/write count by **3.25 MiB per eligible 8,192-row
  layer** (97.5 MiB over 30 layers if all eligible). Exponentials move
  to prep, rather than disappearing. No new launches or allocation;
  prep instructions increase and scan registers shift, so verify A/B
  rather than inferring a speedup from the count.
- **Decode QSA:** share the page-table read between lanes on a 4-cell
  run. For 2,051 active cells, logical active map-lane reads per K/V
  head go from 2,051 to 513–578 in the enumerated sparse schedules; dense
  513. Dense also avoids consumer ID loads; the writer remains for
  fallbacks. The cache, incidence masks and numerical attention
  arithmetic remain intact. Complete replay receipt proves selection,
  not DRAM traffic or output parity on a physical board.
- **Serial MTP:** next-step hidden RMS may read the previous R row
  directly before its same-stream overwrite. Avoid 32 KiB read +
  32 KiB write of residual scratch per eligible step. When the original
  split top-prob path is compatible, also avoid one launch by publishing
  the token and confidence in the same final block. Exclude already-direct,
  packed/alternate sampler or noneligible windows from launch credit.
- **H11P:** `h11p-b-tail-zero` drops deliberate clipped-last-source
  rereads for output rows the final expert tile does not own. Modeled
  49,152 logical bytes per actual skipped pad across GU and Down, not
  DRAM traffic; registers increase slightly and there is a new branch.
  No-alias device tests verify actual valid output cells when a GPU is available.
- **Weight / PLE:** optional HC materialization uses four aligned views
  of one device allocation instead of four; release visits its owner
  and avoids a redundant outer fence. Exact HC check reuses scoped pack
  descriptors (80→1 opens per roster in the single-file fixture) and
  conversion scratch. Resident PLE/CP2 hints and copies bound pending
  duplicate-cache windows to 32 MiB per request; hints are best effort,
  not a claim about physical page cache or SSD. A rejected load preserves
  an already-admitted exact HC slab, and a launch failure drains work
  before freeing its destination. Same-table rollback/retry is covered.
- **Serving:** exact streaming shortcut preserves fences and indentation,
  skips copying a tag lookback on ordinary chunks, and stores pending
  call whitespace separately. Replay reuses marker geometry, bypasses
  absent tags, and avoids joining or transforming preserved multipart
  blocks twice. Solo prompt commands avoid redundant full-line assembly
  and per-ID conversions when their frozen IDs are already validated.
  Synthetic CPU medians: 65,536 ordinary deltas 512.04→92.49 ms;
  long replay fixture 103.69→34.99 ms; a 1M-ID command 235.25→191.99 ms,
  with unchanged peak memory for that last case. These are isolated
  Python operations, not model inference tok/s.

The [prior consolidation ledger](SWIFT_CONSOLIDATION_WORK_REMOVAL_2026_12_16.md)
still distinguishes earlier host evidence from runtime measurement.
