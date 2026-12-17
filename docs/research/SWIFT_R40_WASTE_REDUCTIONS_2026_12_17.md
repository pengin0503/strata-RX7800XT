# Swift GGUF R40: avoid work without changing the reference

Base: `9bb73566a52242991498893cc3c6a88b86ed199a` on `rx7800xt-opt`.
The production variants below preserve the reference by construction or keep
an explicit default-OFF control. CPU fixtures and source-level byte counts
do not establish RX 7800 XT throughput or physical parity.

## Serving and benchmark driver

| Path | Work no longer done |
|---|---|
| Loop guard reset (only when opted in) | Seed the live position window directly, rather than advancing the full period detector over the last three windows and discarding its runs. |
| Tool-output compression (only when opted in) | Split the text once for three classifiers; stop reading search payloads after the visible per-file/per-hit limits and stop matching if the density threshold is unreachable. |
| Tool-output history | Do not resolve names for short results; check positional cardinality before traversing the paired calls, without prepending repeated copies of the accumulated history. |
| Plain OpenAI history | Bypass array validation/flattening for scalar/null content; skip tool alignment entirely when there are no tool links; normalize late system roles during the existing iteration. |
| Tool registry | Reuse the names collected during validation; reorder by direct lookup rather than sorting and re-reading each definition. |
| OpenAI/Anthropic tool-result alignment | Skip trivial/already aligned runs; reorder valid permutations by ID lookup without sorting. Preserve incomplete and ambiguous Chat histories as received. |
| Responses tool-result alignment | Avoid sorting a monotonic run and retain the existing stable ordering for actual inversions, including unknown IDs. |
| Swift benchmark preflight | Reuse stamp-bound asset/geometry projections within a suite. Retain independent validation of per-case controls and hashes/invalidation. |
| Swift quality/evidence parsing | Keep exact byte comparison, finite validation and all capture hashes; bulk-check the common finite FP32 rows. Validate the entire retained engine prompt echo before excluding it from the counter scans; keep the original disk log. |

A/B on artificial CPU inputs, alternated on the same Dot host, not GPU
benchmarks: LoopDetector reset after 32,768 kept IDs 9.671 → 0.690 ms;
14,580-line search result 22.901 → 13.866 ms; normalization of 8,000 plain
chat messages 16.147 → 4.174 ms; ordering a shuffled 512-tool list
0.480 → 0.223 ms. An independent comparison against the base covered 5,400
text/tool-history cases and the checked-in tests pin input, output and skip
behavior. These are timings of the named CPU operations, not inference speed.

## QSA/KV

- Elastic VMM growth records contiguous spans, not an entry per newly mapped
  chunk. Mapping/zero order, surviving prefixes on failure and retry behavior
  are covered by an old/new replay and 19,200 sanitizer-tested transitions.
- `STRATA_SWIFT_KV_DEVICE_INIT=1`: build the identity page table in place for
  the strict resident Swift IQ3_XXS gfx1101 route, removing the CPU table fill
  and upload (320 KiB of logical H2D at 32K across ten layers). Same identity
  values and table storage. Probe: `STRATA_SWIFT_KV_DEVICE_INIT_PROBE=1`.
- `STRATA_SWIFT_QSA_ZERO_COALESCE=1`: combine exactly adjacent FP16 K/V
  spans (2 → 1 submissions) and exactly adjacent index tail/dead/pool
  spans (3 → 1). Never clear padding, gaps, aliased ranges or streamed/ring
  stores. Probe: `STRATA_SWIFT_QSA_ZERO_PROBE=1`. These are reset operations,
  not savings on every generated token.
- Separately, the pool slot limit now uses overflow-free ceiling division
  and the RoPE table is only published after initiation has fenced successfully.
- gfx1101 host/device compilation completed. The eleven existing kv-stream
  device bodies were unchanged modulo assembly labels; the identity kernel
  uses four VGPRs and no LDS/scratch. Real-device parity remains unrun.

## Speculative path

- Numeric suffixes visit only the needed recent spans, stop building
  difference orders once the exact degree is known, and do not copy a window
  already wholly resident in pending IDs. Plain committed IDs are copied in
  bulk. Preserve all predecessor, case admission and exact arithmetic rules.
- SAM sliding-half rebuild keeps the remaining IDs in their existing backing
  storage, then rebuilds the index only; no 128 KiB transient token vector at a
  65,536-token window.
- DFlash2 increments/decrements the parked lineage budget instead of
  rescanning all parked chunks. Build missing-row storage lazily when a ring
  rebuild actually needs a logged row.
- MTP does not read back outputs already latched via their step events and
  does not initialize unread forcing slots. The regular T3 fixture only
  initializes two slots rather than sixteen with force-capable allocation.

## Prefill and PLE

- [Prefill router handoff](SWIFT_PREFILL_ROUTER_HANDOFF_R40_2026_12_17.md):
  optional mapped router IDs and FP32 weight planes, demand-only MMQ
  identity rows, direct expert-job enumeration, no allocation of an empty
  job vector and no idle stager finish/wake. In an eligible 8K/40-layer
  super-chunk, replace up to 80 explicit transfers with mapped stores. The
  bytes still traverse PCIe. A path that never uses MMQ/I8 omits one init
  launch and up to 73,856 int32 writes with an 8K provisioned table.
- The PLE incremental first-owner index now reuses immutable prefixes,
  including across disjoint admissions, while keeping the old probe limit,
  aliases, first physical owner and retry behavior. Per-window production
  object 19,680 → 4,232 B; 16 repeat appends 2,160 → 256 hashed row IDs.
  Eliminate activity clock reads in synchronous I/O and idle clock reads
  without keepalive, and batch the resident cache-hit receipt.
  Differential replay: 36,000 windows with grouped and compacted cases,
  including dependency-only and changed-key retries; plus the linked Swift PLE
  fixture. Planner CPU-only sample T16 repeated 11,720 → 1,199 ns, mixed
  6,592 → 1,807 ns. These are not disk timings.

## Benchmark driver details

Comparison on CPU fixtures: 15-case preflight 55.232 → 43.985 ms with four
asset reads instead of sixty; complete exact LOGS verification (including
hashing rejected rows) 161.765 → 67.134 ms; retained log processing with
canonical echo already prepared at 1,040,384 IDs 610.099 → 3.996 ms.
The report, saved disk contents, judged IDs and quality gates are retained.

## Decode

[Swift logit readback](SWIFT_R40_LOGIT_READBACK_2026_12_17.md) skips untouched
whole 8-row projection chunks via `STRATA_SWIFT_SPARSE_LOGIT_READBACK=1` (off
by default). A request for one group from T16 avoids 7,946,240 logical bytes of
logit writes; it does not accelerate the ordinary greedy head path. Host
diagnostics remove an unused accumulator and use a bounded top-k working set.
Failed copies do not publish partial logits; this correctness change is not
counted as an optimization.

## Count and promotion gate

40 distinct operations cut: serving 11, QSA/KV 4, speculative 9, prefill 6,
PLE 4, decode diagnostics/readback 3, benchmark tooling 3. Test registrations,
probes, documentation, error handling and code-only housekeeping do not
contribute to this count. No claim is made about reaching 100 or about
exhausting the candidate space.

On real RX 7800 XT, test each opt-in alone against the same model/draft and
fixed inputs. Check actual route receipts and device parity first, then
alternate clean timing arms for short, 8K and 32K+8K; compare prefill/TTFT,
late decode and total time. Keep exact IDs, KLD, Needle and zero swap/spill
and use the standing stability gate before promoting any default.
