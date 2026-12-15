# Compact direct PLE prompt plan

Status: opt-in host experiment, not native RX 7800 XT performance evidence.
Baseline: ab3bbb6 (same GPU and PLE model/layout in both arms). Q8_0 weights and
every row's output offset stay unchanged. Direct I/O only; RAM/CP2, decode-size
tickets and the existing GPU image/transfer options are unaffected.

## What the path removes

The old large plan indexed each start page, attached a heap-backed array of
uses to every repeated page, sorted the ~72-byte jobs (or their indices), and
moved/combined them for the pair-pages arm. The new path builds one flat fan-out:
8-byte (row, original output row) keys, sorted by row with four byte passes and
constant digits skipped. Each ordered DirectFile request carries bounds into
that key array. Completion scatters directly from the same 4/8 KiB slot into
the caller's original positions. A full-row short-read check uses the highest
referenced byte before publishing any of its rows. If a straddling row already
needs both pages, reuse its tail page for other rows that fit; do not read a
third page or an unrequested gap. Explicit pairing can still combine two
required 4 KiB pages. The stronger existing pair-pages control already covers
that tail reuse, so do not double-count it as extra I/O savings against pairing.

Enable STRATA_PLE_COMPACT_PLAN=1. Range: 4,096–1,048,576 requested **rows** per
ticket (256–65,536 Swift tokens). A second uncollected compact ticket falls back
to the old planner rather than borrow mutable state. Above the ceiling it also
falls back; 1M total tokens were exercised as 32 chunks, not a gigantic ticket.
All cache hits and out-of-range zero rows can avoid the plan entirely. The two
key arrays' requested capacity is bounded by 16 MiB per reader on the tested
libstdc++ build (2 MiB at 8K and 8 MiB at 32K when all rows miss, if initialized
from empty). This is in addition to the queue, not a total memory cap. The I/O
slab, row cache, queue depth, GPU memory and file contents are unchanged. No
spill/temp artifact in engine runtime. Old overlapping-ticket fallback may
retain its own planner arrays; measure process RSS before adoption.

## Reproduce without an RX 7800 XT

From repo root; GCC/Linux. Use an isolated scratch directory/bin paths.
The real direct probe **requires /tmp on tmpfs**, writes only sentinel rows,
and unlinks its 20.27 GiB *logical-length* sparse file. Do not point it at an SSD
or time its results as NVMe. No root, cache eviction for the host, or model
download is required.

    SRC=docs/research/swift_ple_compact_2026_12_15
    g++ -std=c++17 -O3 -pthread -Wall -Wextra -Werror -Iengine/include \
        "$SRC/plan_probe.cpp" engine/src/ngram/ple_reader.cpp \
        -Wl,--wrap=_Znwm -o /tmp/ple-plan-probe
    /tmp/ple-plan-probe > ple-plan.csv
    g++ -std=c++17 -O3 -pthread -Wall -Wextra -Werror -Iengine/include \
        "$SRC/direct_probe.cpp" engine/src/ngram/ple_reader.cpp \
        engine/src/platform/direct_file.cpp -o /tmp/ple-direct-probe
    /tmp/ple-direct-probe

The first probe uses a mock DirectFile with constant-time requests, a fixed
completions array and zero-filled read slots. CPU wall time, allocator traffic
(sum of bytes requested from scalar operator new, not peak RSS), and I/O
*request counts* only. Geometry: 16 × 136 bytes/token, 160,001,536 rows, 192-byte
file offset, depth 256, 1,048,576 cache rows, synthetic inputs. Cold = a newly
opened reader, not a cache drop. Patterns: uniform, repeated 2,185-token-sized
motif mixed with unique tails, 1,024 reusable rows, and near-clustered. Order:
0/1/2/3/3/2/1/0 (bit 0 pair-pages, bit 1 compact; index sort on both). The
second probe uses native Linux DirectFile with POSIX pread of **all** rows as
oracle, unaligned file offset, random/repeated rows, nonzero sentinels on
2/4 GiB boundaries and a short EOF page. It repeats the same 8/32K queries
twice per fresh reader, separate worker/caller modes, ABBA.

On a pinned Dot cloud Intel 8370C vCPU, comparisons against the strong
**indexed + pair-pages** arm (issue medians, two runs per arm):

| Tokens / cache / pattern | Old → compact issue (ms) | Reads both arms |
|---|---:|---:|
| 8K cold / uniform | 47.28 → 18.62 | 126,436 |
| 8K cold / repeated + random | 25.38 → 5.39 | 58,969 |
| 8K mixed next / repeated + random | 18.22 → 13.67 | 24,782 |
| 8K warm / reusable | 3.18 → 3.34 | 0 |
| 32K cold / uniform | 249.87 → 52.93 | 457,606 |
| 32K cold / clustered | 116.20 → 14.77 | 38,802 |
| 32K mixed next / uniform | 149.80 → 32.26 | 456,116 |
| 32K warm / reusable | 22.11 → 17.26 | 0 |
| 1M, later 32K chunks / uniform | 149.31 → 39.06 | 455,058 median |
| 1M, later 32K chunks / repeated + random | 83.65 → 32.20 | 97,348 median |

The 1M entries summarize 62 later chunk samples per arm from two complete
1M sequences (the first 32K chunk is excluded). This tests planner memory
reuse, not GPU context support. The native DirectFile probe bit-matched every
row in all 32 runs (including warm and worker), with equal read counts and byte
volumes between paired arms. Cold worker issue medians 70.20 → 23.68 ms at 8K
and 290.83 → 90.18 ms at 32K are local tmpfs measurements, not target-machine
predictions.

8K cold uniform: allocation count 4,676 → 39; requested bytes 40,108,924 →
22,533,116. All fully warm probe arms recorded no compact plan; differences
there are timing variation, not gains. With **pair-pages OFF**, exact free
tail reuse lowered 8K uniform 129,439 → 129,333 reads and 546,615,296 →
546,181,120 requested bytes; 32K 499,275 → 497,807 reads and 2,111,590,400 →
2,105,577,472 bytes. A no-pair cold trial can ask for somewhat more cumulative
allocator bytes despite many fewer allocs. Exact IDs/data parity is verified
separately, not concluded from mock timings. Sanitized hardware-free tests
cover reverse completions, still-outstanding old/new tickets, zero rows,
short/failed reads, short submits, the over-budget fallback and completed-page
reuse. No GPU math, effective SSD latency, TTFT or model quality metric is
measured here.

## Target-hardware gate (not yet satisfied)

Use the **same** Swift model, native binary, Q8_0 sidecar, Direct I/O, 16/32K
chunk settings, PLE cache, warm/cold procedure and CPU/GPU clocks. Keep
STRATA_PLE_PAIR_PAGES=1 and STRATA_PLE_INDEXED_JOB_ORDER=1 in *both* arms to
isolate the flat plan; toggle only STRATA_PLE_COMPACT_PLAN=0/1. Verify that
the actual engine logs a positive “compact plans=” counter for B long inputs,
and no activation on short decode windows. Keep the Q8 image/transfer flags
identical. The existing Swift runner strips inherited STRATA_* flags, so a
manual environment prefix must go on the native process, not around a runner
that does not expose this arm. Follow the repository architecture experiment
protocol; capture startup separately from new-prompt prefill, TTFT, 24h and
short/long decode (JA / code), actual reads and bytes, p95/p99, RSS, and NVMe
statistics. Use alternating runs and exact generated IDs/logits plus the
required quality/no-swap/no-unintended-spill gates. Benchmark warm buffers as
well as new prompts; a fully cached batch cannot gain from this planner.

For the sole 12,000 tok/s ordinary-8K target, the synthetic cold-uniform 8K
strong arm still requests 126,436 I/Os / 546.2 MB over the entire prompt.
Even with every millisecond of its 0.683 s budget available for I/O that is
about 185,000 IOPS / 800 MB/s. That is an explicit workload calculation, not
this SSD's capabilities or an extrapolation from historical 97k rows/s;
dispatch/computation/TTFT still require physical evidence. Cold uniform
speed cannot be doubled just by reorganizing already-deduplicated pages.

## Separate read-only experiment: same-prompt chunk lookahead

Set STRATA_PLE_LOOKAHEAD=1 only for this comparison. Keep the compact
planner, pair-pages, indexed order and the packed Q8 prefill transfer on in
both arms. Native integration requires Direct, packed Q8_0, the existing
copy-stream/buffer admission, a current chunk of at least 16,384 tokens
and a next chunk of at least 4,096 tokens; streamed generic gather and
short/decode paths do not qualify. Chunk boundaries use the same scheduler as
the foreground gather. The producer precomputes only the next CPU key array
in the spare index slot, not the next host/DMA output buffer. The recipient
must explicitly accept the hint in the **same** prompt. An intervening ticket,
error, changed prompt or close drops readiness; changed/missing row IDs cannot
substitute another row's bytes.

An exact bitmap of this chunk's demanded pages filters the next chunk's
rows. High cache-hit cases, page density below 5%, more than 8,388,608 table
pages and fewer than 4,096 distinct candidate rows skip staging. When planning
continuous extents, only rows wholly contained in a *real demand read* are
selected; optional tail short reads are discarded, not confused with demand
failures. No read for a candidate is ever queued. Already cached/currently
demanded rows are not duplicated into lookahead when using the normal row
cache. A separate one-shot store, capped at 8 MiB of raw bytes plus an at-most
1 MiB bitmap and bounded key/validity arrays, does not displace the main CLOCK
cache's payload. An allocation failure in optional staging drops the hint
before queuing any of the foreground work. Queue jobs reuse the same-size
inline metadata (x86-64); no additional I/O or device buffer. Successful
issued row hits are reported separately as “lookahead rows=N”.

Use each probe's --lookahead option with the commands above. The mock uses
eight distinct 32K chunks, ABBA (arm 3 compact-only, arm 7 lookahead), strong
CLOCK/pair baseline retained. The native probe tests two distinct 32K chunks
on tmpfs (first as before, second independent random IDs including hits);
both arms are checked against POSIX pread on all demand rows, both modes,
including for complete cancellation/replacement/reset in hardware-free
failure fixtures. This does not implement a speculative SSD queue.

- **Uniform**, later 32K chunks, 14 samples/arm in the final mock: 455,226 →
  420,091 reads (−7.72%), 2,092,650,496 → 1,923,309,568 bytes (−8.10%),
  43,435 hinted logical rows median. First chunk read counts unchanged.
  CPU issue medians 40.41 → 61.70 ms later; first 84.52 → 98.47 ms. Overhead
  is real work, not an effective NVMe timing; same-model TTFT and total time
  still have to win. At fixed profiling counters, avoid assuming that all
  the saved I/O time lies on the exposed path.
- **Mixed repeats**, **fully warm**, and the **narrow clustered** input did
  not activate under the measured density/warm gates. Later read counts
  97,181, zero, and 36,401 respectively were unchanged. These are negative
  controls, not evidence of gains on ordinary held-out prompts.
- Native Linux DirectFile fixture (tmpfs, no physical SSD): uniform second
  chunk 456,529 → 417,895 reads, 2,099,613,696 → 1,913,118,720 bytes and
  47,886 hinted rows, exact bytes in both modes. The current chunk's demand
  never adds requests. Native GPU wrapper compiles to a host object with
  official ROCm 7.1 headers; no GPU launch, target throughput or quality
  improvement is claimed.

Because both experiments are off by default, absence of a “lookahead rows”
marker is a non-reached candidate, not a successful speed comparison. The
real machine's 8K and warm repeats remain controls and must not regress.
For the longer cases record density, reachability, TTFT, full prompt time,
peak host RAM and actual physical NVMe counters before considering adoption.

## Subpage request envelopes, without different model data

With the compact reader enabled, STRATA_PLE_SUBPAGE_READ=1 narrows the
**one already-planned demand interval** to the exact enclosing file-data
alignment (512, 1024 or 2048 bytes). Linux must report it explicitly via
[statx DIO alignment](https://man7.org/linux/man-pages/man2/statx.2.html).
Where the libc/kernel report the distinct read-alignment field, prefer it
over overall DIO data alignment. Missing, ambiguous or >=4 KiB reports
leave the path unchanged; no alignment probe or buffered fallback that
would introduce page-cache residency. Buffers are still 4 KiB aligned
and use the same slot depth. Pages are still deduplicated and sorted in
exactly the same order; the compact reader only then rounds its actual
first/last row bytes. A valid short EOF counts only actual returned bytes;
insufficient demand rows still trigger sticky error. Completed partial
pages are never published, but an entirely valid interior page can be
borrowed and invalidated at the exact shifted slot address. Lookahead is
limited to the **narrowed demand envelope** when both options are enabled.

With the plan probe, use --subpage (arms 3/11, compact+indexed+pair+normal
CLOCK in both, narrow metadata simulated as 512 only in arm 11). Example,
cold requests, 2 repetitions each, requests equal within every pair:

| Prompt/pattern | Full-page requests | Bytes before → after |
|---|---:|---:|
| 8K uniform | 126,436 | 546,181,120 → 95,162,368 |
| 8K mixed repeats | 58,969 | 251,797,504 → 40,701,952 |
| 8K clustered | 9,677 | 74,117,120 → 65,698,304 |
| 32K uniform | 457,606 | 2,105,577,472 → 491,533,312 |

This removes 82.6% of *requested* bytes in the 8K uniform example but does
not remove the corresponding 126,436 I/Os. At 12,000 tok/s, that example
would still need about 185,000 IOPS for the PLE component alone in its full
0.683 s budget. Request bandwidth falls from ~800 to ~139 MB/s; physical
controller/NAND reads may not shrink, and warm retired-page hits can be
lower because fewer full pages are read. A compact row-cache hit or a short
decode request needs no new logic.

For a read-only capability/byte-oracle test on the intended volume, pass an
existing non-sensitive file there (at least 64 KiB) to this utility. It
never writes to that file or creates a dataset.

    g++ -std=c++20 -O2 -pthread -Iengine/include "$SRC/sector_read_probe.cpp" \
        engine/src/platform/direct_file.cpp -o /tmp/ple-sector-probe
    /tmp/ple-sector-probe "$READ_ONLY_FILE"
    STRATA_AIO_DISABLE=1 /tmp/ple-sector-probe "$READ_ONLY_FILE"

Exit 77 = no reported sector support. Dot's inspected ext4 file reported
4,096 byte data alignment and exited 77; the hardware-free tests exercised
512/1024/2048/4096 and unknown capabilities, short reads, cross-page rows
and shifted retired slot invalidation. No claim of kernel subpage reach on
that volume or NVMe speed. On the target, compare both arms with unchanged
model, cache and flags; B must report subpage plans > 0, log read p95/p99,
bytes, prefill/TTFT and exact outputs. Leave default off without that evidence.

## Stream the demand plan rather than materializing another queue

STRATA_PLE_LAZY_COMPACT=1 keeps the same sorted compact (row, original
ordinal) array but materializes a Job only when an actual available I/O slot
can take it. The cursor is a virtual queue head, not extra read-ahead. The
first depth-limited batch can be submitted without constructing every Job
for the prompt. The same production extent builder is used by both arms,
including the optional verified subpage envelope. The same ordered requests,
QD, actual bytes and outputs should result in a matched cold run. Newer
tickets may enqueue behind it but cannot get ahead of that virtual head.

A pending sentinel keeps the input keys/output alive even between reaps when
no physical read is outstanding. Accepted reads add their own obligations;
a failed/partial submit removes only the remaining cursor and ordinary queued
work, never the already issued completions. Closing cancels the virtual head
before releasing its backing state. The active lookahead-preparation route,
an older materialized queue, fewer than 4,096 misses or a mostly hit ticket
(under half misses) still uses the eager plan. Both short requests and
resident memory modes are unchanged. No additional worker, GPU allocation
or file writes. An eager fallback may still retain its original queue
allocation.

Use --lazy on both probes described above. Mock arms 3/19: compact + pair +
indexed order + full row cache in both; neither subpage nor lookahead enabled.
Positive streamed compact plans is the reachability gate. The first-submit
column measures CPU wall time to entering the mock DirectFile submission
method in caller mode, **not** time to physical I/O, and includes sorting
the real key array. It deliberately does not count resubmitting a speculative
page as a saved operation.

- 8K uniform cold: both 126,436 requests / 546,181,120 requested bytes; 39 →
  28 scalar allocations and 22,533,116 → 3,667,964 cumulative allocated bytes.
  Two pinned cloud mock ABBA trials gave median time to first submit
  19.09 → 6.78 ms and 47.11 → 14.70 ms (different competing load).
- Native DirectFile /tmp sparse data: 32/32 byte-exact against independent
  POSIX pread. In the 8K worker cold fixture, both 126,429 reads /
  545,636,544 returned bytes. Local issue medians 18.44 → 7.98 ms,
  completed gather 220.63 → 212.54 ms; this is a tmpfs/run-order observation,
  not NVMe or TTFT. No model or GPU was launched.
- Do not infer a whole-prompt gain from earlier submission alone. The
  initial 1M uniform mock experiment reduced later-chunk first-submit
  medians 37.26 → 26.41 ms but its mock completion median went
  202.12 → 214.44 ms. The extra slot-by-slot scheduling work can move into
  completion handling. Selection is off by default; confirm real 8K and
  32K–1M throughput, warm/p95 controls and exact output on the target.

CPU/AddressSanitizer/UBSan fixtures verify FIFO across a later ticket, reverse
completion, partial submission/read fault, close/drain/reopen, combined
narrow extents and eager fallback with active lookahead or many RAM hits.
Scheduler evidence and read-amplification evidence are independent: the
two flags may be combined only after separate isolated measurements.

Neither option alone proves the 12,000 tok/s objective. Further grouping
across holes exchanges fewer IOPS for extra demand bytes and fewer large
aligned extents per fixed slab. Fully warming the same Q8_0 source (existing
STRATA_PLE_RAM_NOPIN=1) avoids SSD requests on inference, but needs about
20.27 GiB for PLE alone at this geometry. Keep the existing headroom and
cgroup gates and verify coexistence with the model, context and no swap;
do not raise the RAM budget to make these cache-free comparisons look fast.

With the same uniform RNG/geometry as the strong compact controls,
--page-bound enumerates the exact union of demanded 4 KiB pages. It computes
an optimistic lower bound for aligned, gap-free reads with up to K pages as
the sum of ceil(run_length / K) over contiguous page runs. That bound ignores
straddle placement constraints, so an implementation may need **more**
requests, not fewer without reading unneeded pages.

| Cold prompt | Unique required pages | 2-page lower bound | 4-page | 16-page | Unlimited contiguous width |
|---|---:|---:|---:|---:|---:|
| 8K uniform | 133,342 | 126,434 | 126,198 | 126,198 | 126,198 |
| 32K uniform | 514,018 | 457,486 | 451,088 | 451,007 | 451,007 |

The existing compact + pair path submits 126,436 / 457,606 requests for
these shapes. Even arbitrarily large gap-free extents would save at most
238 requests (0.19%) in cold uniform 8K and 6,599 (1.44%) in 32K. That
rejects bigger gap-free slots as an answer to this workload's cold IOPS
wall, especially under a fixed slab budget. It is not a general rejection
of clustered workloads or coalescing over gaps with measured storage
headroom. It also does not bound deliberate RAM placement. Do not reuse it
as a measured property of the user's prompts, filesystem, or SSD.

## Reuse a demand extent while its original read is still in flight

STRATA_PLE_JOIN_INFLIGHT=1 enables bounded, read-only cross-ticket joining.
Previously an already-submitted page could only serve the ticket that
submitted it. The retired-page cache helps after completion, and
partial-prefetch already matches **identical whole n-gram keys**, but neither
covers a different key which needs bytes in a still outstanding read. A
typical exact overlap is a speculative path that disagrees on the older
history token but has the same current/previous tokens: Swift has eight
bigram and eight trigram heads, so the eight bigram rows are shared even
though the sixteen-row key differs.

Only producers of at most 256 logical rows publish their accepted demand
extents; the ordinary cold long-prefill path does not build this index for
its own reads. Already-queued, unrelated, uncached, not wholly contained,
short-sector boundary and exhausted cases use independent reads. A direct-map
collision can miss a reuse opportunity, not select the wrong bytes. The slot's
entire offset/length are checked. Keepalive is not a producer, and a source
completed but not yet reaped is still usable. There is no new SSD, GPU or
row-cache payload; x86-64 index and dependency arrays at depth 256 total
71,680 bytes (up to 188,416 at depth 1,024), with a fixed limit of eight
dependency records per configured slot in aggregate, capped at 4,096.

Dependency records are first staged in an unpublished list under the
submission/completion lock. If a later planning allocation fails, the new
unsubmitted jobs and ticket roll back; the staged list is returned to its
free pool. Only after planning succeeded, and after a potentially
allocating wake or initial pump, attach those records to accepted reads.
In caller mode an exceptional backend submit (no accepted-count result)
closes the backend before discarding its slab so kernel/pool writes cannot
outlive it. These checks prevent a worker from writing a caller destination
for which no ticket was returned.
On successful reaping, copy bytes to each dependent destination before
retiring its independent pending count. Source failures/truncation remain
sticky; no dependent can report successful bytes from a short extent.
Unrelated submission errors and slot reuse cannot release another read's
outstanding dependencies early.

The following probe runs the actual n-gram hash, the production
partial-prefetch slot matcher and DirectFile, with a sparse temporary
file on **tmpfs only** (large logical length but writes only sentinel
rows; unlinks at exit). Use the same build for both AIO and pread fallback:

    SRC=docs/research/swift_ple_compact_2026_12_15
    g++ -std=c++20 -O2 -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections \
        -Iengine/include "$SRC/flight_join_probe.cpp" engine/src/ngram/ple_reader.cpp \
        engine/src/platform/direct_file.cpp engine/src/kernels/ngram.cpp -o /tmp/ple-flight
    /tmp/ple-flight
    STRATA_AIO_DISABLE=1 /tmp/ple-flight

Both Linux backends, ABBA, fully exact independent POSIX pread oracle:
64 → 56 DirectFile requests, and 270,336 → 233,472 returned bytes, with
eight actual joined logical rows and no change to the original n-gram
keys, values, or output order. This is a constructed overlapping
speculative window where the original pages are accepted but not reaped;
it is not a hit-rate claim on natural text, a physical IOPS result, or
a benefit for single-ticket cold 8K prefill. Mis-predicted speculative
branches may have no common rows or the older read may already have
finished before the new request gets submitted. Report those cases
separately. Hardware-free regressions include allocator failure after a
join and a queued foreground job, owner windows of 1/80/256 rows,
dependency budget expiry, subrange rejection, short and failed source read,
unrelated partial-submit failure, throwing wake/submit, reload and slab
reuse. An unpublished-state mutation also demonstrates the allocator
rollback test actually catches a premature write.

Use --arm ple-flight-join in the Swift A/B tool to keep batch prefetch,
partial-prefetch and retired-page reuse on in **both** arms and toggle only
the in-flight join. The timed B arm must log positive in-flight joined rows
or the trial is not a reachable comparison. Quality pair still uses exact
generated IDs and logits; because dumps change execution and only cover a
few tokens, reachability is not required there. This arm is standalone
because the long suite's cold/short controls may legitimately not reach
the path. Collect actual overlap frequency, real decode/TTFT, swap,
unintended spill and independent quality gates on the target before any
promotion. This does not solve the cold-new-8K IOPS bound.

## Request-density trade for a single cold prompt

STRATA_PLE_DENSE_READ=1 is an opt-in for Direct compact streaming
(STRATA_PLE_COMPACT_PLAN=1, STRATA_PLE_LAZY_COMPACT=1). Unlike the gap-free
bound above, it can reduce accepted reads by *including* short gaps, not by
rescheduling output rows or changing model data. It does not assume
an already warm cache, a previous prompt, or a second request. The maximum
gap per join is three 4 KiB pages and the largest extent is 32 KiB.
The I/O slab never grows: a wide extent borrows two or four adjacent
existing 8 KiB cells. Single-cell requests preferentially use isolated or
partly full groups, retaining available contiguous cells. Additional leased
cells are capped at 1/8 of the configured depth (32 at depth 256); this
bounds the reduction in outstanding-request capacity from the lease
mechanism, not the SSD's achieved queue occupancy. Accounting bookkeeping
is about 2.2 KiB in an enabled reader, not more model data or a second slab.

The unrequested-gap byte budget is at most **25% of the bytes that this
same dense ticket's ordinary compact extents would request**, with the
same pairing settings. It is not a bound on total multi-ticket I/O or on
the SSD's internal media reads. Earn credit only from the ordinary
extents as they are consumed; spend four credits per added gap page.
Overlap may reduce bytes further. If contiguous cells, credit or lease
headroom are unavailable, emit the original extent. Prefill still uses
the same request order and output scatter; no raw data from the gaps is
published to the caller. Leased cells and ownership are released on
completion, partial submit, rejection and close. Dense mode stays out of
the short, resident-memory, active subpage and actively staging lookahead
paths; the latter continues to use the eager compact planner.

### Host evidence (not actual media timing)

The plan probe accepts --dense: arms 19/51, both use pair + indexed +
compact + lazy and the same CLOCK budget; only arm 51 widens reads.
The direct probe's --dense mode uses a fixed same-budget depth-256
slab and an unchanged sparse tmpfs fixture, 32 rounds per backend
including caller/worker and cold/warm controls. All output bytes matched
an independent POSIX pread. Neither path writes an SSD or preloads a model.

| Cold uniform synthetic probe | Accepted reads A → B | Returned bytes A → B |
|---|---:|---:|
| 8K native AIO | 126,429 → 118,205 (−6.50%) | 545,636,544 → 608,977,088 (+11.61%) |
| 32K native AIO | 456,976 → 412,786 (−9.67%) | 2,102,120,640 → 2,409,021,632 (+14.60%) |
| 8K pread pool | 126,429 → 118,207–118,223 | 545,636,544 → 608,751,808–608,936,128 |
| 32K pread pool | 456,976 → 413,374–413,753 | 2,102,120,640 → 2,402,287,808–2,404,438,208 |

One simpler allocator had only −3.65% and −1.30% native AIO request
reduction in these fixtures. Packing small slots improved contiguous
lease availability without changing the demand order or capacity.
The pread pool result can vary with completion order, within all caps.
At the 12,000 tok/s objective, these synthetic AIO counts would require
about 173,000 IOPS and 892 MB/s of requested traffic in the cold 8K I/O
component even if it used the entire 0.683 s budget. One larger DirectFile
request is not necessarily one physical controller/NAND command. Measure
real I/O, bandwidth contention, layer-0 overlap and TTFT before making
any speed claim or changing the default.

The boundary probe uses eight contiguous demanded pages and enforces one
**32,768-byte request and four cells** with byte-identical output. It
truncates the file exactly after the last required byte (a short extent
with all demand bytes succeeds), then truncates one byte earlier. That second short completion fails before
scattering any rows. A hardware-free fixture also forces exactly
one 32 KiB accepted prefix followed by partial submission failure;
discarded destinations remain untouched and the reader can reopen.
Another fixture forces a one-cell producer, its joined dependent, and an
unrelated four-cell extent to be physically active at once, checking
distinct leases and byte-exact scatters for all three tickets.
Use the optional Linux syscall witness to verify the backend, not just
the default setting (ptrace was unavailable on the test host):

    SRC=docs/research/swift_ple_compact_2026_12_15
    g++ -std=c++17 -O3 -pthread -Iengine/include "$SRC/direct_probe.cpp" \
        engine/src/ngram/ple_reader.cpp engine/src/platform/direct_file.cpp \
        "$SRC/dense_aio_witness.cpp" -Wl,--wrap=syscall -o /tmp/ple-direct-witness
    /tmp/ple-direct-witness --dense-boundary
    STRATA_AIO_DISABLE=1 /tmp/ple-direct-witness --dense-boundary

The boundary AIO run had six successful io_setup calls and six accepted
native preads; the forced pool had none. Both worker and caller modes
passed on both backends. For a target A/B, use --arm ple-dense-read;
the same Swift/Q8 inputs and exact quality gates apply, and a candidate
without positive "dense elided" telemetry is not an active speed trial.
The long suite's separate short controls do not require this standalone arm.

### Why not rewrite or guess the source data?

The [pinned public Q8_0 sidecar](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/blob/7075570aadec5c33168c9295521d032bc2b83c48/Qwen4-35B-A3B-PLE-Q8_0.gguf)
has a 4,096-byte header followed by 136-byte rows. Bounded HTTP 206 ranges
sampled the first 7,680 rows and four 512-row panels beginning at
6,666,816; 79,168,440; 99,168,888; and 159,170,232. All 9,728 sampled packed
rows were distinct, with no all-zero row. Lossless zlib-9 saved 3.32% on
the first panel and 3.24% over the four held-out ranges combined; this is
not a universal entropy bound, but provides no support for a large exact
zero/duplicate-row prior or for a full sidecar rewrite to avoid requests.
Only these ranges were read; no full model or new sidecar was written.

A small learned RAM tier by definition needs a previous workload or
pre-warming. Charging that work to a genuinely cold first prompt does
not remove its compulsory reads, and a held-out cold prompt may not hit
that prior. The existing full-RAM exact path is a separately measurable
placement experiment, not a comparable fixed-budget cold-SSD result.
