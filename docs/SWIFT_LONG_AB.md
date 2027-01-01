# Swift: short controls and sustained decoding

This native single-request timing screen has **not been measured on a physical
RX 7800 XT**. It is not a serving record, a new default, or a gate for adoption.
It uses the [Swift A/B assets and individual contrasts](SWIFT_Q4LITE_AB.md);
it neither consumes nor rewrites campaign records. Run one contrast at a time on
an idle machine, keeping clocks, power, GPU visibility and display state fixed.

The suite parses each content-pinned prompt once in the parent. Reuse still
rechecks the file identity and each continuation budget, and every child must
echo the exact full input. At the native context ceiling, the parent checks
that echo in bounded token groups before writing the short receipt; malformed,
missing or duplicate echoes fail closed. The separate decode and prefill
timers still come from the engine, not this parent-side parsing.


## Run

Build the `q4_lite` native executable. Use the matching split Swift 40-layer
IQ3_XXS GGUF, verified pack sidecars, Q8_0 PLE, Q4_0/Q4_0 MTP directory,
95,324-ID JA+Code draft vocabulary and a fixed STRP ranking. Provide three
pretokenized files from the same tokenizer. No tokenization, truncation,
padding, teacher forcing or generation-budget fallback is performed.

```bash
swift=/data/Swift-Heretic
common=(--native "$swift/trunk40.gguf" --pack "$swift/pack-trunk40"
        --ple /data/Qwen4-35B-A3B-PLE-Q8_0.gguf --mtp "$swift/mtp-rt-q4"
        --vocab "$swift/draft_vocab_ja_code_95k.bin" --profile "$swift/expert-profile.bin"
        --ja "$swift/ja.ids" --code "$swift/code.ids" --long "$swift/reasoning-32768.ids"
        --max-context 40960)
# One executable, one switch (guard off vs on)
args=("${common[@]}" --binary "$PWD/build-swift-gfx1101/strata"
      --arm guard --out results/swift-long-guard)
python3 tools/bench_swift_long.py "${args[@]}" --dry-run
python3 tools/bench_swift_long.py "${args[@]}"
```

For gfx1101 at the same 40,960-cell cap, `--arm qsa-prefix`
compares the normal register selector with exact early exit. A matching host
dispatch marker is required in B only; confirm device execution separately.
`--arm shelf-qsa-wave` instead
keeps prefix enabled for A and B. Both markers are required, with the
new first-byte wave aggregation on B only.
`--arm qsa-compact` likewise
keeps prefix enabled and measures the compact suffix and DPP scan on B.
Do not combine these contrasts.
The [Swift QSA phase diagnostic](../tools/profile_swift_qsa.py)
matches a separate synchronized ROCm capture against this completed suite.
It also describes the independent scorer parity check and two-build test.
Never mix profiler timings into this suite.

### Fixed placement, same-binary Decode arms

The harness can also schedule fixed-placement exact-path candidates over JA,
code, and the two 32K continuations (2K and 8K outputs). These arms **do not
collect 1K trace bins**: several serial MTP policies intentionally change
behavior when legacy confidence tracing is enabled. The result reports the
untraced full Decode wall time and explicitly marks late bins unmeasured.

Use a current local in-place receipt with `--inplace-receipt` and
`--receipt-root`, a fixed total slot count with `--expert-cache-slots`, and
`--decode-wall-receipt`. Leave `--session3-controls` unset; that policy
uses auto placement. Use `--mtp-expert-layout q4-k --max-context 40962`
for T3 (two extra cells for the final verifier window), or 40963 for the
T4 `mtp-unused-prob` or `mtp-q4-packed-ids` arms. T1 does not need extra context headroom.

```bash
args=("${common[@]}" --binary "$PWD/build-swift-gfx1101/strata"
      --arm mtp-attn-live-chunks --mtp-expert-layout q4-k --max-context 40962
      --inplace-receipt "$swift/actual-assets.json" --receipt-root "$swift"
      --expert-cache-slots "$MATCHED_SWIFT_SLOTS" --decode-wall-receipt
      --out results/swift-live-attention)
python3 tools/bench_swift_long.py "${args[@]}" --dry-run > swift-live-plan.json
python3 tools/bench_swift_long.py "${args[@]}" --require-plan swift-live-plan.json
```

Use the [source/route inventory](../tools/swift_route_inventory.py) for
the list of fixed-placement and standalone-only contrasts. Wide QSA masks
deliberately remain standalone: the 2K short controls cannot exercise the
same 131K+ selector. No arm is a default promotion.

### Rebaseline plain vs speculative decode and fresh 8K prefill

Use the same executable and artifacts for both sides. This is a controlled
decode-mode contrast, not a before/after optimization result. Use an
independent, pretokenized prompt of exactly 8,192 IDs for the fresh-input
case; it must allow at least 256 generated tokens without EOS.

```bash
args=("${common[@]}" --binary "$PWD/build-swift-gfx1101/strata"
      --plain-vs-spec --prefill-8k "$swift/new-input-8192.ids"
      --expert-cache-slots "$MATCHED_SWIFT_SLOTS" --out results/swift-dispatch)
python3 tools/bench_swift_long.py "${args[@]}" --dry-run > swift-dispatch-plan.json
python3 tools/bench_swift_long.py "${args[@]}" --require-plan swift-dispatch-plan.json
```

Set `MATCHED_SWIFT_SLOTS` to the total slots both modes can actually fit,
a multiple of 40 for this layout. The suite never auto-reduces the request.
Both sides use the same verified expert ranking, fixed per-layer allocation,
RAM complement, INT8 KV and Q8_0 direct PLE; adaptive exchanges and prompt
borrowing from the expert cache are disabled to match placement. This is
not the automatic-cache stock preset. If exact placement is unavailable
under the common budget, do not compare unmatched results. The runner
requires actual expert-cache capacity, full profile fill, resident RAM
amount and lock mode, a single gfx1101 RX 7800 XT engine banner and matching
prefill chunk counts. It does not infer achieved residency from the flags.

- A does **not** issue `--spec 1` (unsupported for native IQ), run a fake
  oracle draft or merely reject draft output. It uses
  `--spec 5 --mtp-max-t 1 --suffix-draft 0 --lookup-max-t 0` without loading
  any draft assets. The verifier capacity is five, but every performed
  window must contain exactly one row. Runtime totals must show zero
  drafts offered and accepted, and one round per emitted ID; traced
  launches check every row.
- B uses `--spec 3 --suffix-draft 3 --lookup-max-t 0` (effective capacity
  five), the same target weights and normal greedy target verification.
  Every timed B sample must show real MTP offers after subtracting suffix
  offers. Per-run totals and the accepted-length histogram distinguish
  looked-at drafts, accepted drafts and actually emitted tokens. The
  final accepted burst can be cropped at the requested output length.
  Traced runs cross-check the histogram and suffix counts and report
  conditional acceptance per draft depth, with no rate for untested depths.
- The 8K case uses a fresh process, no prompt/session cache, and exactly
  8,192 input IDs. The prefill-only metric times 8,191 conditioning
  positions. Separately report `prompt_through_first_token_tok_s` =
  8,192 / TTFT in seconds, including the final position/first-token head
  and startup work inside the engine's TTFT interval. Neither counts
  tokens read from a reused prefix. Filesystem cache is **not** flushed.
- This mode adds one untraced 8K-input case to the two short and four
  long measurements below. Default: **56** engine launches, eight
  committed logit positions per quality pair, full greedy-ID equality
  elsewhere. Traced bins remain diagnostic rather than throughput gates.
  All input bytes, including PLE and MTP, are hashed outside timing.

This mode is fail-closed for the listed engine diagnostics but they are
engine-reported, not independent hardware attestation. Record actual ROCm,
power/clocks, memory and build provenance externally. Quality parity is not
held-out intelligence, Needle, or evidence for intentional weight changes.
Evaluate those separately against fixed references under the architecture
protocol. No 1M run, 24h stability or first-objective achievement is claimed.

#### Reduce full-context development time without reducing qualification

Development replay is diagnostic, not an adoption gate. The Wave 4F 247,999-ID
prompt took 60.97 s to prefill and 2.02 s to generate 256 IDs. Repeated target
prefill to investigate a single CUDA draft or QSA kernel is therefore expensive.
Run candidate kernel variants on the same exact recorded shapes; do not use
their timings or even exact output parity as a model-quality or E2E verdict.

**RTX 3060 DFlash2.** Build the existing `bench_cuda_dflash2_sm86` target and
its sm_86 library. The drafter's retained window is 2048 rows, not the target
model's entire context. Its absolute RoPE position still matters. Use the
actual context extent and retained row count from a physical receipt, e.g.
`--long-position 247999 --context-rows 2046` (or the observed 64K position).
An optional untimed full-context capture with `STRATA_DF2_TAP_DUMP` records
FP32 prompt taps with absolute positions on the instrumented route. Pass a
fresh capture file with `--tap-dump`; the reader requires a contiguous complete
tail ending exactly at the requested position, rejects malformed input, and
loads only the ring rows. If that route did not emit the capture, do not claim
real inputs; use the explicitly labeled synthetic variant for development.

```sh
# Example only: replace paths and position/count with the observed capture.
./build-kfd-native/bench_cuda_dflash2_sm86 \
  --lib ./build-kfd-native/libstrata_cuda_dflash2_sm86.so \
  --df2p /path/draft.df2p --vocab /path/vocab.bin \
  --long-position 247999 --context-rows 2046 --iterations 20 \
  --tap-dump /dev/shm/swift-capture.df2taps
```

The head, anchor, and future continuation taps remain synthetic, even with a
captured prompt. This tests draft/context kernel dispatch and timing at the
actual absolute position; it cannot establish acceptance, full target KV
correctness, Needle retrieval or model quality. Omit `--tap-dump` for the
synthetic-only screen. The original short microbenchmark remains available.

**RX 7800 XT QSA.** Build the existing `hip_pa_bench` target. On an untimed
256K/64K native run, set `STRATA_QSA_DUMP` to a fresh temporary capture,
`STRATA_QSA_DUMP_STEPS=1`, and optionally `STRATA_QSA_DUMP_LAYER`
to the selected QSA index. Do not write a capture in the timed run.
Select the actual layer and end position, using `--list` (host-only).
For the measured Q4_0 configuration, use `--kv q4_0` rather than the old
int8-only fixture. The selected cell IDs and per-query steps are from the
capture; Q, K, V and the physical page table are synthetic, deterministic.
Invalid/incomplete/ambiguous records, mismatching operator geometry and
nonfinite output fail the screen.

```sh
./build-gfx1101-linux/hip_pa_bench /dev/shm/swift-qsa.capture --list
# Replace 3 and 247998 with the exact layer/end-position printed above.
PA_BENCH_OUT=/dev/shm/qsa-a.f32 ./build-gfx1101-linux/hip_pa_bench \
  /dev/shm/swift-qsa.capture 5 --layer 3 --end-position 247998 --kv q4_0
# Run the candidate build using the same capture, geometry and settings.
PA_BENCH_REF=/dev/shm/qsa-a.f32 ./candidate-build/hip_pa_bench \
  /dev/shm/swift-qsa.capture 5 --layer 3 --end-position 247998 --kv q4_0 --require-exact
```

The reference output and its `.scope` sidecar must travel together for
`--require-exact`; a mismatched fixture or missing sidecar is rejected.
Only use `--require-exact` for an intended bit-exact change; otherwise inspect
the numeric difference according to the original contract. No capture or
reference is reused for end-to-end qualification. Do not run competing CPU,
GPU or storage workloads during measurement. A rejected screen is diagnostic
until its reason is understood; never discard a viable method merely because
a synthetic workload was not representative.

**Final adoption.** Choose fresh matched E2E comparisons representative of
the change and its intended use, with the applicable committed throughput,
Needle, KLD, memory/zero-swap and stability gates. If a change touches
Prefill, measure the affected Prefill from scratch. Do not infer results for
unmeasured workloads or different binaries. Input length is an experiment
parameter, not a fixed rule; report the actual token count separately from
allocated capacity. For example, specify `--long-prompt-tokens 247999
--max-context 262144` with the matching token file to reproduce the Wave 4F
input length. The suite verifies that requested count and retains the original
repetitions/quality pairs. The
[bilingual Needle generator](../tools/bilingual_needle_512k_suite.py) now
accepts estimated 64K as well as 256K/512K prompts. Its generated-only
output is UNMEASURED; even a provided answer's 3/3 text score is not a
physical inference receipt. Verify actual tokenizer count and the generated
response from the full prompt, not a prompt echo.

#### Exercise the context ceiling, not merely the arena cap

Without `--long-at-cap`, changing `--max-context` allocates a larger
context budget but **does not increase** the normal 32,768-token input.
To exercise the actual 1M boundary, use `--plain-vs-spec --long-at-cap`
and replace the length/path arguments in `args`. Use a new output directory:

```bash
# Keep the other common and matched-dispatch arguments as above,
# but REPLACE --long, --max-context and --out; don't repeat flags.
--long /data/prompts/1m-minus-8k.ids --max-context 1048576 \
--long-at-cap --long-max-new 8192 --out results/swift-context-1m
```

The runner requires **1,040,384 untrimmed input IDs + 8,192 actual committed
output IDs** in the 1M case. The companion shorter continuation uses that
same prompt and exactly 2,048 output IDs. Both budgets have a separate
untraced and traced comparison. Optionally test 32,768 or 131,072 output
IDs with an accordingly shorter input (1,015,808 or 917,504 IDs). The
8K/32K/128K budget choices do not infer missing higher-budget cases.
Prepare long documents with content appropriate to the workload; the
harness will not pad, recycle cached prefixes, or validate accuracy from
the token count. Keep full output parity and the existing short KLD and
spill gates. For the long-context cases in `--long-at-cap`, engine stdout
is captured in private `/dev/shm` scratch rather than the results filesystem.
Each prompt echo is still compared **ID for ID** before the retained log
replaces it with a count and SHA-256 receipt; a mismatch still fails the run.
Output IDs, traces, stderr, and raw-captured vs retained stdout byte counters
are kept. The shorter JA/code/8K control logs are unchanged. Ensure tmpfs
space for one engine stdout and the existing short verification dumps.
A synthetic 1M-boundary replay (1,040,384 input + 8,192 output IDs, 32 long
child launches, including separate quality runs) captured 218,479,481 stdout
bytes and retained 333,049. This is a log-volume check, not a GPU result or
a physical disk-write measurement.

The actual trunk must identify qwen4exp and declare at least the requested
`qwen4exp.context_length`. An active GGUF or runtime RoPE extension, or
an original context shorter than the target, blocks the native-context
claim. The measured report adds exact observed input/output counts; the
dry-run report only validates the plan and metadata. Exact length and
matching greedy tokens do not establish 1M retrieval or reasoning
quality, stability, throughput, or whether that context fits the stock
memory budget. This mode only tests the same resident INT8 KV route;
it cannot silently fall back to streaming/cold KV. Native timing runs
may exceed the existing 30-minute per-process timeout on slower paths.

### Comparing two revisions instead of two settings

Build the two native `q4_lite` executables separately using matching CMake
options, compiler, ROCm runtime and tuning data. Keep both source SHAs and
build logs. Both versions must emit the required native, speculative, expert
I/O and LOGS evidence. Never infer a missing counter from the other build.
Using `common` above, substitute this contrast for the guard example:

```bash
args=("${common[@]}" --binary "$PWD/build-before/strata"
      --candidate-binary "$PWD/build-after/strata" --out results/swift-builds)
python3 tools/bench_swift_long.py "${args[@]}" --dry-run > swift-builds-plan.json
python3 tools/bench_swift_long.py "${args[@]}" --require-plan swift-builds-plan.json
```

Here A is `--binary`, B is `--candidate-binary`. The suite rejects identical
executable bytes, including copies and aliases, and forbids combining this
contrast with `--arm`. Apart from the executable and per-run dump/trace
destinations, the arguments and controlled environment are identical. This
compares whole builds. Executable hashes don't identify shared libraries,
prove a source revision, or establish that a particular kernel ran.

In binary mode `input_sha256` covers both executables and **every** listed
input, including the three prompts, all four MTP files and the entire PLE.
The existing packer sidecar checks still apply. `--require-plan` is optional
and only for live binary runs. It rebuilds the dry-run JSON and rejects drift
in those hashes, commands, controlled environment, GPU visibility filters,
cap, budgets or repeats before starting either engine. It never runs commands
from the file. Keep the preview outside the fresh output directory.

The default display cap is 15360 MiB. Optionally add `--vram-profile auto`
to both invocations for the existing conservative headless probe. Dry-run
validates files and prints commands without launching the engine. Like the
single-case tool, it hashes many GiB of input outside the timed intervals;
a separate live invocation rechecks them. Within one suite the runner reuses
verified hashes only for unchanged stamps (device, inode, size, mtime and
ctime). The suite checks all three prompts and executables before and after
each process. Single-build switch mode still omits full hashing of the
separate PLE and large MTP files. Retain the upstream checksums.

### What is timed

| Role | Exact generated IDs | Instrumentation |
|---|---:|---|
| Distinct JA and code prompts, each 2–2048 IDs | 256 each | untraced |
| Same 32,768-ID prompt | 2,048 | untraced, then separately traced |
| Same 32,768-ID prompt | 8,192 | untraced, then separately traced |

Choose prompts that naturally sustain the requested lengths. All launches use
`--stop-eos` and greedy sampling. EOS, including on the last token, is rejected;
a short answer is not a faster 8K sample. Default `--workload thinking` requires
the long prompt to end in the Qwen4 assistant opening `<think>` (IDs 248045,
74455, 198, 248068; optionally one more 198). A new turn or another
`<think>` / `</think>` marker in the continuation blocks this run. This verifies token markers,
not semantic reasoning. For ordinary long output, use `--workload generation`
and a fresh directory; do not label that result a thinking benchmark. JA/code
labels and prompt representativeness are the operator's responsibility.

Six cases each run a separate untimed quality pair plus at least three timed
pairs (AB, BA, AB by default): **48 fresh processes**, not concurrent.
For a balanced run use `--repeats 4` on both commands (two complete ABBA
blocks per case, **60 fresh processes**). Use a new directory for each run.
Eight committed positions per quality pair must meet KL(A || B) ≤ 0.006.
Temporary binary logits live in a private `/dev/shm` directory and are released
before timed runs. Use Linux tmpfs with at least 72 MiB free for both dumps and no swap.
Normal reports, traces and logs (including prompt/output IDs) are retained.
Timed IDs must match in full across arms, repetitions and tracing modes.
The 2K continuation must equal the prefix of the 8K output. The native pack
and PLE banners, speculative counters, swap and measured expert file counters
are required. Deliberate direct PLE reads are not expert spill.

Each sample starts a **fresh engine process**, not a request in a warm
server. It is also **not** a storage-cold measurement: hashing, the quality
pair and previous processes can warm the Linux page cache. The working set
can exceed RAM, so fully cached reads aren't guaranteed either. No system
caches are dropped. Neither `process_seconds` nor the system-wide major-fault
delta isolates startup cost or proves cache residency.

## Reading `suite.json`

Exit 0 means the requested plan or measurement completed, not a speed win.
Missing required evidence or contradictory measurements abort without publishing a new
`suite.json`; inspect the case logs and use a new directory when retrying.
Each case retains the single-runner `report.json`. The suite file includes
raw A and B samples, adjacent-pair B/A ratios, medians and ranges.
`binary_sha256_by_side` identifies A and B (`binary_sha256` is A for
compatibility); `verified_dry_run_sha256` identifies the pinned preview
when supplied. Each case report binds every launch to its executable and
output-ID digest. `quality_kl` contains six eight-position checks, not
logits from timed runs or evidence about the tail's KL.

Live `runtime` records the host OS, kernel, machine architecture, Python
version and, when printed, the native GPU banner. The banner must identify
visible HIP device 0 as Radeon RX 7800 XT (gfx1101) and remain the same,
including architecture suffixes. It is self-reported, not proof of the
physical board or its clock settings. Linux's native CLI does not identify
the linked HIP version; `hip_version` stays null. The case report's
`Linux-ROCm10.2-...` profile is a **preset**, not a runtime probe.
Absent GPU or inner-prefill diagnostics throughout a suite are flagged
in `screen.missing_native_diagnostics` rather than imputed. Mixed coverage,
duplicate entries or inconsistent counter values stop the comparison.

* **Untraced**: compare `process_seconds` (launch through exit, including model
  setup, I/O, shutdown and host wait overhead), `prefill_ms` and prefill tok/s
  (prompt length minus one, including any refill of lent expert slots),
  `ttft_ms` (engine timer after setup through first verification),
  and `decode_ms` and decode tok/s (all output tokens, including the first
  round). These overlap. Do not add TTFT to decode time. No launch-to-ready
  or client first-byte timestamp is available.
* **Inner prefill**: stderr's `PrefillStats::ms_total` covers the batched
  prompt path through stream synchronization, before the refill. Its
  `inner_prefill_ms`, `inner_prefill_tok_s` and `prefill_chunks` describe
  **all** chunks together, not a kernel timer or a separate request.
  `screen.prefill_direction_changed` flags cases where the paired median
  directions of the inner duration (if available), enclosing prefill
  duration and TTFT do not all agree. Faster chunks need not shorten TTFT.
* **Traced**: the native `STRATA_SPEC_TRACE` in `engine/src/program/generate.cpp`
  gives round durations, not token timestamps. Token 1 is absent. Charge each
  later verification/commit/draft round to its actual emitted burst, crossing
  nominal 1024-token boundaries intact. At the final cap, count emitted IDs
  only, but charge the whole round. Read `first_token`, `last_token`, tokens,
  rounds and `round_ms` for the exact spans. Each case report retains
  integer `round_us` totals of the **printed** durations; rates use those
  sums so equal microsecond totals cannot disagree from accumulation order.
  This does not recover sub-microsecond precision. Check `tokens_per_round` and
  `ms_per_round` to distinguish smaller bursts from more time per round;
  their ratio times 1,000 gives that sample's tok/s, not necessarily the
  ratio of the medians. Per-bin tok/s and the aggregate
  `post_first_round_tok_s` exclude between-round work and are diagnostic, not
  wall-clock rates. `last_over_first_bin` below 1 indicates tail slowdown.
* **Screen**: `untraced_regressions` flags each of the four original durations
  (process, enclosing prefill, TTFT, decode) with median paired
  B/A > 1 independently, including separate JA and code checks. `trace_slowdowns`
  lists individual nominal bin endpoints with median paired B/A tok/s < 1.
  This strict zero-tolerance screen does not test statistical significance.
  Review all raw pairs, especially for short timings or different burst spans.

### Is the difference repeatable?

1. Inspect `paired_B_over_A` for each duration and bin. A ratio below 1 means
   **less time** for a duration, **less throughput** for tok/s. `mad` is
   the median absolute deviation of the raw ratios, unscaled. `order_medians`
   splits AB from BA (both still B/A). `abba_geomeans` gives the geometric
   mean of each consecutive AB and BA ratio, excluding any final unmatched
   pair (`unblocked_pairs`). The original median and screen still use **all**
   pairs. Example: 0.80, 1.25, 0.80 has median 0.80 and MAD 0, but the
   complete ABBA block gives 1.00. Do not assume a repeatable 20% gain.
2. `screen.mixed_pairs` lists timings and bins with ratios on **both**
   sides of 1. `order_disagreement` lists differing AB/BA median directions
   (below, equal, above). These warnings do not erase observed regressions.
   Retry with balanced orders and check clock and thermal state before
   crediting a marginal difference. No confidence bound is implied.
3. For each long case, `trace.comparison` keeps traced `decode_ms` and
   `process_seconds` alongside `traced_over_untraced_medians`: the ratio
   of those batches' medians for A, B and the paired B/A contrast.
   `screen.trace_direction_changed` flags a change in the median B/A
   direction, including transitions to/from a tie. The batches ran at
   different times. Trace writes happen **outside** the round timer but
   inside process wall time. These differences include run-to-run variation
   and possible cache drift; they do not isolate tracing overhead. A bin
   slowdown alone does not prove the untraced run slowed down.

An arm can still bypass a kernel. Confirm target dispatch independently.
For traced runs, the suite checks each side against its own clean-run aggregate
work: verifier width, total rounds and offered/accepted drafts, accepted-length
histogram, native MTP/suffix accounting, and prefill chunk count when available.
The trace must also reproduce the native aggregate reported by the same child.
Identical output token IDs alone are not enough to approve a trace comparison.
A separate `profile_swift_qsa.py` replay also requires those saved controls
and repeats both checks against the profiled child. This does not infer exact
round order in the untraced run.

### Independent task and serving gates

Use saved matched reports from the 18-task harness to gate Japanese quality,
Python correctness, and reasoning separately from inference speed:

```sh
python3 tools/task_quality_harness.py --compare-reports baseline.json candidate.json --require-quality-gate
```

This offline check does not contact either server or execute model output. It
requires complete scoring receipts, a passing baseline task in each domain,
no task regression, no Japanese hard leak or score drop, and no reduction in
passing Python subtests. Ordinary `--compare-reports` remains diagnostic.

The separate `quality_gate_runner.py capture/compare` checks fixed-prompt,
no-thinking greedy output and compares aligned top-20 distributions only. It
requires a fresh schema-2 capture with matching model, prompt suite, and
generation budget. An incomplete or truncated answer and missing top-logprob
rows cannot count as zero divergence. This is **not** full-vocabulary KLD or a
test of generated code. Its `needle` command requires exact standalone answers
and a reported prompt-token count at least as large as each requested target.
The selected server needs room above that prompt length for generation; the
filler proportions are approximate, not tokenized location receipts.

The screen does not establish corpus KLD, Needle 3/3, result quality, stability,
peak RAM/VRAM, absence of KFD eviction, or physical disk I/O. These need
independent evidence before adoption.

Hardware-free synthetic native subprocess and negative tests:

```bash
python3 -B -m unittest discover -s tests -p 'test_bench_swift_long.py' -v
python3 -B -m unittest tools.test_bench_swift_q4lite tools.test_capture_swift_profile
```
