# Swift: short controls and sustained decoding

This native single-request timing screen has **not been measured on a physical
RX 7800 XT**. It is not a serving record, a new default, or a gate for adoption.
It uses the [Swift A/B assets and individual contrasts](SWIFT_Q4LITE_AB.md);
it neither consumes nor rewrites campaign records. Run one contrast at a time on
an idle machine, keeping clocks, power, GPU visibility and display state fixed.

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
Missing, malformed or contradictory evidence aborts without publishing a new
`suite.json`; inspect the case logs and use a new directory when retrying.
Each case retains the single-runner `report.json`. The suite file includes
raw A and B samples, adjacent-pair B/A ratios, medians and ranges.
`binary_sha256_by_side` identifies A and B (`binary_sha256` is A for
compatibility); `verified_dry_run_sha256` identifies the pinned preview
when supplied. Each case report binds every launch to its executable and
output-ID digest. `quality_kl` contains six eight-position checks, not
logits from timed runs or evidence about the tail's KL.

* **Untraced**: compare `process_seconds` (launch through exit, including model
  setup, I/O, shutdown and host wait overhead), `prefill_ms` and prefill tok/s
  (prompt length minus one), `ttft_ms` (engine timer through first verification),
  and `decode_ms` and decode tok/s (all output tokens, including the first
  round). These overlap. Do not add TTFT to decode time. Neither TTFT nor
  process wall time is a direct measurement of first byte at a serving client.
* **Traced**: the native `STRATA_SPEC_TRACE` in `engine/src/program/generate.cpp`
  gives round durations, not token timestamps. Token 1 is absent. Charge each
  later verification/commit/draft round to its actual emitted burst, crossing
  nominal 1024-token boundaries intact. At the final cap, count emitted IDs
  only, but charge the whole round. Read `first_token`, `last_token`, tokens,
  rounds and `round_ms` for the exact spans. Per-bin tok/s and the aggregate
  `post_first_round_tok_s` exclude between-round work and are diagnostic, not
  wall-clock rates. `last_over_first_bin` below 1 indicates tail slowdown.
* **Screen**: `untraced_regressions` flags each duration with median paired
  B/A > 1 independently, including separate JA and code checks. `trace_slowdowns`
  lists individual nominal bin endpoints with median paired B/A tok/s < 1.
  This strict zero-tolerance screen does not test statistical significance.
  Review all raw pairs, especially for short timings or different burst spans.

An arm can still bypass a kernel. Confirm target dispatch independently.
The screen does not establish corpus KLD, Needle 3/3, result quality, stability,
peak RAM/VRAM, absence of KFD eviction, or physical disk I/O. These need
independent evidence before adoption.

Hardware-free synthetic native subprocess and negative tests:

```bash
python3 -B -m unittest discover -s tests -p 'test_bench_swift_long.py' -v
python3 -B -m unittest tools.test_bench_swift_q4lite tools.test_capture_swift_profile
```
