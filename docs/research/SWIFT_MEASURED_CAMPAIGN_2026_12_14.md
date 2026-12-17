# Swift measured optimization campaign (phase 1)

Goal: make the existing Swift A/B evidence actionable without duplicating the
existing autotuners, profiler, or benchmark ledger. Keep production kernel
defaults unchanged until real hardware confirms an improvement.

## Use

Run the same arm, binary, model pack, profile, draft vocabulary (95,324 IDs),
context capacity and options on separate Japanese, code and long-context
prompts using [the Swift A/B protocol](../SWIFT_Q4LITE_AB.md).
Pass `--campaign-proof` to the individual A/B runner (the queue adds it).
Use three or more timed pairs and 256 generated tokens **without EOS**.
If the short retrieval answer ends early, do not count post-EOS work:
use a long task that requires sustained output and check retrieval separately,
or use the structural search's untimed 3-code retrieval gate. Run the long-context
needle check independently and supply the documented 3/3 evidence to the
existing A/B runner. A manually supplied needle count is not independently
verified by this tool. Short prompts must be 2–2048 tokens; long prompts
must be at least 32,511 tokens. Keep all assets in the same location.

```sh
python3 tools/swift_campaign.py --ja results/ja/report.json \
  --code results/code/report.json --needle results/needle/report.json
```

This reads reports only; no model loads, GPU changes, shell commands or
configuration writes. Exit codes: 0 candidate, 2 hold, 3 reject, 4 blocked.
The default policy (proposed, not a pre-existing requirement) is equal
weight per case, at least 5% mean reduction in median paired total latency
for **both** prefill + summed rounds and prefill + native decode wall
(including final drain), no median regression above 3% in prefill, either
decode or total metric, or TTFT in any case, and every total-latency pair
must improve on both clocks. TTFT overlaps decode; it is not added again.
A missing gate, nonfinite input, inconsistent configuration, duplicate
prompt, nonzero swap or KLD above 0.006 blocks screening. Different arms
have different controls; never treat their relative gains as a stock
baseline leaderboard.

The strict campaign format binds SHA-256 even for large PLE and MTP inputs,
GPU visibility, native RX 7800 XT diagnostics, drafter layout, full output
ID digests and quality prefixes. Reports without these receipts are blocked;
do not patch historical reports with inferred evidence. Swap counters must
stay fixed across cases as well as within each launch.

Limitations: case labels and needle evidence are supplied
by the operator. No independent validation of the profiler, external
engine benchmarks, peak memory, SSD reads, GPU power, or quality on an
unseen dataset is implied. Candidate is deliberately not promotion.
No real GPU measurements have been run as part of this change.

## Next stages

1. Use the existing ROCm verify-window profiler to identify critical-path
   time rather than summing overlapping kernel durations; collect actual
   bytes, accepted tokens/round, dispatch gaps and memory counter coverage.
2. Add serial, bounded experiment scheduling over the existing A/B arms,
   with durable rejection records keyed by model, engine revision and
   configuration. Never rerun a rejected experiment without a changed
   hypothesis and never silently stack winning arms.
3. Sweep MTP depth and draft-head designs against held-out JA/code and
   long-context prompts; retain target verification and compare full
   generation latency, not acceptance alone.
4. Evaluate layout/fusion changes, state reuse and storage-tier policy only
   where a measured bottleneck justifies them. Treat heterogeneous GPUs
   as separate devices with explicit transfer costs.

## Tests

```sh
python3 -m unittest discover -s tests -p 'test_swift_campaign.py' -v
```

The phase-one unit tests use synthetic report fixtures, not GPU evidence.
The existing Hardware-Free CI discovers tests under tests/.

## Kernel timeline analysis

The new read-only tool `tools/rocm_timeline_summary.py` consumes a rocprofv3
kernel dispatch CSV with Agent_Id, Kernel_Name, Start_Timestamp and
End_Timestamp columns (integer nanoseconds). Choose the GPU agent and a
measured verify window in the trace clock domain, excluding initialization.

```sh
python3 tools/rocm_timeline_summary.py --csv trace_kernel_trace.csv \
  --agent 1 --start-ns 1000000000 --end-ns 1020000000
```

The numbers and agent ID above are examples, not actual trace coordinates.
The interval union is kernel-covered wall time, overlap counts intervals with
at least two live dispatches, and exclusive time identifies each kernel's
sole-dispatch contribution. Sum of durations is retained separately. The
uncovered time is NOT proven host stall or GPU idle (copies and untraced work
may occur). This is a coverage diagnostic, not a full dependency critical path
or hardware utilization metric. Actual ROCm 10.2 trace ingestion remains to be
verified on the target machine. Four synthetic timeline unit tests are included.

## Phase 2: serial experiment queue

The Linux-only stdlib queue reuses the A/B runner, with no arbitrary shell
commands or runtime configuration writes. Create a manifest (paths relative
to the manifest, or absolute):

```json
{
  "assets": {
    "binary": "/data/build/strata",
    "pack": "/data/Swift/pack-trunk40",
    "native": "/data/Swift/trunk40.gguf",
    "ple": "/data/Qwen4-35B-A3B-PLE-Q8_0.gguf",
    "profile": "/data/Swift/expert-profile.bin",
    "mtp": "/data/Swift/mtp-rt-q4",
    "vocab": "/data/Swift/draft_vocab_ja_code_95k.bin"
  },
  "prompts": {"ja": "ja.ids", "code": "code.ids", "needle": "needle.ids"},
  "arms": ["guard", "dense-fusion"],
  "max_context": 32768,
  "repeats": 3,
  "vram_profile": "display"
}
```

```sh
python3 tools/swift_experiment_queue.py --root results/queue plan --manifest campaign.json --machine gfx1101-rocm10.2-stock-display
python3 tools/swift_experiment_queue.py --root results/queue run --manifest campaign.json --machine gfx1101-rocm10.2-stock-display --max-arms 2
```

For the current Swift single-shard in-place expert path, add top-level
`"inplace_receipt": "actual-assets.json"`, `"receipt_root": "."` and
`"mtp_expert_layout": "q4-k"` to the manifest (adjust paths and use the
actual MTP type). Paths are relative to the manifest. The receipt must be
the existing `inputs_sha256` manifest, not the experiment plan. Without
these fields the legacy packed Q4_0 controls remain available. For 32,768
input IDs plus 256 generated IDs set `"max_context": 40960` on every case.

Within one queue preflight, identical pinned STRP, draft vocabulary and
canonical prompt text are validated once; edited inputs stop the run.
Each live child revalidates independently. Queue logs retain the output IDs
but replace verified prompt echoes with a digest after capture on tmpfs.

Use the same queue root for all invocations on this GPU and never run other
GPU benchmarks concurrently. The machine label is operator-supplied and
must stay stable for identical hardware/driver/power settings. The queue
preflights all three cases using the native runner, verifies each measured
report against its preflight, and stops a new attempt at the first failed
quality/swap/timing check. It uses an exclusive root lock and atomically
written state. A completed, blocked or interrupted key is never rerun
automatically. The key includes runner hash, binary hash, asset metadata,
prompt file digests, commands, env and the machine label; path or revision
changes can create a new key, so this is exact experiment deduplication,
not semantic identification of all historical failed hypotheses. Historical
Markdown rejections still need operator review before listing an arm.
Interrupted processes with an unresolved running state block new runs;
after verifying that the engine really stopped, explicitly use
`ack-interrupted --key KEY --engine-stopped` with the same root.
An interrupt handled by the queue kills its child process group; a hard
kill or machine crash may leave an unresolved run.

A measured attempt remains pending-needle. Decode and inspect the outputs
of both arms using the existing independent needle procedure. Save an
evidence JSON file (replace the digest with the actual SHA-256 from the
attempt's state.json, and the counts with actual observations):

```json
{"report_sha256":"REPLACE_WITH_NEEDLE_REPORT_SHA256","A":3,"B":3,"total":3}
```

```sh
python3 tools/swift_experiment_queue.py --root results/queue finalize --key KEY --needle-evidence evidence.json
```

The original reports are not rewritten; their hashes must match the
recorded files. Both arms must pass 3/3, and the counts are operator
assertions, not independent automated grading. Candidate does not promote
settings. Failed or incomplete evidence is not counted as a win. A
single-contrast allowlist excludes privileged power changes, special files
and streamed-KV arms. No changes to model defaults or kernel code.

## Phase 3: isolate MTP verify width

The `spec-2` and `spec-4` A/B arms compare native width 3 with
width 2 or 4, respectively. Both sides disable suffix drafting
(`--suffix-draft 0`) because otherwise the runtime expands the lookup
window and the printed verify width is not the MTP width. Native IQ
requires `--spec >= 2`; width 1 is not a valid arm. These comparisons
are not versus the normal suffix-enabled baseline. The engine must
report the requested width, nonzero offered drafts, valid accepted
counts and internally consistent printed ratios. Per-run counts
and their timed medians are recorded alongside latency. Existing trace
bins assume width 3 and are intentionally disabled for these two arms.
No width is made the default. List these arms explicitly in the queue
manifest only after reviewing the historical ledger (some quantizations
have already rejected width 4). A winning arm still needs an independent
test with the normal suffix policy before promotion.

## Phase 4: measured Roofline (not static peak estimates)

The timeline CLI now emits a SHA-256 of the actual CSV bytes consumed.
Use an explicit agent and observation interval, then supply independently
measured, normalized device counters and calibrated rates for the same
workload, clock/power state and operation convention:

```sh
python3 tools/rocm_timeline_summary.py --csv trace.csv --agent AGENT --start-ns START --end-ns END > timeline.json
python3 tools/rocm_measured_roofline.py --trace timeline.json --counters counters.json --calibration calibration.json
```

The counter JSON must contain `agent`, `start_ns`, `end_ns`,
`trace_sha256`, `scope` equal to `full-window`, `source`,
`operation_kind`, `committed_tokens` and measured `dram_bytes`
(read plus write, not L2 traffic) and `operations`. Missing traffic or
operation counts yield an insufficient-evidence diagnosis. Zero counts
are rejected to prevent zero-read capture mistakes. The calibration JSON
requires `source`, the same `operation_kind`, `dram_bytes_per_s` and
`operations_per_s`. Use identical operation counting (e.g. two FLOPs per
FMA) and decimal units. The tool does not invent ROCm counter names or
assume an FP16 compute rate for mixed or quantized kernels.

Memory and compute utilization are relative to the supplied empirical
calibration. >=80% is a near-ceiling indicator; >105% indicates conflicting
calibration or scope. No numeric conditional throughput bound is reported
if either measured rate exceeds its calibration or evidence is incomplete.
The conditional bound uses max(bytes / rate, ops / rate), not a sum, and
assumes unchanged work. Kernel overlap and uncovered time are reported
separately; neither proves host stalls or causal critical paths.
No actual GPU counters or calibration values were captured in this PR.
