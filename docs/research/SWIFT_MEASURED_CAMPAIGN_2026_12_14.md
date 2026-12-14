# Swift measured optimization campaign (phase 1)

Goal: make the existing Swift A/B evidence actionable without duplicating the
existing autotuners, profiler, or benchmark ledger. Keep production kernel
defaults unchanged until real hardware confirms an improvement.

## Use

Run the same arm, binary, model pack, profile, draft vocabulary (95,324 IDs),
context capacity and options on separate Japanese, code and long-context
prompts using [the Swift A/B protocol](../SWIFT_Q4LITE_AB.md).
Use three or more timed pairs and 256 generated tokens. Run the long-context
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
(prefill + decode), no median regression above 3% in prefill, decode, TTFT
or total latency in any case, and every total-latency pair must improve.
A missing gate, nonfinite input, inconsistent configuration, duplicate
prompt, nonzero swap or KLD above 0.006 blocks screening. Different arms
have different controls; never treat their relative gains as a stock
baseline leaderboard.

Limitations: the existing report records size/mtime rather than full
hashes for large weight files. Case labels and needle evidence are supplied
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
