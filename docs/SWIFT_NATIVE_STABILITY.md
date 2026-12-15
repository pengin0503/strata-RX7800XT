# Native Swift continuous-run stability evidence

The [first objective](research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)
includes at least 24 hours of stable inference. `bench_swift_stability.py`
runs a **single private local native engine** for that duration. It does not
reuse/drop into an existing server, restart on errors, change GPU settings,
create model copies, or certify absolute speed, 1M correctness or general
reasoning quality. Compare absolute speeds and late-token bins with
[the paired long benchmark](SWIFT_LONG_AB.md).

## Freeze the inputs and known answers

Use the same native Swift, expert pack and Q8 PLE assets as the paired
benchmark. Save known-good committed token IDs **from the independent
reference**, not the candidate under test. For deterministic greedy text,
reuse valid fixed native output lines from reference logs, stripping only the
`output  :` label. Prompt and expected files contain comma/whitespace-separated
integer IDs. Paths below are relative to the manifest.

```json
{
  "ja": {"prompt": "ja.ids", "expected": "ja-256-reference.ids"},
  "code": {"prompt": "code.ids", "expected": "code-256-reference.ids"},
  "prefill_8k": {"prompt": "prefill-8192.ids", "expected": "prefill-256-reference.ids"},
  "long": {"prompt": "thinking-32768.ids", "expected": "thinking-8192-reference.ids"}
}
```

Both short prompts must contain 2–2,048 IDs, the prefill prompt exactly 8,192,
and the long prompt at least 32,768. The long continuation is exactly 8,192
IDs; other cases generate 256. Choose references that do not hit EOS within
those budgets. The default serve context is 40,968: the native serve interface
reserves eight cells, separate from the single-shot context-ceiling suite.
The unchanged model context objective is not inferred from this reservation.

```sh
python3 tools/bench_swift_stability.py \
    --binary ./build-swift/strata --native /models/Swift-Qwen4.gguf \
    --pack /models/swift-pack --ple /models/Qwen4-35B-A3B-PLE-Q8_0.gguf \
    --mtp /models/mtp-rt-q4 --vocab /models/draft-ja-code.i32 \
    --profile /models/swift-experts.txt --expert-cache-slots 4000 \
    --card card1 --vram-profile auto --workload /data/swift-soak.json \
    --mode spec --out /data/results/swift-spec-soak
```

Without `--run` this hashes and validates files, prints a plan, and creates no
result directory or GPU process. Run only in an exclusive physical RX 7800 XT
test window. Add `--run` to start; use a new output directory and
`--mode plain` for the non-speculative run. The cache slot example is not a
memory recommendation. Choose the matched per-layer slot count from the
paired benchmark. Both modes explicitly disable prompt reuse, conversation
parking/spill, and adaptive residency. The selected physical HIP ordinal,
actual expert allocation/fill and RAM complement must match preflight.

## Read the result

- Every committed ID and native `DONE` record must match each known-answer
  workload. Counted prefill expert file bytes, decode file reads and system
  swap must be zero. RAM → GPU copies are recorded separately and are not
  called SSD reads. Accounted engine storage writes after readiness must not
  change; deliberate PLE reads are independent. Use a newly rebuilt binary:
  `DONE prefill_expert_bytes=` is a required appended receipt. Older server
  clients still parse the previous positional fields.
- A bounded native pipe avoids hanging while sending a long prompt or waiting
  for a token. Each request has a separately configurable deadline
  (`--timeout`, default two hours). A failing or timed-out child never produces
  a success report. Journaled completed cycles and a bounded diagnostic tail
  survive a failure; raw model text is not appended repeatedly.
- `cycles.jsonl` records per-case timings and counts; sensor samples are taken
  at request boundaries and at intervals of about five seconds during work.
  Engine RSS, board-wide VRAM, edge temperature and board-power samples are
  summarized. These are **samples**, not allocator leak proofs, total-system
  electricity measurements, or transient peaks. Use an otherwise idle GPU.
- Skip the first cycle as warmup. Compare every later four-cycle window with
  the first four measured cycles; report sampled RSS/VRAM growth and per-case
  median prefill/decode slowdowns. Thresholds are stability-screen tolerances,
  not a change to any first objective. A pass depends on continuous time with
  no restart, full fixture coverage and genuine proposals in both sampled
  windows for speculative mode. Inference output parity on these canaries is
  not broader held-out quality.

Dot verification is limited to a **synthetic native-protocol child** and
hardware-free/compile checks. It has not run this 24-hour workload on the
physical card.
