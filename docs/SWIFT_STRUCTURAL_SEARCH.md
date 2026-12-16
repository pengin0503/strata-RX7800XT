# Swift: search over dataflow, not kernel knobs

`tools/swift_structural_search.py` chooses **which A/B measurements to run
next**. It does not choose production defaults or extrapolate from CPU
fixtures. The fixed [architecture targets](research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)
are unchanged. The experiment is about **committed T=3 speculative decode**.
It cannot establish true T=1 speed, 1M capacity, a task-quality improvement,
or 24-hour stability. Session 3's historical 156.06 code / 127.67 JA tok/s
are not current controls.

| Isolated contrast | Structural change the marker must witness |
|---|---|
| `fetch-rebase` | Publish resolved expert pointers during staged fetch instead of launching rebase separately. Positive PCIe work on both sides; no claim of smaller PCIe payload. |
| `mmvf-index-kq` | Joint K/Q indexer projection. A T=1 marker alone does not qualify a T=3 run. |
| `gdn-commit-factors` | Commit from recorded recurrent factors, with positive multi-row commit counts on B. |
| `mtp-direct-rows` | Borrow verifier residuals and avoid staging, with a completed direct draft. |

Each B changes **one** switch relative to its own A. Common prerequisites
can differ between contrasts. Do not rank their absolute timings against
each other. No widening, stacked flags, power changes or confidence claim.

## Run on the target

Use the native Linux q4_lite build, an idle RX 7800 XT, unchanged power and
display settings, no swap, Python 3.10+ and the terminal tokenizer's `regex`
dependency. Supply the [full in-place receipt and matching Swift assets](SWIFT_Q4LITE_AB.md#repeat-the-measured-layout-swift-heretic-comparison).
Use the [ledger's three-city Needle](RX7800XT_MEASURED_LEDGER.md) with
32,768 **input** IDs (32,767 prefilled positions), not another Needle with
a different answer key. Use distinct Japanese and code tasks that can
sustain 256 tokens each. Use a separate 8,192-ID fresh input and 32,768-ID
thinking prompt ending with an open Qwen4 assistant thinking turn.
No repeated, padded or shortened workload should substitute for a real task.

```bash
# Set the shell variables below to the same artifacts used for the receipt.
args=(--card "$card" --binary "$PWD/build-swift-gfx1101/strata"
  --native "$trunk" --pack "$pack" --ple "$ple" --mtp "$mtp"
  --vocab "$vocab" --profile "$profile" --receipt-root "$model_root"
  --inplace-receipt swift-measurement-inputs.json
  --ja ja.ids --code code.ids --fresh8 fresh8.ids
  --needle needle.ids --long thinking32.ids --out swift-search-run)
python3 tools/swift_structural_search.py "${args[@]}" > search-plan.json
# Review paths, wall controls, workload hashes, and upper budget before running.
python3 tools/swift_structural_search.py "${args[@]}" --run-plan search-plan.json
```

The default is display cap 15,360 MiB. Add `--vram-profile auto` to both
commands only for the existing verified headless selection. Use one or more
`--arm NAME` options in both commands to narrow the slate. Without them the
upper bound is **280** serial engine launches (4 contrasts × 7 cases ×
10 processes). For each invocation large files are hashed once before
timing; this is not a cold-storage test. On storage that benefits from two
simultaneous reads, add `--parallel-input-hash` to **both** commands.
Only native and PLE SHA-256 reads overlap; the worker joins before timing.
Serial reads remain the default. Changing the mode invalidates the preview.
The preview does not launch the engine or create results. The live run rebuilds rather than executes the
supplied preview, checking runner and asset digests, arm order, normalized
prompt IDs, vocabulary, caps, commands, controls and budgets. Only freshly
generated measurements are eligible, never imported summaries.

## Decision rules and evidence

Every case has an isolated quality pair then four alternating timed pairs
(AB, BA, AB, BA). Both arms run on HIP ordinal 0, checked against the named
DRM card and the native gfx1101 device log. Both use in-place Swift IQ3_XXS,
direct Q8_0 PLE, native Q4_K/Q4_K MTP, 95,324 draft IDs and the Session 3
controls at 40,960 context. The runner checks real placement, chunks,
proposals, accepted-depth histogram, exact output IDs and eight byte-exact
sampled logit rows (KLD 0). No shortening, ending thinking early, expert
file spill or system swap. Intentional PLE reads are separate. A missing
dispatch, corrupt measurement or changed pinned input **blocks** the
search rather than recording a performance loss. Timed children are
checked against the first as they finish; invalid evidence stops the run
immediately, leaving an incomplete report. Incomplete progress cannot be
used as a final verdict.

**Rejection only.** After a complete case (quality pair plus two ABBA
blocks), any slower B/A median in an untraced control is already a veto at
the second and final stages. Even arbitrarily large gains elsewhere cannot
undo it. Before launching more cases in the same stage, stop that contrast
as `pruned`, listing `stopped_after`, `slower_medians`, `repeated_harm` and
`skipped_cases`. Missing gains alone never trigger this shortcut. A pruned
contrast has **no result** for omitted cases, including retrieval. It is
not a quality failure or proof of a slowdown. No process is shared between
cases. A `retest` still needs all seven cases (70 launches).

| First veto, all earlier checks pass | Previous launches | Now |
|---|---:|---:|
| JA, >3% harm in every pair | 30 | 10 |
| JA, slower median only; no repeated harm through the short stage | 50 | 10 |
| Code, >3% harm in every pair | 30 | 20 |
| Fresh 8K, slower median | 50 | 40 |
| 32K + 8,192 untraced, slower median | 70 | 60 |

These are schedule counts, not GPU speedups. `engine_launches_saved` is
relative to the full preview, not relative to the previous scheduler.
Verify on CPU with `python3 -m unittest tests.test_swift_structural_search`.
The synthetic comparison covers 5⁵ × 2 timing/trace combinations and real
child-process fixtures, not real model throughput.

1. JA and code, plus retrieval. All eight timed Needle outputs must give
   exactly the three codes in order **before** the first EOS. A fixed 64-token
   retrieval buffer is used only for correctness, never as speed evidence.
   A latency harm exceeding 3% **in every pair** of any untraced control
   metric eliminates the arm, avoiding at least 40 launches. Neutral short cases
   remain eligible for long-context gains.
2. Fresh 8K + 256 and 32K thinking + 2,048. Keep only contrasts with an
   untraced decode wall improvement in all pairs of at least one case and
   B/A geometric mean ≤0.95 in **both** ABBA blocks of that case. A slower
   paired median for any case's decode wall, prefill, TTFT or process wall
   puts the arm on hold; a repeated harm still eliminates it. Either
   disposition here avoids at least 20 more launches. Holds reflect the fixed search
   budget, not proof that smaller gains or late-only effects cannot exist.
3. Survivors receive the same 32K input + 8,192 thinking tokens untraced
   and independently traced by 1K bins. Require exact common continuation
   prefixes. A slower traced median in any bin can block further testing,
   but a trace alone cannot qualify a candidate. `retest` means independent
   confirmation is warranted; it does not promote the path.

For a separate A/B, `--decode-wall-receipt` on `bench_swift_q4lite.py` or
`bench_swift_long.py` requests the same native clock on both sides. It
starts before the first verification round and includes the **existing**
final drain. `decode_wall_us`, `final_drain_us` and
`committed_per_wall_second` are separate from legacy `decode_ms` (sum of
round timers). TTFT overlaps the first round, so do not add it to decode.
The 8,192-input fresh case counts 8,191 prefill positions. Its wall timing
is a control here, not evidence of a 12,000 tok/s result.

Retain `plan.json`, final `search.json`, per-case reports and raw logs
privately (logs can contain prompts and output IDs). Use a fresh output
directory for each attempt. `progress.json` is diagnostic only. Keep the
independent held-out JA, code and reasoning tests, corpus KLD, long-context
retrieval, VRAM telemetry, no-spill and physical stability gates before
adoption. This screen does not measure card-wide VRAM peaks.
