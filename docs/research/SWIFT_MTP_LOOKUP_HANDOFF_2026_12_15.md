# Native Swift: replace the discarded neural draft with K/V upkeep

Baseline: `ab3bbb6d`. Opt-in on Linux/HIP with
`STRATA_MTP_LOOKUP_HANDOFF=1`. This is an implementation for native
single-device serial generate and GEN, not the alternate Q4 .strata engine.
No physical performance or quality gate has been run.

## Work removed and state ownership

In the baseline, the target window commits its accepted prefix, then MTP
makes a whole chain. The next iteration may use an indexed suffix instead,
discarding even the expensive head results. DFlash2 already has a separate
likelihood-based deferral; the MTP equivalent is not wired through its loop.

With this arm, the committed suffix history is probed at the boundary where
the next MTP chain would otherwise start. Require an indexed witness of at
least eight tokens and a real, unpadded proposal that fits the next context
and whose width (chosen by the existing DraftPolicy) is no smaller than
the MTP width. A miss goes through the ordinary producer and reuses the
probe without searching twice. If a bypass verifies only the root, suspend
it until a regular MTP-backed lookup actually accepts at least one proposal.
This is protection against repeated bad bypasses, not a throughput guarantee.

On a hit, the existing MTP front projects and appends K/V for exactly the
committed target rows using their verified residuals and emitted successor
IDs. Wide accepted windows keep the same front-pass shapes as draft_long:
the leading batches and a one-row final pass. Drain the earlier MTP tail
before overwriting mapped inputs, and complete this upkeep before those
buffers can be reused. Do not append provisional suffix K/V. Publish the
lookup only after success. The next window still verifies every retained
token; a rejection cannot publish the speculative suffix or its state.
The last emitted ID is the next pending input, not a committed input row.
Bound CLI keeps by EOS/output limit for this arm; GEN uses its existing
EOS/hold/STOP path. PLE read-ahead names the pending anchor and the actual
lookup tokens, not the discarded MTP guesses. If a GEN actually used a
bypass and will retain its conversation, update its final accepted MTP
K/V even though EOS or length leaves no next draft. A STOP that discards
the whole window does not publish K/V for that window.

For spec3, each bypass removes both full MTP tails (attention after K/V,
FFN, head, and selection) and the second step's front. It retains the
committed span's front, target verify, and commit. For a 95,324-row,
2048-column Q4_0 MTP head this means **219,626,496 logical head-weight
bytes** not requested by those two projections, not measured GDDR6
traffic. Do not apply the old whole MTP interval as a savings estimate.

This toggles the proposal source; it can change verify batch shapes and
timing-dependent policy updates. It's exact greedy at the algorithm
level, not a claim of bitwise equality between physical GPU executions
of different shapes. The target may differ near ties if GPU kernels do
not have shape parity. The arm is off by default; no probabilistic or
coupled proposals, phase temperature, DFlash2, chain lookup, multi-device,
batch/pipeline, confidence/depth/cost exploration, or capture/forcing
diagnostics are added to it. Check grafting/cached continuation on a real
engine before wider adoption.

## CPU evidence

The 768-case native-core mock tests every first mismatch depth, all
accepted, output caps, EOS in a wider accepted window, STOP between
verify and commit, and re-entry into the full neural draft after lookup.
The eligibility tests also cover failed K/V upkeep, padding, numeric-source
exclusion, capacity and the rejected-witness guard. They do not execute
HIP graphs. Both affected C++ translation units generated q4_lite host
objects with Clang 19 HIP targeting gfx1101 and ROCm 7.1 headers.

Replay below uses historical benchy IDs (not actual Swift rollout) and a
synthetic, position-seeded MTP with roughly 70% correct individual
guesses. The baseline is the same fixed-cost width-3 MTP plus lookup, up
to width 5, using each index in turn. Counts sum 20 seeds, not samples
of GPU elapsed time. The final two controls use synthetic IDs at 32K
input + 8K output; the copy case deliberately repeats input.

| Test | Index | Target rounds, off→on | Full neural rounds, off→on |
|---|---|---:|---:|
| Short continuation | standard / AutoSAM / Shelf | 113→113 each | 93→93 each |
| Historical long continuation | standard | 9,998→10,010 | 9,978→9,913 |
| Historical long continuation | AutoSAM | 9,977→9,990 | 9,957→9,899 |
| Historical long continuation | Shelf | 9,999→10,010 | 9,979→9,913 |
| Historical copy | standard | 4,011→3,040 | 3,991→187 |
| Historical copy | AutoSAM | 4,037→3,032 | 4,017→177 |
| Historical copy | Shelf | 3,947→2,962 | 3,927→62 |
| 32K + 8K novel | all three | 75,022→75,022 each | 75,002→75,002 each |
| 32K + 8K exact copy | standard | 43,127→32,820 | 43,107→62 |
| 32K + 8K exact copy | AutoSAM | 44,727→34,390 | 44,707→2,858 |
| 32K + 8K exact copy | Shelf | 43,458→33,094 | 43,438→545 |

The additional target rounds on non-copy historical IDs are a cost, not
proof of a win. E.g. standard had 77 bypasses, 24 rejecting immediately.
No throughput extrapolation from those counts.

```sh
g++ -std=c++17 -O1 -g -Iengine/include -Wall -Wextra -Werror \
    -fsanitize=address,undefined -fno-omit-frame-pointer \
    engine/tests/native_core_review_test.cpp -o /tmp/native_core_review
UBSAN_OPTIONS=halt_on_error=1 /tmp/native_core_review

g++ -std=c++20 -O2 -Iengine/include engine/tests/spec_lookup_handoff_replay.cpp \
    engine/src/spec/{draft_policy,suffix_drafter,draft_source}.cpp -o /tmp/lookup_replay
/tmp/lookup_replay docs/bench-results/2026-10-07-community-arc-b65-v01402/benchy-{short,long}.ids
```

## Physical acceptance

Use the same native Swift binary, model/sidecar hashes, resident budgets,
MTP, greedy sampler, lookup index and prompt IDs for OFF/ON runs. Keep
JA/code controls and the same 32K + 2K/8K continuations and copy/edit cases.
Confirm **positive** stderr `strata MTP lookup: N neural rounds bypassed`
for a candidate meant to exercise the arm, not merely the setting. Record
exact output IDs, full/zero/partial accepts, committed-suffix continuation
parity across STOP and EOS, RR/TTFT, verify/commit/draft GPU phases and
spill. Run both steady-state and cold admissions; the optional K/V-only
graph may need capture on its first use. A copy-only win is not evidence
that novel long thinking, overall quality, or the first-goal rates improved.
