# Where 8–16 accepted rows can come from in native Swift

Baseline for this change: `00537b9`. The 1,000 tok/s first goal is
unchanged. This change makes a case already supported by the wide verifier
reachable from more **real** proposals. No default or quality gate changes.

## Caps are not candidate depth

| Path | Actual bound |
|---|---|
| Ordinary MTP | Loads at most 8 rows (`generate.cpp`'s `mtp_t` and `MtpDrafter::load`). `draft()` has at most `max_t - 1` outputs, further bounded by request limit/confidence, context and hardware state. With `--spec 3`, it normally supplies 2 candidates, not 7. |
| DFlash2 | The compiled block is one anchor + 7 masks (`dflash2.hpp::kRows` and `kDrafts`). Turning up the verifier cap does not add trained draft positions. No longer neural block was established for the tested Swift assets. |
| Direct suffix | Default `--spec 3` + suffix enables up to 5 verifier rows. Explicit `--lookup-max-t 16` can take 15 real proposal IDs from a witnessed repeat. These are conditional on content, not 15 free candidates for novel prose. |
| MTP plus chained suffix | The existing chain asks what follows the actual MTP tokens in history. The old parser discarded every requested tail token after 7. With two MTP candidates it topped out at 10 rows even if a 16-row verifier and a real 13-token suffix were available. |
| Batch or speculative pipeline | Different slot/handoff limits. A batch of 16 does not mean one chain of 16; widening those paths is not exercised here. |

The ordinary HIP build is 16 rows. `Verifier::run` checks both its
allocated width and remaining K/V cells. Its PLE request array is
`kVerifyLongT * PLE_N_HEADS`; PLE gather handles the actual T, and its
history snapshots are T rows in `verify_init.inl`. The long verifier's
GDN commit and PLE history restoration keep the accepted prefix. An
8-row build can divide certain long **lookup** windows into two groups;
that is not a larger MTP. This new chain arm deliberately excludes the
8-row, multi-stage, pipeline, batch, DFlash2 and sampled configurations.
Allocation, KV layout, continuous output quality and up-to-16 actual
graph execution must still be checked on the device.

## Experiment

Use native greedy single-device CLI or serial GEN on a wide Linux/HIP
build. Explicitly request e.g. `--spec 3 --suffix-draft 3
--lookup-max-t 16 --lookup-chain 13` versus `--lookup-chain 7`, fixed
model/MTP and otherwise identical settings. The source/width policy
still decides what to verify. Without an explicit size list the policy
considers widths 1–5 and 16 in this setup, not every width 6–15; set an
identical `--lookup-sizes` on both sides if sweeping intermediate
widths. Never use a sweep or learning filler as evidence of useful depth.

The extension never invents a neural prefix to fill a wider graph. Use
the MTP's actual produced count (not the zero-filled array tail), ask
the existing indexed source for no more IDs than fit, and commit only
accepted rows. The CLI arm also bounds its commit at EOS/output budget. A cached GEN
that actually used a wider chain completes the final committed MTP K/V
without computing another head; a discarded STOP window is not updated.
If the suffix is absent, the option doesn't generate extra neural rows.
The stderr line `strata wide lookup chain: ... max_T=...
extra_offered=... extra_committed=...` only counts genuine chains that
pass the former seven-token tail cap, after graph narrowing. Nonzero
`extra_committed`, not just max T, establishes that the new route
retained useful candidates. It does not establish a speedup.

## Host differential replay

The companion replay fixture has no plain suffix: only one committed ID
matches. Adding the two MTP IDs makes a real three-token witness in the
actual suffix index. With identical DraftPolicy priors and synthetic
fixed costs, old/new return 7/13 consecutive lookup IDs, which select
10/16 verifier rows. The fixture injects the first rejection at every
depth, crosses this with 16 limits and 4 EOS choices, and checks every
kept row and emitted ID (1,664 cases). It does not rely on filler,
forced target output on an invalid prefix, or GPU timing. The ordinary
handoff replay prints identical prior fixture rows. The core test
compares legacy budget arithmetic over 23,104 tuples and records useful
depth only after the former tail cap. Build the replay as in
[the previous handoff report](SWIFT_MTP_LOOKUP_HANDOFF_2026_12_15.md).

The full-accept result is an opportunity for repeating text, not Swift
acceptance evidence. Using the architecture plan's **conditional**
width-16 model (7.016 GB/round, 80% of 624 GB/s, +2.5 ms), even all 16
tokens give only about 967 tok/s; independent p=0.90 gives about 492.
The same utilization and overhead would need ≤6.739 GB/round even
with full acceptance. Real progress toward 1,000 needs reduced
critical-path work and better acceptance in addition to width.
