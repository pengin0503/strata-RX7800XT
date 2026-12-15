# Reuse the verifier's GDN factors at commit

Source baseline `c5021102`. **Implementation, host differential
tests and gfx1101 code generation; not physical latency or KLD.**
Opt-in, with the first-goal rates unchanged.

## What is removed

The native verifier already computes each row's normalized K, decay
`g` and FP32 `delta = (V - g * KᵀS) * beta`. Even the strongest retained
control, rolling commit with fused convolution-history update, recomputes
the dot product, cross-wave reduction, exponential and delta while
replaying the kept prefix. The new producer records its existing delta
and decay. Its commit reads the existing normalized K and applies
`fma(g, S, K * delta)` in the same temporal order, with the same
convolution-history ownership. It does not re-reduce the state. The
QSA, PLE and MTP graphs and the target sampler are unmodified.

At Swift's 30 GDN layers, 32 state heads and 128×128 FP32 matrix per head,
this removes **15,728,640 reduction FMAs per kept row** (31.46M for two,
47.19M for three). The state-update FMAs remain, as do the 60 MiB logical state read in
verify and the 60 MiB read plus 60 MiB write in commit.
The optional arena costs about 7.56 MiB at capacity 16. At T=3 the
producer writes about 1.42 MiB of unique factor data; the kept prefix
consumes only its rows (some loads duplicate across waves). These are
logical work/bytes, not DRAM counter or time measurements.

A single serial verifier owns the log. A provisional window only writes
scratch; committing a prefix publishes only that prefix. An abandoned
window never commits, and the following verification overwrites its
own log before use. If a verify window has two token groups, each
records just its output rows after visiting the earlier causal rows.
The final one-row group also records factors. A one-token self-commit
does not use the log. Commits order after their producer on the existing
stream; paired/batch verifiers are excluded rather than sharing it.
EOS/hold/output limit and STOP still use the existing verifier verdict
and ownership. In particular, root-only rejection applies one factor
row; STOP discarding a window applies none.

This uses the previous reduction and FP32-rounded intermediate values,
not an affine inverse or a reassociated block recurrence. The host
arithmetic agrees bitwise; hardware bitwise parity must still pass.

## Scope and A/B

Use the same native Swift model/sidecars, PLE, MTP and binary on
gfx1101 with a single serial request:
- Both arms: `STRATA_GDN_ROLLING_COMMIT=1 STRATA_GDN_FUSE_HISTORY=1`,
  batched commit, no megakernel and no GDN debug/alternate CPU route.
- Candidate only: `STRATA_GDN_COMMIT_FACTORS=1`.
- Only count the candidate if stderr reports
  `strata GDN: recorded-factor multi-row decode commits=N` with N > 0
  and the request completed successfully. Unsupported allocation/capture layouts keep
  the existing commit kernel; no setting alone certifies dispatch.
- Compare **verify plus commit**, not commit alone. Include cold
  capture, short JA/code, 32K+2K/8K generation, and exact emitted IDs
  plus continuation after EOS/STOP. Report actual residency, memory,
  KLD and needle under the existing quality gates.

Clang 19.1 gfx1101 Wave32 at -O3: fused commit → recorded commit
VGPR 76→73, LDS 1,024→0 B, both private scratch 0. The commit's barrier
and exponential instructions disappear. The split producer with log
increases VGPR 91→94 at this compiler configuration; generic variants
differ too. Traffic and occupancy can offset arithmetic savings.
Nothing here implies the old entire commit time can be removed. The
normalized generated instruction bodies for the original fused commit,
split verify and four generic verify specializations were unchanged from
the baseline in the same compiler configuration.

## Reproduction

Hardware-free: build the existing `gdn_rolling_test` and
`gdn_rolling_grouped_test` HOST targets. The regular fixture compares
11,136 existing column prefixes and 5,030 recorded-prefix/successor
cases spanning all verdict depths, caps, EOS and discarded STOP.
The two-layer gfx1101 test is the new `gdn_rolling_recorded` CTest
(`gdn_rolling_parity recorded` under GFX1101 checks). It compares the
real original/factor verify outputs and fused commits over T=1,3,5,8,16,
split and unsplit, all prefixes and invalid counts, across sequential
windows and followed rollbacks. It requires a physical GPU; the Dot
environment has no /dev/kfd. Host-side syntax checking of that fixture
is not a substitute for its execution.
