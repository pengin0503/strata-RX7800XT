# Swift R16: remove repeated work without pruning

Three independent, opt-in RX 7800 XT contrasts. Counts below are for the
specified execution paths, not changes to end-to-end latency or speed.
Keep the shipped defaults and fixed project targets pending matched device
measurements.

## GDN: reuse the two decay terms in the Prefill scan

Each FP16 H16 GDN tile already has the same gate prefix for every state
column. `STRATA_PF_GDN_DECAY_ONCE=1` evaluates the two decay terms per row
once, in the gate prefix producer. It uses the original padded last lane
on partial tiles and the original exponential intrinsic, then reuses the
values across the state columns and update waves. It does not rearrange
the matrix products or recurrent update, or add a synchronization point.

For the affected expressions only, a 16-row tile/head/layer goes from
4,352 exponential evaluations to 32. A full 8K fresh prompt with all
30 layers and 512 tiles per head covered removes 2,123,366,400 such
evaluations. The extra 64 bytes of LDS and register use can affect actual
throughput. This scan contrast is separate from the R15 Gram **prep**
contrast. It must not be measured by toggling both flags.

## HC: normalize the residual once for Down and Up

`STRATA_RDNA_GR_INPUT_ONCE=1` adds a staged input path to the existing
folded BF16 verifier for T1 and T2/T3 on gfx1101. The RW2 Down grid used
to form the same elementwise residual-times-normalization products in
each projection group. Compute them once before Down and reuse that
plane for Up. Keep the original residual injection FMA, reduction
trees and projected weights. The staging borrows the verifier's idle
query plane with per-group disjoint slices; it does not allocate a
second plane. Other layouts keep their old path.

With all 80 HC halves covered, 11,796,480 products become 655,360 per
verified row. This adds one dispatch per staged HC call: 80 per T1 or
unsplit T3 window, or 160 for a two-group split. It also trades some
redundant reads for scratch traffic. Particularly for T1, launch/wait
overhead could dominate; do not count this as a device speedup.

## MTP: do not compute a probability nobody reads

`STRATA_MTP_SKIP_UNUSED_PROB=1` retains the original projection across all
95,324 draft IDs and the existing exact mapped argmax. In native serial
greedy CLI only, it skips the softmax denominator and draft confidence
publication when no policy or diagnostic consumes confidence. No draft
vocabulary pruning or change to target verification. For a full
four-wide neural round (three proposals), at most 285,972 denominator
terms are omitted. This does not eliminate the logits dot products.

Confidence cutoffs, probability sampling, confidence-dependent lookup
chains, alternative drafters, tracing and serving retain their old path.
Ordinary suffix lookup consumes IDs only, but can change its schedules
in response to timing; the controlled T4 contrast disables it. The
runner rejects incomplete proposal counts and checks full verifier LOGS
including rejected rows, as well as committed IDs.

## Device follow-up

Use `tools/bench_swift_q4lite.py` with the native Swift GGUF and locked
asset receipts, the same measured `--expert-cache-slots N`,
`--decode-wall-receipt`, and enough context for the full intended
generation. For example, choose context with at least 40,960 cells
plus T4 terminal headroom for a 32K prompt and 8K generation. A dry-run
checks the comparison plan, not execution or quality.

- `--arm gdn-decay-once`: require the same native H16 coverage in all 30
  GDN layers for each eligible chunk. Compare 8K and 32K Prefill and TTFT.
- `--arm hc-input-once` or `--arm hc-input-multi`: T1 or isolated T3,
  respectively. Both sides must execute the same complete folded BF16
  route; for the candidate, every reported width must also witness input
  staging. Check Decode wall time separately per arm, then check exact
  outputs and (for T3) full verifier LOGS.
- `--arm mtp-unused-prob`: match isolated T4 with no suffix or lookup
  chains. Require three actual proposals per non-bootstrap round and
  compare short and sustained committed Decode, full verification and
  per-depth acceptance before promotion.

Offline CPU tests and gfx1101 compilation are not device parity,
throughput, language quality, native 1M context or 24-hour stability.
