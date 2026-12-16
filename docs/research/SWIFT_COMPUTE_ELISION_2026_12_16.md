# Swift: remove arithmetic with no consumer, then reuse verifier factors

These gfx1101 trials retain the model, causal visibility, positions, selector,
sampling policy and arithmetic of live outputs. They are separate opt-in
contrasts. The counts below are source-level work removed, not clock cycles,
kernel duration, physical bandwidth or end-to-end speed.

## Prefill: don't project indexer queries for identity-selected rows

With the existing Shelf dense selector, complete early scorer batches emit
the chronological cell IDs without consulting any indexer query or score.
A *mixed* chunk still used to project and normalize all indexer-query rows
because its later batches are sparse. `STRATA_PF_QSA_QUERY_SUFFIX=1` starts
that projection and its RMS/RoPE work at the first live batch. It does not
remove the main attention queries, any K/V or pooled index keys, or any
attention/value computation. Already fully dense chunks get no new credit.

The scoped implementation requires the same gfx1101 Wave32 64×64 BF16
WMMA kernel with unchanged tile phase and arithmetic on both sides. Rows
not in complete dead batches remain computed, even if that individual row
would fit the identity selector. The mixed chunk must leave at least 64 live
rows. Unsupported shapes, precision or diagnostics keep the original code.

For an 8,192-ID prompt (8,191 fresh Prefill rows) with 256-row scorer
batches, the identity bound of 2,051 cells admits eight whole batches:
2,048 rows per layer. Across ten Swift QSA layers that skips 20,480 indexer
queries and **21,474,836,480 multiply-accumulates** in the 2,048×512 BF16
projection, plus the corresponding RMS/RoPE. The 32K first chunk has the
same prefix bound; it does not save this much again in later chunks.

## Decode: reuse the first GDN group's exact factors

A single-stage split speculative verify window computes its second group's
prefix recurrence from the persistent state again. The first group already
published each row's FP32 decay and per-value delta into the commit log.
`STRATA_GDN_REPLAY_PREFIX=1` reuses those factors for the replay-only rows,
with the same ordered state update, instead of repeating their key-state
dot products and reductions. Rows that produce new outputs still do the
normal recurrence and publish their factors. No new factor allocation,
fewer target tokens, or change to which verifier results are committed.

For Swift's 30 GDN layers, 32 value heads and 128×128 state per head, one
replayed row deletes **15,728,640 FMA sites** of state–key products across
the model, plus their reductions. This is not a deletion of the state
update, the second group's own dots, or the commit graph. If the verifier
doesn't split or doesn't have the matching factor log, nothing is credited.
Don't infer a gain for ordinary one-row Decode, or over a different
unsplit baseline.

## Matched physical checks

Use the [pinned Swift A/B setup](../SWIFT_Q4LITE_AB.md), a fixed common
`--expert-cache-slots N`, and `--decode-wall-receipt`. Start with a
`--dry-run` to check arguments and model receipt without running inference.

- `--arm qsa-query-suffix`: use fresh 8K and 32K prompt IDs in separate
  runs. Both sides retain Shelf's dense selection and use T=1 Decode.
  The runner requires all ten layer receipts to match the exact first
  chunk schedule; partial fallback cannot pass. Compare Prefill time and
  TTFT, plus unchanged output IDs and captured logits.
- `--arm gdn-replay-prefix`: use native Swift MTP, with matched width 3,
  `--spec-split`, no suffix / wide lookup, and the same commit-factor
  path on both sides. This arm is for the verifier split, not a GPU
  split. Require nonzero replay in timed and quality runs, matching proposals
  and acceptance, and the same count of recorded commits. The quality pair
  also compares every verifier logit row bitwise, including rejected rows.
  Compare committed
  Decode wall time for short JA/code and a long continuation.

Run the two contrasts independently. Validate KLD, Needle, peak RAM/VRAM,
zero unintended SSD spill and zero swap on the physical target before
adoption. Hardware-free differential checks and successful gfx1101
compilation can't establish those results or a throughput gain.
