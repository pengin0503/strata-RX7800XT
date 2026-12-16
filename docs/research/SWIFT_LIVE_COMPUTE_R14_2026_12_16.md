# Swift: run only the arithmetic with live results

Keep the [fixed RX 7800 XT targets](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md).
These independent opt-ins preserve the output budget, selection, precision
and context. Counts are source geometry, not measured speed.

## History-only Prefill at the terminal QSA layer

In one-shot native T=1 generation, the batched prompt path consumes all but
the final prompt ID. The final ID gets its own full forward pass, including
the last layer and the head. For the earlier prompt rows, no next model
layer or callback consumes the last QSA layer's outputs. That layer still
builds and appends **all** attention K/V and index keys. It need not execute
its historical attention/query/output or MoE/FFN branch, including their
expert work, when there is no consumer.

`STRATA_PF_QSA_TERMINAL_STATE=1` applies only to the admitted native
chunk-major, single-stage Swift terminal layer. State-build and route
receipts must cover every prompt chunk and position. Residual/state taps
and unsupported modes use the ordinary route. The final unprefilled
prompt ID still goes through the complete model, not this shortened path.

For 8,191 history rows, the three fixed Q, index-Q and output projections
alone are **214,722,150,400 logical MACs** removed:
`8191 × (2048×8192 + 2048×512 + 4096×2048)`.
Adding the source dimensions of the removed FFN HC, router, shared expert,
and eight routed experts brings the matrix-only estimate to
485,557,237,760 logical MACs. For the controlled 2,051-cell QSA width,
the QK and AV interactions of those rows add a further
120,401,641,472 MACs to the source model, for **605,958,879,232** in
total before scorer and normalization work. These are operation counts,
not estimates of physical latency, bandwidth, or peak arithmetic rates.

## Fold the T=1 hyperconnection projection input once

On the admitted gfx1101 Swift HC Up path, 128 output groups reconstructed
the same 256-dimensional low-rank input independently. The
`STRATA_RDNA_GR_FOLD_ONCE=1` prelude evaluates the same ordered reduction,
normalization and SiLU once, and the groups read those values. The output
dot products and weights stay unchanged. The extra launch for each half
uses existing scratch space. With two halves across 40 layers, the SiLU
count is **2,621,440 → 20,480** per eligible main verifier row.
The added launch and reads can offset some or all of the savings; test
true ordinary T=1 separately from speculative and Prefill workloads.
Counting the four ordered folds per low-rank coordinate, it also removes
10,403,840 FP32 pair adds and 10,403,840 FMA sites per matching row.

## Don't commit state after a one-shot run has already ended

`STRATA_TERMINAL_VERIFY_COMMIT=1` removes the last deferred state commit
only when an accepted prefix reaches the unmodified output budget or exposes
EOS. The verifier computes all the same rows, including rejected ones,
with the same graph widths, logits, choices and emission. The commit's
GDN/QSA/PLE state is never consumed again by this command. A serving
session, reusable state, diagnostics that observe state, and single-row
self-commit use their prior paths. Prior pending work and cleanup are
drained exactly as before.

This removes at most one graph per run. In the unlogged Swift GDN commit,
each kept row avoided represents 15,728,640 KᵀS FMA sites across all
30 GDN layers (up to 47,185,920 for a three-row terminal commit), plus the
state updates and indexer work. It is a short-request latency contrast, not
a per-token saving in sustained generation.

## Run independently on the physical machine

Use the [pinned Swift A/B setup](../SWIFT_Q4LITE_AB.md) and matching
`--expert-cache-slots N --decode-wall-receipt`. Dry-run validates assets
without exercising GPU dispatch. Benchmark one pair at a time:

- `--arm qsa-terminal-state`: 8K and 32K fresh IDs (allow context
  headroom for the latter, e.g. `--max-context 40960`); verify all rows' K/V
  and index coverage in each phase, plus exact final IDs/logits. Compare
  Prefill time, TTFT and resource use.
- `--arm hc-fold-once`: normal T=1 Decode, no drafter, plain BF16 HC in
  both arms. Require the full 40-layer/80-half receipt, compare short
  Japanese and code as well as the end of a long continuation.
- `--arm terminal-verify-commit`: isolated T3 MTP, same max-new and
  output IDs, no suffix/lookup or split comparison. Require the same final
  width, kept rows and stop point. Full verifier LOGS must match in the
  quality comparison, not just logits from accepted proposals. Choose a
  case whose last window actually exercised a multi-row commit.

Adoption still requires physical matched speed, quality, context and
resource gates, including zero unintended spill and zero swap. Successful
host checks and gfx1101 compilation are not an RX 7800 XT measurement.
