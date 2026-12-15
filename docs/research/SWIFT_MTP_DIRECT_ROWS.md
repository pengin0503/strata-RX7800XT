# Direct row handoff for Swift speculation

**Off by default.** The [Session 3 reference](../RX7800XT_MEASURED_LEDGER.md)
uses width 3 and a 95,324-ID draft vocabulary. Reducing the subset cost
acceptance; increasing width cost time. This candidate instead changes
which buffers feed the same projections. No token, layer, draft step,
probability calculation, verification or acceptance rule is removed.

## Lifetime contract

- With normal serial catch-up, the accepted row `a` fixes graph width
  `T = a + 1`, even on partial acceptance. K/V append consumes all T rows.
  The tail uses the last row's step, position and packed Q8_1 for Q before
  the attention output projection overwrites scratch. The MLP hyper-connection
  reads that same row's residual and injection, writing the result to row 0.
- The round's hidden normalization borrows the verifier's bound device rows
  read-only. It does not change verifier ownership or remove cross-device
  staging. For later steps the previous residual at row 0 is consumed by
  normalization before the same stream writes it again. A one-thread kernel
  publishes the ID and probability with the same system fence; no residual
  copy is needed even when the chain stops early.
- With native experts, the routed and shared branches quantize the same input.
  The serial shared path can use the routed read-only Q8_1 buffer. An early
  concurrent shared branch cannot, and retains its original input.
- Select at load with `STRATA_MTP_DIRECT_ROWS=1` (gfx1101 Wave32, 2048×4,
  native experts). Full-window catch-up, forced chains, shared-weight
  drafter instances, coupled sampling and prefill retain staging. Keep
  `STRATA_MTP_CATCHUP_ALL=0` fixed for the process lifetime. At least one
  completed direct draft emits `strata mtp: direct residual rows`.

## Cost and checks

For T=3 **catch-up rows** and two drafts, the removed logical copy traffic
(read + write) is `2 × (3 × 32768 + 32768 + 16 + 2304 + 2 × 32768)`
= 397,856 bytes. This is not a DRAM measurement. The first mapped submission
has 3 rather than 7 descriptors. One selected-row gather launch disappears
when T>1. Two more quantization launches disappear if neither shared input
was pre-fused and both run serially. The publish kernel replaces, not removes,
the old select launch. Counts vary with acceptance, flags and context.
The staging arena stays allocated for prefill and fallback.

Run host `verify_mapped_test` and device `verify_parity --selftest`, then
compare fresh processes with just `STRATA_MTP_DIRECT_ROWS=0/1` changed.
Use the [pinned Session 3 inputs](../SWIFT_Q4LITE_AB.md#repeat-the-measured-layout-swift-heretic-comparison),
T=3, no suffix/lookup, same Q4_K experts, 95K vocabulary, cap and graph
settings. Require the marker on B only, actual proposals, matching accepted
counts, window histograms, output IDs and logits. Compare both short JA/code
and post-32K sustained throughput with unchanged continuation budgets. Keep
the original quality, Needle, KLD, spill and stability gates. No target
hardware result is claimed.
