# Swift: remove work before tuning the kernels (R8)

The [architecture goals](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)
are unchanged. Treat a smaller instruction count or different compiler
occupancy as diagnostic, not as sufficient reason to promote a change.
Prioritize eliminating data sources, repeated reads, launches, or
serialization boundaries while retaining the model, context and quality gates.

## Start with the bytes and the correct clock

The [R8 Roofline re-analysis](SWIFT_ROOFLINE_R8_2026_12_16.md) keeps the
physical Session 2 non-speculative run separate from Session 3 speculative
runs, and uses actually committed tokens. The one-GPU, one-pass **logical
projection** model is about 2.54 GB per ordinary token; the 260 tok/s
budget at the board's [624 GB/s raw rating](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7800-xt.html)
is 2.40 GB/token even before other work. This is not a measured DRAM
counter or an unconditional speed limit: sustained bandwidth, resident
reuse, memory layout and the execution contract determine the real bound.
It does explain why small locality/instruction changes alone are not the
right bet in that schedule. The useful next question is whether an
exactly identical working representation can be supplied in fewer bytes
(or reused across actually committed rows). In particular, do not read
already-expanded HC BF16 just to reconstruct the same values: the companion
audit matches the packer's BF16 bits for all 16,252,928 finite FP16-scale ×
int8-value cases on CPU. An exact fused GPU consumer of those compressed
source blocks is still a separate experiment, not the old low-precision
HC route and not implemented or timed by this audit.

On native one-shot runs, `STRATA_DECODE_WALL_RECEIPT=1` records actual
emitted tokens, verifier rounds, elapsed microseconds from the first decode
loop entry, and the final commit/drain subset. It adds no GPU
synchronization and does not replace the legacy sum-of-rounds counter.
With `STRATA_ROUTE_STATS=1:layers`, the optional after-drain diagnostic
also exports raw-size-weighted first occurrences per expert layer and width.
This route profile changes diagnostics, not the chosen width; its planned
logical bytes are not DRAM/PCIe traffic counters.

## Stop moving duplicated PLE groups

`ple-q8-groups` interns complete eight-head bigram/trigram groups before
requesting their rows. An equality check compares every key before reusing
a group. Its short inverse map restores the original layout at the fused
consumer; there is no separate expansion launch or expanded device image.
This composes with the existing Q8 transfer and image path on its eligible
pinned native setup, and can fall back without moving more payload when
reuse is weak. In a 5,000-ID offline replay with remapped IDs and a
synthetic Direct PLE table, requested reader rows were 80,000→54,104 and
planned H2D payload including the map was 10,880,000→7,398,144 B.
The reference and candidate expanded bytes agreed. Read jobs were unchanged
in the matched comparisons, so these are not SSD savings or target GPU
timings.

## Let prefill consumers read the separate HC streams

`pf-draft-hc-view` consumes the separate projected residual and embedding
directly in the native Swift draft-K/V prefill norm and mix kernels. It
removes the broadcast-add launch and mixed FP32 write, but retains the
original rounded addition, FMA/reduction order, FP16 image for the K/V
projections, scratch reservations and batch schedule. Under the eligible
N=2048, HC=4, gfx1101 FP16 schedule this removes a modeled 64 KiB of
logical traffic per row (168→104 KiB); this is not measured DRAM traffic.
The independent standalone A/B also verifies that both arms took the same
number of candidate rows and batches. The gfx1101 image/scale fixture
includes tail rows and runs via `hip_pf_draft_rows_parity`.

## Remove a submission boundary in fixed T=3

`mtp-round-chain` compares two separate opt-ins without changing the
number of neural proposals: A already borrows the direct rows, B joins
the two fixed greedy MTP steps in one captured graph when both are
requested. Two graph submissions become one; the separate publication
nodes are folded into the final selection kernels. This is not a
shorter draft, not a reduced vocabulary, and not a blanket replacement
for early cutoff, coupled sampling, or an adaptive relay. Verify it on
the actual pinned Session 3 assets with
`--arm mtp-round-chain --session3-controls --decode-wall-receipt` and
compare accepted counts, emitted IDs, sampled logits and the full decode
wall through the final drain.

### Independent fixed-greedy controls

The standalone `mtp-id-only` route skips the 95,324-ID probability scan when no consumer
needs draft probabilities. Both proposals keep deterministic selection
and the original drafter vocabulary; the target still verifies the same
width. The separate `mtp-tail-relay` can avoid one whole
second neural draft, but only with an observed continuation witness and
full target verification. The offline relay reduced work in recent-copy
replays and made rounds worse on an adversarial conflicting trace; it is
not a global default or even a universal improvement. Do not stack these
routes with the joined graph or use the no-probability paths in a traced,
sampled, or confidence-adaptive comparison. Both standalone arms require
`--session3-controls` and at least two spare context cells beyond prompt
plus generation. No physical acceptance,
quality or throughput is established by the host proxy.

## Other boundary deletion: long serving requests

The negotiated `idwirecap1` capability extends the existing single-writer
opt-in exact prefix protocol past 524,288 IDs, capped by context and by
1,048,576 IDs. Old endpoints keep the previous size limit; batch and image
requests still send the full payload. The incremental-capable session keeps one
bounded mirror (at most 4 MiB on each endpoint), not a KV handle or a
claim that the GPU supports a new context length. In a real synthetic
stdin pipe with 917,504 input IDs and only the final ID changed, the
second token payload went from 6,422,522 to 20 bytes. The first still sends
all IDs. This does not imply lower GPU traffic or an inference-speed gain.

## Search and acceptance

Use [the bounded structural search](../SWIFT_STRUCTURAL_SEARCH.md) to
stage only independent, evidenced contrasts. Do not compare unlike
baselines or let synthetic runs assign a winner. The wall receipt is
required on physical search runs; legacy historical round sums remain
useful only at their own scope.

Compare independent structural contrasts through their actual dispatch,
then measure complete paired rounds, directly observed storage/placement
and a separate quality gate. Do not rank variants by their compile-time
values or by synthetic profiling. Exact greedy output, independent
held-out quality and Needle, no swap/unintended storage, long continuing
generation and 24-hour stability remain separate gates. Keep candidates
off by default without physical release evidence.
