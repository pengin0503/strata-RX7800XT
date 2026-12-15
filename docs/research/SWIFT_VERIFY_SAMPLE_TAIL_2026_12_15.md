# Keep the sampled Swift verify tail on the same stream

Baseline: `30e5bd8110b21dd8b5b6501cbe355b1515afb0f5`.
The ordinary Linux HIP single-stage native sampled verifier runs the graph,
waits for it on the host, launches the split target sampler on the same
stream, and waits again. Its per-window logits are already on the device.
Host expert/PLE service is finished before this part of `Verifier::run`.
The warm split sampler does not need the graph's results on the host.
It reads the same logits/history and writes the same mapped output after
the graph, in stream order. The host reads the output only after the
combined stream fence and the existing verification-error checks.

The steady eligible path therefore has **one instead of two main-stream
completion fences per verify window**. The sampler and graph do not perform
fewer device operations. Allocation, cache growth, or guarded cases retain
the old order. This change does not change Philox counters, filters, bias,
penalties, speculative acceptance, state commit, stop, or EOS policies.
Greedy previously had one fence and does not take this path. Exclusions
include probabilistic/gated proposals, an unfinished copy stream, split or
batched windows, lazy head materialization, and active LM-head LoRA.

## Reproduce

* Hardware-free: configure `engine` with `-DSTRATA_CHECKS_ONLY=HOST`; run
  `ctest -R 'verify_replay_host|sampler_scratch_cache' --output-on-failure`.
  The host tests check the mandatory fence even on a partially submitted
  tail, full fallback, and that a cold or undersized stream cache cannot
  allocate or lock early.
* On gfx1101: configure with `-DSTRATA_CHECKS_ONLY=GFX1101` and
  `-DCMAKE_HIP_ARCHITECTURES=gfx1101` and run
  `ctest -R '^sample_tail_plain_' --output-on-failure`. These compare the
  two-fence control to the one-fence candidate with a real same-stream
  producer, mapped output, warm-path assertion, a cold refusal, plain
  and penalty/bias paths, Gumbel/Philox and widths through 16. No-device is
  a skip, not a pass.
* Native model A/B: the same binary and asset/requests with
  `STRATA_VERIFY_SAMPLE_TAIL` unset or `0` for control, and `1` for candidate.
  The path is opt-in pending real-device validation.
  Require `STRATA_VERIFY_SAMPLE_TAIL_TRACE=1` to report
  `strata verify: same-stream sampled tail joined in one fence` in a
  separate reachability run. Use the same sampled settings/seeds for
  short Japanese/code and long thinking, and compare output IDs before
  comparing throughput. Measure greedy separately as a no-change control.

Host tests (including ASan/UBSan), production HIP host objects and gfx1101
sampler device code were checked. No RX 7800 XT was attached; device parity,
wall-time speed, and model-quality measurements are still open.

## Independently remove the probabilistic draft-ID reupload

In the existing opt-in `STRATA_SPEC_PROB=1` path, the graph already copies
the root and proposed token IDs into `tok_` before looking up embeddings.
For a freshly staged single-device window that same immutable device
array supplies `tok_ + 1` to rejection sampling, dropping one extra H2D
submission (up to 60 bytes at width 16). The actual q rows, exact per-row
proposal law and failure/fallback policy are unchanged. A point-only
proposal that borrows its device IDs no longer reserves an unused q
buffer. Split, batch, and previously staged inputs still follow the
conservative copy path. This is independent of the sampler fence opt-in.

Source proof: `Verifier::run` requires that this call ran
`stage_inputs(T, tokens, pos0)` (never prelaunched or prestaged).
`stage_inputs` copies all T IDs unmodified into mapped `h_tok_`/`m_tok_`.
In `record_window`, the single-input and side-branch configurations
explicitly call `copy_i32_from_mapped(tok_, m_tok_, T, cs)`; the fused
multi-input configuration receives the very same destination, source,
and count via `copy_window_inputs`. Both embedding paths consume this
same `tok_` as read-only input. Its T-int arena range is carved separately
from position, commit, activation, and head scratch; sampler output and
q storage are separate buffers, too. There is no writer between the
completed verify graph and the sampler on its stream. The sampler reads
one ID for each of rows 0..T−2 (graph indices 1..T−1); the last row
never reads a draft ID.

Leave `STRATA_VERIFY_PROPOSAL_REUSE_IDS` unset (or `0`) for the
old-copy control. Set it explicitly to `1` only for the experimental
candidate, and `STRATA_VERIFY_PROPOSAL_REUSE_IDS_TRACE=1` for the
reachability message,
`strata verify: proposal reused staged draft IDs without reupload`.
The hardware-free replay test compares ID/q slices, transfer counts and
injected copy/alloc failures in 224 settings: widths 1/2/5/16, each
q count from zero to the width, both input paths, four failure settings.
The GFX1101 check tier's `spec_proposal_parity` device
fixture compares resident vs reuploaded IDs against the existing CPU
oracle, including NULL, rejected offers, bonus tokens, point masses, and
invalid measures. GPU execution remains unmeasured.
