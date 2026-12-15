# PR #39 integration on the RX 7800 XT branch

This is a selective integration of [PR #39](https://github.com/pengin0503/strata-RX7800XT/pull/39)
at its original head `6835e33214a94821daae7b753abac19fc3062063`, against
`15e2f3157474abb15ba6cae2ebe7a5e1407f6ded`. Neither the hardware target nor the
default reference policy changes.

## Serving and desktop

The integration retains count-only tokenization and cache-free prompt sizing,
the two-zone piece cache, shorter control-tag/test searches, bounded monitor
chunks, coalesce wakeups, ordered stop matching, and the desktop history/index
changes. The Swift-specific effort conversion is shared with the normal
Anthropic Messages route. The pinned public Swift header is an optional
fixture for checking cold and warm count parity against actual input IDs.
Cache mutations and clearing share one lock; expensive BPE work remains
outside it, and duplicate misses cannot evict unrelated entries.

The proposed SSE buffer reuse was left out: CPython drops the capacity of a
cleared bytearray, and the direct framing comparison was slower, not faster.

## Model loading

Keep CPU-only repack inputs pageable (`30abbd0e7`); they never feed H2D
directly. Keep the stdio buffer for small/sparse Copy runs and coalesce only
source- and destination-adjacent Copy spans. Large runs use a bounded
positional read (`2401a6fe2`, `0d82694e4` adapted), not blanket `pread`.
This keeps the old current-file/fallback semantics and the HC in-place
read-before-convert boundary. In the host mock: staging pins 20 → 16 MiB per
tested chunk; large contiguous 32 KiB Copy fixture 264 → 72 read syscalls
with identical output bytes and H2D calls. Wall time was not improved in
that fixture. The stricter existing same-FD MTP span path already covers
`4b2f0d780`; its current opt-in/default is unchanged.

## GPU decisions

- H07 (`ce3bcf8c5`): keep mixer FP32 writes for FFN, block-input tap and upmix
  comparison. Attention-only elision is an independent gfx1101 HIP opt-in
  (`STRATA_PF_SKIP_ATTN_MIX_STORE=1`). H09 in the same commit is already
  represented by mainline's tested-shape PairReload opt-in; the LDS reference
  and route selection stay intact.
- `c27d63d62`: an already-enabled `STRATA_SHELF_QSA_DENSE=1` now skips
  indexer-query projection and norm/RoPE if *all* rows are dense. It still
  builds indexer keys; mixed dense/sparse chunks and the two-pass, dump,
  FP16-check, overlap and old-selector paths retain the query.
- `cf186d2ab`: `STRATA_VERIFY_QSA_DENSE=1` selects a distinct gfx1101 Linux
  single-stage verify graph when all rows fit the identity selector. The
  reference identity writer emits real ascending IDs, including for paged KV.
  Split, batched, sparse and long-context score selection stay on their
  existing routes; normal and wide-mask graphs do not share the dense slot.

## Not applied wholesale

- `376f778a6`, `43f96d8d7`, `30bc0da69`, `8125ba4a6`: the corresponding
  MMVQ/Q8 and Swift profile controls are not made default-on. The measured
  ledger records multiple controls as opt-in, and a prefill gain does not
  license a short Japanese decode regression.
- The final `6835e3321` bundle is **not** a safe replacement for the current
  engine. Its [hardware-free](https://github.com/pengin0503/strata-RX7800XT/actions/runs/49481147911) and [invariant](https://github.com/pengin0503/strata-RX7800XT/actions/runs/49481147845) runs failed. It combines default-on
  routes, malformed radix11 diagnostics, shared-memory alignment failures, and
  an over-budget source slice. It also enables fixed Top-M QSA pruning, which
  has a known counterexample. K02's cached group bounds are not keyed by
  session/state generation; sampling the first key does not invalidate them
  on same-prefix session replacement or snapshot restore. K01's fallback can
  try to score into a null score slab after a stream-selector refusal. The
  default-on Shelf KV RMS sum also changes the FP32 reduction order. Keep the exact
  current selector. The original commit remains available for independent,
  reproducible ports; don't re-enable speculative candidates as a bundle.

No new speed, output parity, or 24h result on a physical RX 7800 XT is implied
by compilation or by these integration tests. For a physical comparison,
toggle one control at a time, check contiguous verify T=1/3 just below/on/above
the 2,051-cell cutoff, then replay the same T after rewind and exercise streamed
KV and a prompt crossing from dense to sparse; include short Japanese/code
controls and unchanged KLD/Needle/spill gates.
