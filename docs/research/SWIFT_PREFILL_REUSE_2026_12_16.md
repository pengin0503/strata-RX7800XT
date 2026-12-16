# Swift Prefill: reuse data across token and layer visits

Apply the [optimization priority rules](../NEXT_ACTION.md#最適化の優先順位を決める基準):
first remove real transfers or work. Keep the original arithmetic,
context and quality controls. These are separate opt-in contrasts,
not a combined release configuration or measured speed claim.

## Reuse layer-major position records across QSA layers

The layer-major loop used to rebuild and upload the same four int32
position records before each QSA layer visits each sub-chunk. The
records depend on the sub-chunk's actual absolute positions and the
global QSA shape, not on the layer or its K/V data. We can construct
one immutable host/device image per super-chunk. Each layer borrows
the same span at the physical sub-chunk offset. A producer checks
complete ordered coverage, all spans, and the int32 position bounds
before writing any records. It calls the original descriptor writer.

`STRATA_PF_LM_QSA_STEPS=1` is a gfx1101 single-stage layer-major opt-in.
A 32,768-ID prompt with 32,767 fresh Prefill rows, a single super-chunk,
two sub-chunks and ten QSA layers changes the exact requested metadata
upload from **5,242,720 to 524,272 B** and **20 to 1** logical copy.
Host fills similarly go from 327,670 to 32,767 rows. The added device
payload is at most 512 KiB for a 32K super-chunk (plus allocation
padding); host staging is bounded by the same schedule. It does not
remove model, K/V, residual, or expert traffic. The host harness
compares row images under unequal sub-chunks, offset positions and
different sequences, and rejects invalid/overlapping spans before
publishing partial records.

Use `--arm lm-qsa-steps --expert-cache-slots N --decode-wall-receipt`
in the standalone Swift runner at 32K, with the same actual
super-/sub-chunk schedule and enough common placement headroom.
This arm requests the explicit HIP layer-major walk and uses its
non-fused FP16 expert route in both sides. Unsupported (or silently
chunk-major) runs cannot furnish the required layer-major receipt.

## Consume compact HC Up in the existing Upmix tile

For chunk-major native compact HC, use `STRATA_PF_HC_UPMIX_Q8=1`
**only** with a configuration already selecting the S23 Upmix consumer.
The candidate reads the same immutable planar weights as the R10
compact decode reader. It reconstructs the identical BF16 operand
rounding (and the same BF16→FP16 conversion where the original S23
path uses it) directly into the shared tile. The dot, mix and output
store contract do not change. It can walk more token groups with that
tile still live instead of repeatedly loading the full restored matrix.
The existing scoped 4 MiB BF16 buffer remains allocated for fallbacks;
the eligible launch does not fill or read that global image. Decode is
unchanged. A refused request or different arithmetic mode uses the normal
restore and existing consumer instead.

At exactly 8,192 Prefill rows, the simple source model of S23 Up weights
is 32 × 4 MiB loaded per matrix, plus 2.125 MiB read and 4 MiB written
for the restore. The four-way compact schedule requests 4 × 2.125 MiB
per matrix without that restore. Across all 80 eligible matrices the
bounded requested-weight payload is **10,730→680 MiB**. Repeated old
reads may hit caches, so this is **not** a DRAM, PCIe or throughput
measurement. Four in-tile reconstructions replace one global restore
per matrix; register pressure and workgroup balance can change. Verify
TTFT and kernel time as well as exactness.

Use `--arm hc-up-compact-prefill --expert-cache-slots N --decode-wall-receipt`.
Both sides request compact weights, the same S23 Upmix, stock Down and
single-row Decode. A must restore and use stock Upmix for each matrix;
B must use the direct compact path for the same matrices and fresh chunk
schedule. A fallback, incomplete sweep or a different layout cannot
pass. Use the exact SDK parity fixture and the same long prompts,
quality and spill gates. Unfused or previously non-S23 configurations
should not be compared as though they were this contrast.

## Reuse keys and queries in the long QSA scorer

The independent `STRATA_PF_QSA_SCORE_STRIPE=1` scorer groups four
queries and walks up to 128 pooled keys per workgroup. Query fragments
remain available across the stripe, and each pooled key serves the
four query rows. The head order, warp reduction, tail masks, score slab
layout and selector contract stay unchanged. No new model or arena
copy. Existing explicit scorer choices and unsupported layouts keep
their previous routes.

The source operand-request proxy for one final 256-row score batch
ending at 32K is **5,348,229,120→301,547,520 B** in the eligible
layout. This is instruction-level duplicate demand, including cacheable
loads, not a measured physical traffic or speed bound. Added shared
storage and register pressure are part of the experiment. Short, dense
and under-width tails remain safe; do not credit pruned positions as
scored results.

Use `--arm qsa-score-stripe --expert-cache-slots N --decode-wall-receipt`
to require a real gfx1101 dispatch and the same fresh-prefill schedule.
Evaluate the three contrasts separately; physical retests of any
combined configuration are an additional gate, not inferred from
individual proofs.
