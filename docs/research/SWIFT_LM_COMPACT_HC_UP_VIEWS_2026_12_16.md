# Reuse exact compact HC Up views during layer-major Swift prefill

On gfx1101, the optional layer-major walk processes a layer's attention
and FFN halves for every sub-chunk before moving to the next layer. Both
HC Up matrices are immutable during that visit. The compact loader omits
the canonical copies; the legacy walk rebuilt each 4 MiB BF16 view on
every sub-chunk, even though the same matrices are read next time.

**STRATA_PF_LM_HC_UP_VIEWS=1** retains the prior attention view and carves
one additional 4 MiB FFN view into the layer-major scratch allocation.
Each view uses the same exact planar Q8-to-BF16 restore as the legacy
path. Later sub-chunks read the same view in the same BF16 GEMM with
unchanged operation order; all staging and reads use the compute
stream. The views are reset at every layer of every super-chunk, and
the extra allocation is released after the walk. This does not change
the chunk-major Upmix tile or decode.

The switch is OFF by default. Eligibility requires a compact loader
receipt, Linux HIP/gfx1101 Wave32, and a single-stage layer-major walk
with more than one sub-chunk. The 4 MiB is only admitted if it fits
**after** sizing the original walk with its VRAM margin. This cannot
reduce its super-chunk size or move its residual placement. Failure to
allocate the extra scratch retries the original allocation with the
same dimensions. A single sub-chunk does not need both views. A
non-compact model, split/peer path or chunk-major fallback does not
activate this switch.

## Requested bytes, not measured GPU traffic

For a 40-layer model, 8,192 fresh rows, 512 rows per sub-chunk and two
4,096-row super-chunks:

| Work specific to compact HC up restores | Per sub-chunk | Per layer/super-chunk |
|---|---:|---:|
| Restore launches | 1,280 | 160 |
| BF16 destination writes | 5,120 MiB | 640 MiB |
| Planar Q8 reads (2.125 MiB per restore) | 2,720 MiB | 340 MiB |
| Additional prefill-only scratch | 0 | 4 MiB |

GEMM reads and all original arithmetic still happen on both sides.
Requested bytes include repeated reads that could hit cache; no actual
VRAM/GTT bandwidth or prefill speed is inferred. Session 5's default
native decode runs do not by themselves prove eligibility for this
different prefill schedule.

## Matched physical comparison

Use the pinned assets, swap/VRAM controls and ABBA repetitions from
the [native compact recipe](SWIFT_MTP_COMPACT_HC_R28_2026_12_16.md).
In **both** arms keep a single stage, the same compact mode, pin
STRATA_LM_HIP=1, STRATA_PREFILL_LAYER_MAJOR=1, STRATA_PREFILL_LM_TOKENS=4096
and choose the same STRATA_PREFILL_LM_R placement. Use the same
--prefill 512, identical model/input IDs, precision, expert placement and
decode command. Both arms must actually run layer-major. Change only
STRATA_PF_LM_HC_UP_VIEWS, 0 versus 1. For the schedule above, require:

    strata prefill: layer-major compact HC Up request=0 scratch=0 restores=1280 reuses=0 bf16_write_bytes=5368709120
    strata prefill: layer-major compact HC Up request=1 scratch=4194304 restores=160 reuses=1120 bf16_write_bytes=671088640

For other schedules, expected restorations in A are 80 times the
sub-chunk count and in B are 80 times the super-chunk count. A's restore
count must equal B's restores plus reuses, with at least one real reuse.
These receipts are emitted after the compute and copy streams complete.
A fallback, missing receipt or diverging prompt schedule is not a
valid contrast. Check exact output IDs and proposal trajectories,
fresh-prefill wall time, TTFT, VRAM/GTT/swap, and short-generation
regression; repeat on a long prompt and run Needle separately.

The host test models both scratch slots and verifies first use, reuse,
half isolation, repeated layer/super-chunk visits, failed restore
invalidation, and exact headroom boundaries. It does not execute the
GEMMs or supply a physical speed/stability result.
