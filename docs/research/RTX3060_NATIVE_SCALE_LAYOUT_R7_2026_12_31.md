# Native SM86 row-scale layout (R7)

Base `5f98cfa899e364bc8d5c6c3a48ff9f6704abb50b`. No physical GPU measurement.
`STRATA_CUDA_SM86_ROW_SCALE_NATIVE=1` (default OFF) uses the actual
KFD relay's `[row, block]` scale mirror in IQ3-only and IQ3/mixed K-quant
Gate/Up projections instead of transposing every prefill/verify chunk on
the CPU. Other callers with block-major scales and the M=1 case retain the
original layout; down projection still uses its existing block-major
intermediate. Graph capture/replay checks the real layout and falls back
rather than consuming an incompatible scale view.

The new GPU scale load maps each warp to four rows times eight adjacent
scale floats, then writes to a `row*8 + (block ^ (row&7))` shared swizzle.
All 128 destination slots are uniquely owned; each 32-lane producer has a
unique bank and the eight distinct consumer rows for each fixed block
also have unique banks (four lanes broadcast the same scale). The existing
IQ3 weight decoder, MMA arithmetic and scale values are unchanged. Mixed
FP16 consumers use the existing row-major dequantizer. No extra GPU
transpose launch or scratch, same PCIe byte count. This is one reusable
layout mechanism, with 18 compiled kernel variants, not 18 improvements.

For CPU-only H=6656, ABBA median of warmed 2,000-iteration staging runs
(16 samples per arm, same input and checksum) was 3.858 -> 3.580 us per
16-row chunk, 18.254 -> 12.852 us per 64-row chunk (~29.6% host staging
reduction in this fixture). These include copying activations, not GPU
execution or actual pinned transfer. Host test covers all row/block
swizzle slots, both layouts, last chunks and mixed formats. Official
CUDA 13.2.86 nvcc compiled all 18 new native kernels for sm_86, zero
warnings or spills. CUDA cubin ELF `.text` comparison with R6 (normalized
added false template parameter and anonymous namespace hash) found all
97 existing kernels byte-identical, zero differences. Device performance
and output parity are unmeasured pending A/B.

Optional `STRATA_CUDA_SM86_RECEIPTS=1` emits
`[STRATA FLAG] STRATA_CUDA_SM86_ROW_SCALE_NATIVE selected=N eligible=M`.
Eligibility requires an actual M>1 row-major input mirror and at least one
IQ3 Gate/Up. Counts are committed only after successful direct or graph
execution/D2H fence; capture itself cannot count. Keep receipt setting and
input/workload fixed across A/B.
