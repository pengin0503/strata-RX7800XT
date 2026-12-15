# Native Swift prefill: paired shared WMMA + SwiGLU

`STRATA_PF_SHARED_PFG=1` is an opt-in alternative to **the same S23 FP16
PFG arithmetic** on gfx1101 (set `STRATA_PF_GEMM=1` on both sides).
Swift's pinned GGUF revision `6e756eda6afacf513878395e435ba72364288f1d`
has Q8_0 2,048 × 512 gate/up on all 40 layers. Runtime checks the real
formats, payload extents, shape, device, scratch and selected GEMM; the
public header alone does not establish a reached path.

Each Wave32 of the S23 128-row tile ordinarily holds two FP32 accumulator
tiles for 32 features of one projection. The paired kernel instead holds
one tile of gate and one of up for the same 16 features. There is no
cross-wave exchange or second reduction. It keeps the same A/B operand
order, FP16 weights from the same dequantizer, 32-wide K steps and ordered
16-wide WMMA updates. Each lane executes the same FP32 SwiGLU and saturated
FP16 rounding as the standalone producer. The shared down and its BF16
scalar gate use their existing code. Both chunk-major and layer-major use
the paired path where eligible.

| Fresh piece, per eligible layer | Separate S23 | Paired |
|---|---:|---:|
| Gate+up global FP32 stores, 8,192 × 512 | 32 MiB | 0 |
| Gate+up global FP32 reads by SwiGLU | 32 MiB | 0 |
| FP16 H stored for down | 8 MiB | 8 MiB |
| Kernels (not counting the two identical weight decodes) | 3 | 1 |

The 64 MiB cut is **logical** intermediate traffic, not measured GDDR6 or
PCIe bytes. Tile count at 8K is 512 across both projections in either
case; WMMA work and payload bytes do not decrease. Both decoded weights
fit in two slices of the existing GEMM scratch (4 MiB or 4.125 MiB with
`STRATA_PF_PAD=1`). No new buffer or synchronization. Existing fallback
arena reservations are unchanged, so this is not a peak-VRAM reduction.

Other shapes/quantizations, pieces below 4,096, different architectures,
WMMA V2, range/NaN/cold diagnostics, FP16-I/O and the weight-cache
policy keep their old paths. An eligible launch failure is not a
silent fallback. Default inference and decode are unchanged.

## Hardware-free evidence

The production q4_lite TU emitted real gfx1101 Wave32 objects with
LLVM 19.1.7 and ROCm 10.2 AMD Clang 24, `-O3`:

| Per projection CTA kernel | Clang 19 VGPR | ROCm 10.2 VGPR | SGPR | LDS bytes | Scratch / spills |
|---|---:|---:|---:|---:|---:|
| Separate S23 128 × 128 | 197 | 194 | 19 | 40,960 | 0 / 0 |
| Paired 128 × (64 + 64) | 193 | 192 | 21 | 40,960 | 0 / 0 |

Setprio off/on has the same resource counts. Static kernel bodies have
16 WMMA and 8 wide global loads on both sides; the paired body has 32
FP16 stores instead of 64 FP32 stores plus the separate consumer. These
are compiler and operation counts, **not** time, occupancy or quality
measured on a GPU. All 23 earlier WMMA TU function bodies were byte-identical
in the ROCm 10.2 device objects against `fc902d6`. No RX 7800 XT was available.

- `ctest --test-dir <host-build> -R '^prefill_shared_pfg_test$' --output-on-failure`:
  14 tile/tail shapes through 8K, 4,608 paired FP32 dot and SwiGLU checks
  with Q8-like half weights and exact output-map coverage.
- On a gfx1101 native q4_lite HIP build, build
  `hip_prefill_shared_pfg_parity` and run
  `ctest --test-dir <hip-build> -R '^hip_prefill_shared_pfg_parity$' --output-on-failure`.
  This compares the actual Gemm/Q8_0/SwiGLU path with the actual candidate
  at 4,096/4,097/8,191/8,192, padded/unpadded, using exact FP16 words and
  canaries, including signed zeros, large values and NaNs. Skip 77 is
  not a parity result.

For engine A/B, use the same binary, Native Swift assets, cache/residency,
and real uncached 8,192-token prefill pieces (at least 8,193 prompt IDs).
Set `STRATA_PF_GEMM=1`, `STRATA_WMMA_GEMM_V2=0` and
`STRATA_PF_W16_CACHE_MIB=0` in both arms. Vary only
`STRATA_PF_SHARED_PFG=0/1`; test padded/unpadded separately. Require B
to log `strata prefill: paired shared PFG SwiGLU (8192 tokens,...)` and
no such dispatch in A. Environment-cleaning runners must not strip
these settings. Alternate runs and compare actual prefill and TTFT,
short JA/code controls, matched logits and output, KLD, Needle, quality
and zero unintended spill. Also compare against the strongest measured
control; parity with S23 is not proof of a win over other backends.
