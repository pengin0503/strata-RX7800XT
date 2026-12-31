# Native same-codec block32 fused gate/up
Candidate, not a measured performance result. Default OFF:
`STRATA_KFD_BLOCK32_FUSED_GU=1` (literal 1).
The separate native codec flag and corresponding resolved projection/repack
symbols remain mandatory. No model-name or file-level quant-label admission.

## Contract and integration
- Q8_0, Q4_0, IQ4_NL, Q4_1 same-codec Tile16 gate/up pairs share one
  activation tile and one WMMA dispatch in decode, prefill and verify.
  Mixed pairs retain independent projections. Each accumulator's K/block/
  half-fragment order is unchanged. The shared fragment source preserves
  independently rounded FP16 weights, including nonlinear IQ4 and affine Q4_1.
- The epilogue is the existing separate SiLU exp2 expression and FP16
  conversion, without an extra accumulator-finiteness clamp. No lossy
  approximation, reduced dimensions, token pruning, or changed down weights.
- Row/verify require a known FP16 down consumer; IQ3 packed down uses the
  existing separate path. Prefill consumes the admitted FP16 route. Flags,
  exact codec, shape, alignment, buffer coverage and disjoint input/output
  ranges are checked. The output borrows the idle gate scratch after attention
  completes; the post-norm input is a distinct allocation. PM4 barriers before
  the producer and after it are retained. Direct M1 is selected only if its
  existing separately qualified path is available and requested; a missing
  fusion symbol falls back to the previous projection pair.
- `glimmer_block32_gu_gfx1101.gfx1101.hsaco`, twelve opt-in entries
  `glimmer_{q8,q4_0,iq4_nl,q4_1}_gu_{m16,m32,m1_direct}_kernel`.
  Host ABI: four 64-bit addresses, three signed 32-bit sizes, zero padding;
  48 bytes. Loader verifies Wave32, no scratch or preloaded arguments,
  exact argument size and LDS (8448, 16896 or 0), as well as native codec
  availability. No extra HSACO is loaded by default.

## Logical traffic and dispatch reduction
The old path stores gate and up as two FP32 matrices, then reads both
for SiLU. Fusing eliminates **16 x I bytes per row per layer** (319,488
bytes at I=19,968); it still writes the same FP16 down activation and
reads the same weights. Three dispatches become one and the interstage
barrier is unnecessary; the activation tile is staged once rather than
twice. These are logical traffic quantities, not measured VRAM bandwidth
or tok/s. Register pressure increases and performance may regress;
qualify M1, verify and long prefill independently before promotion.

## Offline verification
Real ROCm 10.2 gfx1101 compilation, strict COv5 metadata, descriptor
checks and unchanged baseline code objects:
| Codec | M16 VGPR | M32 VGPR | Direct M1 VGPR |
| --- | ---: | ---: | ---: |
| Q8_0 | 90 | 122 | 82 |
| Q4_0 | 99 | 131 | 86 |
| IQ4_NL | 94 | 126 | 83 |
| Q4_1 | 99 | 133 | 86 |

All twelve: SGPR22, Wave32, no SGPR/VGPR spills, private segment 0,
descriptor preload 0, actual kernarg size 48, max LDS 16896 bytes.
A full SHA256 comparison of Q8_0, Q4_0, IQ4_NL, Q4_1 and original
direct-M1 code objects before/after extraction of the shared fragment is
byte-identical. Existing measured defaults are therefore unaffected.
Host tests exercise positive shapes, all four codecs, direct-M1 availability,
disabled flags/caps, mixed types, unsupported down precision, invalid
shape, overlap and insufficient buffer size. Board output parity,
actual speed and energy are unmeasured; keep OFF until a controlled,
matched-device and matched-model A/B is obtained.
