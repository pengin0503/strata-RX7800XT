# Q4_0 native Tile16 target projections

**Opt-in, real GPU execution/performance unverified.** Set exactly
`STRATA_KFD_Q4_0_PROJECTION=1`; normal repack is required. The existing
native graph/model shape, vocabulary/embedding/head/VRAM admission remains
in force. A similarly named raw HIP MMVQ kernel is not interchangeable with
the native KFD Tile16 format.

The new Q4_0 Tile16 repack uses the GGUF wire 32-element block, exact
18 B (F16 scale + 16 code bytes). A 256-element per-row superblock is
8*18=144 B; a physical 16-row tile is 8*288=2304 B. Each 288-byte
subtile stores the 32-byte F16 scale plane and 16 consecutive packed
bytes for each output row. Lane16 selects the output row and the high
half-wave selects high nibbles (first 16 logical values low, second 16
high). Dequantization is the existing F16 WMMA contract: nonfinite scale
mapped to zero, F32 scale times signed `nibble-8` then F16 RN, F32
tensor-core accumulation. Finite half overflow behavior is not changed.

The Q8 and Q4_0 operators share a compile-time block32 capability/dispatch
contract, physical tile geometry and WMMA body, while each format has its own
actual symbol bank. The Q8 original full HSACO SHA256 remained exactly
`938babb702990710d5d0dadf8813ea3685050a493e9cc326693930ca3c856d74`
after extraction. No existing kernel body was replaced. Q4_0 has its own
small optional code object and repack, M16 and M32 symbols. M1/8/16 use M16,
M32/64 row or M32 verify use M32, and M64/128/256/384/512 prefill uses
M32 tiles. Verify retains explicit split-major F32 partials for S1/2/4.
M32 reuses each weight tile/dequantized fragment across two groups of 16
rows without a persistent F16 weight expansion or new transfer.

A physical 256-column Tile16 tile is 4352 B for the Q8 layout and 2304 B
for Q4_0. This is storage and logical weight traffic for equal shapes,
**not a claim that Q4_0 is quality-equivalent to Q8 or faster on the board**.
Q4_0 is a separate model quantization. M32 logically halves weight
tile loads/dequant work compared with separate M16 projections for a
32-row group. Quantization quality, occupancy and physical memory
bandwidth must be measured independently.

Both optional codecs need their own exact repacker/projection metadata and
byte/shape check. Heterogeneous Q4_0 FFN additionally requires the compiled
CUDA capability and literal `STRATA_CUDA_SM86_Q4_0_FFN=1`; without both
actual backend admissions the FFN split is rejected before CUDA uploads.
Q4_0 attention projections on AMD may coexist with already admitted CUDA
FFN codecs. No silent CPU, SSD, swap or backend substitute is allowed.

The historical ledger contains no adopted native target-layer Q4_0
Tile16 route. This is new support/optimization, not a repeat of a
previously failed precision or bandwidth toggle. No old measured
configuration changes by default.

## Hardware-free compile and target-board test

ROCm gfx1101 strict metadata (all Wave32, no scratch/spill/preload):
repack 12 VGPR / 12 SGPR, LDS0, arg24; M16 66 VGPR / 41 SGPR,
LDS8448, arg304; M32 90 VGPR / 41 SGPR, LDS16896, arg304. Both WMMA
arg304 are 48 explicit + 256 hidden COv5. The existing Q8 module was
recompiled with the same compiler and remained byte-identical.

Build the model-free optional test target and run on the real board:
```
cmake --build build-kfd-native-hsaco --target bench_kfd_q8_projection -j2
build-kfd-native-hsaco/bench_kfd_q8_projection \
  build-kfd-native-hsaco/hsaco --q4_0
```
The Q4 option runs the actual GPU repacker, verifies every scale and code
byte versus the canonical raw layout, then compares the M16 and M32
partial outputs bit-for-bit and against a dyadic exact CPU dot. Cases
include M1 through M512, split 1/2/4, nonfinite scales and distinct low/high
nibbles. The existing Q8 test remains available without `--q4_0`.
This target is not a speed measurement and is not claimed GPU-tested
in the hardware-free cloud.

Only promote after actual model quality, logits/token/Needle/KLD gates,
short/long prefill/decode, paired GPU placement, stable PCIe Gen3x4, zero
swap/SSD and full runtime validation pass.
