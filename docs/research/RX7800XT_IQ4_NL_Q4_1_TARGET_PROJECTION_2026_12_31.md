# Native IQ4_NL / Q4_1 target projections on the shared block32 route

**Opt-in, no actual GPU execution/performance claim.** The exact flags are
`STRATA_KFD_IQ4_NL_PROJECTION=1` and `STRATA_KFD_Q4_1_PROJECTION=1`,
and normal repacking (not `--skip-repack`) is required. The existing
model graph, embedding, head, norm and physical placement checks remain.
The generic HIP raw-row kernels are not interchangeable with this KFD
Tile16 layout.

The native target adapter now distinguishes four 32-element codecs
(Q8_0, Q4_0, IQ4_NL, Q4_1), with a per-codec capability bit and actual
repack/M16/M32 operator bank. Both new formats use the same shared
compile-time one- or two-M16 WMMA body. The direct M1 path is optional with
`STRATA_KFD_BLOCK32_M1_DIRECT=1` after a baseline codec is admitted.
No additional persistent F16 weight expansion or GPU/host transfer.

## Wire and arithmetic contract

* **IQ4_NL (GGUF wire 20)**: 18 B per 32 values, 144 B per 256-value
  placement/repack unit. Tile16 288 B per 32-column subtile, 2,304 B
  per 256-column tile. Same physical scale/code locations as Q4_0,
  but the nibble is a nonlinear signed IQ4 codebook index, not q-8.
  The compact LUT comes from the exact canonical generated
  `KVALUES_IQ4NL` bytes. Three gfx1101 v_perm operations decode four
  nibbles to four signed code bytes; F32 finite-or-zero half scale times
  that signed byte, then F16 RN and the existing F32 WMMA order.
* **Q4_1 (GGUF wire 3)**: 20 B per 32 values, 160 B per 256-value
  unit. Tile16 320 B per subtile (16 d-half values, 16 m-half values,
  then 16 rows of 16 code bytes), 2,560 B per 256-column tile.
  Per-row half scale d and half min m each convert to F32; a nonfinite
  component becomes zero independently. Weight = F16 RN(d * q + m),
  q in [0,15]. F32 d*q is exactly representable for a finite half and
  integer nibble, then affine addition and final half RN. This preserves
  the canonical low-nibble first 16, high-nibble second 16 arrangement.

The physical block32 superblock contracts are shared with the CUDA FFN
worker. The NVIDIA projection type has its own physical Tile8 layout,
not the AMD Tile16 layout. Heterogeneous IQ4_NL or Q4_1 FFN requires
the independently compiled and explicitly enabled CUDA kernel path
(`STRATA_CUDA_SM86_IQ4_NL_FFN=1` or `STRATA_CUDA_SM86_Q4_1_FFN=1`)
as well as AMD symbols and its corresponding native flag. If either
backend is absent or not opted in, that FFN type is rejected before CUDA
partition upload, never silently substituted. The hardware-free
`--native-projection-capabilities` JSON uses the very same manifest
identities, but reports no runtime or model compatibility proof.

## Validation

All four code paths reuse the source body with compile-time codec and tile
size; the three pre-existing Q8/Q4_0/direct-M1 complete HSACOs reproduced
identical SHA256:
`938babb702990710d5d0dadf8813ea3685050a493e9cc326693930ca3c856d74`,
`4e08b74566582a862ece8b339eb6eaeea51c61fbe1f25de57646a1f99971ff3a`,
`d6d2df6231ac96d58726f0b16cf4eb846894b9fb2323e6ec0ac5d362b866cf19`.

New gfx1101 strict metadata (repack, M16, M32, direct M1):
IQ4_NL VGPR 12/62/86/56, SGPR 12/41/41/21; Q4_1 VGPR
12/67/91/60, SGPR 12/41/41/19. Both have LDS 0/8448/16896/0,
Wave32, no spills/scratch/preload, descriptor ABI 24/304/304/304.
The host projection tests exercise distinct codec flags, matching bank
symbol, M1 through M512, S1/2/4, exact wire sizes, rejection of raw
layout/transpose and invalid precision, and all 65,536 four-nibble
LUT combinations against the canonical table. The model-free real-board
fixture supports the exact new repack, M16/M32 and direct M1 parity
paths (run separately on actual gfx1101; see qualification commands).
Physical bytes and compiled resource use are not measured tok/s.
