# Q8_0 native target projection via real Tile16 operators

**Experimental, default OFF, hardware unmeasured.** Opt in with literal
`STRATA_KFD_Q8_PROJECTION=1` and normal repacking (not `--skip-repack`).
This is a per-role projection capability for the native model adapter,
not approval of an arbitrary Q8 GGUF architecture, full Q8 model VRAM
fit, Q8 token embedding or output head. Existing model admission, tensor
shapes, vocabulary constraints, VRAM limits, and supported graph remain.

The AMD Q8_0 Tile16 repacker and DFlash2 M<=16 WMMA are already present in
`glimmer_dflash2_gfx1101.hip`, but the common target registry previously
accepted Q8_0 only for repack, not row/verify/prefill. Existing raw-row Q8
matmul kernels are not Tile16-compatible. The existing native Tile16
M16 kernel also ignores grid.y, so binding it to an M32+ launch would
silently omit rows. The new route:

* Reuses the actual DFlash2 native Q8 tile symbol for M1/8/16 and M16
  verification. Preserves weight scale finite-mask, F16 rounding, Wave32
  multiplication/accumulation, F32 output and split-major partial layout.
* Adds a separate M32 Tile16 WMMA operator for M32/64 row, M32 verify and
  M64/128/256/384/512 prefill. Two M16 fragments share each loaded Q8
  weight tile and its F16 dequantization. Relative to invoking one M16
  projection for each 16 rows, a complete M32 tile halves weight
  tile loads/dequant work; LDS and accumulator lifetimes rise. No new
  persistent tensor or transfer. M32 tiling, grid.y row base, and grid.z
  split-K output stride are explicit.
* Uses wire geometry 32 elements / 34 bytes from the common GGUF contract;
  256-element partition/repack superblocks are exactly 8*34 = 272 bytes.
  Q8 uses F16 input, not the IQ3 I8/scale activation path.
* Requires the actual repack, M16, M32 Wave32 no-scratch, no-preload symbols
  with their exact 24/304/304-byte kernarg contracts. Missing/mismatched
  code objects, incompatible tensor dimensions or byte count and raw
  layout are rejected, not routed to a different codec.
* AMD+CUDA FFN placement needs the independent compiled CUDA Q8 FFN
  capability and explicit `STRATA_CUDA_SM86_Q8_FFN=1` as well as the AMD
  flag and native symbols. Common physical format classification alone
  does **not** admit a CUDA operation. With the old CUDA header or either
  feature missing, Q8 FFN is rejected before CUDA slice upload. AMD Q8
  attention projections may use the existing five-format CUDA FFN routes.

The historical ledger includes Q8 DFlash drafter results, not a target
layer Q8 result. No new timing or quality claim is drawn from them.

## Compile evidence

Separate M32 object: 86 VGPR, 41 SGPR, 16,896 B LDS, Wave32, no spills,
no scratch, 304-byte COv5 descriptor (48 explicit + 256 hidden), preload0.
The initial loop-unrolled attempt used 220 VGPR; narrow scheduling avoids
that register inflation. Existing DFlash2 source was unchanged and the
actual targeted compile resolved Q8 repack (12 VGPR/14 SGPR, LDS0, arg24)
and M16 projection (107 VGPR/25 SGPR, LDS8448, arg304); both Wave32,
zero spill/scratch and no kernarg preload. Existing unrelated IQ3
occupancy-target warnings were observed in the unchanged DFlash2 TU.

## Board qualification

Without any model download, build and run this dedicated target:
```
cmake --build build-kfd-native-hsaco --target bench_kfd_q8_projection -j2
build-kfd-native-hsaco/bench_kfd_q8_projection build-kfd-native-hsaco/hsaco
```
Normal offline build supplies the DFlash2 and new Q8 projection HSACOs.
The benchmark runs the actual GPU repacker, original M16 and candidate
M32 for M1/8/16/17/31/32/64/128/512, split 1/2/4 (large cases split1).
It compares exact dyadic CPU dot results and bitwise original M16
partials; signed code extremes and masked nonfinite scales are included.
This tool is a correctness screen, not a model-speed claim.

On the actual target model, separately qualify finite output, logits/
token quality, KLD, Needle, short and long context/prefill/verify speed,
VRAM/RAM/0 swap/no SSD, and normal CUDA Gen3x4 relay when both routes
are admitted. Keep the candidate opt-in until these pass.
