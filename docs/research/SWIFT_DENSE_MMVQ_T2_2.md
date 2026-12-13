# Swift q4_lite: same-input native MMVQ (T2-2)

**Experiment, off by default.** Set `STRATA_FUSE_DENSE_PROJ=1` before process
startup / graph capture in the GGUF `strata` engine built with
`-DSTRATA_GEOMETRY=q4_lite`. This is independent of the `.strata` and MIX
executables. No changes to the Swift IQ3_XXS / PLE Q8_0 files or VRAM budget.

- gfx1101 Wave32, exact mode, 2–4 columns. Native Q5_K, Q4_K and Q8_0 only.
  Two or three projections share the Q8_1 input. Each CTA still runs the
  original two-row MMVQ body, including the optional transposed reduction.
  Each output retains its own base pointer, row tail and column stride.
- GDN QKV + Z only on the serial path. QSA K/V and, if not on a separate
  branch, Q (including gate). With mixed quantization, fuse just the matching
  pair and run the other matrix normally. The shared expert tries this only
  after the interleaved and legacy LFUSE pair paths decline.
- Leave packed Q8, Q8 wave, RDNA K-quant overrides, integer tensor-core
  dispatch, B6, forced rows1, single-token and >4-column paths alone.
  No new scratch allocation. Different quantization or model placement
  can reduce the number of eligible launches to zero.
- `STRATA_DISPATCH_REPORT` records dense cat=1 var=32 (two) or 33 (three),
  with n_out equal to the sum of output widths. These are dispatch/capture
  counts, **not** hardware timings. Profiled QKV or K/V regions include
  any Z or Q work moved into them.

## Verification

```sh
cmake -S engine -B build-host -DSTRATA_CHECKS_ONLY=HOST
cmake --build build-host --target mmvq_fused_plan_test
ctest --test-dir build-host -R '^mmvq_fused_plan_test$' --output-on-failure

cmake -S engine -B build-swift -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DSTRATA_BUILD_TESTS=ON
cmake --build build-swift --target mmvq_fused_parity strata
ctest --test-dir build-swift -R '^mmvq_fused_(off|parity_ts[01])$' --output-on-failure
```

The GPU tests require gfx1101 (skip code 77 otherwise). Compare the same
Q8_1 buffer against ordinary native calls, with finite scales, guard zones,
odd row tails, mixed pairs and both TSUM settings. A skipped run is **not**
evidence of bitwise parity.

Before adoption, alternate separate runs of the existing Swift record command
with only this flag changed (0/1). Fix the model, PLE direct I/O, draft vocab,
spec depth, prompts and seed. Require actual fused dispatch, equal token IDs,
KLD ≤ 0.006, 32K Needle 3/3, no unintended swap/SSD spill, stable VRAM within
the display budget and repeatable Japanese/code decode gains. Compare actual
launches with rocprofv3, then time without profiling. Do not infer gains or
launch counts from the design estimate.
