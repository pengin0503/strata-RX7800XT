# Swift q4_lite: same-input native MMVQ (T2-2)

**Two independent, default-off switches.** For plain decode, use
[`STRATA_FUSE_DENSE_T1=1`](#plain-decode-t1-2048-input). For multi-column
verification, set `STRATA_FUSE_DENSE_PROJ=1` before process
startup / graph capture in the GGUF `strata` engine built with
`-DSTRATA_GEOMETRY=q4_lite`. This is independent of the `.strata` and MIX
executables. No changes to the Swift IQ3_XXS / PLE Q8_0 files or VRAM budget.

- gfx1101 Wave32, exact mode, 2–8 columns. Native Q4_0, Q5_0, Q8_0, Q4_K,
  Q5_K and Q6_K.
  Two or three projections share the Q8_1 input. Each CTA still runs the
  original two-row MMVQ body, including the optional transposed reduction.
  Each output retains its own base pointer, row tail and column stride.
- GDN QKV + Z only on the serial path. QSA K/V and, if not on a separate
  branch, Q (including gate). With mixed quantization, fuse just the matching
  pair and run the other matrix normally. The shared expert tries this only
  after the interleaved and legacy LFUSE pair paths decline.
- Leave packed Q8/Q6, Q8 wave, eligible RDNA K-quant overrides, integer
  tensor-core dispatch, B6, forced rows1, single-token and >8-column paths
  alone when only the multi-column switch is set.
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


## Plain decode: T=1, 2048 input

The [December 15 session 3 ledger](../RX7800XT_MEASURED_LEDGER.md)
attributes **3.73 ms/round** to dense MMVQ **and** BF16 GEMV together.
This is not an isolated T=1 timing. The plain switch targets only MMVQ
projections that share the same Q8_1 vector and stream. It changes neither
BF16 GEMV nor the old 2–8-column setting, and adds no device allocations.

The [pinned Swift header](swift_deep_device_2026_12_14/swift_header.py)
has 14 Q5_K, 6 Q4_K and 10 IQ4_XS GDN layers. The trunk splitter preserves
the quantized rows and separates each 12,288-row matrix at row 8,192.
There are also 40 shared Q8_0 Gate/Up pairs and 10 QSA K/V pairs (on-disk
BF16; native_dense already converts these to Q8_0). Shape matches are
**not** proof of dispatch. For example:

- GDN on a side projection/DF branch, packed Q8, conflicting per-matrix
  Q8 cache hints, active IL/dense-I8 overrides, partial tiles, unsupported
  widths or non-gfx1101 devices keep their old paths. Shared Q8 direct
  SwiGLU has priority over the new pairing.
- With `STRATA_RDNA_Q6K=1` and `STRATA_RDNA_KQ_ALL` unset, the dedicated
  IQ4_XS path still wins. At most **70** eligible pairs (20 + 40 + 10)
  then replace **140** separate launches by **70**. With the RDNA override
  absent, at most 80 pairs participate. Neither is a total model launch
  count, an observed dispatch count, nor a measured speedup.

For K=2048, each Q4_K/Q5_K group now processes two neighboring rows with
one set of Q8_1 loads. Each old wave visits exactly the same quant blocks
and retains its accumulation order. The shared integer correction uses
the same activation sum twice, multiplied by the row-specific minima.
IQ4_XS keeps a four-row tile but no longer launches two waves whose
starting blocks (8 and 12) are out of range. Generic Q8_0 handles two rows
per group; Q8_WAVE handles two per wave using the existing FMA body.

### Checks before physical A/B

ROCm 10.2 gfx1101 compilation of the extracted kernel bodies with the
production q4_lite release flags, **not a GPU timing**:

| Path | VGPR/lane, old → pair | LDS bytes/group, old → pair |
|---|---:|---:|
| Q4_K | 26 → 26 | 384 → 768 |
| Q5_K | 31 → 34 | 384 → 768 |
| IQ4_XS | 50 → 94 | 1536 → 512 |
| Q8_0, cached and NT | 15 → 19 | 384 → 768 |
| Q8_WAVE | 52 → 78 | 0 → 0 |

All six candidates report zero scratch and compiler occupancy 16. Higher
live VGPR use is a risk, especially on IQ4_XS. For two rows in one
K=2048 iteration, Q4_K and Q5_K each take 12 instead of 16 static dot4
instructions per lane. Global load instruction counts in that loop are
24 → 18 and 28 → 22 respectively. The same weight bytes are read; cache
effects and actual bandwidth must be profiled separately.

CPU lane replay compared the extracted single-row and tiled dot bodies,
the ascending cross-wave partials, and a descending 16/8/4/2/1 XOR model
at the respective store lanes. With 512 synthetic Q8_1 inputs per variant
and 28 sampled rows, 2,752,512 pre-XOR FP32 values and 86,016 output
values matched bitwise (ASan/UBSan, CPU). This checks arithmetic and
addressing, not HIP execution, model quality, or actual graph replay.
The 112 unique weight rows used 163,072 bytes of the public first shard
[at revision 6e756eda6a](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf):
the first 12 QKV and 16 Z rows of layers 0/8/1 respectively, plus
the first 12 shared Gate and 16 shared Up rows of layer 0.

Use the build steps above, then run:

```sh
ctest --test-dir build-swift -R '^mmvq_fused_(plain_.*|off|parity_ts[01])$' --output-on-failure
```

The native parity executable compares every output byte with separate
dispatch and checks sentinel regions, untouched projections, explicit
fallbacks and independent switches. A skip is not a pass. Use the matched
Swift runner's `--arm dense-t1-pair` for plain A/B. Do not attach an MTP,
suffix or lookup drafter to either side. Require actual T=1 rounds and
the one-time candidate stderr line
`strata dense T1: fused 2048x(8192+4096) gfx1101` only in B. This marks
submission or capture; verify replay separately. Optional dispatch counts:
cat=1 var=36 (ordinary) or 37 (Q8_WAVE), ncols=1, n_in=2048. Apply the same
quality, resource, long-context and timing gates as above before promotion.
