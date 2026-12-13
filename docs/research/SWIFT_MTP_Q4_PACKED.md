# Swift q4_lite: Wave32 draft-head trial (T2-1)

Off by default. For an existing Swift invocation using the 95,324-token
draft vocabulary, keep the same model, PLE, MTP pack, context, prompts, RNG,
and cache settings for all three runs:

1. Current record: no additional flag. The MTP pack's Q4 projections do not
   select a Q4 vocabulary head.
2. Quantization control: add `--mtp-q4 head` alone.
3. Packed trial: add `--mtp-q4 head` and set `STRATA_MTP_Q4_PACKED=1`.
   Require the startup log to contain `Q4_0 packed Wave32`. A missing marker
   means that the packed path was **not** tested.

The flag only applies to the gathered draft subset on the same gfx1101
Wave32 device (width 2048, no peer split). It does not modify the target
head, verifier, or the on-disk model. The subset is quantized once at bind
using the existing Q4_0 conversion. If the main head itself is Q4_0, keep
the generic path: preserving its original codes need not reproduce its
existing dequantization/requantization behavior.
A chunked gather reuses the final allocation. The subset matrix alone takes
`95324 * 64 * 18 = 109813248` bytes (104.7 MiB), versus 152.7 MiB for Q6_K.
This is a layout calculation, not a measured increase in available VRAM.

## Checks

From the repo root, with `$build` pointing to an existing gfx1101 HIP build:

```sh
cmake -S engine -B build-head-host -DSTRATA_CHECKS_ONLY=HOST
cmake --build build-head-host --target mtp_q4_packed_test
ctest --test-dir build-head-host -R '^mtp_q4_packed_test$' --output-on-failure
cmake -S engine -B "$build" -DSTRATA_PARITY_MTP_Q4_PACKED=ON
cmake --build "$build" --target mtp_q4_packed_parity
ctest --test-dir "$build" -R '^mtp_q4_packed_parity$' -V
```

The HIP check runs the packed kernel through graph capture and replay and
requires bitwise equality with one ordinary Q4_0 MMVQ per column, including
an odd row tail and the real vocabulary shape. Exit 77 is a skip, not parity.
Q4 draft choices can differ from Q6_K. Check actual acceptance, final tokens,
KLD (≤0.006), Needle 3/3, repeatability, 15360 MiB display cap, zero unintended
spill and JA/Code throughput before adoption. Do not infer any speedup or
quality result from the kernel test.
