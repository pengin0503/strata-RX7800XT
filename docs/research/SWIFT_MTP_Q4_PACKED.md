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

## T=3 ordered packed draft head (2026-12-16, experimental)

This is **not** a smaller draft vocabulary or a wider speculative window.
The [measured ledger](../RX7800XT_MEASURED_LEDGER.md) reports that the
95K → 48K screen reduced committed tokens per round from 2.42 to 1.66,
and fixed widths 4–6 regressed on the tested prompts. Keep the Swift-matched
drafter, 95,324 IDs, T=3 and all verifier/rollback decisions unchanged.
The earlier packed-head screen reduced MTP time from 1.679 to 1.395 ms;
it does not establish that the latest 156.06 tok/s stack ran a packed head.

On an eligible single-column greedy packed-head call, the fused projection
uses 64 blocks × 8 waves. Each wave traverses 186–187 rows before publishing
its online softmax partial. The optional ordered path instead projects
2,979 blocks × 4 waves × at most 8 rows. A second kernel assigns one thread
to each of the original 512 row sequences. It preserves their 512-row stride,
the eight-way then 32-way butterfly order, tie-breaking by subset index, and
the final vocabulary map. No row is screened. Both paths launch twice.
The trade-off is more fetches of the same 2,304-byte Q8_1 activation and
762,592 logical bytes of logit writes and reads per step; the existing
`head_logits_` allocation is reused. The ordered reduction is one workgroup
and may itself limit throughput. Neither grid size nor static register counts
are physical speedups.

Repeat the HIP test above with `STRATA_MTP_Q4_PACKED_NT=0` and `=1`.
In addition to the original logit checks, it compares graph-replayed token
IDs and FP32 probabilities bitwise with the fused path at 512, 513 and
95,324 rows. An all-zero replay forces a full tie without rebuilding the
graph. Missing hardware (77) does not satisfy the gate.

For full-model A/B, keep `--mtp-q4 head --spec 3`,
`STRATA_MTP_Q4_PACKED=1` and `STRATA_MTP_Q4_FUSED_ARGMAX=1` in both arms.
Start a fresh process for each arm. Set `STRATA_MTP_Q4_ORDERED=0` in A,
`=1` in B. Require exactly the matching selection line in stderr:

```text
strata mtp: packed Wave32 fused projection rows=95324
strata mtp: packed Wave32 ordered projection rows=95324
```

These lines indicate recording/dispatch, not completed work. Require actual
neural proposals, identical acceptance/round counts and output IDs, and the
quality/resource gates above. Alternate at least three pairs on short JA,
code, and 32K + sustained continuation, with graph replay on/off separately.
Measure untraced overall committed throughput and profile draft-head plus
reduction time separately. Recheck against a non-requantized draft head
before considering adoption. Missing/unsupported flags, coupled sampling,
Top-2, slot batches and short grids keep their prior paths.
