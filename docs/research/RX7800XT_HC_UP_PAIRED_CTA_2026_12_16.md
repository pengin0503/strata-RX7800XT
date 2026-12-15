# Swift HC Up: share the fold and finish each Q8_1 block in one wave

Base: `49d755a`. This is an implementation of the RDNA-specific
[H02 idea](SWIFT_ASTRA_OPTIMIZATION_WAVE2_2026_12_14.md), with one
512-thread CTA instead of two 16-column passes. It also removes half
the replicated coefficient generation from H01 without a third launch.
This targets the [measured HC cost](../RX7800XT_MEASURED_LEDGER.md);
that timing includes Down, not just these operations.

## What changes

* Opt in with `STRATA_RDNA_GR_UP_PAIR=1`. Only the native RDNA reader,
  gfx1101 Wave32, Swift 2048/4/256, BF16 or exact-FP16 Up and T=1,2,3.
  Streaming, fine-Up, other geometries and larger windows keep their
  original launch. HC weight quantization is not part of this candidate.
* 128 × 256 threads become 64 × 512. The same four lanes own each
  projection; the FMA order, four-lane sum, residual and stream sum
  are unchanged. Each CTA builds the normalized 256-vector once instead
  of twice. The matrix reads are **unchanged**. Logical Down-partial
  loads saved per token and eligible half: (128−64) × 256 × 8 × 4 =
  524,288 bytes; 40 MiB if all 80 layer halves qualify. This is not
  GDDR traffic; partials can hit cache. Larger CTAs and fewer groups
  may cost more than the saved work.
* Where the caller requests a Q8_1 output, a full wave writes each
  token's 32 mixed values and packs those registers directly. No
  inter-CTA atomics, device fences, or mixed reload. One eligible
  counter-backed Up launch therefore avoids 128 increments and 64
  resets, plus 8 KiB of mixed rereads per token. With no Q8_1 request
  the benefit is limited to the shared fold.
* Correctness fixes apply to both arms. RDNA previously attempted to
  increment a null counter for local Q8_1 requests from MTP. The small
  tiles now use a stream-ordered packing kernel only when the caller
  requested Q8_1 but owns no counter. This respects each token's
  independent destination. The 32-column kernel needs no such launch.
  The normal reader ignores absent injection partials and only CTA
  zero folds the injection outputs. Inactive streaming Down rows do
  not copy uninitialized lookahead weights.
* RDNA Q8_1 sums now follow the independent native quantizer: on
  gfx1101 with `STRATA_Q81_VEC4=1` (default) and 16-byte-aligned input,
  XOR offsets 1,2,16,8,4; otherwise 16,8,4,2,1. These differ even
  after half rounding: columns 0,1,16 = 1e8,1,−1e8 and all others zero
  give 0 vs 1. This repairs a pre-existing numerical discrepancy; do
  not compare accuracy or speed against the earlier tree as if this
  were only a scheduling change.

## Evidence and hardware gate

The HOST `hc_down_pair_plan_test` checks all 8,192 projected rows,
token/wave ownership, fallback policy and 4,096 scalar/vec4 reduction
cases. On the ROCm 10.2 gfx1101 build the six paired kernel objects
use Wave32, zero private bytes/spills, no atomic instructions, no
`ds_bpermute` and three static barriers (stock T1: five). BF16 T1
uses 50 VGPR and 1,584 bytes LDS versus 54 and 1,332 on the corrected
16-column arm. These are static results, not runtime speed or parity.

Build and run on the target before adopting:

    cmake --build build-swift --target hc_fp16_parity
    ctest --test-dir build-swift -R '^hc_(up_pair|down_pair|fp16)_parity' --output-on-failure

The paired fixture checks T1–3 plus T8 fallback, direct and captured
execution, BF16 and exact FP16, with/without pending application and
injection, counters, reversed counter-free destinations and unaligned
inputs. It compares state and independently quantized output bytes.
Exit 77 is a skip, not a pass.

For matched short JA/code and long continuations fix
`STRATA_GR_RDNA=1 STRATA_RDNA_GR_STREAM=0 STRATA_RDNA_GR_FINE_UP=0 STRATA_HC_PERSIST=0 STRATA_HC_Q8=0 STRATA_HC_REQ8=0`
and compare only `STRATA_RDNA_GR_UP_PAIR=0/1`. Test with and without
Q8_1 separately. Require the actual `strata HC Up pair: gfx1101 2048x256 UC32 T=1`
dispatch only for the candidate in plain decode (stats category 3,
variant 45, type 1, input 256, output 8192). Check token IDs and
logits, KLD ≤0.006, Needle 3/3, zero swap/unintended spill, and
matched quality and stability before enabling. Hold the same cap,
power profile, draft budget, prompts and generation lengths fixed.
