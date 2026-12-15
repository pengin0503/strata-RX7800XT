# Shared Q8 direct SwiGLU (gfx1101)

Opt-in via **STRATA_SHARED_Q8_SWIGLU=1**. This is a single-target-row
architecture experiment, not a change to the 260 / 1,000 tok/s, 12,000 tok/s
prefill, 1M-context and quality goals. No model file, weight, sampling,
context, rollback, placement budget or optimizer default changes.

## What runs

In the native single-request verifier, the shared expert uses the same
quantized hidden vector for Gate and Up, then only their SwiGLU product
reaches the Down projection. Two separate native MMVQs materialize two
vectors that no later operation observes. The new grid consumes the
same Q8_1 bytes for both dots and writes just the SwiGLU product to the
existing gate scratch. The second grid reuses the stock Q8_1 encoder.
The input and output Q8_1 images may share storage: all input reads finish
before the second grid writes. The Down projection and optional shared
scalar gate are unchanged. No new device allocation or synchronization.

For native Swift IQ, ordinary decode still uses the verifier: native
packs require --spec >= 2 to load, **not** two actual target rows.
Measure actual one-row rounds with no MTP, lookup or suffix proposal,
and report speculative widths separately. Default prefill and T>=2
retain the existing projection paths, including interleave and LFUSE.
The public pinned Swift GGUF first-shard directory (revision
6e756eda6afacf513878395e435ba72364288f1d) has Q8_0 2048 x 512 Gate and Up
on all 40 model layers. Do not assume that every other artifact shares
these formats, or that shape metadata proves dispatch.

There are two comparison arms. Without Q8_WAVE, the candidate uses the
standard stock large-K four-warp-per-row dots, same NT choice per weight
matrix, same sequential cross-wave adds and XOR tree. With
STRATA_Q8_WAVE=1, the 2048-input candidate preserves the existing
one-wave-per-row FMA order (two FMA steps for each of four virtual
partitions, adds in their original order). It leaves other Wave shapes
alone. Packed/in-place registered weights, higher-priority dense I8 TC,
unsupported shapes, non-gfx1101 devices and explicitly unfused SwiGLU
retain their paths. Both arms preserve vec4 vs scalar activation
quantization; they do not silently substitute one sum tree for the other.

## Evidence before hardware A/B

Production TUs and parity fixture compiled on Dot Linux using Clang
19.1.7, HIP 7.1 headers, gfx1101 Wave32 code generation. These are device
assembly resources, not occupancy/time measured on an RX 7800 XT:

| Gate/Up matrix kernels only | VGPR per variant | LDS (B/CTA) | Static scratch (B) | Combined code bytes |
|---|---:|---:|---:|---:|
| Two standard Q8 GEMVs | 15 | 384 | 0 | 1,328 |
| One fused, cached or NT | 25 | 768 | 0 | 1,040 |
| Two established Wave32 Q8 GEMVs | 53 | 0 | 0 | 2,784 |
| One fused Wave32 | 77 | 0 | 0 | 2,320 |

Fusing removes one graph node and **shared activation load requests**
in paired dots. It does not remove Gate/Up weight bytes or halve VRAM
traffic; the same input vector may already be cache-hot. At 512 outputs,
the product path requests 4,096 fewer bytes of global intermediate
FP32 traffic per layer (160 KiB across forty layers). The higher live
VGPR count of the Wave candidate may reduce latency hiding. Neither the
instruction/code count nor the static register report proves a time win.

The extracted device bodies compared bit for bit against the original
separate dots plus SwiGLU in CPU SIMT replay: 4,928 generic output rows
(NT and cached) and 704 Wave output rows, using the same sum trees and
including signed weights, nonzero scales and non-multiple-of-1024 K.
The CPU uses libm exp, not the GPU transcendental implementation. CUDA
runtime / HIP device parity, token parity and machine throughput remain
unmeasured.

## Reproduction / acceptance

Run the synthetic tests on a gfx1101 machine with a q4_lite HIP build:

    cmake --build build-swift --target mmvq_fused_parity strata
    ctest --test-dir build-swift -R '^mmvq_shared_swiglu_' --output-on-failure

The fixture compares Q8_1 bytes including scales/sums, alignment/guards,
in-place Q8_1 images and distinct images, small/tail K, both Q8_1 trees,
NT/cached, Wave priority and the actual shared_expert_multi Down output.
Skip 77 is not evidence of parity.

Compare otherwise identical runs with STRATA_SHARED_Q8_SWIGLU=0 and =1.
In one pair set STRATA_Q8_WAVE=0; in a separate pair set it to 1 (the
stronger previously measured option in the ledger). Do not compare
changing both flags. On separate diagnostic native launches, assign distinct
paths such as STRATA_DISPATCH_REPORT=/tmp/swift-A.dispatch.json and
/tmp/swift-B.dispatch.json (this variable is an output path). Find kDense cat=1
var=34 (generic) or var=35 (Wave), type=8, n_in=2048, n_out=512, ncols=1.
Require nonzero matching dispatch in B and no such dispatch in A; capture
counts are not launch timing. Time separate, uninstrumented A/B with the
same model, prompts, thread placement, caps, actual row count and clocks.
Require median/range over at least three interleaved repeats, exact IDs,
KLD <= 0.006, Needle 3/3, no spill/swap, no short JA/code or long-decode
regression, and repeatable improvement against the strong control. This
experiment remains disabled by default until those checks pass.
