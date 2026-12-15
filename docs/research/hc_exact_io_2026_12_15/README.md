# Exact HC weight I/O on gfx1101: rate vs decode cost

Research and reproducible compiler/CPU probes only. **Keep the runtime
BF16 path unchanged.** The user-level 260 / 1,000 / 12,000 tok/s,
1M context and quality goals are unchanged. This note does not
replace any goal with a partial throughput figure.

## Contracts and results on real weights

The pinned Swift GGUF has Q8_0 source HC down/inject and up.
The default canonical path uses rounded BF16; this is not equivalent
to the existing HC-Q8 experiment, which is allowed to quantize the
BF16 target again or use quantized activations. Compare these three
layouts against the *same* BF16 values and per-lane FP32 FMA order:

1. **F12/32:** accept finite BF16 with at most a 14-span nonzero
   exponent band in a 32-element block, reserve exponent code 0
   for both signed zeros. Store 48 B of 12-bit values plus a separate
   1-byte exponent origin. No Q8 provenance required. A nonzero
   subnormal, nonfinite, or overwide band refuses conversion before
   any write. The simple whole-buffer layout only fits if all blocks
   qualify, so it needs no per-block fallback/index on the GPU.
2. **Original Q8 lattice:** keep the original 32 bytes of signed
   codes and 2-byte half scale, not newly quantized codes. Rebuild
   each BF16 weight as RNE(d * q) before the FP32 FMA. The binary16
   significand (11 bits) times a signed byte's magnitude fits FP32
   exactly, so BF16 round-to-nearest-even is the only weight rounding.
   Only accept finite source scales and attest that the source
   transform produced the canonical BF16 values for the target
   descriptor. A model with arbitrary canonical BF16 cannot use
   this format without equivalence evidence.
3. **Exact FP16 operand view:** a compute control, not compression.
   Accept any value that round-trips losslessly, preserving signed
   zero and detecting span and alignment issues at load time.
   Finite BF16 exponent fields 110..142 are always representable,
   exp 103..109 only when the low bits permit exact FP16 subnormals,
   and the other nonzero finite values fail. Reject nonfinite. The
   compiler can use FMA_MIX on gfx1101, with the original FP32
   activation and accumulator.

Samples are the **attention** half (one Down, one Up each) of layers
0, 13, 20 and 39; no routed models, FFN HC half or 4 inject rows are
in the sample. In the original merged source the inject rows are the
last four rows of down_inject; the probe takes only its first 256.
All 16,777,216 weights matched bit for bit with **both** exact storage
paths, all 524,288 F12 blocks packed, and both paths gave exactly the
same results after every ascending-coordinate FP32 FMA in CPU replay.
This does not test the full GPU HC state transition. The widest local
exponent span was 7, despite weight-wide spans of up to 17. All sampled
weights are also exactly binary16-representable (including FP16
subnormal values), but the remaining tensors/other models are not
covered. The exhaustive CPU boundary check covers 16,252,928 finite
binary16-scale / signed-byte pairs against an independent integer
rounding oracle and all 65,536 raw BF16 patterns (8,704 are finite and
exactly binary16-representable).

Negative controls: using d * q **without** the BF16 RNE changes
16,086,771 BF16-reference FP32 operands. Re-quantizing BF16 to Q8
using the existing max/127 scaling and round/clamp rule, then returning
to BF16 changes 10,244,354 values. Those are operand counts, not a
measurement of KLD or task-quality loss.

## Full-size extrapolation and static cost

For 80 HC halves with 8192 × 256 Down and 256 × 8192 Up,
full usage would request 671,088,640 B of matrix weights per token
before caches, inject, alignment and workspace. F12/32 would remove
157,286,400 B (23.44%); the Q8 source lattice would remove 314,572,800 B
(46.875%). These are **logical weight bytes saved if all matrices
qualify and nothing is duplicated**, not measured DRAM counters. The
exact-FP16 operand view uses the same weight bytes as BF16.

LLVM 19.1.7, gfx1101 Wave32. The fragment compares actual dot8
arithmetic and operand fetches, using 4/8 groups per lane as in RDNA HC
and 1/3 token consumers. It is not a generated full
rdna_gr_down/up kernel. Weights use non-temporal loads; synthetic input
fetch is the same across arms (not HC's LDS staging). The FP16 control
is the stock 16-bit format with provably exact values and mixed FMA.

| T / terms | BF16 VALU | F12 VALU | Q8 lattice VALU | Exact FP16 VALU / FMA_MIX |
|---|---:|---:|---:|---:|
| 1 / 32 | 65 | 330 | 245 | 46 / 32 |
| 1 / 64 | 115 | 650 | 492 | 77 / 64 |
| 3 / 32 | 125 | 375 | 295 | 108 / 96 |
| 3 / 64 | 223 | 736 | 600 | 204 / 192 |

Every fragment has zero scratch. Metadata for F12 and Q8 costs more
VMEM instructions even though fewer weight bytes are requested.
F12 occupancy estimate is 12 instead of 16 for three of the four
configurations; Q8 drops to 12 for 3/64. Exact FP16 keeps the BF16
occupancy estimate at 16 across all four and does not add VMEM
instructions, but can increase instruction encoding size at T=3.
See the [AMD RDNA3 ISA](https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content#page=75)
for VOP3P mixed-input semantics; compiler-output counts are not
silicon utilization or latency.

**Decision:** reject direct F12 and lattice decode as deployment
candidates until their extra decode work can be placed outside the
critical load/FMA body. The byte savings alone do not establish speed.
Delayed materialization in a small reusable BF16 staging cache could
recover the savings only if extra launches, traffic and synchronization
are actually hidden; compare against plain non-temporal BF16 with
DRAM counters, not an ideal roofline. The exact FP16 operand format
is the better *arithmetic* follow-up. A real design must cover every
reader (prefill, one-row decode, multi-row verify, final head HC,
split/layer placements) without keeping two resident copies or swapping
shared storage under in-flight graphs. Require validated origin/shape,
exact GPU outputs including FP16 subnormals, no quality regression,
and repeatable physical wins. Nothing here enables it as a flag.

## Reproduce

The four inputs are raw 4,524,032-byte ranges from the [pinned Swift
shard](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf).
Column offset is the HTTP range start; inclusive end is
offset + 4,524,031. Require HTTP 206, matching Content-Range and SHA256.
No raw weights are embedded here.

| Layer | Offset | SHA256 |
|---|---:|---|
| 0 | 1727083232 | cf6527f52203c5fad3a6f2067a9cebb1289e0da7919411ea815ebafe0d1fc850 |
| 13 | 5707883744 | 9243edd323fa40aee3a13d19d5acabd4da66b81f8343525e4069a662fd6fe868 |
| 20 | 8189631456 | 3a2e7c73e32ff03d7bbd32f2e4e043e610a477686367d0feb4bb15452043236a |
| 39 | 15039451360 | 9eeb121f3d602140c03fcfe9c59937f1c5df9ea27b12ad7380f64ad0fecab7f9 |

From the repository root, build and compare:

    D=docs/research/hc_exact_io_2026_12_15
    g++ -std=c++20 -Wall -Wextra -Werror -O2 -ffp-contract=off -Iengine/include \
        -fsanitize=address,undefined -fno-sanitize-recover=all \
        "$D/codec_check.cpp" -o /tmp/hc-codec-check
    /tmp/hc-codec-check /tmp/hc-samples/0.bin /tmp/hc-samples/13.bin /tmp/hc-samples/20.bin /tmp/hc-samples/39.bin
    clang++ -x hip -std=c++20 --offload-arch=gfx1101 -mno-wavefrontsize64 \
        -fcuda-approx-transcendentals --cuda-device-only -O3 -S \
        -Iengine/include "$D/dot8_probe.cu" -o /tmp/hc-dot8.s
    python3 -B "$D/asm_metrics.py" /tmp/hc-dot8.s

The CPU executable also works without data arguments for synthetic
exhaustive tests. Python only parses compiler assembly; LLVM spelling
or codegen can change with version.
