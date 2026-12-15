# Exact FP16 HC Up operands, RX 7800 XT

**Opt-in, not yet qualified on a physical RX 7800 XT.** This does not
change the [first objectives](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md).
It builds on [HC exact I/O](hc_exact_io_2026_12_15/README.md) without
adopting either of its costly compressed-weight readers.

At normal arena load, an eligible raw BF16 HC Up matrix can use the
**same resident 2-byte-per-value allocation** for exact FP16 operands.
Verify the whole immutable matrix in the existing pinned staging slot;
change not one byte if any value, shape, alignment, storage or consumer
fails eligibility. Native Swift q4_lite has 8192 × 256 Up projections,
each exactly 4 MiB as raw16. No extra file pass, pinned buffer, H2D
payload or resident second copy. Promoted-F32, larger/multi-chunk and
unrepresentable raw rows remain BF16.

Only layer HC Up reads use this representation. Preserve FP32 FMA
term order, split/fold tree, Down, inject, normalization, recurrence
and head. Both the stock and stronger stream / fine RDNA Up paths can
use mixed FP16-operand FP32-accumulation. Signed zeros and exactly
representable FP16 subnormals are preserved; nonfinite values are
ineligible. No clipping, re-quantization or update to weights files.

Prefill retains the existing BF16 behavior. It reconstructs the
currently used Up into one scoped BF16 view on its existing compute
stream, not a duplicate model. Count and carve agree on the workspace
size (4 MiB for Swift, zero if no matrix converted). The view adds
materialization work to prefill: measure TTFT and 8K/32K prefill,
rather than assuming no regression. The old persistent HC reader
declines a tagged Up; the verifier checks the selected reader.

## Why only Up

Actual production kernels compiled with LLVM 19.1.7, HIP 7.1 headers,
gfx1101 Wave32 and FP16 denormal mode 3. This is static code-generation
evidence, not timings or measured occupancy:

| Up | T | VALU lines BF16→FP16 | Code bytes | VGPR | LLVM occupancy |
|---|---:|---:|---:|---:|---:|
| stock RDNA | 1 | 353→298 | 3792→3660 | 57→57 | 16→16 |
| stream | 1 | 332→298 | 3848→3684 | 51→51 | 16→16 |
| fine | 1 | 332→298 | 3860→3696 | 51→51 | 16→16 |
| stock RDNA | 3 | 533→516 | 5732→6168 | 68→66 | 16→16 |
| stream | 3 | 546→520 | 5712→6156 | 72→69 | 16→16 |
| fine | 3 | 545→519 | 5712→6156 | 72→69 | 16→16 |

24 exact-FP16 Up variants (T=1..8 × three layouts) have zero static
scratch and preserve or increase LLVM's occupancy estimate. There are
64 FMA_MIX instructions at T=1 and 192 at T=3. Some T=4..8 variants
grow in VALU lines and code size. The tested Down prototype needed
an inject-layout branch: stock T=3 two-row CTA VGPR 113→138, reported
occupancy 12→10 and no FMA_MIX, so it was rejected, not enabled.

Host loader regression covers the entire BF16 pattern space, signed
zero, subnormal, ineligible last element, alignment, unchanged transfer
size/count and filter-out of Down/inject. A separate HIP parity fixture
tests the real RDNA reader's state, Q8_1 bytes and graph replay and
the exact inverse prefill copy. It was compiled offline, not run on
gfx1101.

## Activate and compare

Use single-GPU gfx1101 native q4_lite generate (not serve, split,
peer or batch). Hold STRATA_GR_RDNA=1 and both forms of HC Q8 off.
Compare STRATA_HC_EXACT_FP16=0 versus 1 under identical settings:
one pair for stock RDNA, another for the strongest stream/fine-up
hardware baseline. Do not compare different reductions or widths.

    cmake --build build-swift --target hc_fp16_parity strata
    ctest --test-dir build-swift -R '^hc_fp16_parity_mode' --output-on-failure

STRATA_DISPATCH_REPORT=1 should show cat=3 var=42, type=1,
n_in=256 n_out=8192 and the intended ncols (1 for ordinary decode)
in B only. The loader also prints exact FP16 resident=<matrix count>
and prefill_view_elements=<elements>. Loading without matching
dispatch is not evidence of exposure. Measure separate uninstrumented
A/B runs using the same model, actual row width, seed, sampling,
placement, clocks and caps. Require at least three interleaved
repeats, exact IDs, KLD <= 0.006, Needle 3/3, the existing long-context
and no-spill gates, prefill/TTFT, and repeatable JA/code speed against
the strong control. No physical speed or quality gain is claimed yet.
