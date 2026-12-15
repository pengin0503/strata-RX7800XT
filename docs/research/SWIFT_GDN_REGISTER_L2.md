# Swift prefill: retain the GDN convolution through L2

The latest 8K ledger attributes 489 ms to the GDN stage, **not** to the
convolution alone. The existing discrete RDNA3 `STRATA_GDN_CONVL2=1`
kernel fuses launches but materializes the SiLU result for all channels in
`h`. For each Q/K channel it reads that buffer once for the norm, reads
it again for the final multiply, then overwrites it.

`STRATA_PF_GDN_REG_L2=1` (off by default) keeps eight Q/K results per
thread in registers, exchanges the same four Wave32 partial sums through
two alternating LDS strips, and writes only the final normalized output.
The next strip's barrier protects reuse of the prior strip. V heads use
the causal four-tap walk without any norm or barrier. For an incomplete
Q/K strip only, up to seven dummy rows read the last valid input; no
padding is stored. History still comes from the original QKV in a separate
ordered launch. No new buffer or launch. Linux HIP, gfx1101 Wave32,
`STRATA_GDN_CONVL2=1`, at least 4096 tokens in this invocation; serial
convolution and the separate fused WMMA recurrence bypass this path.

At exactly T=8192, 32 Q/K heads × 128 channels × T × 3 avoided FP32
accesses = 384 MiB/layer, or **11.25 GiB logical** over 30 Swift GDN
layers. This is not measured memory-bus traffic or throughput. The kernel
trades seven block barriers per full Q/K tile for eight and adds code.
ROCm 10.2 gfx1101 q4_lite release object, stock → candidate: VGPR 35→32,
SGPR 23→31, LDS 256→256 bytes, scratch and register spills zero,
text 2496→5128 bytes. The original convolution kernels' machine code was
unchanged. Compiler contraction matters: unrolling the four taps reversed
the first rounded product. The candidate pins tap 1's rounded multiply,
then FMA taps 0, 2 and 3, as in this build's stock CONVL2=1 assembly.

A host-side replay of the extracted candidate body with simulated 128
threads, wave exchanges and block barriers matched 200,704 FP32 outputs
on heads 0/31/32/63 at lengths 65, 71, 127 and 129 (direct body coverage,
not the production threshold). Reversing the first multiply broke that
check. This tests indexing and arithmetic with host math, not GPU parity.

## Hardware gate

Build `hip_gdn_stage_bench` with the same q4_lite geometry as the engine.
The stage and recurrence fixtures now derive geometry from the build;
Flash-Next's hardcoded 48 heads would test the wrong stride and include
unwritten output for Swift's 32.

```sh
GDN_BENCH_REG_CHECK=1 ./hip_gdn_stage_bench 4096 4097 4103 4159 8192 8193
unset STRATA_GDN_CONV_SERIAL GDN_BENCH_REG_CHECK
for arm in 0 1; do
  STRATA_GDN_CONVL2=1 STRATA_GDN_FUSE=0 STRATA_GDN_CHUNKED=0 \
  STRATA_GDN_MMA=0 STRATA_GDN_HEAD=1 STRATA_GDN_PP=2 STRATA_GDN_NOY=1 \
  STRATA_PF_KV_AB_PROBE=1 STRATA_PF_GDN_REG_L2=$arm \
  ./hip_gdn_stage_bench 8192 8193 16384
done
```

The first check compares all convolution and history bytes with different
output poisons, refusing a skipped candidate. For the timed runs require a
matching `GDN register L2 active=0` / `active=1` witness, identical Y and
state hashes, and `split_same=1`. Then require fresh end-to-end matched
8K and long-prompt wall times, short controls, output IDs, KLD ≤ 0.006,
Needle 3/3, no swap or unintended spill, and stability/quality checks
before any promotion. No physical result was available here.
