# Reusable local-attention RoPE phase (gfx1101)

The scalar and batched QK-norm kernels compute the same F32
`exp2f(theta*pair)`, position multiply and `sincosf` independently for
each Q and K head in each local layer. For the admitted linear
interleaved 128-dimensional GQA graph, all local layers share theta.
Other geometry, non-linear/tree positions, different per-layer theta,
NoPE and global paths do not share this phase contract.

`STRATA_KFD_ROPE_PHASE=1` (default OFF) inserts one phase producer per
static IB after entry normalization has consumed the FP32 activation
scratch. The existing now-idle `d_norm` allocation is checked for
512 B per row, alignment and address bounds; it remains owned by the
phase table through the last local QK norm. There is no new allocation.
The producer reads the current coherent base position every invocation
(including prefix restore and replay). Its table stores float sine
and cosine with the same frequency and angle operations as before.
The consumer retains the existing two-wave128-value RMSNorm,
multiplication order, interleaved rotation and FP16 K/V stores. The
ordinary scalar, row and wide WMMA prefill entry points use the shared
producer only with their existing linear position authority; the
legacy per-row indirect fallback, global NoPE, speculative verify
and tree kernels are unchanged.

For Glimmer 32 Q / 2 KV heads and 39 local layers, 84,864 frequency and
sincos pairs per row become 64 (one additional dispatch/barrier per
IB). The extra table loads are logical cache reads; actual GPU timing,
output parity, long-context and no-regression gates are pending.
The same operator admits other GQA ratios with the exact 128-dimensional
interleaved per-head normalization/cache layout and one shared theta.

The optional norm HSACO is rebuilt separately; prior six machine
functions remain byte-identical. New producer/consumer metadata:
24/96-byte kernarg, 64 threads, Wave32, 21/13 VGPR, 12/31 SGPR,
0/8 B LDS and zero scratch/spills. Host tests compare 326,592 phase/
rotation combinations, capacity/geometry and wrap/overflow boundaries.
Reference scalar and batched GPU sources remain unchanged.

## QK-norm cache-only output

`STRATA_KFD_QKNORM_CACHE_ONLY=1` (OFF by default) independently removes
the dead normalized F32 K output in ordinary row and WMMA prefill.
After the existing Q/K/V projections, subsequent attention reads the
F32 Q and FP16 cache pools, not the normalized F32 K tensor (including
compressed global readers and deferred gate). The separate cache-only
kernel accepts K as **const** input, materializes Q normally and writes
the identical FP16 K/V cache state. No new allocation/dispatch. The
SWA power-of-two/non-power-of-two and global compressed sink/ring slot
maps match the original. Probes, tree, verify, non-linear fallback
and unknown/liveness-incompatible routes retain their old behavior.

There are separate phase-sharing (96-byte ABI) and inline-trig/NoPE
(104-byte ABI) cache-only symbols, so enabling both independent flags
does not reintroduce the trigonometric register cost. For 2 KV heads,
128 dimensions and 52 layers, this avoids 1,024 F32 write bytes per
row/layer, 53,248 bytes per row across every layer (26 MiB for a
512-row tile). It is a logical write reduction, not a DRAM/speed
measurement. Both new symbols have 64 threads/Wave32, 8 B LDS, no
scratch/spills; packed/legacy physical output parity remains a board
gate. Every previous machine function in the optional module remains
byte-identical. The host checks the output-liveness gate and the
original global/ring wrap mapping up to 512K.
Precisely, the shared-phase cache-only variant uses 11 VGPR/32 SGPR
and the inline/NoPE cache-only variant uses 24 VGPR/33 SGPR. The new
slot helper was differentially checked across 118,391 position/cap
cases (both local and global stores).

## Nonterminal prompt KV-only final-layer prefix

`STRATA_KFD_PREFIX_KV_ONLY=1` (OFF by default) splits only the final
layer of admitted batched linear prefill IBs. A common staged emitter
publishes the dispatchable KV prefix after the existing producer fence:
K/V projections → barrier → disjoint KV-head norm and cache store →
barrier → finalized prefix view. The *full* terminal IB continues
with the original Q/Gate projections (respecting any existing deferred
gate), barrier, disjoint Q-head norm and barrier. All earlier layers,
tap capture and KV slots remain live and unchanged. Scalar M=1 decode,
tree/verify, missing/incompatible symbols and insufficient command
space retain their previous route. Both prefix and complete view use
the same original IB allocation, with no extra VRAM. Mixed AMD/CUDA
FFN boundaries are unchanged: the nonterminal prefix ends before the
final layer FFN, as before.

This saves an eager Q and Gate projection and their Q normalization
for each nonterminal wide prompt chunk, not just the final chunk.
For Q=4,096, H=6,656 and 512 rows the projection work alone is
2*Q*H*512 = 27,917,287,424 MACs per chunk (418.76B MACs for fifteen
nonterminal chunks of an 8K prompt with 512-row tiles). A row route
that already deferred Gate saves the Q projection only. Do not count
the separate cache-only F32 K write elimination again. The complete
terminal IB adds one norm dispatch and two barriers, so qualification
must compare long and short prompts and use actual prefix execution.
Profiling spans identify prefix KV vs terminal Q stages separately.

The common staging function has explicit fail-path/ordering tests:
no Q operation precedes the cache fence and prefix publication.
Head-range admission proves a disjoint exhaustive partition across
all Q and KV heads. New optional subset symbols use 96/104-byte ABI,
Wave32, 64 threads, 11/24 VGPR, 32 SGPR, 8 B LDS and zero spill/scratch.
All prior ten dedicated-module machine bodies remain byte-identical.
GPU timing, numerical/cache parity and full-board qualification are
not claimed.
