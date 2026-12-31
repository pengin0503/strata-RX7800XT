# RotG4 split-K query reuse (R7 candidate)

**Default OFF, not measured on the RX 7800 XT.** This independent mechanism
applies to the existing RotG4 32 Q-head / 2 KV-head / D128 shape, regardless
of the weight quantization. It does not admit a new geometry or codec.
The measured ledger already establishes the original two-pass split-K route;
it does not contain this once-per-query rotation variant. No previous failed
quantization/layout experiment is repeated.

The old cold-only P1 recomputes log2 scaling, sign mixing and WHT128 for each
nonempty split. The candidate prepares precisely those F32 values once
(Wave32, identical scale, sign, butterfly and rounding sequence). Each P1
split reads the prepared tensor through the same per-head/per-lane indexing.
P1's block partition, online-softmax order, K/V decoding, metadata and
accumulators are unchanged. P2 still consumes the **original** Q (FP16 hot
cache attention is unchanged), and merges the same ascending split sequence.

At M1/S32, each of 32 Q heads has 32 rotations instead of one: 1024 -> 32
WHT128s (992 avoided, up to 888,832 butterfly add/sub results avoided).
At M16/S16, 8192 -> 512 (7680 avoided). These counts assume all splits have
cold tokens; an empty cold region skips preparation on GPU. This is logical
arithmetic work, not a measured speedup. The extra prepare launch/barrier,
one F32 write and one input read per row/head, and cache behavior can offset
the savings; qualify on actual long-context decode/verification.

The dead F32 attention output allocation doubles as temporary prepared Q.
It must be disjoint from Q and both capacities must cover the exact row/head
extent. A PM4 barrier follows preparation, and the existing P1/P2 barrier
ensures P2 can overwrite that scratch after P1 finishes reading it. No new
VRAM/RAM/transfer requirement, no changed KV capacity, no host/PCIe round trip.
Only the existing split-K execution with M<=16 and S16/32 is eligible.
An incompatible shape, missing symbol, ABI/preload/metadata mismatch, short
or overlapping buffer, legacy or unsupported backend uses the original route.

The new code object has only two kernels and is loaded solely for the literal
`STRATA_KFD_ROTG4_PREPARED_Q=1`. The original Attention module remains
byte-identical: adding entries to that same module changed PC-relative
constant references of eight older kernels, so the optional object is
separate. A shared P1 source body preserves the measured code and prevents
independent arithmetic implementations from drifting.

## Validation and target-board qualification

Build the normal native KFD offline outputs (including the new module).
Use the existing actual-GPU microbench:
```
build-kfd-native-hsaco/bench_kfd_rotg4_gfx1101 \
  build-kfd-native-hsaco/hsaco/glimmer_attention_gfx1101.gfx1101.hsaco \
  15 --prepared-q
```
It compares the same split count, input, original P2 and output shape
against the original P1 route, requiring bitwise identical F32 outputs for
the candidate in addition to the existing finite/tolerance checks. The
timings include the preparation and both passes. On the real model, compare
flag unset vs exact `=1` with identical artifact/placement/context/draft
and output, short and long reasoning, Needle, KLD, no swap/SSD and no
link-replay regression. Until board results are recorded do not promote.

Hardware-free verification: existing host planner tests exercise all row
counts 1–64, split counts 4/8/16/32, feature off, undersize, overlap, bad
alignment, overflow, unsupported shape and zero rows. Target gfx1101 HSACO
metadata: prepare 19 VGPR / 16 SGPR, LDS 0, explicit arg 40 bytes;
prepared-P1 114 VGPR / 27 SGPR, LDS 8192, explicit arg 80 + COv5 hidden 256.
Both Wave32, no scratch/spills, no kernarg preload. The old complete Attention
HSACO hashes identically to pre-change `60d44393e6084e33e29c62e0a64cd823691697dc8cc72ffab35754929e403461`.
These are compiler/host results only, not GPU execution.
