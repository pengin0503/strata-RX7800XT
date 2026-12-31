# Explicit post-normalization activation semantics

An absent output pointer is not a numeric policy. The current 1024-thread
native and heterogeneous post-norm implementations use a binary16 round-trip
only when the F16 output pointer is non-null. The row paths always supply
that pointer, even when every downstream projection consumes packed I8.
Simply removing it changes the I8/scale values. The existing verify route
uses a different policy and must not be changed.

The proposed experiment keeps the existing two reductions, operation
order, I8 block layout and mirror wire format. A separate optional
round-half-I8-only symbol executes the same binary16 round-trip in
registers without storing the unused F16 tensor. Select it only on the
row path, when each actual downstream operator is known to consume
I8BlockScale and no additional F16 consumer exists. Final LM output and
unknown/mixed operators retain the previous route. On a missing or
incompatible symbol, keep the existing route. GPU experiment default OFF.

One selected norm stage removes 2*H logical output bytes per row (13,312
bytes at H=6656), up to two stages/layer. No new allocations or launches.
Hardware throughput and parity claims require board validation.

Implementation uses a separate, optional native norm code object
`glimmer_native_norm_gfx1101.gfx1101.hsaco`; it is loaded only for exact
`STRATA_KFD_POSTNORM_HALF_I8_ONLY=1`. This avoids changing *any* existing
DFlash2 or E2E code object. The initial experiment of adding two symbols
inside the DFlash2 TU changed unrelated old IQ3 fused GEMV machine code
even after the seven old norm machine bodies were made identical; that
approach was rejected. The dedicated module uses one specialized body
for both native and heterogeneous paths, preserving the original
SplitK=1 reduction and mirror packing. It is about 13 KiB in the test
compiler. Rebuild just `glimmer_native_norm_gfx1101_hsaco` and
`strata-glimmer-kfd` after configuration with offline HSACO enabled.

The host test enumerates 2,401 projection-type tuples and every
non-NaN binary16 bit pattern with neighboring F32 inputs; 126,977 F32
inputs differ from their half-rounded values, which proves the danger of
the legacy null-output policy. Both optional symbols compiled on the
gfx1101 target: 80-byte/112-byte kernarg, Wave32, 28 VGPR, 34/40 SGPR,
32 KiB LDS, zero scratch/spill. No change in old TU source or default
dispatch, no hardware results claimed.

## Entry RMSNorm direct representation

The old row entry runs F32 RMSNorm, a separate F32→F16 conversion and a
separate F16→I8 quantizer even if the latter output has no consumer. The
scalar and batched entry use the same 256-thread Wave32 reduction order.
The additional `STRATA_KFD_ENTRY_NORM=1` experiment uses the same
reduction and finite handling, then finalizes directly: F16-only for
K-quants, I8-only (preserving the intermediate binary16 round) for
all-packed input, or both for mixed consumers. A compatible projection
kernel and exact dimensions must exist for every Q/K/V/gate operator;
all other paths retain the existing three operations. Both symbols are
in the optional common norm module, with no change to the old E2E TU.

Every admitted entry chunk removes two dispatches/barriers. Per row:
the mixed route removes 10*H bytes of logical temporary transfers
(8*H FP32 round trip plus the packing read of F16); the all-packed
route removes 12*H (including dead F16 output). F16-only also avoids
the old 2*H F16 quantizer read and H+H/8 packed output/scale bytes,
in addition to the 8*H FP32 round trip. Counts are logical traffic,
not DRAM or measured throughput.

The dedicated CMake target successfully built both entry symbols
(56-byte kernarg, 256 threads, Wave32, 32 B LDS, 0 spill/scratch);
F16: 10 VGPR/17 SGPR, packed: 19 VGPR/24 SGPR. The earlier two
postnorm machine bodies in the dedicated module remained byte-identical
after adding the entry symbols. Host comparison isolates the epilogue
using a common CPU inverse RMS; actual GPU reduction/output parity is
not claimed.

## F32-result direct packing

The long-context compressed/legacy attention producer materializes
FP32; IQ3 O-projection currently requires a separate cast to F16 and
blockwise packing dispatch. `STRATA_KFD_F32_HALF_I8=1` (OFF by default)
selects a generic one-pass epilogue, retaining the exact half round in
registers, original 32-cell wave reduction and block-major scale wire
layout. It applies only when an existing F32 attention result has a
known packed O consumer, including tree16 compressed global verify.
It never competes with the direct shared-row packed route or removes a
live F16 output. Actual allocation sizes, address overflow, alignments
and non-overlap are checked before admission; malformed/unsupported
views fall back. No new allocations. One launch, one barrier and
4*Q bytes/row/layer of logical F16 write/read are removed (16 KiB for
Q=4096, 256 KiB for a 16-row verify batch). This does not imply a GPU
speedup until measured on the board.

The new direct F32 pack symbol has 32-byte kernarg, 128 threads, Wave32,
11 VGPR/16 SGPR, and zero LDS/scratch/spill on the gfx1101 build. The
same host half-rounding differential and block-scale contract applies;
the new buffer plan includes deliberately overlapping, truncated,
misaligned and overflowing fixtures.

## Separate gate/up SiLU direct packing

The `STRATA_KFD_SILU_HALF_I8=1` experiment applies only to the existing
*separate* FP32 gate/up projection path with a packed IQ3 down consumer.
It preserves the source SiLU cutoff/exp2 arithmetic and exact binary16
round before quantization. The old sequence first writes F16 and only
then recycles the FP32 gate/up buffers for I8/scales; combining those
writes into the same invocation would race across workgroups. This
candidate instead waits for the existing gate/up visibility barrier,
checks actual capacity and non-overlap, and writes to the already-idle
input activation/scale allocations. Those allocations cannot be reused
on fused gate/up routes, whose CTAs still read them. Both row and
verify keep the existing subsequent barrier and consume the newly
bound output; mixed, unsupported, already-fused or insufficient
scratch cases retain their old route. No added memory allocation.
One launch/barrier and the F16 intermediate round trip are removed
(4*I_amd bytes per row/layer, 79,872 B for I_amd=19,968). Default OFF.

The exact-value host check covers 65,596 SiLU cutoff/rounding cases and
the checked output-plan rebound to idle scratch. The dedicated gfx1101
symbol compiles with 40-byte kernarg, Wave32, 128 threads, 13 VGPR /
18 SGPR, 0 LDS, scratch or spill. All five previously added norm/pack
machine functions in this optional code object are byte-identical after
this addition. The original E2E and DFlash2 sources remain unchanged.
No board throughput/quality measurement is asserted.
