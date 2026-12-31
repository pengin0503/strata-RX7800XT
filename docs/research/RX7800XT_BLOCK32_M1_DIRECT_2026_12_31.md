# Q8_0 / Q4_0 direct M1 WMMA activation fragment

**Experimental, default OFF.** Exact `STRATA_KFD_BLOCK32_M1_DIRECT=1`
enables the optional candidate only if the matching Q4_0 or Q8_0 native
codec is already admitted (its own exact flag, Tile16 repacker, M16/M32
kernels, shape and byte extent). This flag can never admit a new codec,
architecture or unavailable backend on its own. Actual row geometry
must be M=1, split-K=1. Baseline symbols are required and an absent
candidate or unaligned address falls back to the original M16 route.
No change to decode/prefill M>1, verify, prior measured codecs or
model-level default flags.

Both existing M16 block32 WMMA paths stage 16x256 half values in LDS for
each K256 superblock, including fifteen rows of zero padding at M1, then
perform a workgroup barrier before and after the WMMA loop. The new
shared direct-A fragment gets exactly the one live FP16 activation row
through an aligned global fragment load for lane16==0 (both half-waves),
with the same zero fragments for all other rows. The weight tile loads,
F16 dequantization, own/other lane exchange, ordered K256/subblock WMMA,
F32 epilogue and output address are identical. No dummy activation slots
are materialized and no dynamic LDS or new buffer is needed.

Per CTA/K256 this avoids writing 8,192 logical LDS bytes (7,680 of those
were padded zeros), all corresponding LDS fragment reads and two
workgroup barriers. Static LDS 8,448 -> 0 bytes. It does **not** reduce
the physical 16x16 WMMA arithmetic width and the X fragment is fetched
by each wave rather than staged once per CTA (up to 8x logical global
read of the one activation row). The small hot activation is shared across
CTAs and may cache; actual memory transactions, CU occupancy, launch
throughput and performance must be tested. No increase in persistent
VRAM, host RAM, PCIe payload or context state.

The existing M16 Q8 symbol compiled with 107 VGPR / 25 SGPR,
and Q4_0 M16 with 66 VGPR / 41 SGPR; both had 8,448 B LDS.
New optional module `glimmer_block32_m1_gfx1101.gfx1101.hsaco`
has Q8 direct M1 55 VGPR / 19 SGPR, Q4_0 direct M1
59 VGPR / 19 SGPR. Both Wave32, LDS0, scratch0 and no spills,
304-byte COv5 descriptor (48 explicit + 256 hidden).
Disassembly contains WMMA instructions and no LDS read/write or
workgroup barrier. The exact new descriptor preload is zero.
The shared-body refactor preserved complete byte equality of the Q8
M32 and Q4_0 M16/M32/repack HSACOs:
`938babb702990710d5d0dadf8813ea3685050a493e9cc326693930ca3c856d74`
and `4e08b74566582a862ece8b339eb6eaeea51c61fbe1f25de57646a1f99971ff3a`.

Model-free real-board bitwise comparison against the same reference M16,
M1/S1 input and actual Tile16 data is required for both codecs before
model profiling and qualification. Include exact-token/logit validation,
short and long generation, KLD/Needle/quality/stability and 0 swap/SSD
on the actual hardware. No board output parity or speed measured in the
hardware-free cloud.
