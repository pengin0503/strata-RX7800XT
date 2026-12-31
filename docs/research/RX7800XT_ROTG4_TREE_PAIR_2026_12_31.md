# RotG4 Tree16 split-K P2 paired hot-prefix attention

**Experimental, default OFF, no GPU measurement.** Run under exact
`STRATA_KFD_ROTG4_TREE_PAIR=1` only. This independent candidate applies
to the existing RotG4 split-K 32Q/2KV/D128 route for masked Tree16 verify,
regardless of weight quantization. It does not change model/codec admission.
The measured ledger already establishes the baseline P1/P2 kernels and
earlier cooperative cold decoding; it does not establish this specific
shared FP16 hot-prefix P2. The previously measured 4-query Wave32
P2 remains unchanged and is the fallback when the new geometry, metadata,
mask or K/V addresses are not compatible.

In tree verification, every row sees the same committed sink and recent
ring. Only the per-row tree masks differ. A wave processes four adjacent
Q heads of each of two rows (8 queries), loads/converts each FP16 K/V vector
once for both rows, and applies the reference online-softmax arithmetic to
each query. Ascending cold split merge and inverse-WHT remain shared with
the original kernel source. Each row then independently visits its tree
suffix in ascending set-bit order and writes the original output offsets.
The order of operations for any single query is still sink -> cold ->
recent -> tree -> gate. No row reads another row's suffix. The P1 dispatch,
cold representation, partial-buffer layout, F32/FP16 semantics and
output dimensions remain identical.

Maximum logical hot reads with M16 and 2112 committed hot tokens:
`16 * 8 * 2112 * 512 B = 132 MiB` -> `66 MiB` per P2 call. For 13
global layers that is up to 858 MiB less logical read traffic per verify
round, not a physical PCIe/VRAM throughput measurement. CTA count is
128 -> 64 (RX 7800 XT has 60 CUs), no extra launches, scratch, host or
GPU storage. VGPR use increases from original 61 to candidate 100;
occupancy/cache effects must be tested because static logical read
reduction alone is not a speed guarantee.

Use the existing paired real-GPU benchmark, including distinct ancestor
masks:
```
build-kfd-native-hsaco/bench_kfd_rotg4_gfx1101 \
  build-kfd-native-hsaco/hsaco/glimmer_attention_gfx1101.gfx1101.hsaco \
  15 --tree-pair
```
For each Tree16 case and split count it compares identical P1, inputs and
split count, requiring bitwise equality against original P2, plus existing
finite/tolerance checks against legacy. The entire P1/P2 timing is reported.
Qualify the actual model independently with the single flag, controlled
placement/artifacts/outputs, long/short contexts, KLD, Needle, stability,
0 swap/SSD/replay regression. Do not promote without target-board data.

The dedicated gfx1101 module has one Wave32 kernel, 100 VGPR, 56 SGPR,
LDS0, scratch0, 0 spills, explicit 112-byte ABI. Both pre-existing code
objects rebuilt byte-for-byte identical: original Attention SHA256
`60d44393e6084e33e29c62e0a64cd823691697dc8cc72ffab35754929e403461`
and R7 prepared-Q SHA256
`ff5bcb39e5c3b70d7b8965e750c64374637fa6138a81d5cef69a83eaecab82ce`.
Host checks cover all row counts 0–32, feature, mask, tree combinations and
unsupported shape/alignment. Target-board behavior remains unverified.
