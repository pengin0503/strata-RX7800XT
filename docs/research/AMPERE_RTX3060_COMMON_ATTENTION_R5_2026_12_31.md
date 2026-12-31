# Native SM86 common attention improvements (R5)

Base: `6bc7a72687dff7e8ea259a4628a7163109948230`. No physical GPU
measurement or default performance promotion. Source inspiration: ZeusLLM
MIT `6e50a8dfaee70ffe4b30666e119c22161091c18f`, `src/cuda/dflash2.cu`
and its KV page visibility discipline; existing Strata gfx1101 GQA attention
and native CUDA BF16 attention primitives. These are independent adaptations,
not a direct copy of external code or a model-specific external format.

## 1. Exact empty-chunk elimination

`STRATA_CUDA_SM86_DF2_SKIP_EMPTY_ATTN=1` (default OFF) keeps the same fixed
17-chunk CUDA Graph topology; inactive CTAs now return before writing dummy
partials. Merge derives the live prefix from the same device anchor and
window and never reads stale partial slots. The previous `-Inf` maxima were
identities, and the original FP32 merge order of live partials is preserved.
All physical eight block keys, tags, masks, and potentially nonfinite V values
remain untouched. At position 0 and window 2048, 16 empty chunks are removed:
1,064,960 logical bytes written per 16-Q/2-KV layer or 2,129,920 bytes per
32-Q/8-KV layer. Full window (17 live chunks) saves no work. Partial scratch
capacity is unchanged, and graph size is unchanged. Applicable to scalar and
TC native attention independently of the terminal query prefix experiment.

## 2. Reuse existing BF16 Tensor Core attention for other GQA geometries

`STRATA_CUDA_SM86_DF2_GENERAL_TC_ATTN=1` (default OFF), still subject to
`STRATA_DF2_ATTN_TC` and sm_86 hardware gate. Each CTA owns four query heads;
GQA mapping is `kvh=qgrp/(n_qgrp/nkv)` rather than hard-coded one CTA per KV
head. Native Swift 16-Q/2-KV now has a candidate BF16 TC path instead of the
scalar-only route, while existing 32-Q/8-KV unchanged. Geometry admission,
query offset, K/V ring stride and partial-buffer indexing are shared and
host-checked. Native engine model-format validation remains unchanged; this
is reusable implementation code, not unrestricted architecture support.
BF16 Q/K/P/V operands differ from scalar FP32; quality and speed must pass
real physical A/B before promotion. No external weights or SSD fallback.

## 3. BF16 Tensor Core resident context ring

`STRATA_CUDA_SM86_DF2_BF16_RING=1` (default OFF) stores the representation
already consumed by the existing BF16 TC attention. K is rounded with the
same pair conversion and V with the same scalar conversion when the ring is
published, rather than reading FP32 and recasting every attention tile.
The packed TC path loads four BF16 elements as `uint2`; existing FP32 block
K/V and all visibility/tag rules are preserved. The two typed ring planes
are allocated instead of, not alongside, legacy FP32 planes. A packed ring
never enters scalar attention; open fails unless sm_86 and TC admission
hold (Swift also needs `STRATA_CUDA_SM86_DF2_GENERAL_TC_ATTN=1`; explicit
`STRATA_DF2_ATTN_TC=0` refuses the packed ring). TC becoming unavailable is
an error, not an unsafe fallback. Batched context upload, graph and profile
all use the same writer. For 2048 slots, head_dim=128 and five layers,
Swift 2-KV saves 10 MiB VRAM, Flash 8-KV saves 40 MiB. At full context the
logical K/V resident read traffic is halved, 4 MiB/layer less for 16-Q/2-KV
and 8 MiB/layer less for 32-Q/8-KV (does not imply physical DRAM bytes).
Source concept: ZeusLLM's persistent compact KV representation and explicit
residency map; no lossy KV quantizer, routing or code is imported. This is
an operand-storage reform of Strata's existing BF16 TC path, not equivalent
to the scalar FP32 path. Actual device rounding/parity and speed remain
unverified pending controlled physical measurement.

## 4. Head upload peak and exact ownership

`STRATA_CUDA_SM86_DF2_HEAD_STAGE=1` (default OFF) reduces Q6_K draft head
load staging from the whole raw head to at most 4 MiB of whole 210-byte
blocks. Existing planar Q6_K repack operates on independent blocks and uses
a global destination offset per plane. H2D and repack share one stream;
its fence precedes reuse. H2D bytes and final packed weight layout do not
change. For 202048 rows x 2048, staging was 339,440,640 B (~323.72 MiB),
now at most 4,194,120 B. Peak reduction ~319.7 MiB; for 248320 rows x 2560,
~493.3 MiB. This is loading capacity, not an inference tok/s claim.

The previous raw Q6_K allocation also remained live during screened-head
allocations. Its lifetime now ends directly after successful repack (both
staging modes). Head rebind refuses an outstanding draft, validates exact
canonical GGUF row geometry and selector token IDs before destroying the
previous head, makes partial bind failures unbound, and retains allocation
ownership on all failure paths. Rebinding subtracts previously owned head
bytes before charging new bytes, rather than accumulating stale head charges.
The exact top-k capacity is checked before upload, with the existing HS2
screened route still admitted independently. No format is newly accepted
without a projection kernel; no SSD/pageable inference fallback is added.
Mask embedding, vocab map, raw heads and optional HS2 planes now publish on
the same nonblocking compute stream and fence before graph capture (or
before local/caller-owned host data can leave scope on failure). This avoids
relying on pageable synchronous-copy completion in an unrelated stream.

## 5. DF2P initial upload staging, whole Tile8 groups

`STRATA_CUDA_SM86_DF2_PACK_STAGE=1` (default OFF) bounds both initial host
and device temporary pack upload buffers to 4 MiB. Existing Q4_0/Q8_0
repack kernels consume independent eight-row groups; each chunk addresses
the original full matrix's corresponding quant and scale plane offsets.
Raw tensors are uploaded directly to their final byte ranges, not through
GPU scratch. The default path also stops allocating device scratch for the
largest non-tiled tensor and frees both scratch allocations before reserving
inference workspace. Checked file extents, nonoverlap, unique names,
16-byte offsets and exact tiled wire sizes are validated prior to allocating
the blob. Every copy and repack is fenced before reusing or freeing host
storage; there is no runtime file or SSD fallback. Illustrative 248320 x 256
BF16 codebook = 127,139,840 B, formerly allocated as both host and GPU
scratch maxima even though raw codebooks do not need GPU staging. Exact
capacity relief depends on the pack's largest tiled tensor. No inference
throughput or physical load-time claim without measurement.
