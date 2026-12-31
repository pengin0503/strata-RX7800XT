# Native SM86 next-stage reuse

Baseline: Strata 775640c60ac7811380b49a6f8b5ae41ba5134dd8.

Sources reviewed:
- [llamAmpere](https://github.com/JakeATX/llamAmpere/tree/5441bb79e50e897de6ece115d5dce69819080bca), MIT: `ggml/src/ggml-cuda/head-topk.cu` uses tile-local top-K followed by group/final merge; `dflash2-sel.cu` packs candidate/selector work. These illustrate local candidate reuse. Here the actual Strata partition ordering and complete vocabulary are used instead of importing a codec or shortlist.
- [ZeusLLM](https://github.com/Inex0rablePwz/zeusllm/tree/6e50a8dfaee70ffe4b30666e119c22161091c18f), MIT: `src/cuda/dflash2.cu` also uses part/merge top-16. Strata already has this two-stage route, so that is not counted as a new port.
- [Marlin](https://github.com/IST-DASLab/marlin/tree/1f25790bdd49fba53106164a24666dade68d7c90) Apache-2.0 and [basalt-ampere](https://github.com/Fabbbrrr/basalt-ampere/tree/8b0bd4bb3ed64b57819f2eb098a96b5103228902) MIT previously reviewed for tiling and shared async staging, now present as separately gated routes. Their format-specific weight packing is not substituted for GGUF.
No external source lines vendored; adaptations use current Strata primitives.

## Exact DFlash2 sorted-run top-16

The stock part kernel returns 64 sorted runs of 16 candidates per draft row,
with -1 index exhaustion. The old merge scans 1024 entries sixteen times,
including winners already visited; the new 64-thread merge holds one head
per sorted run. Each round advances only the winning run. Ties compare
original column index before any vocabulary mapping, as previously; all
candidates remain eligible. No change to top-K, head quant, selector,
attention, acceptance, or target logits.

- `STRATA_CUDA_SM86_DF2_SORTED_MERGE=1`: 64 initial loads + at most 15
  subsequent pair loads, versus loading the full 1024 candidates then
  16 scans of the shared arrays. Per-round cross-warp reduction across
  two warps instead of eight; scratch reads are not PCIe traffic.
- `STRATA_CUDA_SM86_DF2_LANE_WINNERS=1`: reuses the existing AMD
  exact-part winner-state primitive on CUDA; only a stripe that loses
  an entry rescans its local scores. Its dynamic shared buffer is sized
  by the actual chunk span. The flags are independently selected at
  drafter open (including graph capture and profiling).
Both default OFF; AMD dispatch and original API remain unchanged.
Host differential tests compare ordered results for 256 × 64 runs with
empty/partial runs, +Inf, ties and sorted order. Verify actual logits/
token ids, graph and profile timings on the 28-SM RTX 3060 before
promotion. No GPU measurement in this work.

CUDA13.2.86 sm_86 offline compilation: sorted merge 30 registers, 32 B
shared, 0 stack/spills; baseline merge 40 registers, 8,288 B shared,
0 stack/spills. Lane-winner partial 27 registers, 80 B static shared plus
actual-span dynamic shared, 0 stack/spills. Both affected TUs compile.

## Deduplicate repeated PLE rows without changing model data

[llamAmpere's compact PLE RAM cache](https://github.com/JakeATX/llamAmpere/blob/5441bb79e50e897de6ece115d5dce69819080bca/docs/ple-ram-cache.md)
separates reusable exact rows from the original table. The previous Strata
port compacted only the resident request subset, not repeated requests.
`STRATA_CUDA_SM86_PLE_DEDUP=1` now identifies stable first occurrences in
each bounded 4096-row chunk, gathers only the unique resident rows using
unchanged raw/FP32 kernels, decodes host rows once, then copies duplicates
from the exact first output. Invalid IDs keep the same zero representation.
A bounded open-address table stores first request positions. No per-request
allocation; optional persistent workspace is allocated only when enabled.

Both long FP32 and raw requests use two existing slots; retirement fences
the slot before reuse. Slot 0 may use the existing exact-size graph;
slot 1 uses direct enqueue. Fully resident, tiered and all-host workloads
are supported. With 96 requested Q8_0 rows of width 160 but 16 unique
resident IDs, raw D2H is 16,320 to 2,720 B and FP32 61,440 to 10,240 B,
including 384 to 64 B of H2D IDs. CPU host-tier dequant counts similarly
follow unique valid rows. Requests containing no repeated rows do not
receive a transfer-size reduction and hashing/extra scheduling may cost
time, so the experiment stays off by default. Compare on an actual
long repeated-token workload, not just a synthetic all-duplicate input.
Host differential tests retain all output multiplicities for varied
capacities, unique/duplicate/invalid IDs and 1..4096 row chunks;
CUDA13.2 offline compile is required before integrating.

## Share existing exact DFlash2 work-reduction primitives across AMD and CUDA

Strata already implements AMD-side repeated-mask normalization (Plasm
inspiration documented in `dflash2_runtime.inl`), final selector-plane reuse,
and causal terminal-prefix output restriction. The native SM86 drafter
previously used its older full-row schedule. Reuse the same shared
`quant_block`, RMS, GEMM and attention contracts; do not import any external
encoding or change the graph's physical eight-row width. Four independently
gated changes in the runtime (all default OFF; same code used by graph and
profile):

- `STRATA_CUDA_SM86_DF2_MASK_REUSE=1`: the existing CUDA fill uses the same
  model mask vector for seven rows. Fill only anchor/mask, compute their
  RMS and quantization in two groups rather than eight, then fan out
  the identical raw residual, normalized and quantized values.
- `STRATA_CUDA_SM86_DF2_SELECTOR_REUSE=1`: the final fused RMS already
  writes row-aligned selector-compatible code/scale planes. Use the
  draft-only offset instead of an independent quantize launch. For
  N=2048 and five drafts this eliminates 40,960 B of FP32 reads plus
  11,520 B of code/scale writes (logical payload, not DRAM measurement).
  Preserve the separate Q8_1 head input.
- `STRATA_CUDA_SM86_DF2_TERMINAL_PREFIX=1`: only causal mode with
  fewer than seven drafts can reduce the final output span. For three
  drafts, final attention merge and intermediate conv/RMS/SwiGLU live
  rows 8→4, final RMS 8→3 (anchor no output). All earlier layers and
  every Q/K/V and GEMM remain eight rows, including masked K/V entries
  and the predecessor of the first draft. Do not alter noncausal mode.
- `STRATA_CUDA_SM86_DF2_LIVE_ROPE=1`: context gap [n_new,8) is not read
  by the context update; keep slots [0,n_new) and [8,16). For n_new=1,
  seven dead 64-pair sincos operations are removed (448 pairs) while all
  positions and the shared FP32 RoPE function remain identical.

No special model name or artifact format. The first three routes admit
N in the supported 512-multiple 512..3072 range; selector width must match.
Host tests cover widths, drafts, flags, causal/noncausal and every live
RoPE slot. Existing HIP wrappers and measured defaults are retained.
CUDA compilation is validation only, not proof of output parity or speed.

## Long context tap upload: use the actual two-slot pipeline

llamAmpere's documented transfer overlap (NVIDIA peer path, not available
as-is for AMD↔NVIDIA), and ZeusLLM/Basalt's async staging principle are
adapted to the existing host-staged native CUDA DFlash2 interface. No peer
access or alternate wire representation is introduced.

`STRATA_CUDA_SM86_DF2_CONTEXT_PIPE=1` creates an optional dedicated copy
stream and per-slot ready/consumed events. Old path synchronized the full
compute stream before every 64-row context tile. New path:
- wait for prior DMA completion before CPU pinned-slot reuse;
- copy stream waits only for the previous device-slot quantizer read;
- compute stream waits for this tile's ready event, quantizes, publishes
  consumed, and continues the unchanged ordered FC, RMS, K/V and ring tag updates.

At H=2048, 5 taps, 64 rows = 2.5 MiB H2D/tile, and a 2048-row retained
context needs 32 tiles/80 MiB. Payload bytes, quant math, order and ring
extent are unchanged; the transfer can overlap prior tile compute rather
than 31 intervening full compute-stream synchronizations. Single-tile
requests retain the unpipelined path; success waits for all work; failures
drain submitted work before slot reuse. Pending draft work cannot race
context writes or graph recapture. No pageable/SSD fallback or swap change.
The experiment stays off until real Gen3 x4 board timing and exact-token/
long-context parity have been checked.

## FFN activation scratch ownership / model-wide fusion admission

`STRATA_CUDA_SM86_COMPACT_SCRATCH=1` (default OFF) uses the native SM86 relay's
single serialized compute stream to alias the mutually exclusive INT8+FP32
scale and FP16 hidden-activation views. No input/output slot or DMA buffer is
aliased, and graph capture sees fixed pointers. Gate/Up emits only the view
required by the down projection; Down consumes it before the next chunk.
All-layer Gate/Up format admission uses the same common predicate as dispatch:
IQ3 pairs, Q4_K pairs, and Q4_K/Q5_K pairs when mixed M=1 fusion is separately
enabled need no FP32 Gate/Up fallback workspace. Other shapes allocate both
planes before uploading the first affected layer (including final-chunk M=1).
Allocation failure is reported without partial scratch ownership; no host/SSD
fallback. The KFD planner charges the actual conditional scratch extent while
keeping its 384 MiB safety reserve. At 64 x 6656 elements, shared activation
storage saves 479,232 bytes, and models with all Gate/Up pairs fused additionally
avoid 3,407,872 bytes (3,887,104 bytes total). This is allocation relief, not an
inference-speed claim; mixed-model GPU equivalence and speed remain unmeasured.
