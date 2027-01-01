# R22: FFN semantic-to-physical execution plan

Base: `a0a4a3a`. Scope: native gfx1101 KFD plus sm_86 CUDA FFN, no model/quant label veto and no new quality/benchmark restriction.

## Architectural decision

Keep C++23 on the KFD side, C++17-compatible shared contracts for the CUDA translation unit, native PM4/SDMA and existing HIP-compiled HSACO/PTX. Lower the **dataflow and hot loops**, not the entire codebase to another language. Rewriting stable loaders, orchestration or the entire engine in assembly would not reduce GPU weight reads and would make new model/quantization support harder. Existing numerical kernels, capture layout, verified split heuristics and GPU opt-ins are retained.

A feed-forward layer is now planned as Gate and Up projections, SiLU product, and Down projection. Its physical contract records role, owner, packed layout, GGUF wire ID, matrix geometry, packed payload and the activation representations needed. The AMD prefix and CUDA suffix split the intermediate axis; the Down source is strided, not contiguous. The plan distinguishes original GGUF source span (holes included) from resident bytes (holes excluded).

## Implemented

- One physical FFN split plan checks all layer slices before their uploads, including original byte extents and pointer displacement; no duplicate weight copies. Single-GPU uses the same contract. Existing FFN/LM placement ranking remains unchanged.
- AMD slab allocation, source offsets, strided Down upload and resident projection dimensions derive from the plan. CUDA upload uses the same local projection contract to validate extents, price memory and select repacking; local plan is published only when all three uploads have completed. No model-specific names were added.
- Gate/Up representation demand and Down consumer demand are determined once per bound layer. Direct, graph capture and replay selection reuse this demand instead of repeatedly resolving wire IDs for each relay chunk. Repack and upload checks remain independent of executable kernel admission.
- KFD row projections now bind actual resolved kernel, shape, native layout and the chosen M1 route together. The same binding determines representation liveness and generates the real PM4 kernarg structs. A missing baseline symbol is not admitted by an optional direct symbol; unset/misaligned/unavailable direct route retains the baseline. Required operand pointers are checked before emission. The existing WMMA prefill and verify ABI contracts are unchanged.
- The Gen3 relay's row-to-block-major scale-plane transpose uses bit-preserving AVX2 8x8 tiles for the shapes where paired host trials support it, otherwise the original SSE/scalar recipe. It does not change the wire bytes, scales, accumulation, graph shapes, GPU transfer size or model support.
- Common GGUF byte geometry uses the index directly in constexpr sizing. This preserves the existing legacy admission set and allows GCC14 ASan to compile static FFN wire assertions (previously failed on the instrumented global-pointer null comparison).
- Binding output `[KFD FFN PLAN]` gives AMD and CUDA payload bytes, not total free VRAM or inference evidence. `[KFD FFN EXECUTION]` is emitted only on successful cleanup after full M1 streams have actually retired, identifies fused versus separate AMD Gate/Up routes and CUDA layers, excludes prefix-only and other width streams, and includes diagnostic replays. A separate route means no compatible fused route was selected. These are execution counts, not committed tokens or measured speed.

## Validation

- Host fixture: all nine native FFN quant formats in each role, reconstruction of both raw slices without missing/duplicate bytes; Q4_0/Q8_0/Q4_0 numerical FFN on real packed blocks. Full decoded reference and split per-device reference agree exactly using the same per-slice accumulation order (not a claim of equivalence to a GPU kernel or single-device accumulation order).
- All 81 Gate/Up wire pairs share the direct/capture scale-layout rule; exact raw planes, including NaN representations, offset rows, odd tails and wide rows. GCC14 ASan+UBSan host fixture passes (leak detector disabled for executor restrictions).
- KFD row ABI fixture compares nine codecs and five widths against existing grid and ABI contracts, absent symbols, direct alignment fallback, and null operands.
- Paired warm host component trial (7 alternating trials of 1,200 transposes, medians, same arbitrary float bits and exact result): M=64, H=6656 (208 scale columns) 6.411 -> 2.902 µs (2.21x); M=128 13.725 -> 5.961 µs (2.30x); M=256 41.133 -> 12.194 µs (3.37x). At 8/16 rows with 208 columns 1.47/1.84x. Mid-sized/narrow tall shapes where the candidate regressed stay on the previous recipe. This is the CPU scale transpose only, not total relay or model throughput; Zen 5 board timing remains unknown.
- Final Linux CMake Release native CLI and all 19 KFD host tests passed. The CUDA-enabled KFD translation unit passed C++23 syntax checking; CUDA 13.2.78 compiled the final FFN translation unit with `-O2 -std=c++17 -arch=sm_86` without diagnostics. Quick hardware-free tier: 19 passed, 0 failed, 2 skipped (Python/Node full suites); context SSOT and staged next-action links passed.
- No prompt/quality shortening; no Nano weights acquired; no actual GPU run. Existing GPU acceleration switches remain unchanged.

## Continue

Extend the semantic contract to Q/K/V/O and LM head/argmax, then use allocation owners and lifetimes to plan the KV and temporary buffers together with persistent weights. Do not introduce a second interpreter in the token loop: bind real kernel handles into existing PM4 IBs and CUDA graphs. Where an operator lacks a backend implementation, keep compatible fallbacks and report capability rather than rejecting its model label.

For board qualification use the existing matched A/B procedure in [KFD 2GPU relay](../KFD_2GPU_RELAY.md), including the same artifact, prompt/output end, resident weights, GPU identity, quality and zero unintended spill. Check the new binding and completed M1 receipts separately from prefill/verify timing; no full-speed or quality claim before applicable real measurements.
