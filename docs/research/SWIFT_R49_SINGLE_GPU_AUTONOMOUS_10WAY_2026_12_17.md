# SWIFT R49: 10-Way Parallel Single-GPU RX 7800 XT Autonomous Decode & RDNA3 Wave32 Pass (2026-12-17)

Base: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, HEAD `9fbe060f1ae9038c73a39fe30eebb7ed7d106c85`)  
Target: Single AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM, Wave32, 64 MiB MALL) on Ubuntu 24.04.5 LTS / ROCm 10.2 + Ryzen 7 9700X (OCuLink MixedGPU deferred until year-end)

## 10-Way Parallel Single-GPU Optimizations

1. **Stream 1 — GPU-Autonomous Zero-CPU-Sync Decode Primitives (`tools/patches/hip_prototypes/rx7800xt_gpu_autonomous_decode.cuh`, `rx7800xt_hip_optin_wiring.hpp`, `CMakeLists.txt`)**:
   - Wave32 `k_gfx1101_embed_gather_i8_bf16_f32` reads `*d_token_id` directly on GPU (VRAM or zero-copy pinned host memory, 0-ULP parity across 1,260 rows) + 1-thread `k_gfx1101_ring_commit_and_advance` writes `*d_argmax` to a pinned ring buffer, advances `*d_token_id`/`*d_pos`, and latches `*d_stopped` on EOS. Opt-in `STRATA_GPU_AUTONOMOUS_DECODE` (default OFF).
2. **Stream 2 — `step_logits` HIP Graph Capture & Device-Side Position Advance (`q4_attn.hpp`, `q4_attn.cu`, `mix_runtime_decode.inl`)**:
   - Added 1-thread GPU `attn_decode_inc_pos`, enabled bucketed HIP Graph capture for non-greedy `step_logits`, and added opt-in `MixRuntime::step_greedy_burst` reusing captured decode graphs with once-per-burst env snapshots.
3. **Stream 3 — RDNA3 Wave32 `argmax_rows_q4` & O(W) Stack-Hash Penalty Window (`q4_glue.cu`, `q4_sampling.hpp`)**:
   - 2×-unrolled `float4` scan + 5-step Wave32 butterfly argmax with exact scalar tail and `nb == 1` zero-atomic fast path for draft/screen heads; replaced `std::sort` in `apply_pen_window` (`W <= 256`) with a zero-alloc stack hash table (2.83×–3.27× clean `-O2` host speedup, 0-ULP parity across 2,943 cases).
4. **Stream 4 — Elementwise & Dequant BF16 RDNA3 Vectorization (`elementwise.cu`, `dequant_bf16.cu`)**:
   - Tail-safe 16B-aligned `float4`/`uint4`/`uint2` fast paths (`scale`, `add`, `silu`, `f32_to_f16/bf16`, `copy`, `embedding_gather_f4_kernel`), Wave32 launch bounds raised to `(THREADS, 4)`, and `wide8` dequant expanded to `Q4_0`/`Q5_0`/`Q5_1`/`IQ4_NL` (0-ULP parity).
5. **Stream 5 — Fused Gated DeltaNet (`fused_gdn.cu`)**:
   - Reliable ROCm 10.2 GFX11 5-step Wave32 `permlanex16` + DPP `row_xmask` reduction (`bound_ctrl=true`), plus opt-in `STRATA_GDN_STATE_VEC4=1` 16B-aligned `float4` state load/store kernels (`vec4` & `split2_vec4`) with 0/32 LDS bank conflicts and 0-ULP parity.
6. **Stream 6 — QSA Decode Attention (`qsa_decode_attn.cu`, `qsa_decode_attn_kernels.cuh`)**:
   - 5-step Wave32 `warp_sum_down` & `wave32_broadcast_lane0_f32`, cooperative 32-lane `attn_merge_kernel`, `alignas(16)` LDS tiles + `float4` merge broadcasts, broadened GFX11 launch bounds, removed `static const` env cache (78,298/78,298 checks PASS).
7. **Stream 7 — MTP Speculative Drafter Zero-Sync Chain (`mix_mtp_drafter.hpp`)**:
   - Dynamic opt-in `STRATA_MTP_GPU_CHAIN` (default OFF): 4-slot pinned embedding ring, zero-copy `ref_graph[n]` binding, graph-captured argmax D2H + `hipEventDisableTiming` sync, elided unused `d_Rsel`/`ix_tail` copies, removed all raw `std::atoi(std::getenv(...))`.
8. **Stream 8 — Single-GPU Chunked Prefill Overlap (`mix_runtime_prefill.inl`)**:
   - Multi-chunk double-buffered host staging default-ON (`STRATA_MIX_PF_ASYNC_PLE`, opt-out via `=0`), worker-side H2D event wait, `ev_route_d2h` replacing per-layer `hipStreamSynchronize`, and `stream2` PLE `norm_query` overlap.
9. **Stream 9 — Linux ROCm 10.2 HIP Graph Upload & Replay Fast Path (`graph.cpp`, `session_token_graph.inl`)**:
   - Added `cudaGraphUpload`/`hipGraphUpload` warmup right after instantiate, dual-lane SplitMix64 state fingerprinting, zero-allocation hot replay/error paths, relaxed-atomic graph counters, and `std::strtol` env parsing.
10. **Stream 10 — 1-Command Single-GPU Sprint Orchestrator (`tools/rx7800xt_single_gpu_sprint.py`)**:
    - Chains `ci_hardware_free_all.py --changed-only` → `cmake --preset hip-linux-gfx1101-zen5-sprint` build → `bench_rx7800xt_upstream_optin_ab.py --sprint` (`--auto-resume`, `--dry-run`, compact stage timing + verdict table).

## Verification Summary (Hardware-Free / Host)

- Python unit tests (9 suites): **121/121 PASS** (3.47 s)
- Parallel CI (`ci_hardware_free_all.py --quick`): **8/8 PASS** (1.48 s; 12/12 HIP prototypes PASS)
- Static GPU audits (`audit_shared_align.py`, `audit_rdna3_roofline.py --audit`, 25 files): **`P0=0 P1=0 P2=0`**
- C++20 ASan+UBSan `-Werror` tests (5 new R49 suites): **ALL 5 PASS** (0-ULP parity across all kernels/codecs)
- Untouched directories (`engine/src/split/`, `engine/src/inkling2/`): **0 violations**
