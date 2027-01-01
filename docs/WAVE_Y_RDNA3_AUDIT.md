# Wave Y RDNA3 (`gfx1101`) Audit: `STRATA_ROUTE_WIN=1` & `STRATA_QSA_ROWS=1` (Qwen4-35B-A3B, `NE=256 / K=8`)

<!-- docs-status: historical -->
> **履歴 / Historical reference.** Wave Y の特定形状・旧コミットの監査。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

Date: 2026-12-07  
Target: ROCm/HIP Wave32 (`gfx1101`, RX 7800 XT)  
Model Geometry: Qwen4-35B-A3B (`q4_lite.hpp`: `n_embd=2048`, `n_expert=256`, `n_expert_used=8`, `idx_key_dim=128`, `idx_q_heads=4`, `idx_block=4`)

## Executive Summary

| Flag | Primary Location | HIP Excluded? | Bugs for `NE=256 / K=8` on `gfx1101`? | Default on `gfx1101` | Runtime Patch Needed? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `STRATA_ROUTE_WIN=1` | `engine/src/core/verify.cpp` (`317–327`, `2748–2756`) + `layer.cpp` (`614–638`) | **No** | **None** (bitwise exact vs per-token) | OFF (opt-in) | **No** (test coverage gap only) |
| `STRATA_QSA_ROWS=1` | `engine/src/kernels/cuda/qsa_select.cu` (`1084–1182`, `2042–2056`, `2467–2469`, `2544–2557`) | **No** | **None** (bitwise exact vs `multi` for `nq <= 4`) | OFF (opt-in) | **No** (HIP bench target gap only) |

Both features are already compiled, reachable, Wave32-safe, and bit-identical to their baselines on ROCm/HIP `gfx1101` for Qwen4-35B-A3B. No kernel or runtime changes to `verify.cpp` or `qsa_select.cu` are required. A minimal standalone verification patch (`patches/wave_y/01_hip_route_win_and_qsa_rows.patch`) is provided to enable `qsa_rows_bench` on HIP and add the `(N=2048, E=256, K=8)` shape to `route_window_parity`.

---

## 1. `STRATA_ROUTE_WIN=1` Audit

### Dispatch Path on `gfx1101` (`NE=256, K=8, n_embd=2048`)
1. **Env gate (`engine/src/core/verify.cpp:317–327`)**: `route_window_on()` defaults ON only under `#if defined(STRATA_HIP_GFX906)`; on all other backends including `gfx1101` (`STRATA_USE_HIP`), it returns `true` when `STRATA_ROUTE_WIN` starts with `'1'`.
2. **Router selection (`engine/src/core/verify.cpp:2729–2756`)**:
   - `native_router_256` is `false` unless `STRATA_NATIVE_ROUTER_256=1`.
   - `native_router_batched` is `false` for `NE=256, K=8` (only default-active for `NE=512, K=10`).
   - `dec_batch` is `true` by default (`STRATA_DEC_BATCH` unset, `verify.cpp:1579`).
   - Therefore `else if (dec_batch && route_window_on())` executes and calls `moe_route_window(...)`.
3. **Batched routing (`engine/src/core/layer.cpp:614–638`)**:
   - In `--native` mode (`generate.cpp:5260, 6215`), `native_bf16_projections == true`, `!(native_router_enabled() && 256 == 512 && 8 == 10)` is `true`, and `STRATA_ROUTE_PER_TOKEN` is unset.
   - For verify windows `n > 1`, `moe_route_window` launches two kernels instead of `2 * n`:
     - **Projection**: `bf16_gemv_fp32_mmvf_cols` (`native_bf16.cu:629–639`) → `bf16_gemv_fp32_mmvf_multi` with `n_in=2048`, `n_out=256`, `mmvf_block_size(2048)=256` (8 Wave32s). Uses `mmvf_warp_sum` (`__shfl_xor_sync(0xffffffffu, ..., 32)` via `hip_compat/intrinsics.hpp:119–122`) and identical ordered `__fmaf_rn` pairs → **bit-identical** to per-token `bf16_gemv_fp32_mmvf`.
     - **Top-K**: `router_top10(logits, n, 256, 8, ids, weights, stream)` (`router_top10.cu:538–574`) → under `__HIPCC__` (non-`gfx906`), dispatches to `router_top10_fast_kernel<false>` (`296–400`) with `grid = n`, `threads = router_threads(256) = 256`, `smem = 3328 B` (`<= 65536 B` LDS budget). Wave 0 holds `PER = 16` slots (`e = lane + 32*j`, `live = 0xff` for `NE = 256`), executes `k = 8` passes of Wave32 `warp_argmax_xor` with deterministic lowest-index tie-breaking and a certified FP64 softmax bracket → **bit-identical** to per-token `moe_route`.

### Caveats & Minor Gaps
- **Precedence**: If `STRATA_NATIVE_ROUTER_256=1` is also set, `native_router_batched` (`verify.cpp:2734`, using zero-LDS `route_multi_k<256, 8>` and optional `STRATA_LFUSE=1` aux gate fusion) takes precedence over `STRATA_ROUTE_WIN=1`.
- **PR #18 router hooks**: `moe_route` (`layer.cpp:577–584, 607–609`) invokes opt-in `rdna3_mall_pin`, `remoe_trustkl_router`, and `online_hotset_tracker` hooks; `moe_route_window` (`n > 1`) bypasses `moe_route`, so those hooks do not run when `STRATA_ROUTE_WIN=1` is active.
- **Measured RDNA performance**: Prior measurements (`docs/RX7800XT_MEASURED_LEDGER.md:116`, `docs/RX7800XT_PHASE_G_WEB_BREAKTHROUGHS.md:17`, `Niko1221/Strata#8263`) showed neutral or `-3.8%` to `-5.8%` regression at long context on RDNA; keeping `STRATA_ROUTE_WIN` opt-in (default OFF) on `gfx1101` is appropriate.
- **Parity test shape gap**: `engine/src/kernels/route_window_parity.cpp:26` builds on HIP (`strata_gpu_engine.cmake:1114`) but only tests `(N=2560, E=256, K=10)`, not Qwen4-35B-A3B's `(N=2048, E=256, K=8)`. Addressed in `patches/wave_y/01_hip_route_win_and_qsa_rows.patch`.

---

## 2. `STRATA_QSA_ROWS=1` Audit

### Dispatch Path on `gfx1101` (`idx_dim=128, idx_heads=4, R=4`)
1. **No HIP exclusion**: `block_scores_rows_body<NQ>` (`qsa_select.cu:1084–1148`), `block_scores_rows_kernel<NQ>` (`1150–1157`), `block_scores_slot_groups_rows_kernel<MAX_NQ>` (`1161–1182`), `qsa_block_scores_rows(...)` (`2544–2557`), and both `STRATA_QSA_ROWS` checks (`2042–2045`, `2468`) have **no `#if !defined(__HIPCC__)` or `#if !defined(STRATA_USE_HIP)` guard**.
2. **Decode dispatch (`verify.cpp:2366` → `qsa_select.cu:2452–2494`)**:
   - Decode calls pass `active_blocks = -1` and `nq = n` (`1..8`). `scores_multi_on()` is `true` by default (`qsa_select.cu:1614–1617`).
   - When `STRATA_QSA_ROWS=1` (exact `"1"`), `qsa_block_scores_rows` matches Qwen4-35B-A3B's indexer geometry (`128 / 4 / 4`) and launches `block_scores_rows_kernel<n><<<256, 256>>>` for `1 <= n <= 4` (covering `--spec 1..4`, including mainline `--spec 3`).
   - For `5 <= n <= 8`, `qsa_block_scores_rows` returns `false` and `qsa_block_scores` falls back cleanly to `block_scores_multi_kernel`.
   - Slot-grouped batch decode (`qsa_block_scores_slot_groups`, `2029–2064`) likewise takes `block_scores_slot_groups_rows_kernel<max_ntok>` for `max_ntok <= 4`.

### Wave32 & Correctness Audit (`block_scores_rows_body`)
- **Wave32 uniformity**: Launch block is `SCORE_WARPS * 32 = 256` threads = 8 Wave32s. `b = blockIdx.x * 8 + (threadIdx.x >> 5)` is Wave32-uniform, and `s_nbid[qi]` is CTA-uniform, so `if (b > n_bid) continue;` is 100% uniform across all 32 lanes. Every `__shfl_xor_sync(0xffffffffu, ...)` and `__shfl_sync(0xffffffffu, ...)` runs with all 32 lanes active via `hip_compat/intrinsics.hpp:119–140, 200, 203`.
- **Bitwise exactness**: The 4-head reduce-scatter (`xor 16` → `xor 8` → `xor 4` → `xor 2` → `xor 1`) followed by lane `{0, 8, 16, 24}` gather pairs the exact same IEEE-754 float operands at every butterfly level as `block_scores_multi_body` and accumulates ReLU in head order `0, 1, 2, 3` with identical `+1e9f` tail handling. (The `0.007212` `code` ΔKLD seen in `docs/research/qwen4-wave5-results.md:38` was identical across six unrelated bitwise-exact switches in that sweep, indicating baseline run variance rather than a `STRATA_QSA_ROWS` numerical bug.)
- **Register & LDS budget**: Static LDS is `<= 64 B` (`s_nkv[NQ]`, `s_nbid[NQ]`). `float4 qr[NQ][4]` uses 16–64 VGPRs for `NQ = 1..4` (~32–96 VGPRs/lane total), fitting cleanly on `gfx1101` Wave32 with zero spilling.

### Caveats & Minor Gaps
- **Precedence**: On HIP, `STRATA_QSA_INDEXER_INT8=1` (`qsa_select.cu:2460`) and `STRATA_SELECT_LONG=1` + `STRATA_SCORES_DX=1` (`verify.cpp:2359` → `qsa_select.cu:3532`) intercept before `STRATA_QSA_ROWS=1`. (If `STRATA_SELECT_LONG=1` is set without `STRATA_SCORES_DX=1`, `qsa_block_scores_dx` declines and falls through to `STRATA_QSA_ROWS=1`.)
- **HIP benchmark/parity target gap**: `qsa_rows_bench` (`engine/src/kernels/qsa_rows_bench.cpp`, which verifies bit-for-bit `STRATA_QSA_ROWS=1` parity via `--rows`) uses only portable `<cuda_runtime.h>` APIs, yet `engine/cmake/strata_gpu_engine.cmake:228–232` gates it behind `if(STRATA_ENABLE_CUDA)` only. Addressed in `patches/wave_y/01_hip_route_win_and_qsa_rows.patch`.

---

## 3. Standalone Patch (`patches/wave_y/01_hip_route_win_and_qsa_rows.patch`)

Because no kernel or runtime bug exists in `verify.cpp` or `qsa_select.cu`, the patch strictly addresses the two HIP verification gaps without modifying `verify.cpp`, `qsa_select.cu`, or `patches/wave_ow/`:
1. `engine/cmake/strata_gpu_engine.cmake`: build `qsa_rows_bench` (`EXCLUDE_FROM_ALL`) on `STRATA_ENABLE_HIP` as well as `STRATA_ENABLE_CUDA`.
2. `engine/src/kernels/route_window_parity.cpp`: test both `(N=2560, E=256, K=10)` and Qwen4-35B-A3B's `(N=2048, E=256, K=8)`.
