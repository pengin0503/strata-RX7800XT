# PR #19 — 32-Lane Full-Engine Overhaul (Wave 1 + Wave 2 + Wave 3)

<!-- docs-status: historical -->
> **履歴 / Historical reference.** PR #19 のWindows 11前提の変更記録。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

Target Host: Stock-clocked **AMD Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM / Safe HIP Cap `14848 MiB`, 64 MiB MALL)** + **Ryzen 7 9700X (8C/16T Zen 5 AVX-512)** + **32 GB DDR5-5600** on Windows 11 + ROCm 10.2.

## Non-Negotiable Hardware & Quality Invariants
- `GPU_MAX_HW_QUEUES` strictly UNSET
- Windows ROCm 10 HIP Graphs strictly OFF (`STRATA_HIP_GRAPH=0`)
- JSON-first CLI output (`--json-only`) across verification and planning tools
- All new switches strictly opt-in default OFF (`ΔKLD = 0` when OFF)
- Fixed-Baseline KLD Policy (`≤ 0.001` Gold / `≤ 0.005` Silver / `> 0.005` Reject; IQ2 strictly blocked)
- `ink_*` untouched; 0-SSD wear; no GitHub Releases/tags; full Windows 11 MSVC/Clang-CL + Linux GCC C++17 portability

## Wave 1 (Lanes 01–10)
- **Lane 01**: RDNA3 `gfx1101` Wave32 MMVQ, GR, Fused GDN, and WMMA kernels (`pr19_lane01_hip_gfx1101_test`)
- **Lane 02**: KV Q4/Q8/stream hardening & 4K–1M budget planner (`pr19_lane02_kv_1m_test`)
- **Lane 03**: Quantization dispatch, safe dequant, and Fixed-Baseline KLD/IQ2 gate (`pr19_lane03_quant_kld_test`)
- **Lane 04**: Direct `Pr18RuntimeHooks` live wiring in `layer.cpp`, MoE expert cache & 27B Dense (`pr19_lane04_moe_dense_test`)
- **Lane 05**: Zen 5 AVX-512 CPU expert kernels & `alignas(64)` thread pool (`pr19_lane05_zen5_cpu_test`)
- **Lane 06**: Speculative controller, DFlash-2 VRAM fallback cascade & MTP cum-window (`pr19_lane06_spec_dflash2_test`)
- **Lane 07**: Win11 `gfx1101` WDDM guard, VMM OOM/overflow safety, RAII weights & host pin cap (`pr19_lane07_vram_startup_test`)
- **Lane 08**: Strata Desktop Local RLHF/BoN/RSD wiring, UI polish & WDDM VRAM supervisor (`pr19-lane08-desktop-e2e.test.mjs`)
- **Lane 09**: AGY (Neon) `PR19_Audit` preset, `-RunCTest` ledger & Japanese RLHF quality suite (`test_pr19_lane09_agy_suite.py`)
- **Lane 10**: CMake/CTest registration & atomic runtime hooks telemetry (`pr19_lane10_full_engine_integration_test`)

## Wave 2 (Lanes W2-01–W2-12: Full Bundle + Extreme Efficiency + Zero-Breakage Code Reduction)
- **W2-01**: Bundled `patches/pr19_w2_lane06_spec_dflash2_mtp.patch` + `patches/pr19_w2_desktop_index_live_wiring.patch` into idempotent `tools/apply_wave_p3_wiring.py` (`--apply --json-only`, `--self-test`)
- **W2-02**: Split-K LDS-pipelined `wmma_gemm.cu` / `gdn_chunk.cu` & streamlined BLAS tuning (`pr19_w2_prefill_splitk_test`)
- **W2-03**: `gfx1101` QSA/FlashAttention decode & hardened INT8 two-pass indexer (`pr19_w2_qsa_flash_test`)
- **W2-04**: Wave32 `sampler.cu` / `rope.cu` / `elementwise.cu` deduplication & `frontier_sampler.hpp` (`pr19_w2_sampler_rope_test`)
- **W2-05**: MoE `router_top10.cu` / `shared_expert.cu` / `s2_expert_grouped.cu` / `route_prior.cu` (`pr19_w2_moe_kernels_test`)
- **W2-06**: Shared `strata_opt_common.hpp` factoring & K1/M1/M2 zero-breakage deduplication (`pr19_w2_common_dedup_test`)
- **W2-07**: PR #16 Zero-KLD 5-header code reduction & `alignas(64)` hardening (`pr19_w2_zero_kld_pack_test`)
- **W2-08**: GGUF/Strata fast metadata reader & 4x-unrolled PLE-CP2 non-pinned RAM loader (`pr19_w2_reader_ple_test`)
- **W2-09**: 1M-context `session.cpp` / `conversation_memory.cpp` / `conversation_state.cpp` & lossless verify (`pr19_w2_session_verify_test`)
- **W2-10**: Zen 5 AVX-512 `dot_avx512.cpp` / `act_avx512.cpp` / `sk_codecs_avx512.cpp` / `tq_avx512.cpp` deduplication (`pr19_w2_zen5_quant_test`)
- **W2-11**: Desktop BoN/RSD & WDDM headroom performance suite (`pr19-w2-desktop-perf.test.mjs`)
- **W2-12**: Full 24-test CTest registration in `engine/tests/CMakeLists.txt` & master runbook

## Wave 3 (Lanes W3-01–W3-10: Native Kernel Polish + Spec/CPU/Quant Cleanup + 32-Test Automation)
- **W3-01**: Prefill & MoE hot-path kernel consolidation and occupancy polish (`pr19_w3_prefill_moe_test`)
- **W3-02**: Native GDN + MoE fused dispatch & LDS tile hardening (`pr19_w3_native_gdn_moe_test`)
- **W3-03**: Native QSA & MoE router Wave32 warp-shuffle path (`pr19_w3_native_qsa_router_test`)
- **W3-04**: Core graph & tensor memory layout alignment (`pr19_w3_core_graph_layout_test`)
- **W3-05**: Planner header deduplication & shared budget invariants (`pr19_w3_planners_dedup_test`)
- **W3-06**: Speculative SAM & suffix drafter hardening (`pr19_w3_spec_sam_suffix_test`, links `suffix_drafter.cpp`)
- **W3-07**: Zen 5 CPU native Hadamard transform optimization (`pr19_w3_cpu_hadamard_native_test`, links `hadamard.cpp`)
- **W3-08**: Quantization SK codec & dispatch hardening (`pr19_w3_quant_sk_test`, links `strata_quant`)
- **W3-09**: Desktop & runtime telemetry / end-to-end verification polish
- **W3-10**: Wave 3 CTest auto-registration (32 C++17 targets), JSON-first Python tooling cleanup (`strata_startup_cache.py`, `vram_planner_rx7800xt.py`, `verify_qwen4_suites.py`), and 32-lane Windows 11 AGY runbook

## Windows 11 / AGY (Neon) 1-Pass Verification Runbook
```powershell
# 0. Ensure hardware invariants (GPU_MAX_HW_QUEUES unset, HIP graphs off)
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:STRATA_HIP_GRAPH = "0"

# 1. Apply all bundled large-file patches idempotently (JSON-only)
python tools/apply_wave_p3_wiring.py --apply --json-only

# 2. Verify Python tooling self-tests (14848 MiB Safe HIP Cap & IQ2-blocked invariants)
python tools/strata_startup_cache.py --self-test --json-only
python tools/vram_planner_rx7800xt.py --self-test --json-only
python tools/verify/verify_qwen4_suites.py --self-test --json-only

# 3. Build & run all 32 C++17 CTest targets (Wave 1 + Wave 2 + Wave 3)
cmake -B build -DSTRATA_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure

# 4. Run AGY (Neon) PR19_Audit (CTest + Preflight + Quick unified STRATA_PR18_PACK bench)
pwsh -File tools/AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset PR19_Audit -RunCTest -JsonOnly
```
