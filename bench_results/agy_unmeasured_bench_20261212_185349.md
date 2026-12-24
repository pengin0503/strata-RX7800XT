# Strata RX 7800 XT — Detailed Real-Hardware Benchmark & 62-Module Inventory Report

> Generated for Antigravity (`agy`). Includes hardware-sampled sysfs telemetry per stage, per-arm A/B breakdown, full 62-header wiring & C++20 test table, and desktop UI/telemetry audit.

## 1. Run Metadata, Hardware Snapshot & Hard Invariants
- **Timestamp**: `2026-12-12T18:53:49+09:00` (Total Elapsed: `8s` / ~0m 8s)
- **Git Branch / HEAD**: `feat/phase-c-track1-4-hardware-free-pack` @ `d8514e699`
- **Strata Binary**: `NOT_FOUND`
- **Model Path**: `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix`
- **CPU**: ``
- **AMD GPU / ROCm**: `GPU: 0 ASIC: MARKET_NAME: AMD Radeon RX 7800 XT VENDOR_ID: 0x1002 VENDOR_NAME: Advanced Micro Devices Inc. [AMD/ATI] SUBVENDOR_ID: 0x1da2 `
- **Secondary NVIDIA GPU**: `none`
- **Hard Invariants Enforced**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_GDN_QUANT_UNSAFE=0`, `STRATA_DRIVE_TEMP` unset
- **0-SSD Swap Audit**: Start=`0.0 MiB` -> End=`0.0 MiB` (**PASS**)
- **Benchmark Stages**: **PASS=3** | **FAIL=10** | **SKIP=1**
- **C++20 Module Tests**: **PASS=59** | **FAIL=0** | **NO_STANDALONE_TEST=3** (Total inventoried headers: 62)

## 2. Real-Hardware Benchmark Stages (with Live Sysfs GPU Telemetry)

| Stage | Suite / Optimization Group | Status | Time | Prefill | Decode | TTFT | ΔKLD | VRAM (sysfs/log) | T_mem (end) | Power (end) | Swap Δ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S0a | ROCm Env Doctor | **FAIL(rc=2)** | 0s | — | — | — | — | 807 MiB | 38.0 C | 18.0 W | 0.0 MiB |
| S0b | GFX1101 Display/Headless Detect | **PASS** | 0s | — | — | — | — | 829 MiB | 38.0 C | 19.0 W | 0.0 MiB |
| S0c | Zero-Spill SSD Audit | **FAIL(rc=2)** | 0s | — | — | — | — | 829 MiB | 38.0 C | 20.0 W | 0.0 MiB |
| S1 | Track 1 Cumulative ΔKLD + Zero-Code A/B | **FAIL(rc=2)** | 0s | — | — | — | — | 829 MiB | 38.0 C | 14.0 W | 0.0 MiB |
| S2 | Universal Model-Agnostic Profiles A/B (Pack 26-28) | **FAIL(rc=1)** | 0s | — | — | — | — | 829 MiB | 38.0 C | 18.0 W | 0.0 MiB |
| S3 | SOTA Profile Presets A/B | **FAIL(rc=1)** | 0s | — | — | — | — | 829 MiB | 38.0 C | 16.0 W | 0.0 MiB |
| S4a | Phase C Wave 8-11 A/B | **FAIL(rc=127)** | 0s | — | — | — | — | 829 MiB | 38.0 C | 15.0 W | 0.0 MiB |
| S4b | Wave X/Y A/B | **FAIL(rc=1)** | 0s | — | — | — | 0.001 | 829 MiB | 38.0 C | 17.0 W | 0.0 MiB |
| S5 | ROCm HIP Graph A/B | **FAIL(rc=2)** | 0s | — | — | — | — | 829 MiB | 38.0 C | 17.0 W | 0.0 MiB |
| S6a | Long-Context RX 7800 XT Bench | **FAIL(rc=1)** | 0s | — | — | — | 0.0 | 829 MiB | 38.0 C | 15.0 W | 0.0 MiB |
| S6b | Multi-Turn 20T Bench | **PASS** | 0s | — | — | — | — | 829 MiB | 36.0 C | 15.0 W | 0.0 MiB |
| S7 | Japanese Quality Gate Bench | **FAIL(rc=1)** | 0s | — | — | — | — | 829 MiB | 36.0 C | 13.0 W | 0.0 MiB |
| S8 | Sustained 10-Min Thermal/Power | **SKIP (opt-in)** | 0s | — | — | — | — | — | — | — | 0.0 MiB |
| S9 | Desktop Linux ROCm Telemetry Tests | **PASS** | 0s | — | — | — | — | 829 MiB | 36.0 C | 9.0 W | 0.0 MiB |

## 2B. Detailed Per-Arm / Per-Profile / Per-Knob Measured Comparison

| Stage | Arm / Profile / Knob | Prefill | Decode | TTFT | ΔKLD | Raw Measured Line |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S2 | `STRATA_HC_Q8=0` | — | — | — | — | `Hard Invariants : STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ZERO_SSD_PASS=1 STRATA_GDN_LINEAR_ONLY=1 STRATA_ALLOW_SSD_KV_SPILL=0 STRATA_GDN_QUANT_UNSAFE=0` |
| S2 | `Baseline` | — | — | — | — | `Arms (3) : BaselineOff UniversalFast UniversalLongCtx` |
| S3 | `STRATA_HC_Q8=0` | — | — | — | — | `Hard Invariants : STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ZERO_SSD_PASS=1 STRATA_GDN_LINEAR_ONLY=1` |
| S3 | `Baseline` | — | — | — | — | `Arms (7) : BaselineOff Rx7800XtLowLatency Rx7800Xt1MContext Rx7800XtLoraBoost AgenticToolCallJson Rx7800XtWave6Max Rx7800Xt1MWave6Ultra` |
| S6a | `BASELINE` | — | — | — | 0.0 | `Config: BASELINE=ALL_OPT_IN_OFF(Delta-KLD=0.0)` |

## 3. Complete SOTA / Novel / Runtime Header Inventory & C++20 Test Results

| # | Header (`engine/include/strata/core/`) | LOC | Model-Agnostic | Wiring Status | Wired Callsites | C++20 Test | Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `adaptive_softcap_turbokv.hpp` | 1352 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1004ms |
| 2 | `advanced_sampler_pipeline.hpp` | 470 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 935ms |
| 3 | `cacheblend_rag_fuser.hpp` | 569 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1282ms |
| 4 | `cascade_shared_prefix_attention.hpp` | 1410 | Yes | ORCHESTRATOR-WIRED | `sota_prefill_hook` | **PASS** | 1137ms |
| 5 | `causal_radix_cacheblend.hpp` | 727 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1105ms |
| 6 | `chunked_prefill_scheduler.hpp` | 730 | Yes | ORCHESTRATOR-WIRED | `sota_prefill_hook` | **PASS** | 1070ms |
| 7 | `deepseek_nsa_native_sparse.hpp` | 473 | Arch-Specific | PLANNER-HEADER-ONLY | `—` | **PASS** | 840ms |
| 8 | `duo_attention_router.hpp` | 472 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 841ms |
| 9 | `duo_turbo_quest_cascade.hpp` | 739 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 862ms |
| 10 | `dynamic_rope_ntk_yarn_planner.hpp` | 467 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 397ms |
| 11 | `eagle3_dynamic_tree.hpp` | 535 | Yes | ORCHESTRATOR-WIRED | `sota_mtp_hook` | **PASS** | 2920ms |
| 12 | `entropy_adaptive_spec_depth.hpp` | 673 | Yes | ORCHESTRATOR-WIRED | `sota_verify_hook` | **PASS** | 587ms |
| 13 | `flash_splitkv_planner.hpp` | 426 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 576ms |
| 14 | `gdn_hybrid_state_compactor.hpp` | 537 | Arch-Specific | PLANNER-HEADER-ONLY | `—` | **PASS** | 563ms |
| 15 | `grammar_guided_spec_tree.hpp` | 967 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1579ms |
| 16 | `hetero_zerobubble_balancer.hpp` | 555 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 380ms |
| 17 | `hip_graph_bucket_planner.hpp` | 944 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 537ms |
| 18 | `incoherence_block_dequant_plan.hpp` | 749 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 706ms |
| 19 | `infinity_cache_tiling_planner.hpp` | 451 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 468ms |
| 20 | `iteration_level_batch_scheduler.hpp` | 1510 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1191ms |
| 21 | `lookahead_ngram_pool.hpp` | 399 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1022ms |
| 22 | `mall_cascade_snapkv_coplanner.hpp` | 1160 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1069ms |
| 23 | `mall_kv_lora_fuser.hpp` | 563 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 680ms |
| 24 | `mallpin_speculative_moe.hpp` | 409 | Arch-Specific | ORCHESTRATOR-WIRED | `sota_expert_cache_hook` | **PASS** | 1325ms |
| 25 | `multiturn_ram_kv_vault.hpp` | 1211 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 678ms |
| 26 | `overlap_async_scheduler.hpp` | 521 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1005ms |
| 27 | `paged_kv_block_manager.hpp` | 672 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 806ms |
| 28 | `paged_kv_defrag_compactor.hpp` | 524 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 857ms |
| 29 | `parallel_tree_verify_planner.hpp` | 1357 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1467ms |
| 30 | `pcie_dual_gpu_kv_pipeline_planner.hpp` | 429 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 342ms |
| 31 | `ple_mall_joint_prefetch.hpp` | 415 | Arch-Specific | ORCHESTRATOR-WIRED | `sota_mtp_hook, sota_expert_cache_hook` | **PASS** | 539ms |
| 32 | `pregated_moe_scheduler.hpp` | 654 | Arch-Specific | ORCHESTRATOR-WIRED | `sota_expert_cache_hook` | **PASS** | 688ms |
| 33 | `radix_prefix_cache.hpp` | 648 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1143ms |
| 34 | `rdna3_wmma_tile_planner.hpp` | 414 | Yes | ORCHESTRATOR-WIRED | `sota_prefill_hook` | **PASS** | 415ms |
| 35 | `retrieval_suffix_draft_pool.hpp` | 1194 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1127ms |
| 36 | `rope_aware_mla_quant.hpp` | 476 | Arch-Specific | PLANNER-HEADER-ONLY | `—` | **PASS** | 660ms |
| 37 | `shadowkv_quest_selector.hpp` | 396 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1998ms |
| 38 | `sink_softcap_attention_planner.hpp` | 273 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 379ms |
| 39 | `snapkv_heavy_hitter_planner.hpp` | 976 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 811ms |
| 40 | `sota_common_primitives.hpp` | 184 | Yes | SHARED-PRIMITIVES | `core foundation` | **NO_TEST** | — |
| 41 | `sota_expert_cache_hook.hpp` | 392 | Arch-Specific | RUNTIME-WIRED | `core/expert_cache.cpp` | **PASS** | 1795ms |
| 42 | `sota_inference_harvest.hpp` | 298 | Yes | PLANNER-HEADER-ONLY | `—` | **NO_TEST** | — |
| 43 | `sota_mtp_hook.hpp` | 348 | Arch-Specific | RUNTIME-WIRED | `core/mtp.cpp` | **PASS** | 1282ms |
| 44 | `sota_prefill_hook.hpp` | 503 | Yes | RUNTIME-WIRED | `prefill/prefill.cpp` | **PASS** | 1432ms |
| 45 | `sota_profile_presets.hpp` | 545 | Yes | RUNTIME-WIRED | `core/arch_defaults.cpp, core/arch_defaults_test.cpp` | **PASS** | 933ms |
| 46 | `sota_runtime_orchestrator.hpp` | 1106 | Yes | RUNTIME-WIRED | `core/arch_defaults.cpp, core/arch_defaults_test.cpp` | **PASS** | 3012ms |
| 47 | `sota_session_hook.hpp` | 528 | Yes | RUNTIME-WIRED | `core/session.cpp` | **PASS** | 723ms |
| 48 | `sota_universal_profile_bridge.hpp` | 850 | Yes (100%) | RUNTIME-WIRED | `core/arch_defaults.cpp` | **PASS** | 865ms |
| 49 | `sota_verify_hook.hpp` | 301 | Yes | RUNTIME-WIRED | `core/verify.cpp` | **PASS** | 804ms |
| 50 | `spec_kv_cow_rollback.hpp` | 504 | Yes | ORCHESTRATOR-WIRED | `sota_verify_hook` | **PASS** | 818ms |
| 51 | `speculative_cascade_router.hpp` | 481 | Yes | ORCHESTRATOR-WIRED | `sota_mtp_hook` | **PASS** | 366ms |
| 52 | `strata_opt_common.hpp` | 138 | Yes | ORCHESTRATOR-WIRED | `sota_runtime_orchestrator, sota_verify_hook (+3)` | **NO_TEST** | — |
| 53 | `thermal_sustain_governor.hpp` | 745 | Yes | ORCHESTRATOR-WIRED | `sota_verify_hook` | **PASS** | 492ms |
| 54 | `turboquant_kv_codec.hpp` | 565 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 968ms |
| 55 | `unified_max_flatgemm_planner.hpp` | 951 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 539ms |
| 56 | `wave32_dpp_reduction_plan.hpp` | 528 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 610ms |
| 57 | `wave32_warp_fused_norm_quant.hpp` | 449 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 477ms |
| 58 | `xgrammar_bitmask_fsm.hpp` | 445 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 648ms |
| 59 | `zen5_dualstream_iq_planner.hpp` | 580 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 512ms |
| 60 | `zen5_mall_shadow_cache.hpp` | 1245 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 680ms |
| 61 | `zero_copy_pinned_streamer.hpp` | 1738 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 968ms |
| 62 | `zerocopy_tree_shadow_verify.hpp` | 1188 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1014ms |

- **Summary**: `62` headers inventoried | `8` directly `RUNTIME-WIRED` into `engine/src/` | `41` `PLANNER-HEADER-ONLY` (unit-tested, awaiting direct kernel/runtime callsite wiring).

## 4. Desktop App UI (`--st-*` Harmonization) & Linux Telemetry Audit

| Component | `--st-*` Token Refs | Legacy Vars | Status |
| :--- | :--- | :--- | :--- |
| `app/host/src/components/rx7800xt/Rx7800XtContextRing.tsx` | 38 | 0 | **PASS** |
| `app/host/src/components/rx7800xt/Rx7800XtDrawer.tsx` | 0 | 0 | **PASS** |
| `app/host/src/components/rx7800xt/Rx7800XtHeaderPill.tsx` | 6 | 0 | **PASS** |
| `app/host/src/components/rx7800xt/Rx7800XtMixDesktopBar.tsx` | 54 | 0 | **PASS** |
| `app/host/src/components/rx7800xt/Rx7800XtThinkingPanel.tsx` | 17 | 0 | **PASS** |

## 5. Action Queue & Next Steps for Antigravity (`agy`)
- **[STAGE S0a FAIL(rc=2)]** `ROCm Env Doctor` — inspect `bench_results/raw_20261212_185349/S0a_.log`
- **[STAGE S0c FAIL(rc=2)]** `Zero-Spill SSD Audit` — inspect `bench_results/raw_20261212_185349/S0c_.log`
- **[STAGE S1 FAIL(rc=2)]** `Track 1 Cumulative ΔKLD + Zero-Code A/B` — inspect `bench_results/raw_20261212_185349/S1_.log`
- **[STAGE S2 FAIL(rc=1)]** `Universal Model-Agnostic Profiles A/B (Pack 26-28)` — inspect `bench_results/raw_20261212_185349/S2_.log`
- **[STAGE S3 FAIL(rc=1)]** `SOTA Profile Presets A/B` — inspect `bench_results/raw_20261212_185349/S3_.log`
- **[STAGE S4a FAIL(rc=127)]** `Phase C Wave 8-11 A/B` — inspect `bench_results/raw_20261212_185349/S4a_.log`
- **[STAGE S4b FAIL(rc=1)]** `Wave X/Y A/B` — inspect `bench_results/raw_20261212_185349/S4b_.log`
- **[STAGE S5 FAIL(rc=2)]** `ROCm HIP Graph A/B` — inspect `bench_results/raw_20261212_185349/S5_.log`
- **[STAGE S6a FAIL(rc=1)]** `Long-Context RX 7800 XT Bench` — inspect `bench_results/raw_20261212_185349/S6a_.log`
- **[STAGE S7 FAIL(rc=1)]** `Japanese Quality Gate Bench` — inspect `bench_results/raw_20261212_185349/S7_.log`
- **Planner-Header-Only Modules (41)**: Wire only high-ROI model-agnostic planners into `engine/src/` where real-HW A/B proves speedup with ΔKLD <= 0.01.
- **Next Priority (User Confirmed)**: Ubuntu 24.04.5 LTS Strata Desktop App (Tauri / WebKitGTK) stabilization & lightweighting (startup/daemon, model load & Chat/SSE stalls, Monitor/Tuning/Serving/Settings tabs, WebKitGTK CSS/render overhead).

## 6. Per-Stage Log Excerpts (Last 35 Lines Each)
### S0a: ROCm Env Doctor — `FAIL(rc=2)` (0s)
- Raw log: `bench_results/raw_20261212_185349/S0a_.log`

```text
ROCm 10.2 Environment Doctor — Status: UNHEALTHY (4 passed, 3 failed)
  [PASS] os_ubuntu_2404: Ubuntu 24.04.x confirmed
  [FAIL] rocm_apt_packages: Missing apt ROCm 10.2 packages or amdgpu-install present
  [PASS] gpu_gfx1101_present: RX 7800 XT (gfx1101 / 0x747e) detected
  [PASS] forbidden_env_unset: HSA_OVERRIDE_GFX_VERSION and GPU_MAX_HW_QUEUES are unset
  [FAIL] zero_ssd_swap: vm.swappiness=0, SwapTotal=8388604 kB (expected 0/0)
  [FAIL] win_models_ro_mount: /mnt/win-k-models not mounted read-only
  [PASS] telemetry_tools: amd-smi and sensors available in PATH
```

### S0b: GFX1101 Display/Headless Detect — `PASS` (0s)
- Raw log: `bench_results/raw_20261212_185349/S0b_.log`

```text
profile=linux-display
safe_cap_mib=15360
gfx1101_index=0
hip_visible_devices=0
rocr_visible_devices=0
headless=false
simulated=false
igpu_detected=true
```

### S0c: Zero-Spill SSD Audit — `FAIL(rc=2)` (0s)
- Raw log: `bench_results/raw_20261212_185349/S0c_.log`

```text
Zero-Spill 0-SSD Audit: FAIL
  - SwapTotal=8388604 kB (expected 0)
```

### S1: Track 1 Cumulative ΔKLD + Zero-Code A/B — `FAIL(rc=2)` (0s)
- Raw log: `bench_results/raw_20261212_185349/S1_.log`

```text
Error: --model <path> is required in live mode (or pass --dry-run).
```

### S2: Universal Model-Agnostic Profiles A/B (Pack 26-28) — `FAIL(rc=1)` (0s)
- Raw log: `bench_results/raw_20261212_185349/S2_.log`

```text
==============================================================================
 Strata 100% Model-Agnostic Universal Profiles A/B Harness (Ubuntu 24.04.5)
==============================================================================
 Mode            : profiles (EXECUTE)
 GPU Topology    : Single-GPU (RX 7800 XT 16 GiB)
 Detected dGPUs  : 1 (AMD=1, NVIDIA=0)
 Binary          : /home/pengin0503/Strata/build-gfx1101-linux/strata
 Model           : /models/universal-model.gguf
 Prompt File     : <built-in default>
 ROCm Path       : /opt/rocm
 Gen / Ctx / TO  : gen=128 tok | max-ctx=8192 | timeout=600s
 Hard Invariants : STRATA_HC_Q8=0  STRATA_KV_FP8=0  STRATA_ZERO_SSD_PASS=1  STRATA_GDN_LINEAR_ONLY=1  STRATA_ALLOW_SSD_KV_SPILL=0  STRATA_GDN_QUANT_UNSAFE=0
 Model-Agnostic  : ZERO MoE / GDN / MLA / Softcap optimization flags
 Arms (3)        : BaselineOff UniversalFast UniversalLongCtx
------------------------------------------------------------------------------
[ERROR] Strata binary not found or not executable: /home/pengin0503/Strata/build-gfx1101-linux/strata
        Build with tools/AGY-VERIFY-RX7800XT-LINUX.sh or pass --bin <path>.
```

### S3: SOTA Profile Presets A/B — `FAIL(rc=1)` (0s)
- Raw log: `bench_results/raw_20261212_185349/S3_.log`

```text
==============================================================================
 Strata SOTA Profiles & Flags A/B Benchmark Harness (Ubuntu 24.04.5 + ROCm 10.2)
==============================================================================
 Mode            : profiles (EXECUTE)
 Binary          : /home/pengin0503/Strata/build-gfx1101-linux/strata
 Model           : /models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
 Prompt File     : <built-in default>
 ROCm Path       : /opt/rocm
 Detected dGPUs  : 1 (AMD=1, NVIDIA=0)
 Hard Invariants : STRATA_HC_Q8=0  STRATA_KV_FP8=0  STRATA_ZERO_SSD_PASS=1  STRATA_GDN_LINEAR_ONLY=1
 Arms (7)        : BaselineOff Rx7800XtLowLatency Rx7800Xt1MContext Rx7800XtLoraBoost AgenticToolCallJson Rx7800XtWave6Max Rx7800Xt1MWave6Ultra
------------------------------------------------------------------------------
[ERROR] Strata binary not found or not executable: /home/pengin0503/Strata/build-gfx1101-linux/strata
        Build with tools/AGY-VERIFY-RX7800XT-LINUX.sh or pass --bin <path>.
```

### S4a: Phase C Wave 8-11 A/B — `FAIL(rc=127)` (0s)
- Raw log: `bench_results/raw_20261212_185349/S4a_.log`

```text
=== [ARM] kv-96k-int8 (cap=15360MiB) ===
ENV: STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_HIP_SAFE_CAP_MIB=15360 STRATA_MIX_PREFILL_CHUNK=1024
CMD: ./build-linux-rocm/strata-mix --model /mnt/k-drive/Qwen4-35B-A3B-MIX1/Qwen4-35B-A3B-mix-s.mix --ple /mnt/k-drive/Qwen4-35B-A3B-MIX1/Qwen4-35B-A3B-PLE-Q5_1.gguf --graph 1 --ctx 98304 --kv int8
env: `./build-linux-rocm/strata-mix': そのようなファイルやディレクトリはありません
```

### S4b: Wave X/Y A/B — `FAIL(rc=1)` (0s)
- Raw log: `bench_results/raw_20261212_185349/S4b_.log`

```text
=== [BENCH-WAVE-XY-AB-LINUX] Ubuntu 24.04.5 + ROCm 10.2.0 + RX 7800 XT ===
  Binary      : /home/pengin0503/Strata/build-gfx1101-linux/strata
  Model       : /models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
  PLE         : /models/Qwen4-35B-A3B-GSQ-RCO/ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
  Out Dir     : /home/pengin0503/Strata/bench-results/wave_xy_ab_linux
  Fixed Base  : /home/pengin0503/Strata/bench-results/opt_sweep_phase2/base_w9
  Protocol    : Interleaved A/B x 2 pairs (A/B/A/B when pairs=2)
  Arms (17)    : wx_route_win wx_qsa_rows wx_mtp_hip_prio wx_attn_pre75 wy_q4_hc_w32_fuse wy_q4_mixers_w32 wy_q4_mtp_w32 wy_rdna3_q6k_head_w32 waa_qsa_nq16 waa_wmma_swizzle waa_gdn_vgpr waa_q4_vram_pack waa_hybrid_overlap wave_x_all wave_y_all wave_xy_all wave_aa_all
  VRAM sysfs  : /sys/class/drm/card1/device/mem_info_vram_used
  SwapUsed    : 0 KiB (gate: == 0)
  NVMe devs   : nvme1n1 nvme2n1 nvme0n1  (gate: read delta == 0)
  KLD Gate    : tools/verify_kld_gate.py (GOLD <= 0.001, SILVER <= 0.005, REJECT > 0.005)
ERROR: Missing executable strata binary: /home/pengin0503/Strata/build-gfx1101-linux/strata
```

### S5: ROCm HIP Graph A/B — `FAIL(rc=2)` (0s)
- Raw log: `bench_results/raw_20261212_185349/S5_.log`

```text
ERROR: Model file not found or not readable: /mnt/win-k-models/Qwen4-35B-A3B/IQ3_XXS.gguf
```

### S6a: Long-Context RX 7800 XT Bench — `FAIL(rc=1)` (0s)
- Raw log: `bench_results/raw_20261212_185349/S6a_.log`

```text
=== [Preflight] Long-Context Suite | RX 7800 XT (gfx1101) Linux ROCm ===
  Mode: STANDARD (RDNA3/Wave X flags OFF; opt-in via --tuned / --fast)
Traceback (most recent call last):
  File "<stdin>", line 15, in <module>
  File "/home/pengin0503/Strata/terminal/tools/strata_tokenizer.py", line 264, in from_gguf
    md = GGUFFile(pathlib.Path(path)).metadata
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/pengin0503/Strata/terminal/tools/gguf_reader.py", line 103, in __init__
    with self.path.open("rb") as fh:
         ^^^^^^^^^^^^^^^^^^^^
  File "/usr/lib/python3.12/pathlib.py", line 1015, in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'

=== [LongCtx 32k | code_niah | base_w9] ===
  Config: BASELINE=ALL_OPT_IN_OFF(Delta-KLD=0.0)
Missing executable: /home/pengin0503/Strata/build-gfx1101-linux/strata
```

### S6b: Multi-Turn 20T Bench — `PASS` (0s)
- Raw log: `bench_results/raw_20261212_185349/S6b_.log`

```text
[INFO] Multi-Turn 20T Bench | OS=[Linux-ROCm10.2-headless] | Cap=15872 MiB | Turns=20
[DRY-RUN] STRATA_HIP_SAFE_CAP_MIB=15872 python3 "/home/pengin0503/Strata/tools/bench_multiturn_20t.py" --endpoint "http://127.0.0.1:8080/v1/chat/completions" --turns 20
[PASS] Multi-turn wrapper complete
```

### S7: Japanese Quality Gate Bench — `FAIL(rc=1)` (0s)
- Raw log: `bench_results/raw_20261212_185349/S7_.log`

```text
[BENCH-JA-QUALITY] mode=run server=http://127.0.0.1:8080/v1 model=qwen4-35b-a3b
[1/6] Running 01_ja_tech_explain (Japanese Technical Explanation) ...
    -> ERROR: URLError: <urlopen error [Errno 111] Connection refused>
[2/6] Running 02_ja_business_email (Japanese Business Email Rewrite) ...
    -> ERROR: URLError: <urlopen error [Errno 111] Connection refused>
[3/6] Running 03_code_cpp_rust_bugfix (C++/Rust Bug Fix with Japanese Explanation) ...
    -> ERROR: URLError: <urlopen error [Errno 111] Connection refused>
[4/6] Running 04_code_python_ja_comments (Python Script with Japanese Comments) ...
    -> ERROR: URLError: <urlopen error [Errno 111] Connection refused>
[5/6] Running 05_ja_json_summary (Structured JSON Summary in Japanese) ...
    -> ERROR: URLError: <urlopen error [Errno 111] Connection refused>
[6/6] Running 06_ja_multilingual_trap (Multilingual Trap Prompt (Zero Simplified Chinese Leakage)) ...
    -> ERROR: URLError: <urlopen error [Errno 111] Connection refused>

Reports written:
  JSON     : /home/pengin0503/Strata/bench-results/japanese_quality_linux/japanese_quality_report.json
  Markdown : /home/pengin0503/Strata/bench-results/japanese_quality_linux/japanese_quality_summary.md
Overall: FAIL (0/6 passed, SC=0, CYR=0, HAN=0)
```

### S9: Desktop Linux ROCm Telemetry Tests — `PASS` (0s)
- Raw log: `bench_results/raw_20261212_185349/S9_.log`

```text
✔ Dual-GPU filtering: selects RX 7800 XT (card1) and strictly ignores Ryzen 7 9700X iGPU (card0) (11.281189ms)
✔ Display output auto-detection: all disconnected -> linux_rocm_headless (15,872 MiB cap) + power1_input fallback (2.296612ms)
✔ amd-smi --json fallback: recovers missing sysfs hwmon while filtering out iGPU in JSON output (3.317158ms)
✔ Fail-closed on anomalous NaN / negative / sentinel sensor readings and non-zero swap (1.577711ms)
✔ Thermal / PPT limit breach flags TPRS over-limit even when sensors are valid (1.842158ms)
✔ Pure helpers: computePowerEfficiency, parseAmdSmiJson, and readProcMeminfo edge cases (0.700705ms)
✔ CLI failure cooldown prevents repeated amd-smi/rocm-smi/nvidia-smi spawns during polling window (0.727496ms)
ℹ tests 7
ℹ suites 0
ℹ pass 7
ℹ fail 0
ℹ cancelled 0
ℹ skipped 0
ℹ todo 0
ℹ duration_ms 62.316013
```

