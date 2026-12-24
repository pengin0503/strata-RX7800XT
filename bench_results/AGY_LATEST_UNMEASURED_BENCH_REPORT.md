# Strata RX 7800 XT — Detailed Real-Hardware Benchmark & 62-Module Inventory Report

> Generated for Antigravity (`agy`). Includes hardware-sampled sysfs telemetry per stage, per-arm A/B breakdown, full 62-header wiring & C++20 test table, and desktop UI/telemetry audit.

## 1. Run Metadata, Hardware Snapshot & Hard Invariants
- **Timestamp**: `2026-12-12T19:02:50+09:00` (Total Elapsed: `55s` / ~0m 55s)
- **Git Branch / HEAD**: `feat/phase-c-track1-4-hardware-free-pack` @ `e446d4e9a`
- **Strata Binary**: `/home/pengin0503/Strata/build-linux-gfx1101/strata (mix: /home/pengin0503/Strata/build-linux-q4lite-hip/strata-mix)`
- **Model Path**: `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix (gguf: NOT_SET)`
- **CPU**: ``
- **AMD GPU / ROCm**: `GPU: 0 ASIC: MARKET_NAME: AMD Radeon RX 7800 XT VENDOR_ID: 0x1002 VENDOR_NAME: Advanced Micro Devices Inc. [AMD/ATI] SUBVENDOR_ID: 0x1da2 `
- **Secondary NVIDIA GPU**: `none`
- **Hard Invariants Enforced**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_GDN_QUANT_UNSAFE=0`, `STRATA_DRIVE_TEMP` unset
- **0-SSD Swap Audit**: Start=`0.0 MiB` -> End=`0.0 MiB` (**PASS**)
- **Benchmark Stages**: **PASS=10** | **FAIL=5** | **SKIP=2**
- **C++20 Module Tests**: **PASS=59** | **FAIL=0** | **NO_STANDALONE_TEST=3** (Total inventoried headers: 62)

## 2. Real-Hardware Benchmark Stages (with Live Sysfs GPU Telemetry)

| Stage | Suite / Optimization Group | Status | Time | Prefill | Decode | TTFT | ΔKLD | VRAM (sysfs/log) | T_mem (end) | Power (end) | Swap Δ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S0a | ROCm Env Doctor | **FAIL(rc=2)** | 0s | — | — | — | — | 700 MiB | 38.0 C | 8.0 W | 0.0 MiB |
| S0b | GFX1101 Display/Headless Detect | **PASS** | 0s | — | — | — | — | 700 MiB | 38.0 C | 13.0 W | 0.0 MiB |
| S0c | Zero-Spill SSD Audit | **FAIL(rc=2)** | 0s | — | — | — | — | 700 MiB | 38.0 C | 16.0 W | 0.0 MiB |
| M1 | Direct strata-mix: Baseline_AllOff (graph=0, ctx=4096) | **PASS** | 6s | — | — | — | — | 12796.0 MiB | 40.0 C | 49.0 W | 0.0 MiB |
| M2 | Direct strata-mix: HIPGraph_On (graph=1, ctx=4096) | **PASS** | 6s | — | — | — | — | 12796.0 MiB | 42.0 C | 48.0 W | 0.0 MiB |
| M3 | Direct strata-mix: Track1_RDNA3_DPP (DPP=1, graph=1) | **PASS** | 6s | — | — | — | — | 12796.0 MiB | 44.0 C | 46.0 W | 0.0 MiB |
| M4 | Direct strata-mix: UniversalFast (Pack26-28, graph=1) | **PASS** | 5s | — | — | — | — | 12796.0 MiB | 44.0 C | 43.0 W | 0.0 MiB |
| M5 | Direct strata-mix: UniversalLongCtx (Pack26-28, graph=1) | **PASS** | 5s | — | — | — | — | 12796.0 MiB | 46.0 C | 37.0 W | 0.0 MiB |
| M6 | Direct strata-mix: SotaProfile_Rx7800XtLowLatency (graph=1) | **PASS** | 6s | — | — | — | — | 12796.0 MiB | 48.0 C | 52.0 W | 0.0 MiB |
| M7 | Direct strata-mix: MTP_SpecAuto (graph=1, --spec auto) | **PASS** | 6s | — | — | — | — | 13232.0 MiB | 51.0 C | 92.0 W | 0.0 MiB |
| M8 | Direct strata-mix: LongCtx_32K_UniversalLongCtx (ctx=32768) | **PASS** | 5s | — | — | — | — | 13908.0 MiB | 51.0 C | 90.0 W | 0.0 MiB |
| S2 | GGUF Universal Model-Agnostic Profiles A/B | **FAIL(rc=1)** | 0s | — | — | — | — | 588.5 MiB | 49.0 C | 16.0 W | 0.0 MiB |
| S3 | GGUF SOTA Profile Presets A/B | **FAIL(rc=1)** | 1s | — | — | — | — | 588.5 MiB | 48.0 C | 16.0 W | 0.0 MiB |
| S5 | GGUF ROCm HIP Graph A/B | **FAIL(rc=2)** | 1s | — | — | — | — | 589 MiB | 48.0 C | 17.0 W | 0.0 MiB |
| S6b | Multi-Turn 20T Bench (HTTP :8080) | **SKIP (no :8080 server)** | 0s | — | — | — | — | — | — | — | 0.0 MiB |
| S7 | Japanese Quality Gate Bench (HTTP :8080) | **SKIP (no :8080 server)** | 0s | — | — | — | — | — | — | — | 0.0 MiB |
| S9 | Desktop Linux ROCm Telemetry Tests | **PASS** | 0s | — | — | — | — | 589 MiB | 48.0 C | 16.0 W | 0.0 MiB |

## 2B. Detailed Per-Arm / Per-Profile / Per-Knob Measured Comparison

| Stage | Arm / Profile / Knob | Prefill | Decode | TTFT | ΔKLD | Raw Measured Line |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S2 | `STRATA_HC_Q8=0` | — | — | — | — | `Hard Invariants : STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ZERO_SSD_PASS=1 STRATA_GDN_LINEAR_ONLY=1 STRATA_ALLOW_SSD_KV_SPILL=0 STRATA_GDN_QUANT_UNSAFE=0` |
| S2 | `Baseline` | — | — | — | — | `Arms (3) : BaselineOff UniversalFast UniversalLongCtx` |
| S2 | `STRATA_HC_Q8=0` | — | — | — | — | `env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA` |
| S2 | `STRATA_HC_Q8=0` | — | — | — | — | `env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA` |
| S2 | `STRATA_HC_Q8=0` | — | — | — | — | `env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA` |
| S2 | `STRATA_HC_Q8=0`` | — | — | — | — | `- **Enforced Invariants**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_ZERO_SSD_PASS=1`, `STRATA_GDN_LINEAR_ONLY=1`, `STRATA_ALLOW_SSD_KV_SPILL=0`, `STRATA_GDN` |
| S2 | `Baseline` | — | — | — | — | `\| `BaselineOff` \| ERR(2) \| N/A \| baseline \| N/A \| baseline \| N/A \| baseline \| 588.5 \| baseline \| FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB))` |
| S3 | `STRATA_HC_Q8=0` | — | — | — | — | `Hard Invariants : STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ZERO_SSD_PASS=1 STRATA_GDN_LINEAR_ONLY=1` |
| S3 | `Baseline` | — | — | — | — | `Arms (7) : BaselineOff Rx7800XtLowLatency Rx7800Xt1MContext Rx7800XtLoraBoost AgenticToolCallJson Rx7800XtWave6Max Rx7800Xt1MWave6Ultra` |
| S3 | `STRATA_HC_Q8=0` | — | — | — | — | `env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA` |
| S3 | `STRATA_HC_Q8=0` | — | — | — | — | `env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA` |
| S3 | `STRATA_HC_Q8=0` | — | — | — | — | `env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA` |
| S3 | `STRATA_HC_Q8=0` | — | — | — | — | `env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA` |
| S3 | `STRATA_HC_Q8=0` | — | — | — | — | `env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA` |
| S3 | `STRATA_HC_Q8=0` | — | — | — | — | `env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA` |
| S3 | `STRATA_HC_Q8=0` | — | — | — | — | `env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA` |
| S3 | `STRATA_HC_Q8=0`` | — | — | — | — | `- **Enforced Invariants**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_ZERO_SSD_PASS=1`, `STRATA_GDN_LINEAR_ONLY=1`` |
| S3 | `Baseline` | — | — | — | — | `\| `BaselineOff` \| ERR(2) \| N/A \| baseline \| N/A \| baseline \| N/A \| baseline \| 588.5 \| baseline \| FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB))` |
| S3 | `Rx7800XtLowLatency` | — | — | — | — | `\| `Rx7800XtLowLatency` \| ERR(2) \| N/A \| N/A \| N/A \| N/A \| N/A \| N/A \| 588.5 \| 0.00% \| FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) \|` |
| S3 | `Rx7800Xt1MContext` | — | — | — | — | `\| `Rx7800Xt1MContext` \| ERR(2) \| N/A \| N/A \| N/A \| N/A \| N/A \| N/A \| 588.5 \| 0.00% \| FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) \|` |
| S3 | `Rx7800XtLoraBoost` | — | — | — | — | `\| `Rx7800XtLoraBoost` \| ERR(2) \| N/A \| N/A \| N/A \| N/A \| N/A \| N/A \| 588.5 \| 0.00% \| FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) \|` |
| S3 | `Rx7800XtWave6Max` | — | — | — | — | `\| `Rx7800XtWave6Max` \| ERR(2) \| N/A \| N/A \| N/A \| N/A \| N/A \| N/A \| 588.5 \| 0.00% \| FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) \|` |
| S3 | `Rx7800Xt1MWave6Ultra` | — | — | — | — | `\| `Rx7800Xt1MWave6Ultra` \| ERR(2) \| N/A \| N/A \| N/A \| N/A \| N/A \| N/A \| 588.5 \| 0.00% \| FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) \|` |

## 3. Complete SOTA / Novel / Runtime Header Inventory & C++20 Test Results

| # | Header (`engine/include/strata/core/`) | LOC | Model-Agnostic | Wiring Status | Wired Callsites | C++20 Test | Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `adaptive_softcap_turbokv.hpp` | 1352 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 909ms |
| 2 | `advanced_sampler_pipeline.hpp` | 470 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 822ms |
| 3 | `cacheblend_rag_fuser.hpp` | 569 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1169ms |
| 4 | `cascade_shared_prefix_attention.hpp` | 1410 | Yes | ORCHESTRATOR-WIRED | `sota_prefill_hook` | **PASS** | 998ms |
| 5 | `causal_radix_cacheblend.hpp` | 727 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1004ms |
| 6 | `chunked_prefill_scheduler.hpp` | 730 | Yes | ORCHESTRATOR-WIRED | `sota_prefill_hook` | **PASS** | 938ms |
| 7 | `deepseek_nsa_native_sparse.hpp` | 473 | Arch-Specific | PLANNER-HEADER-ONLY | `—` | **PASS** | 743ms |
| 8 | `duo_attention_router.hpp` | 472 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 720ms |
| 9 | `duo_turbo_quest_cascade.hpp` | 739 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 819ms |
| 10 | `dynamic_rope_ntk_yarn_planner.hpp` | 467 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 384ms |
| 11 | `eagle3_dynamic_tree.hpp` | 535 | Yes | ORCHESTRATOR-WIRED | `sota_mtp_hook` | **PASS** | 2786ms |
| 12 | `entropy_adaptive_spec_depth.hpp` | 673 | Yes | ORCHESTRATOR-WIRED | `sota_verify_hook` | **PASS** | 597ms |
| 13 | `flash_splitkv_planner.hpp` | 426 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 511ms |
| 14 | `gdn_hybrid_state_compactor.hpp` | 537 | Arch-Specific | PLANNER-HEADER-ONLY | `—` | **PASS** | 539ms |
| 15 | `grammar_guided_spec_tree.hpp` | 967 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1507ms |
| 16 | `hetero_zerobubble_balancer.hpp` | 555 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 381ms |
| 17 | `hip_graph_bucket_planner.hpp` | 944 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 520ms |
| 18 | `incoherence_block_dequant_plan.hpp` | 749 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 680ms |
| 19 | `infinity_cache_tiling_planner.hpp` | 451 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 453ms |
| 20 | `iteration_level_batch_scheduler.hpp` | 1510 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1163ms |
| 21 | `lookahead_ngram_pool.hpp` | 399 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 910ms |
| 22 | `mall_cascade_snapkv_coplanner.hpp` | 1160 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1053ms |
| 23 | `mall_kv_lora_fuser.hpp` | 563 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 646ms |
| 24 | `mallpin_speculative_moe.hpp` | 409 | Arch-Specific | ORCHESTRATOR-WIRED | `sota_expert_cache_hook` | **PASS** | 1315ms |
| 25 | `multiturn_ram_kv_vault.hpp` | 1211 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 670ms |
| 26 | `overlap_async_scheduler.hpp` | 521 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 944ms |
| 27 | `paged_kv_block_manager.hpp` | 672 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 769ms |
| 28 | `paged_kv_defrag_compactor.hpp` | 524 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 836ms |
| 29 | `parallel_tree_verify_planner.hpp` | 1357 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1396ms |
| 30 | `pcie_dual_gpu_kv_pipeline_planner.hpp` | 429 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 328ms |
| 31 | `ple_mall_joint_prefetch.hpp` | 415 | Arch-Specific | ORCHESTRATOR-WIRED | `sota_mtp_hook, sota_expert_cache_hook` | **PASS** | 532ms |
| 32 | `pregated_moe_scheduler.hpp` | 654 | Arch-Specific | ORCHESTRATOR-WIRED | `sota_expert_cache_hook` | **PASS** | 670ms |
| 33 | `radix_prefix_cache.hpp` | 648 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1107ms |
| 34 | `rdna3_wmma_tile_planner.hpp` | 414 | Yes | ORCHESTRATOR-WIRED | `sota_prefill_hook` | **PASS** | 386ms |
| 35 | `retrieval_suffix_draft_pool.hpp` | 1194 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 1088ms |
| 36 | `rope_aware_mla_quant.hpp` | 476 | Arch-Specific | PLANNER-HEADER-ONLY | `—` | **PASS** | 658ms |
| 37 | `shadowkv_quest_selector.hpp` | 396 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 2009ms |
| 38 | `sink_softcap_attention_planner.hpp` | 273 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 337ms |
| 39 | `snapkv_heavy_hitter_planner.hpp` | 976 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 799ms |
| 40 | `sota_common_primitives.hpp` | 184 | Yes | SHARED-PRIMITIVES | `core foundation` | **NO_TEST** | — |
| 41 | `sota_expert_cache_hook.hpp` | 392 | Arch-Specific | RUNTIME-WIRED | `core/expert_cache.cpp` | **PASS** | 1724ms |
| 42 | `sota_inference_harvest.hpp` | 298 | Yes | PLANNER-HEADER-ONLY | `—` | **NO_TEST** | — |
| 43 | `sota_mtp_hook.hpp` | 348 | Arch-Specific | RUNTIME-WIRED | `core/mtp.cpp` | **PASS** | 1231ms |
| 44 | `sota_prefill_hook.hpp` | 503 | Yes | RUNTIME-WIRED | `prefill/prefill.cpp` | **PASS** | 1363ms |
| 45 | `sota_profile_presets.hpp` | 545 | Yes | RUNTIME-WIRED | `core/arch_defaults.cpp, core/arch_defaults_test.cpp` | **PASS** | 886ms |
| 46 | `sota_runtime_orchestrator.hpp` | 1106 | Yes | RUNTIME-WIRED | `core/arch_defaults.cpp, core/arch_defaults_test.cpp` | **PASS** | 2875ms |
| 47 | `sota_session_hook.hpp` | 528 | Yes | RUNTIME-WIRED | `core/session.cpp` | **PASS** | 701ms |
| 48 | `sota_universal_profile_bridge.hpp` | 850 | Yes (100%) | RUNTIME-WIRED | `core/arch_defaults.cpp` | **PASS** | 880ms |
| 49 | `sota_verify_hook.hpp` | 301 | Yes | RUNTIME-WIRED | `core/verify.cpp` | **PASS** | 755ms |
| 50 | `spec_kv_cow_rollback.hpp` | 504 | Yes | ORCHESTRATOR-WIRED | `sota_verify_hook` | **PASS** | 760ms |
| 51 | `speculative_cascade_router.hpp` | 481 | Yes | ORCHESTRATOR-WIRED | `sota_mtp_hook` | **PASS** | 341ms |
| 52 | `strata_opt_common.hpp` | 138 | Yes | ORCHESTRATOR-WIRED | `sota_runtime_orchestrator, sota_verify_hook (+3)` | **NO_TEST** | — |
| 53 | `thermal_sustain_governor.hpp` | 745 | Yes | ORCHESTRATOR-WIRED | `sota_verify_hook` | **PASS** | 414ms |
| 54 | `turboquant_kv_codec.hpp` | 565 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 920ms |
| 55 | `unified_max_flatgemm_planner.hpp` | 951 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 488ms |
| 56 | `wave32_dpp_reduction_plan.hpp` | 528 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 569ms |
| 57 | `wave32_warp_fused_norm_quant.hpp` | 449 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 436ms |
| 58 | `xgrammar_bitmask_fsm.hpp` | 445 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 597ms |
| 59 | `zen5_dualstream_iq_planner.hpp` | 580 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 498ms |
| 60 | `zen5_mall_shadow_cache.hpp` | 1245 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 666ms |
| 61 | `zero_copy_pinned_streamer.hpp` | 1738 | Yes (100%) | PLANNER-HEADER-ONLY | `—` | **PASS** | 959ms |
| 62 | `zerocopy_tree_shadow_verify.hpp` | 1188 | Yes | PLANNER-HEADER-ONLY | `—` | **PASS** | 990ms |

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
- **[STAGE S0a FAIL(rc=2)]** `ROCm Env Doctor` — inspect `bench_results/raw_20261212_190250/S0a_.log`
- **[STAGE S0c FAIL(rc=2)]** `Zero-Spill SSD Audit` — inspect `bench_results/raw_20261212_190250/S0c_.log`
- **[STAGE S2 FAIL(rc=1)]** `GGUF Universal Model-Agnostic Profiles A/B` — inspect `bench_results/raw_20261212_190250/S2_.log`
- **[STAGE S3 FAIL(rc=1)]** `GGUF SOTA Profile Presets A/B` — inspect `bench_results/raw_20261212_190250/S3_.log`
- **[STAGE S5 FAIL(rc=2)]** `GGUF ROCm HIP Graph A/B` — inspect `bench_results/raw_20261212_190250/S5_.log`
- **Planner-Header-Only Modules (41)**: Wire only high-ROI model-agnostic planners into `engine/src/` where real-HW A/B proves speedup with ΔKLD <= 0.01.
- **Next Priority (User Confirmed)**: Ubuntu 24.04.5 LTS Strata Desktop App (Tauri / WebKitGTK) stabilization & lightweighting (startup/daemon, model load & Chat/SSE stalls, Monitor/Tuning/Serving/Settings tabs, WebKitGTK CSS/render overhead).

## 6. Per-Stage Log Excerpts (Last 35 Lines Each)
### S0a: ROCm Env Doctor — `FAIL(rc=2)` (0s)
- Raw log: `bench_results/raw_20261212_190250/S0a_.log`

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
- Raw log: `bench_results/raw_20261212_190250/S0b_.log`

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
- Raw log: `bench_results/raw_20261212_190250/S0c_.log`

```text
Zero-Spill 0-SSD Audit: FAIL
  - SwapTotal=8388604 kB (expected 0)
```

### M1: Direct strata-mix: Baseline_AllOff (graph=0, ctx=4096) — `PASS` (6s)
- Raw log: `bench_results/raw_20261212_190250/M1_.log`

```text
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
--- METRICS ---
Prefill : 19 toks in 138.3 ms (7.28 ms/tok, 137.4 tok/s)
Decode  : 128 toks (127 steps) in 2100.7 ms (16.54 ms/tok, 60.46 tok/s)
0-SSD   : pswpin_delta=0, pswpout_delta=0 (PASS)
```

### M2: Direct strata-mix: HIPGraph_On (graph=1, ctx=4096) — `PASS` (6s)
- Raw log: `bench_results/raw_20261212_190250/M2_.log`

```text
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
--- METRICS ---
Prefill : 19 toks in 132.7 ms (6.99 ms/tok, 143.2 tok/s)
Decode  : 128 toks (127 steps) in 2001.2 ms (15.76 ms/tok, 63.46 tok/s)
0-SSD   : pswpin_delta=0, pswpout_delta=0 (PASS)
```

### M3: Direct strata-mix: Track1_RDNA3_DPP (DPP=1, graph=1) — `PASS` (6s)
- Raw log: `bench_results/raw_20261212_190250/M3_.log`

```text
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
--- METRICS ---
Prefill : 19 toks in 132.8 ms (6.99 ms/tok, 143.1 tok/s)
Decode  : 128 toks (127 steps) in 1976.1 ms (15.56 ms/tok, 64.27 tok/s)
0-SSD   : pswpin_delta=0, pswpout_delta=0 (PASS)
```

### M4: Direct strata-mix: UniversalFast (Pack26-28, graph=1) — `PASS` (5s)
- Raw log: `bench_results/raw_20261212_190250/M4_.log`

```text
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
--- METRICS ---
Prefill : 19 toks in 128.5 ms (6.76 ms/tok, 147.9 tok/s)
Decode  : 128 toks (127 steps) in 1989.8 ms (15.67 ms/tok, 63.83 tok/s)
0-SSD   : pswpin_delta=0, pswpout_delta=0 (PASS)
```

### M5: Direct strata-mix: UniversalLongCtx (Pack26-28, graph=1) — `PASS` (5s)
- Raw log: `bench_results/raw_20261212_190250/M5_.log`

```text
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
--- METRICS ---
Prefill : 19 toks in 133.9 ms (7.05 ms/tok, 141.9 tok/s)
Decode  : 128 toks (127 steps) in 2003.1 ms (15.77 ms/tok, 63.40 tok/s)
0-SSD   : pswpin_delta=0, pswpout_delta=0 (PASS)
```

### M6: Direct strata-mix: SotaProfile_Rx7800XtLowLatency (graph=1) — `PASS` (6s)
- Raw log: `bench_results/raw_20261212_190250/M6_.log`

```text
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
 المطnd
--- METRICS ---
Prefill : 19 toks in 128.5 ms (6.77 ms/tok, 147.8 tok/s)
Decode  : 128 toks (127 steps) in 1982.9 ms (15.61 ms/tok, 64.05 tok/s)
0-SSD   : pswpin_delta=0, pswpout_delta=0 (PASS)
```

### M7: Direct strata-mix: MTP_SpecAuto (graph=1, --spec auto) — `PASS` (6s)
- Raw log: `bench_results/raw_20261212_190250/M7_.log`

```text
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders

--- METRICS ---
Prefill : 19 toks in 428.4 ms (22.55 ms/tok, 44.4 tok/s)
Decode  : 128 toks (127 steps) in 895.1 ms (7.05 ms/tok, 141.88 tok/s)
Spec    : K=auto(k1=7,k2=2,k3=4,k4=19), rounds=32, avg_tok/round=3.97, accept=96.0% (95/99)
0-SSD   : pswpin_delta=0, pswpout_delta=0 (PASS)
```

### M8: Direct strata-mix: LongCtx_32K_UniversalLongCtx (ctx=32768) — `PASS` (5s)
- Raw log: `bench_results/raw_20261212_190250/M8_.log`

```text
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders
 المطnders

--- METRICS ---
Prefill : 19 toks in 422.0 ms (22.21 ms/tok, 45.0 tok/s)
Decode  : 128 toks (127 steps) in 902.7 ms (7.11 ms/tok, 140.68 tok/s)
Spec    : K=auto(k1=7,k2=2,k3=4,k4=19), rounds=32, avg_tok/round=3.97, accept=96.0% (95/99)
0-SSD   : pswpin_delta=0, pswpout_delta=0 (PASS)
```

### S2: GGUF Universal Model-Agnostic Profiles A/B — `FAIL(rc=1)` (0s)
- Raw log: `bench_results/raw_20261212_190250/S2_.log`

```text

 Static 0-SSD Precheck: FAIL(SwapTotal=8388604kB)

[1/3] Running arm: BaselineOff
  env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA_MTP -u STRATA_PLE STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ZERO_SSD_PASS=1 STRATA_GDN_LINEAR_ONLY=1 STRATA_ALLOW_SSD_KV_SPILL=0 STRATA_GDN_QUANT_UNSAFE=0 ROCM_PATH=/opt/rocm STRATA_SOTA_PROFILE=BaselineOff STRATA_SOTA_AUTOPILOT=0 STRATA_SOTA_UNIVERSAL_PROFILE=baseline_off /home/pengin0503/Strata/build-linux-gfx1101/strata -m /home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix -n 128 --max-ctx 8192 --vram-reserve-mib 512
  rc=2 | wall=0.10s | peak_vram=588.5 MiB | 0-SSD=FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) | nvme_wr=0 KiB

[2/3] Running arm: UniversalFast
  env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA_MTP -u STRATA_PLE STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ZERO_SSD_PASS=1 STRATA_GDN_LINEAR_ONLY=1 STRATA_ALLOW_SSD_KV_SPILL=0 STRATA_GDN_QUANT_UNSAFE=0 ROCM_PATH=/opt/rocm STRATA_SOTA_PROFILE=BaselineOff STRATA_SOTA_AUTOPILOT=0 STRATA_SOTA_UNIVERSAL_PROFILE=universal_fast STRATA_RADIX_PREFIX_CACHE=1 STRATA_PAGED_KV_MANAGER=1 STRATA_CHUNKED_PREFILL_SCHED=1 STRATA_OVERLAP_SCHEDULER=1 STRATA_ITER_BATCH_SCHED=1 STRATA_CASCADE_PREFIX_ATTN=1 STRATA_UNIFIED_MAX_FLATGEMM=1 STRATA_HIP_GRAPH_BUCKET=1 STRATA_ZERO_COPY_PINNED_STREAM=1 STRATA_ADAPTIVE_ATTN_AUTOTUNE=1 STRATA_DRAFTLESS_UNIVERSAL_SPEC=1 STRATA_RETRIEVAL_SUFFIX_DRAFT=1 STRATA_SPEC_KV_COW_ROLLBACK=1 STRATA_THERMAL_SUSTAIN_GOV=1 /home/pengin0503/Strata/build-linux-gfx1101/strata -m /home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix -n 128 --max-ctx 8192 --vram-reserve-mib 512
  rc=2 | wall=0.10s | peak_vram=588.5 MiB | 0-SSD=FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) | nvme_wr=0 KiB

[3/3] Running arm: UniversalLongCtx
  env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA_MTP -u STRATA_PLE STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ZERO_SSD_PASS=1 STRATA_GDN_LINEAR_ONLY=1 STRATA_ALLOW_SSD_KV_SPILL=0 STRATA_GDN_QUANT_UNSAFE=0 ROCM_PATH=/opt/rocm STRATA_SOTA_PROFILE=BaselineOff STRATA_SOTA_AUTOPILOT=0 STRATA_SOTA_UNIVERSAL_PROFILE=universal_long_ctx STRATA_SNAPKV_HEAVY_HITTER=1 STRATA_MULTITURN_RAM_KV_VAULT=1 STRATA_CASCADE_PREFIX_ATTN=1 STRATA_PAGED_KV_MANAGER=1 STRATA_FLASH_SPLITKV_PLANNER=1 STRATA_ADAPTIVE_ATTN_AUTOTUNE=1 STRATA_ZERO_COPY_PINNED_STREAM=1 STRATA_THERMAL_SUSTAIN_GOV=1 /home/pengin0503/Strata/build-linux-gfx1101/strata -m /home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix -n 128 --max-ctx 8192 --vram-reserve-mib 512
  rc=2 | wall=0.10s | peak_vram=588.5 MiB | 0-SSD=FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) | nvme_wr=0 KiB

=== Markdown A/B Summary ===

# Strata 100% Model-Agnostic Universal Profiles A/B Benchmark Report

- **Timestamp (UTC)**: `20261212T100343Z`
- **GPU Topology**: `Single-GPU (RX 7800 XT 16 GiB)`
- **Detected dGPUs**: `1`
- **Binary**: `/home/pengin0503/Strata/build-linux-gfx1101/strata`
- **Model**: `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix`
- **Enforced Invariants**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_ZERO_SSD_PASS=1`, `STRATA_GDN_LINEAR_ONLY=1`, `STRATA_ALLOW_SSD_KV_SPILL=0`, `STRATA_GDN_QUANT_UNSAFE=0`, `STRATA_DRIVE_TEMP` unset
- **Model-Agnostic Scope**: Dense / MoE / Hybrid GGUF (ZERO MoE/GDN/MLA/Softcap flags)

| Arm | Status | Decode (tok/s) | Decode Delta | Prefill (tok/s) | Prefill Delta | TTFT (ms) | TTFT Delta | Peak VRAM (MiB) | VRAM Delta | 0-SSD PASS |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `BaselineOff` | ERR(2) | N/A | baseline | N/A | baseline | N/A | baseline | 588.5 | baseline | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `UniversalFast` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `UniversalLongCtx` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |

Report saved to: /home/pengin0503/Strata/bench-results/universal_model_agnostic_ab/20261212T100343Z/universal_model_agnostic_ab_report.md
[ERROR] Benchmark completed with failures (arm_failed=1, zero_ssd_failed=1).
```

### S3: GGUF SOTA Profile Presets A/B — `FAIL(rc=1)` (1s)
- Raw log: `bench_results/raw_20261212_190250/S3_.log`

```text

[5/7] Running arm: AgenticToolCallJson
  env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA_MTP -u STRATA_PLE STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ALLOW_SSD_KV_SPILL=0 STRATA_GDN_QUANT_UNSAFE=0 STRATA_ZERO_SSD_PASS=1 STRATA_GDN_LINEAR_ONLY=1 ROCM_PATH=/opt/rocm STRATA_SOTA_AUTOPILOT=0 STRATA_SOTA_PROFILE=AgenticToolCallJson /home/pengin0503/Strata/build-linux-gfx1101/strata -m /home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix -n 128 --max-ctx 8192 --vram-reserve-mib 512
  rc=2 | wall=0.10s | peak_vram=588.5 MiB | 0-SSD=FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) | nvme_wr=0 KiB

[6/7] Running arm: Rx7800XtWave6Max
  env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA_MTP -u STRATA_PLE STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ALLOW_SSD_KV_SPILL=0 STRATA_GDN_QUANT_UNSAFE=0 STRATA_ZERO_SSD_PASS=1 STRATA_GDN_LINEAR_ONLY=1 ROCM_PATH=/opt/rocm STRATA_SOTA_AUTOPILOT=0 STRATA_SOTA_PROFILE=Rx7800XtWave6Max /home/pengin0503/Strata/build-linux-gfx1101/strata -m /home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix -n 128 --max-ctx 8192 --vram-reserve-mib 512
  rc=2 | wall=0.10s | peak_vram=588.5 MiB | 0-SSD=FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) | nvme_wr=0 KiB

[7/7] Running arm: Rx7800Xt1MWave6Ultra
  env -u STRATA_DRIVE_TEMP -u STRATA_BIN -u STRATA_GDN_QUANT_UNSAFE -u STRATA_HC_Q8 -u STRATA_JA_LORA -u STRATA_KV_FP8 -u STRATA_MIX_BIN -u STRATA_MODEL -u STRATA_MTP -u STRATA_PLE STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ALLOW_SSD_KV_SPILL=0 STRATA_GDN_QUANT_UNSAFE=0 STRATA_ZERO_SSD_PASS=1 STRATA_GDN_LINEAR_ONLY=1 ROCM_PATH=/opt/rocm STRATA_SOTA_AUTOPILOT=0 STRATA_SOTA_PROFILE=Rx7800Xt1MWave6Ultra /home/pengin0503/Strata/build-linux-gfx1101/strata -m /home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix -n 128 --max-ctx 8192 --vram-reserve-mib 512
  rc=2 | wall=0.10s | peak_vram=588.5 MiB | 0-SSD=FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) | nvme_wr=0 KiB

=== Markdown A/B Summary ===

# Strata SOTA Profiles A/B Benchmark Report

- **Timestamp (UTC)**: `20261212T100343Z`
- **Binary**: `/home/pengin0503/Strata/build-linux-gfx1101/strata`
- **Model**: `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix`
- **Detected dGPUs**: `1`
- **Enforced Invariants**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_ZERO_SSD_PASS=1`, `STRATA_GDN_LINEAR_ONLY=1`

| Arm | Status | Decode (tok/s) | Decode Delta | Prefill (tok/s) | Prefill Delta | TTFT (ms) | TTFT Delta | Peak VRAM (MiB) | VRAM Delta | 0-SSD Check |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `BaselineOff` | ERR(2) | N/A | baseline | N/A | baseline | N/A | baseline | 588.5 | baseline | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `Rx7800XtLowLatency` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `Rx7800Xt1MContext` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `Rx7800XtLoraBoost` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `AgenticToolCallJson` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `Rx7800XtWave6Max` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `Rx7800Xt1MWave6Ultra` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |

Report saved to: /home/pengin0503/Strata/bench-results/sota_profiles_ab/20261212T100343Z/sota_profiles_ab_report.md
[ERROR] Benchmark completed with failures (arm_failed=1, zero_ssd_failed=1).
```

### S5: GGUF ROCm HIP Graph A/B — `FAIL(rc=2)` (1s)
- Raw log: `bench_results/raw_20261212_190250/S5_.log`

```text
>>> Running A1 (baseline): STRATA_HIP_GRAPH=0 STRATA_HIP_SAFE_CAP_MIB=15360
ERROR [A1]: strata exited with status 2 (see build-linux-gfx1101/hipgraph-ab/A1.log)
```

### S9: Desktop Linux ROCm Telemetry Tests — `PASS` (0s)
- Raw log: `bench_results/raw_20261212_190250/S9_.log`

```text
✔ Dual-GPU filtering: selects RX 7800 XT (card1) and strictly ignores Ryzen 7 9700X iGPU (card0) (7.033622ms)
✔ Display output auto-detection: all disconnected -> linux_rocm_headless (15,872 MiB cap) + power1_input fallback (2.290162ms)
✔ amd-smi --json fallback: recovers missing sysfs hwmon while filtering out iGPU in JSON output (1.521942ms)
✔ Fail-closed on anomalous NaN / negative / sentinel sensor readings and non-zero swap (1.568038ms)
✔ Thermal / PPT limit breach flags TPRS over-limit even when sensors are valid (1.593486ms)
✔ Pure helpers: computePowerEfficiency, parseAmdSmiJson, and readProcMeminfo edge cases (0.561823ms)
✔ CLI failure cooldown prevents repeated amd-smi/rocm-smi/nvidia-smi spawns during polling window (0.607899ms)
ℹ tests 7
ℹ suites 0
ℹ pass 7
ℹ fail 0
ℹ cancelled 0
ℹ skipped 0
ℹ todo 0
ℹ duration_ms 39.1974
```

