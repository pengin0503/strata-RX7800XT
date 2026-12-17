# SWIFT R50 — Single RX 7800 XT (`gfx1101`) 10-Way VRAM Reduction & Redundant-Compute Elimination (2026-12-17)

## Target Platform & Constraints
- **GPU**: Single AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM, 60 CU / 30 WGP, Wave32, 64 MiB MALL, 624 GB/s peak)
- **Host**: Ryzen 7 9700X (Zen 5 AVX-512, 32 GiB DDR5) / Ubuntu 24.04.5 LTS / ROCm 10.2 (`amdrocm10.2-gfx1101`)
- **Base Commit**: `9fbe060f1ae9038c73a39fe30eebb7ed7d106c85` (`rx7800xt-opt`, cumulative R44–R50)
- **Hard Invariants**: `Delta-KLD = 0.0`, `0-SSD` unintended spill, `P0=0 P1=0 P2=0` across all 39 modified GPU files, untouched `engine/src/split/` & `engine/src/inkling2/`, zero `static const ... std::getenv`, zero raw `atoi(getenv)`, zero DPP `bound_ctrl=false`, opt-in (`default OFF`) for unmeasured VRAM/cache/KV knobs.

## 10-Way Optimization Summary

| Stream | Scope | Key Optimizations | Verification |
|---|---|---|---|
| S1 | `q4_kv_elastic.cu/.hpp` | Opt-in `STRATA_KV_ELASTIC_TRIM` (default OFF), `kv_elastic_trim_to_fit(...)`, active-range-only `zero_active_range` / `copy_active_from` (no unused tail memset/D2D) | 7 new Python tests + RDNA3 audits `P0=0 P1=0 P2=0` |
| S2 | `layer_qsa_kv_grow.inl`, `layer_qsa_kv.inl` | Opt-in `STRATA_KV_GROW_TIGHT` (+4K/+16K/+32K, 1.25x cap past 64K → 37.5% KV VRAM saved past 64K/128K), O(1) VMM frontier tracking, active-range-only `qsa_state_zero` | 9 new Python tests + `kv_pool_grow_test.cpp` (19,200 transitions) |
| S3 | `expert_cache.cpp`, `expert_cache_vmm_profile.inl` | Opt-in `STRATA_EXPERT_CACHE_LFU_GUARD` (bounded 4-slot clock-LFU probe; Zipfian sim: -84.4% evictions, -81.5% PCIe H2D), O(1) `mapped_bytes()`/`shrink()`, contiguous `rank_learned_profile()` | 10 new Python tests + `g++ -Werror -fsyntax-only` |
| S4 | `q4_moe.cu`, `q4_moe_kernels.cuh` | Eliminated 3× P0 `__builtin_nontemporal_load` (MALL-preserving cached loads), zero-weight (`w == ±0.0f`) & invalid (`eid < 0`) expert early-skip, warp-uniform tail-row skip, `alignas(16)` LDS | C++20 ASan+UBSan `rx7800xt_q4_moe_test` (13,123 checks) + audits `P0=0` |
| S5 | `q4_router.cu`, `q4_router.hpp` | Eliminated 4× P0 `__builtin_nontemporal_load`, single-pass 5-step Wave32 register butterfly Top-K (`wave_topk_inreg`), `MAX_CHUNKS` specialization up to `E <= 512`, Wave32 ballot dedup plan | C++20 ASan+UBSan `rx7800xt_q4_router_test` (56,629 assertions) + audits `P0=0` |
| S6 | `q4_gdn_wmma_g11.inc`, `q4_gdn.cu` | GFX11 Wave32 DPP `ROW_SHR` prefix sum (`bound_ctrl=true`), fixed `gdn_shfl_xor_f32` `bound_ctrl=false -> true`, cached `exp_sg[8]` + hoisted `g_c`, compact `GwChunkH16` (-12 VGPRs), `float4`/`ds_read_b128` | C++20 ASan+UBSan `rx7800xt_q4_gdn_g11_test` (6/6 PASS) + audits `P0=0` |
| S7 | `q4_hc.cu`, `q4_hc_kernels.cuh` | Eliminated 4× P0 `__builtin_nontemporal_load`, fixed `hc_quad_bcast` DPP `bound_ctrl=false -> true`, register-cached `h` in `k_hc_norm_rot` (`D==2048`), 16B-aligned `float4` across 80×/token HC kernels | C++20 ASan+UBSan `rx7800xt_q4_hc_test` (4/4 PASS) + audits `P0=0` |
| S8 | `bf16_gemv.cu`, `q4_gemv.cu` | Eliminated 3× P0 `__builtin_nontemporal_load`, canonical 5-step Wave32 `wave32_reduce_sum_f32`, 128-bit `uint4` BF16 loads with tail guards, 0-ULP FMA `q4_div255`, unrolled `dot8_s8` | C++20 ASan+UBSan `rx7800xt_bf16_q4_gemv_test` (5/5 PASS) + audits `P0=0` |
| S9 | `q4_mtp.cu`, `q4_mtp_kernels.cuh`, `q4_mtp_reserve.hpp` | Eliminated 1× P0 `__builtin_nontemporal_load`, opt-in `STRATA_MTP_VRAM_TIGHT` (phase-disjoint 256B scratch union: -53–214 MiB scratch / -102–267 MiB reserve), `load_screen` leak guard, 2-stage Wave32 `rms_rows` | 9 new Python tests + `q4_mtp_reserve_test.cpp` + audits `P0=0` |
| S10 | `q4_tier.cu`, `q4_tier.cpp`, `q4_tier.hpp` | Unconditional VRAM cap enforcement, 512 MiB auto-headroom on `<= 16 GiB` GPUs, tail-packing, per-model residency short-circuit (0 B duplicate reloads), free-before-reallocate (no 2× VRAM peak), `layer_has_ssd_` sync skip, true LRU RO-SSD ring | 7 new Python tests + `g++ -Werror` + audits `P0=0` |

## Hardware-Free Integrated Verification (VM)
- **Python Unit Tests (16 suites)**: `143/143 OK` (`3.89s`).
- **Parallel Hardware-Free CI (`--quick`)**: `8/8 PASS` (`1.53s`), `12/12` HIP prototypes `P0=0 P1=0 P2=0`.
- **RDNA3 Static Audits (39 modified GPU files)**: `audit_shared_align.py` `P0=0 P1=0 P2=0`, `audit_rdna3_roofline.py --audit` `P0=0 P1=0 P2=0` (15× P0 `__builtin_nontemporal_load` + 2× DPP `bound_ctrl=false` eliminated in R50).
- **C++20 ASan+UBSan `-Werror` Tests (5 new R50 tests)**: `5/5 PASS` (0-ULP bit-exact).
- **Untouched Directories (`engine/src/split/`, `engine/src/inkling2/`)**: `0 violations`.
- *Note*: All numbers above are VM / host / simulation / static-audit results; physical RX 7800 XT tok/s and VRAM telemetry must be measured on the Ubuntu 24.04.5 + ROCm 10.2 machine via `tools/rx7800xt_single_gpu_sprint.py`.
