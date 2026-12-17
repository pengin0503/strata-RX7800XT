# SWIFT R48: 10× Faster Physical Dev-Loop + RDNA3 P0 Zero-Out & Zen 5 Core Opts (2026-12-17)

Base: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, HEAD `9fbe060f1ae9038c73a39fe30eebb7ed7d106c85`)  
Target: Ubuntu 24.04.5 LTS / ROCm 10.2 / AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM, Wave32, 64 MiB MALL) + Ryzen 7 9700X (Zen 5 AVX-512, 32 GiB DDR5) + RTX 3060 MixedGPU (`engine/mixed_split`)

## 1. Physical-Machine Dev-Loop Acceleration (Target: ~1/10th Wall Time)

1. **Single-Arch Linux RX 7800 XT CMake Presets & Fast HIP Build (`engine/CMakePresets.json`, `engine/cmake/hip_backend.cmake`)**:
   - Added 3 Linux presets targeting `gfx1101` + Zen 5 with Ninja (`jobs: 0`, `targets: ["strata"]`):
     - `hip-linux-gfx1101-zen5-sprint`: `STRATA_BUILD_TESTS=OFF`, `STRATA_BUILD_INKLING=OFF`, `STRATA_HOST_ZEN5=ON`, `STRATA_ENABLE_SCCACHE=ON`, `STRATA_ENABLE_THINLTO=OFF`, `STRATA_HIP_FAST_BUILD=ON`.
     - `hip-linux-gfx1101-zen5-release`: Peak-performance build (`ThinLTO=ON`, `STRATA_HIP_GFX1101_FAST_CODEGEN=ON`).
     - `hip-linux-gfx1101-zen5-mixed`: RX 7800 XT + RTX 3060 MixedGPU (`STRATA_MIXED_SPLIT=ON`, `STRATA_GEOMETRY=q4_lite`).
   - Added `STRATA_HIP_FAST_BUILD` (default `OFF`): scopes `-fno-gpu-rdc`, `--offload-compress`, and `-parallel-jobs=4` (checked via `check_compiler_flag`) to `COMPILE_LANGUAGE:HIP` and enables `-fuse-ld=lld` when `ld.lld` is available.

2. **1/10th-Time A/B Benchmark Runner (`tools/bench_rx7800xt_upstream_optin_ab.py`, `tools/rx7800xt_first_boot_ab.py`)**:
   - `bench_rx7800xt_upstream_optin_ab.py`:
     - `--sprint`: `runs=1`, `max_tokens=32`, `timeout_s=60.0`, `--early-prune`, `--preset-arms sprint` (`baseline` + `qsa_verify_fused`, `spec_sampling_coupling`, `q8_inplace` → **4 invocations vs 33**, 8.25× fewer launches / 16.5× fewer decode tokens).
     - `--preset-arms {all,sprint,r47}`, `--arms <csv>`, `--early-prune` (`--prune-regress-pct 1.5`), and `--resume <prior-report.json>` (reuses completed arms with matching `env_overrides`).
   - `rx7800xt_first_boot_ab.py`:
     - `--sprint`: `1 repeat × 4 turns × 256 tokens`, `--ctx 32768` (**30× fewer tokens** than default `3×20×512`).

3. **Parallel Hardware-Free Verification & Changed-Only Gate (`tools/verify_hip_prototypes.py`, `tools/ci_hardware_free_all.py`)**:
   - Parallelized per-file audit + `g++ -fsyntax-only` (`-j`/`--jobs`, deterministic sorted output).
   - Parallelized independent CI gates (`-j`/`--jobs`, 1.48s total in `--quick` on 2-vCPU VM) and added `--changed-only` (runs only gates matching `git diff --name-only`, always keeping `untouched_dirs`; 84.2 ms on clean tree).

## 2. Engine Optimizations (RDNA3 P0 Cleanup + Zen 5 Host Core)

4. **RDNA3 SLC/MALL Non-Temporal P0 Elimination (`engine/src/kernels/cuda/fused_gr_base.cuh`, `engine/src/kernels/cuda/head_screen_2bit.cu`)**:
   - Replaced all 4 pre-existing `[P0] GFX1101_NONTEMPORAL_SLC_MISUSE` `__builtin_nontemporal_load` calls with RDNA3-safe cached load helpers (`*p` on HIP/AMD, `__ldg(p)` on CUDA).
   - Static audit across all 17 modified GPU files (`audit_shared_align.py`, `audit_rdna3_roofline.py --audit`): **`P0=0 P1=0 P2=0`**.

5. **Zen 5 Host Core Fast Paths (`engine/include/strata/core/logit_bias.hpp`, `engine/include/strata/core/conversation_cache.hpp`)**:
   - `logit_bias.hpp`: Locale-independent inline int parser + `std::from_chars` + flat `uint64_t` bitset (3.92× on 103,215 bans), compact sorted `LogitBiasMap` (`parse_logit_bias_sparse` 4.03×), direct sparse apply (446×), SIMD dense apply (3.08×), zero-alloc candidate apply (52.9×).
   - `conversation_cache.hpp`: Runtime CPUID AVX-512F/AVX2 LCP scanner + O(1) 5-point interior probe + 512-bit per-`cvec` first-token Bloom filter (`cache.best` 256K `int64_t` 2.69×, miss 15.9×).

## 3. Verification Summary (Hardware-Free / Host)

- Python tests: 75/75 PASS (`test_rx7800xt_invariants.py`, `test_rx7800xt_upstream_optin_ab.py`, `test_rx7800xt_first_boot_ab.py`, `test_verify_hip_prototypes.py`)
- Parallel CI (`ci_hardware_free_all.py --quick`): 8/8 PASS (1.48 s)
- Static GPU audits: 17 files, `P0=0 P1=0 P2=0`
- C++ ASan+UBSan `-Werror`: `logit_bias_test` PASS; `conversation_cache_test` 73,327 checks PASS
- Node ESM tests: 30/30 PASS (`rx7800xt-desktop-ux-optin.test.mjs`, `rx7800xt-radix-splice.test.mjs`)
- Untouched directories (`engine/src/split/`, `engine/src/inkling2/`): 0 violations
