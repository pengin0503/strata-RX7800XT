---
trigger: always_on
description: Pure Ubuntu 24.04.5 LTS + RX 7800 XT (gfx1101, 16 GB) + RTX 3060 (sm_86, 12 GB) performance-first invariants for pengin0503/strata-RX7800XT.
---

# RX 7800 XT (`gfx1101`) + RTX 3060 (`sm_86`) Linux-Only Hard Invariants (`pengin0503/strata-RX7800XT`)

## 1. Pure Ubuntu 2-GPU Target (`gfx1101` + `sm_86`, Zero Compatibility Overhead)

- **Exact machine target:** Ubuntu 24.04.5 LTS on **AMD Radeon RX 7800 XT (`gfx1101`, 16 GB) + NVIDIA RTX 3060 (`sm_86`, 12 GB, OCuLink Gen3 x4)** (28 GB heterogeneous 2-GPU).
- **No compatibility retention:** Do NOT preserve Windows/WDDM/DXGI, SYCL, Metal, non-`gfx1101` AMD archs, portable CPU/AVX2 fallbacks, or C++17 fallbacks when they impede optimization or add complexity/overhead. **KEEP and optimize active RTX 3060 (`sm_86`) CUDA / `--gpu2` / 2-GPU hetero paths (`kfd_hetero_2gpu`, `cuda_ffn_sm86`, `libstrata_cuda_ple_sm86`, `libstrata_cuda_dflash2_sm86`).**
- Tag measurements with display topology on Ubuntu (headless iGPU vs dGPU display).

## 2. Stock-Clocked Hardware Baseline

- **Primary GPU**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL / Infinity Cache, 16 GB VRAM)
- **Secondary GPU**: NVIDIA RTX 3060 (`sm_86`, 12 GB VRAM, OCuLink Gen3 x4, CUDA FFN/PLE/DFlash2/LM-Head hetero relay)
- **CPU**: AMD Ryzen 7 9700X (8C/16T Zen 5, AVX-512; iGPU `gfx1036` drives display)
- **RAM**: 32 GB DDR5-5600

## 3. Ubuntu 24.04.5 LTS + ROCm 10.2 / Native KFD Profile

- **Packages**: `amdrocm10.2-gfx1101` + `amdrocm-core-sdk10.2-gfx1101` via `apt` (never `amdgpu-install`).
- **Driver Stack**: Native Linux `/dev/kfd` + `amdgpu` (no WDDM 2s TDR timeout). Direct KFD/PM4/SDMA execution bypassing HIP/ROCr is preferred whenever faster.
- **VRAM Caps (separated by display attachment)**:
  - Display attached to RX 7800 XT (dGPU): `15360 MiB` (`15.00 GiB`).
  - Headless dGPU (**active topology** — display attached to Ryzen 7 9700X iGPU `gfx1036`): `15872 MiB` (`15.50 GiB`).
  - Reference budgets may be retuned directly using measured headroom.
- **Host Memory Policy**: `vm.swappiness=0`, Swap=`0`, 2 MiB HugePages / `mlock`.
- **Model Storage**: `/mnt/win-k-models` is **read-only**. Never write to `/mnt/win-k-models`.

## 4. Hard Invariants

- **Zero unintended SSD spill**: Strict `0 B` unintended spill and OS swap. Explicit measured PLE placement is permitted. Keep `STRATA_DRIVE_TEMP` **UNSET**.
- **Quality Gate (fixed-baseline KLD)**:
  - Exact match: `ΔKLD = 0`
  - Non-exact Gold: `ΔKLD <= 0.001`
  - Non-exact Silver: `ΔKLD <= 0.005`
  - Hard cap (reject above): `0.006`
  - Needle `3/3` and stability required on real `gfx1101` + `sm_86` 2-GPU hardware.
- **Repository & Scope**:
  - Primary branch: `rx7800xt-opt`. No GitHub Releases or git tags.
  - **Engine scope**: Zero protected or frozen source paths. Rewrite, replace, or delete any engine path directly for maximum RX 7800 XT (`gfx1101`) + RTX 3060 (`sm_86`) 2-GPU performance.
  - **Protected history**: Never delete `docs/bench-results/`, `docs/history/`, `docs/research/`, or `PROGRESS.md`.

- **Admission discipline:** follow [AGENTS.md — Model openness and meaningful validation](../../AGENTS.md#model-openness-and-meaningful-validation-owner-2026-12-31). A target-specific fast path may decline incompatible geometry; it must not deny valid models just because their names, labels or catalog entries are unfamiliar. The zero-spill invariant concerns actual execution, not configured-but-unused swap.
