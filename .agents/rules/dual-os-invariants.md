---
trigger: always_on
description: Pure Ubuntu 24.04.5 LTS + RX 7800 XT (gfx1101) performance-first invariants for pengin0503/strata-RX7800XT.
---

# RX 7800 XT (`gfx1101`) Linux-Only Hard Invariants (`pengin0503/strata-RX7800XT`)

## 1. Pure Ubuntu `gfx1101` Target (Zero Compatibility Overhead)

- **Single target only:** Ubuntu 24.04.5 LTS on AMD Radeon RX 7800 XT (`gfx1101`).
- **No compatibility retention:** Do NOT preserve Windows/WDDM/DXGI, CUDA (`sm_86`), SYCL, Metal, Multi-GPU/Split-Engine, portable CPU/AVX2 fallbacks, C++17 fallbacks, or HIP/ROCr compatibility shims when they impede optimization or add complexity/overhead. Delete superseded paths directly.
- Tag measurements with display topology on Ubuntu (headless iGPU vs dGPU display).

## 2. Stock-Clocked Hardware Baseline

- **GPU**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL / Infinity Cache, 16 GB VRAM)
- **CPU**: AMD Ryzen 7 9700X (8C/16T Zen 5, AVX-512)
- **RAM**: 32 GB DDR5-5600

## 3. Ubuntu 24.04.5 LTS + ROCm 10.2 / Native KFD Profile

- **Packages**: `amdrocm10.2-gfx1101` + `amdrocm-core-sdk10.2-gfx1101` via `apt` (never `amdgpu-install`).
- **Driver Stack**: Native Linux `/dev/kfd` + `amdgpu` (no WDDM 2s TDR timeout). Direct KFD/PM4/SDMA execution bypassing HIP/ROCr is preferred whenever faster.
- **VRAM Caps (separated by display attachment)**:
  - Display attached to RX 7800 XT (dGPU): `15360 MiB` (`15.00 GiB`).
  - Headless dGPU (display attached to Ryzen 7 9700X iGPU): `15872 MiB` (`15.50 GiB`).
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
  - Needle `3/3` and stability required on real `gfx1101` hardware.
- **Repository & Scope**:
  - Primary branch: `rx7800xt-opt`. No GitHub Releases or git tags.
  - **Engine scope**: Zero protected or frozen source paths. Rewrite, replace, or delete any engine path directly for maximum RX 7800 XT performance.
  - **Protected history**: Never delete `docs/bench-results/`, `docs/history/`, `docs/research/`, or `PROGRESS.md`.
