---
trigger: always_on
description: Strictly separated Dual-OS (Ubuntu 24.04.5 LTS vs Windows 11) ROCm 10.2 policies, VRAM caps, and shared hard invariants for RX 7800 XT (gfx1101) optimization in pengin0503/strata-RX7800XT.
---

# Dual-OS & Shared Hard Invariants (`pengin0503/strata-RX7800XT`)

## 1. Linux-only development; strict historical OS separation

**NEVER merge, unify, average, or cross-apply numeric caps, runtime flags, or benchmark baselines between Windows 11 and Ubuntu 24.04.5 LTS.**

- Windows support is retired. Prioritize Ubuntu gfx1101 for builds, benchmarks and validation. Preserve Linux CUDA (RTX 3060 `sm_86`), Multi-GPU / Split-Engine, CPU AVX2 and portable fallbacks; Windows values below are historical records, not current requirements.
- Tag every measurement, ledger row, and commit/PR note with the exact OS (and display topology on Ubuntu).

## 2. Stock-Clocked Hardware Baseline

- **GPU**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL / Infinity Cache, 16 GB VRAM)
- **CPU**: AMD Ryzen 7 9700X (8C/16T Zen 5, AVX-512)
- **RAM**: 32 GB DDR5-5600

## 3. Ubuntu 24.04.5 LTS + apt ROCm 10.2 Profile

- **Packages**: `amdrocm10.2-gfx1101` + `amdrocm-core-sdk10.2-gfx1101` via `apt`.
  - Do **not** run `amdgpu-install` (it fails because `amdrocm-gfx1101` does not exist).
  - Verify GPU agent enumeration via `rocminfo` (`Agent 2 = gfx1101`).
- **Driver Stack**: Native KFD/amdgpu (no WDDM 2s TDR timeout).
- **VRAM Caps (separated by display attachment)**:
  - Display attached to RX 7800 XT (dGPU): `15360 MiB` (`15.00 GiB`).
  - Headless dGPU (display attached to Ryzen 7 9700X iGPU): `15872 MiB` (`15.50 GiB`).
- **HIP Graphs**: `STRATA_HIP_GRAPH` is opt-in and A/B testable (`0` vs `1`) against the fixed baseline.
- **Host Memory Policy**: `vm.swappiness=0`, Swap=`0`, 2 MiB HugePages / `mlock`.
- **Model Storage**: Windows NTFS `K:\Models` (`nvme1n1`) mounted **read-only** at `/mnt/win-k-models`. Never write to `/mnt/win-k-models`.

## 4. Historical Windows 11 + TheRock ROCm 10.2 Profile (not supported)

- **Toolchain**: TheRock ROCm 10.2 at `K:\Strata\.rocm-win`.
- **Driver Stack**: WDDM (subject to 2s TDR).
- **Mandatory VRAM Cap**: `STRATA_HIP_SAFE_CAP_MIB=14848` (`14.50 GiB`).
- **Mandatory Runtime Flags**:
  - `STRATA_HIP_GRAPH=0` (`STRATA_MTP_HIP_GRAPH` is decoupled and controlled independently).
  - `GPU_MAX_HW_QUEUES` must remain **UNSET**.
  - `HSA_OVERRIDE_GFX_VERSION` must remain **UNSET**.
- **Process Termination**: Graceful exit only. **NEVER** run `taskkill /F` on GPU/inference processes.

## 5. Shared Hard Invariants (All OSes)

- **Zero unintended SSD spill**: Strict `0 B` unintended spill and OS swap. Explicit measured PLE SSD placement is permitted. Keep `STRATA_DRIVE_TEMP` **UNSET**.
- **Precision & Compression reference settings (experiments may vary)**: `STRATA_HC_Q8=0` and `STRATA_KV_FP8=0`.
- **Adoption & KLD Quality Gate**:
  - Experimental branches may enable or replace implementations directly. Adoption requires reproducible improvement on real `gfx1101` hardware, Needle 3/3, stability and zero unintended spill.
  - Every optimization MUST pass the fixed-baseline KLD gate:
    - Exact match: `ΔKLD = 0`
    - Non-exact Gold: `ΔKLD <= 0.001`
    - Non-exact Silver: `ΔKLD <= 0.005`
    - Hard cap (reject above): `0.006`
- **Repository & Scope Guards**:
  - Primary branch: `rx7800xt-opt`; use the current task branch for experiments.
  - No GitHub Releases or git tags. Default gfx1101 build keeps CUDA, SYCL and Metal off; Linux CUDA compatibility checks are allowed when relevant. Do not remove Linux CUDA or split-engine paths as part of Windows retirement.
  - **Engine scope**: No protected source paths. Inkling is frozen and low priority, not prohibited. Linux-only redesign is permitted; Windows is a historical reference only, not a fallback or compatibility gate. Ubuntu VRAM caps are reference settings and may be safely retuned using measured headroom.
  - **Protected history & evidence**: Never delete `docs/bench-results/`, `docs/history/`, `docs/research/`, or `PROGRESS.md`.
