# Next Action — RX 7800 XT (`gfx1101`) Dual-OS Authoritative Runbook

**Last Updated**: `2026-12-13`
**Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM) + AMD Ryzen 7 9700X (with iGPU) on **ASUS TUF GAMING B650-PLUS WIFI**
**Preferred Ubuntu Target**: Permanent Ryzen 7 9700X iGPU display (board DP 1.4) + **headless RX 7800 XT (`15872 MiB` / `15.50 GiB`)** in `~/Strata`
**Working branch**: use the current experiment branch based on `rx7800xt-opt`; PR #24 is historical.
**CI Status**: `RX 7800 XT Hardware-Free Invariants CI` **100% PASS**
**Primary Model Focus**: Qwen 4 (`Qwen4-35B-A3B`) with zero unintended SSD spill; intentional PLE SSD placement is permitted

> **Cold-Start Entry Point**: Starting a fresh coding-agent session on Ubuntu (`~/Strata`) with zero prior chat history? Start with [`AGENTS.md`](../AGENTS.md), run `python3 tools/agy_context_pack.py --compact` (or `bash tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh`), and follow this runbook. For copy-paste Japanese prompts, see [`AGY_LINUX_COLDSTART_PLAYBOOK.md`](AGY_LINUX_COLDSTART_PLAYBOOK.md). For **ASUS TUF GAMING B650-PLUS WIFI** BIOS & permanent DP 1.4 swap steps, see [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md). For Wave 5 `~/Strata` bring-up & Priority 1→5 auto-pipeline, see [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md). For 5-pillar Zero-Config Auto-Tuner ("おまかせ / Auto" mode), see [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md).

## 1. Strictly Separated OS VRAM Profiles (Never Mix Across OSes)

Every benchmark, build, and runtime check MUST declare its OS profile explicitly. Never reuse a Linux VRAM cap on Windows WDDM, and never benchmark Linux under the conservative Windows WDDM cap unless running a controlled A/B comparison.

| OS Profile | Driver / Runtime | Display Output | `STRATA_HIP_SAFE_CAP_MIB` | Effective Cap | `STRATA_HIP_GRAPH` | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Windows 11 (WDDM)** | TheRock ROCm 10.2 | RX 7800 XT (dGPU) | **`14848`** | `14.50 GiB` | `0` (WDDM blocked) | Verified baseline (`2026-12-07`) |
| **Ubuntu 24.04.5 LTS (KFD, Headless dGPU)** | apt ROCm 10.2 (`gfx1101`) | Ryzen 7 9700X iGPU | **`15872`** | `15.50 GiB` | `0` (baseline) → **`1` (A/B target)** | **Preferred Active Day-1 Target (`2026-12-09`)** |
| **Ubuntu 24.04.5 LTS (KFD, dGPU Display)** | apt ROCm 10.2 (`gfx1101`) | RX 7800 XT (dGPU) | **`15360`** | `15.00 GiB` | `0` (baseline) → `1` (opt-in) | Fallback if display remains on dGPU |

## 2. Preserved Windows 11 Verified Records (`2026-12-07` — Authoritative Win11 Baseline)

All Windows 11 numbers below remain the authoritative WDDM reference for Linux A/B delta evaluation. Do not overwrite or discard these records when adding Linux measurements.

### Local Windows Paths (Preserved)
- **Repository Root**: `K:\Strata`
- **Qwen 4 PR20 Model Directory**: `D:\Models\Qwen4-35B-A3B-PR20`
- **Qwen 4 Strata IQ3_S Directory**: `K:\Qwen4-35B-A3B\strata-iq3s`

### Current Records (`STRATA_HIP_SAFE_CAP_MIB=14848`, `STRATA_HIP_GRAPH=0`, `0-SSD`)

- **`IQ3_XXS` 32K decode**: `ja 126.42 tok/s` (no LoRA) / `109.73 tok/s` (GPU LoRA) | `code 161.03 tok/s` (GPU LoRA)
- **`IQ3_XXS` + GPU LoRA 16K prefill**: `3,904.19 tok/s` (chunk `4,092.4`), post-prefill decode `87.21 tok/s`
- **`UD-IQ3_S` 32K/96K/192K**: `ja 118.00 / code 143.47`, `p16k 4,152`, `96K 3,732 (needle 3/3)`, `192K 3,271 (needle 3/3)`
- **40-layer verify window anchor (Win11)**: `~11.86–12.01 ms/round` (GDN / QSA / MoE / `lm_head` / MTP `3.0 ms/round`)

| Quant / Configuration | Context / Workload | Measured Result | Notes |
| :--- | :--- | :--- | :--- |
| **`IQ3_XXS`** (no LoRA) | 32K decode (`ja`) | **`126.42 tok/s`** | Peak Win11 Japanese decode baseline |
| **`IQ3_XXS`** + GPU LoRA | 32K decode (`ja`) | **`109.73 tok/s`** | GPU-resident LoRA active |
| **`IQ3_XXS`** + GPU LoRA | 32K decode (`code`) | **`161.03 tok/s`** | Peak Win11 code decode baseline |
| **`IQ3_XXS`** + GPU LoRA | 16K prefill (`p16k`) | **`3,904.19 tok/s`** (chunk **`4,092.4`**) | Post-prefill decode: **`87.21 tok/s`** |
| **`UD-IQ3_S`** | 32K decode (`ja` / `code`) | **`ja 118.00 tok/s` / `code 143.47 tok/s`** | Full 32K reference |
| **`UD-IQ3_S`** | 16K prefill (`p16k`) | **`4,152 tok/s`** | Win11 WDDM reference |
| **`UD-IQ3_S`** | 96K prefill + needle | **`3,732 tok/s`** (**needle `3/3`**) | 0-SSD verified |
| **`UD-IQ3_S`** | 192K prefill + needle | **`3,271 tok/s`** (**needle `3/3`**) | 0-SSD verified |

Full historical detail: [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) and [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md).

## 3. Ubuntu 24.04.5 LTS + apt ROCm 10.2 Environment (`2026-12-09`)

### Verified Stack
- **OS**: Ubuntu 24.04.5 LTS (Dual-boot alongside Windows 11, default repo path `~/Strata`)
- **ROCm Distribution**: apt ROCm 10.2 packages (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`; never run `amdgpu-install`)
- **GPU Detection**: `rocminfo` confirms **`Agent 2 = gfx1101`** (AMD Radeon RX 7800 XT)
- **Preferred Display Topology**: Monitor permanently connected to **ASUS TUF GAMING B650-PLUS WIFI** rear DisplayPort 1.4 (Ryzen 7 9700X iGPU, `UMA Frame Buffer Size = 512M`) so RX 7800 XT runs **headless** at `15872 MiB` (`15.50 GiB`, `+512 MiB` over dGPU display / `+1,024 MiB` over Win11 WDDM)
- **Shared Model Storage (Read-Only NTFS)**:
  - Windows `K:\Models` (`nvme1n1`) mounted **read-only** at `/mnt/win-k-models`
  - Mount script: `tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh`
  - **Safety Rule**: Never mount the Windows NTFS volume read-write while Windows Fast Startup / hibernation could exist; always use the read-only helper script.

### Pre-Flight Verification Commands (Linux `~/Strata`)
```bash
# 1. Check telemetry/build deps (amd-smi, sensors, rocprofv3, cmake, ninja, ccache) & apply 0-SSD sysctl
bash tools/CHECK-TELEMETRY-DEPS-LINUX.sh
sudo bash tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh --apply

# 2. Build Strata for gfx1101 only & run cold-start bootstrap
bash tools/BUILD-STRATA-LINUX-ROCM102.sh --execute
bash tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh

# 3. Verify 9700X iGPU display + headless RX 7800 XT (15872 MiB) & 0-SSD
bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh
bash tools/ZERO-SPILL-AUDIT-LINUX.sh --json
python3 tools/agy_pr24_readiness_report.py
```

Detailed Linux setup guides: [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md), [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md), [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md), [`WIN11_TO_LINUX_TOOL_MATRIX.md`](WIN11_TO_LINUX_TOOL_MATRIX.md), [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md), [`RX7800XT_WAVE3_OPERATIONS_GUIDE.md`](RX7800XT_WAVE3_OPERATIONS_GUIDE.md), and [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md).

## 4. Next Action Queue — Ubuntu Day-1 Priority Optimization (Qwen 4 Focus)

For new architecture work, first identify the measured end-to-end bottleneck, establish a same-host baseline, and choose a reversible experiment. Compare accepted tokens/s, prefill, memory and quality; do not promote based on isolated kernel speed alone. Record negative results and changed assumptions. Treat the following as historical bring-up tasks, not a mandatory sequence. Select work from current Linux profiling, expected end-to-end gains and experiment cost. Skip completed tasks. Prefer architectural experiments when incremental tuning is insufficient; allow full rewrites, fusion, scheduling, memory layout, quantization and speculative decoding redesign. Inkling is frozen and low priority, not prohibited. Revisit prior failures only with changed assumptions or implementation. Preserve quality and rollback, and remove obsolete paths after validation. The optional legacy pipeline can run all five tasks ( `python3 tools/agy_priority_pipeline_runner.py --execute --vram-cap-mib 15872 --append-ledger docs/RX7800XT_MEASURED_LEDGER.md`). Audit ideas with `tools/agy_dead_end_checker.py`, hunt bottlenecks with `tools/agy_bottleneck_hunter.py`, enforce KLD/Needle parity with `tools/agy_kld_regression_guard.py`, measure `31 JPY/kWh` power/thermals with `tools/rocm_power_thermal_cost.py`, and generate Win11 A/B tables with `tools/linux_vs_win11_ab_reporter.py`.

1. **Priority 1 — 9700X iGPU Headless Bring-Up (`15872 MiB`) + `SETUP-LINUX-ZERO-SSD-SYSCTL.sh` + `BUILD-STRATA-LINUX-ROCM102.sh`**: Route DP 1.4 permanently through the **ASUS TUF GAMING B650-PLUS WIFI** rear port (`Integrated Graphics = Force`, `UMA = 512M`), check `amd-smi`/`sensors`/`rocprofv3` via `tools/CHECK-TELEMETRY-DEPS-LINUX.sh`, apply `0-SSD` `sysctl`/HugePages/`mlock`, build `gfx1101`, confirm headless `15872 MiB`, and run `tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh`.
2. **Priority 2 — First-Boot Linux Headless Baseline vs. Win11 A/B (`15872 MiB`, `0-SSD`)**: Run `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh`, `tools/BENCH-MULTITURN-20T-LINUX.sh`, and `tools/linux_vs_win11_ab_reporter.py` under `STRATA_HIP_SAFE_CAP_MIB=15872`, `STRATA_HIP_GRAPH=0` against preserved Win11 `2026-12-07` baselines (`ja 126.42 / 109.73`, `code 161.03`, `p16k 3,904.19`, decode `87.21`).
3. **Priority 3 — `ROCM-HIPGRAPH-AB-LINUX.sh` (`STRATA_HIP_GRAPH=0` vs `1`) + `TUNE-HIPBLASLT-SAFE-LINUX.sh`**: Unlock native KFD HIP Graph capture/replay and safe `hipBLASLt` tuning under headless `15872 MiB` with `tools/agy_kld_regression_guard.py` (`KLD <= 0.006`, Needle `3/3`, `0-SSD`).
4. **Priority 4 — `agy_bottleneck_hunter.py` + `rocm_verify_window_profiler.py` + `rocm_power_thermal_cost.py`**: Profile the 40-layer verify window (`GDN` / `QSA` / `MoE` / `lm_head` / `MTP`; Win11 anchor `~11.86–12.01 ms/round`), run `/linux-bottleneck-hunt` to rank optimization keys, verify 10-minute stability via `tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh`, and record `amd-smi` + `sensors -j` thermals and `31 JPY/kWh` electricity cost.
5. **Priority 5 — `LINUX-LONGCTX-NEEDLE-BENCH.sh` (`96K / 192K / 256K` VRAM-Fast + Needle `3/3`)**: Validate `IQ3_XXS + PLE Q5_1 + GPU LoRA` and `UD-IQ3_S` across `96K`, `192K`, and `256K` under headless `15872 MiB` with `/proc/vmstat` `0-SSD` and Needle `3/3`.

## 5. Authoritative References (Verified Links)

- [`AGENTS.md`](../AGENTS.md) — Repo-wide agent contract, invariants, and workflow rules
- [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md) — 5-pillar Zero-Config Auto-Tuner ("おまかせ / Auto" mode) specification
- [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md) — Wave 5 `~/Strata` bring-up, `sysctl`/HugePages/`mlock`, & Priority 1→5 auto-pipeline
- [`AGY_LINUX_COLDSTART_PLAYBOOK.md`](AGY_LINUX_COLDSTART_PLAYBOOK.md) — Zero-history Japanese/English cold-start prompts
- [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md) — Exact ASUS TUF GAMING B650-PLUS WIFI BIOS & permanent DP 1.4 guide
- [`WIN11_TO_LINUX_TOOL_MATRIX.md`](WIN11_TO_LINUX_TOOL_MATRIX.md) — Win11-to-Linux tool reuse matrix (98 `.py` + Wave 1–4 `.sh` ports)
- [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md) — Ryzen 7 9700X iGPU display + headless RX 7800 XT (`15872 MiB`) guide
- [`RX7800XT_WAVE3_OPERATIONS_GUIDE.md`](RX7800XT_WAVE3_OPERATIONS_GUIDE.md) — Day-1→Priority 5 operations & `31 JPY/kWh` telemetry runbook
- [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md) — Canonical Win11 & Linux benchmark ledger
- [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md) — Ubuntu 24.04.5 LTS + apt ROCm 10.2 setup & dual-OS guide
- [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) — Preserved Win11 `2026-12-07` milestone summary
