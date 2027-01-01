# Win11-to-Linux Tool Reuse Matrix (`tools/`)

<!-- docs-status: historical -->
> **履歴 / Historical reference.** 2026-12-09 時点の移行調査。現在のツール一覧と必須コマンドではない。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

**Last Updated**: `2026-12-09`  
**Audit Scope**: All Python (`tools/*.py`), PowerShell (`tools/*.ps1`), and Bash (`tools/*.sh`) automation in `pengin0503/Strata`  
**Key Finding**: **98 of 106** existing Python tools (`tools/*.py`) are already pure stdlib / cross-platform and run natively on Ubuntu 24.04.5 LTS + ROCm 10.2 without modification. All critical Windows `.ps1` benchmark, audit, and tuning harnesses now have native Linux `.sh` counterparts (Waves 1–4).

---

## 1. High-Value Cross-Platform Python Tools (Ready on Ubuntu As-Is)

`agy` should **reuse** these existing Win11-era analyzers directly on Ubuntu instead of rewriting them:

| Category | Reusable Tools (`tools/*.py`) | Purpose on Ubuntu ROCm 10.2 (`gfx1101`) |
| :--- | :--- | :--- |
| **Bottleneck & Roofline Hunting** | `agy_bottleneck_hunter.py`, `rocm_verify_window_profiler.py`, `audit_rdna3_roofline.py`, `spec_vocab_optimizer.py` | Parse `rocprofv3` traces, pinpoint `GDN`/`QSA`/`MoE`/`lm_head`/`MTP` stalls, check RDNA 3 MALL/HBM roofline |
| **Quality, KLD & Dead-End Gates** | `agy_kld_regression_guard.py`, `verify_kld_gate.py`, `agy_kld_gate_ledger.py`, `agy_dead_end_checker.py`, `frontier_200b_benchmark_gate.py` | Enforce `ΔKLD <= 0.006`, Needle `3/3`, `0-SSD`, and block confirmed dead ends |
| **VRAM Packing & Planning** | `vram_planner_rx7800xt.py`, `universal_rx7800xt_packer.py` | Compute `15872 MiB` headless vs `15360 MiB` display layer/KV/PLE budgets |
| **Telemetry, Cost & A/B Reporting** | `rocm_power_thermal_cost.py`, `linux_vs_win11_ab_reporter.py`, `rx7800xt_dual_os_ab.py`, `rx7800xt_bench_report_generator.py` | `amd-smi` + `sensors -j` thermals, `31 JPY/kWh` electricity cost, Win11 vs Linux A/B tables |
| **Multi-Turn & Eval Drivers** | `bench_multiturn_20t.py`, `agy_context_pack.py`, `agy_session_logger.py`, `agy_pr24_readiness_report.py`, `ci_hardware_free_all.py` | 20-turn KV reuse harness, zero-history session resume, ledger persistence, hardware-free CI |

---

## 2. Windows PowerShell (`.ps1`) → Linux Bash (`.sh`) Porting Matrix

| Windows 11 Script (`tools/*.ps1`) | Ubuntu 24.04.5 LTS Port (`tools/*.sh`) | Wave | Notes |
| :--- | :--- | :---: | :--- |
| `BENCH-GSQ-RCO-IQ3XXS.ps1` | `BENCH-GSQ-RCO-IQ3XXS-LINUX.sh` | Wave 1 | `15872`/`15360` headless/display cap |
| `BENCH-LONGCTX-RX7800XT.ps1` | `BENCH-LONGCTX-RX7800XT-LINUX.sh` & `LINUX-LONGCTX-NEEDLE-BENCH.sh` | Wave 1 / 3 | `96K`/`192K`/`256K` + Needle `3/3` + `/proc/vmstat` `0-SSD` |
| `BENCH-JAPANESE-QUALITY.ps1` | `BENCH-JAPANESE-QUALITY-LINUX.sh` | Wave 1 | Japanese quality & KLD gate |
| `BENCH-WAVE-XY-AB.ps1` | `BENCH-WAVE-XY-AB-LINUX.sh` | Wave 1 | Controlled A/B comparison |
| `ROCM-TELEMETRY-WATCH.ps1` | `ROCM-TELEMETRY-WATCH-LINUX.sh` | Wave 1 | `amd-smi` + `sensors` telemetry |
| `SERVE-RX7800XT.ps1` | `SERVE-RX7800XT-LINUX.sh` | Wave 1 | Local inference server |
| `TUNE-HIPBLASLT-GFX1101.ps1` | `TUNE-HIPBLASLT-GFX1101-LINUX.sh` & `TUNE-HIPBLASLT-SAFE-LINUX.sh` | Wave 1 / 4 | Safe workspace guard (`<= 256 MiB`) + rollback |
| `BENCH-SUSTAINED-10M-RX7800XT.ps1` | `BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh` | Wave 4 | 10-minute sustained thermal/throttling & `0-SSD` drift check |
| `BENCH-MULTITURN-20T.ps1` | `BENCH-MULTITURN-20T-LINUX.sh` | Wave 4 | 20-turn conversational KV reuse wrapper around `bench_multiturn_20t.py` |
| `ZERO-SPILL-AUDIT.ps1` | `ZERO-SPILL-AUDIT-LINUX.sh` | Wave 4 | `/proc/vmstat` `pswpin`/`pswpout` + `vm.swappiness=0` + `STRATA_DRIVE_TEMP` unset audit |

---

## 3. Windows-Specific Python Tools (8 of 106 — Do Not Run Directly on Linux)

The following 8 Python tools reference Windows WDDM paths (`K:\Strata`, `HWiNFO64`, or Windows-only registry/power probes). Use their Linux replacements instead:

| Windows-Leaning Tool | Reason | Ubuntu 24.04.5 LTS Replacement |
| :--- | :--- | :--- |
| `win11_hwinfo_telemetry.py` | Parses Windows HWiNFO64 CSV sensors | `tools/rocm_power_thermal_cost.py` (`amd-smi` + `sensors -j`) |
| `rx7800xt_first_boot_ab.py` | Defaults to Win11 WDDM paths | `tools/LINUX-DAY1-FULL-SUITE.sh` + `tools/linux_vs_win11_ab_reporter.py` |
| `rx7800xt_os_profile_generator.py` / `test_rx7800xt_os_profile_generator.py` | Win11 profile template generator | `tools/DETECT-GFX1101-HEADLESS-LINUX.sh` (`15872`/`15360`) |
| `strata_rx7800xt_common_autotune.py` | Win11 PowerShell wrapper assumptions | `tools/TUNE-HIPBLASLT-SAFE-LINUX.sh` + `tools/ROCM-HIPGRAPH-AB-LINUX.sh` |
| `vram_ram_packer_512k.py` | Win11 WDDM 14848 MiB budget assumptions | `tools/vram_planner_rx7800xt.py` with `--cap-mib 15872` |
| `day0_universal_eval_harness.py` | Win11 local path defaults | `tools/LINUX-DAY1-FULL-SUITE.sh` + `tools/agy_kld_regression_guard.py` |
| `plamo3_translation_proxy.py` | Win11 desktop proxy defaults | Run with explicit `--endpoint` on Linux or via `tools/SERVE-RX7800XT-LINUX.sh` |

---

## 4. Related Guides

- [`NEXT_ACTION.md`](NEXT_ACTION.md) — Dual-OS authoritative runbook & Priority 1–5 queue
- [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md) — Motherboard BIOS & DP swap guide
- [`RX7800XT_WAVE3_OPERATIONS_GUIDE.md`](RX7800XT_WAVE3_OPERATIONS_GUIDE.md) — Day-1 → Priority 5 operations & `31 JPY/kWh` telemetry
