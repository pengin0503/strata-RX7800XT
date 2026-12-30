---
name: linux-bottleneck-hunt
description: Hunt RX 7800 XT (gfx1101) kernel bottlenecks and optimization keys on Ubuntu 24.04.5 LTS + ROCm 10.2 by combining rocprofv3 traces, agy_bottleneck_hunter.py, agy_dead_end_checker.py, and Strata's 98 cross-platform Python analysis tools.
---

# Linux Bottleneck Hunt — RX 7800 XT (`gfx1101`) Optimization Key Discovery

Use this skill when profiling Ubuntu 24.04.5 LTS + apt ROCm 10.2 runs to locate the highest-leverage bottleneck in the 40-layer verify window (`GDN` / `QSA` / `MoE` / `lm_head` / `MTP`) and rank actionable optimization candidates without repeating unchanged failed experiments.

## Prerequisites & Hard Invariants

- **OS Profile**: Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`).
- **VRAM Cap**: `STRATA_HIP_SAFE_CAP_MIB=15872` (`15.50 GiB`, headless with Ryzen 7 9700X iGPU display) or `15360` (`15.00 GiB`, dGPU display). Never apply the Windows WDDM cap (`14848`) as a Linux target.
- **Zero unintended spill & precision baselines**: `STRATA_DRIVE_TEMP` UNSET, `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`.
- **Scope**: All engine paths may be rewritten (**zero protected or frozen paths**), including active RX 7800 XT (`gfx1101`) + RTX 3060 (`sm_86`, `--gpu2`) 2-GPU hetero paths. Preserve historical evidence in `docs/bench-results/`.

## Step-by-Step Workflow

### 1. Capture `rocprofv3` Kernel Trace (or Run Dry-Run)

```bash
# Dry-run check (hardware-free)
python3 tools/agy_bottleneck_hunter.py --dry-run --format markdown

# Live capture on Ubuntu RX 7800 XT (gfx1101)
rocprofv3 --kernel-trace --output-format csv --output-file /tmp/strata_ktrace -- \
  ./build/strata-cli --model /mnt/win-k-models/Qwen4-35B-A3B-IQ3_XXS.gguf --prompt-tokens 512 --gen-tokens 64

python3 tools/agy_bottleneck_hunter.py \
  --rocprof-csv /tmp/strata_ktrace_kernel_trace.csv \
  --rounds 32 \
  --format markdown
```

### 2. Cross-Check with Existing Cross-Platform Python Analyzers (98 Reusable Tools)

Reuse Strata's existing cross-platform `tools/*.py` suite (originally built on Win11 and 100% compatible with Linux — see `docs/WIN11_TO_LINUX_TOOL_MATRIX.md`):

- **Roofline & MALL/HBM Bandwidth Audit**: `python3 tools/audit_rdna3_roofline.py`
- **40-Layer Verify Window Breakdown**: `python3 tools/rocm_verify_window_profiler.py`
- **VRAM / RAM Packing**: `python3 tools/vram_planner_rx7800xt.py` and `python3 tools/universal_rx7800xt_packer.py`
- **Power / Thermal / `31 JPY/kWh` Cost**: `python3 tools/rocm_power_thermal_cost.py`
- **Historical Win11 Archive Comparison (optional)**: `python3 tools/linux_vs_win11_ab_reporter.py`

### 3. Screen Every Candidate Against Confirmed Dead Ends

Before proposing or implementing any kernel/runtime optimization key, run:

```bash
python3 tools/agy_dead_end_checker.py --idea "<candidate optimization summary>"
```

Treat NO-GO as evidence against an unchanged experiment, not a permanent veto. Record changed assumptions, mechanism, and validation plan before retesting. Do not bypass hardware safety or adoption quality gates.

### 4. Validate Safe Tuning & Zero-Spill Stability

- **Safe `hipBLASLt` tuning**: `bash tools/TUNE-HIPBLASLT-SAFE-LINUX.sh`
- **0-SSD spill verification**: `bash tools/ZERO-SPILL-AUDIT-LINUX.sh`
- **10-minute sustained thermal/tok/s stability**: `bash tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh`
- **20-turn multi-turn KV reuse**: `bash tools/BENCH-MULTITURN-20T-LINUX.sh`
- **KLD & Needle Parity Gate**: `python3 tools/agy_kld_regression_guard.py` (`ΔKLD <= 0.005` target / `0.006` hard cap, Needle `3/3`, `0-SSD`)

### 5. Persist Findings

Record every validated speedup or rejected hypothesis via `python3 tools/agy_session_logger.py` (or `/log-result`) so future zero-history sessions inherit the exact bottleneck evidence.
