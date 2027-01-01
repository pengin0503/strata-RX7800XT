---
name: linux-day1-pipeline
description: Execute the unified Priority 1 to Priority 5 Ubuntu 24.04.5 LTS ROCm 10.2 optimization pipeline in ~/Strata, enforce 0-SSD sysctl/HugePages/mlock, hunt bottlenecks, compare against Win11 2026-12-07 records, and emit structured ledger/PROGRESS.md updates.
---

# Linux Day-1 Unified Pipeline (`~/Strata`, Priority 1 → Priority 5)

Use this skill when bringing up a fresh Ubuntu 24.04.5 LTS + apt ROCm 10.2 session on the **ASUS TUF GAMING B650-PLUS WIFI** + Ryzen 7 9700X iGPU display + headless RX 7800 XT (`15872 MiB`) and running the full end-to-end validation chain.

## Prerequisites & Hard Invariants

- **Default Repository Path**: `~/Strata` on the current task branch based on `rx7800xt-opt`.
- **OS Profile**: `[Linux-ROCm10.2-headless]` (`STRATA_HIP_SAFE_CAP_MIB=15872`, `15.50 GiB`) + active RTX 3060 12 GB (`sm_86`, OCuLink Gen3 x4, `--gpu2`, `28 GB` combined). Fallback `[Linux-ROCm10.2-display]` (`15360`) only if monitor is attached to the RX 7800 XT.
- **0-SSD Host Memory**: `vm.swappiness=0`, `SwapTotal=0`, 2 MiB HugePages, `memlock unlimited`, `STRATA_DRIVE_TEMP` UNSET.
- **Precision reference settings**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`.

## Optional bring-up workflow

Run only missing steps; this is not the mandatory optimization order. Precision and Linux VRAM settings are reference baselines; controlled experiments may vary them under AGENTS.md.


### 1. Apply 0-SSD Host Memory & HugePages (`sysctl` + `limits.d`)

```bash
# Preview first (safe, no root)
bash tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh --dry-run

# Apply on Ubuntu 24.04.5 LTS
sudo bash tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh --apply
```

### 2. Run the Unified Priority 1→5 Pipeline

```bash
# Hardware-free dry-run check
python3 tools/agy_priority_pipeline_runner.py --dry-run --format markdown

# Live execution on Ubuntu headless RX 7800 XT (15872 MiB)
python3 tools/agy_priority_pipeline_runner.py \
  --execute \
  --vram-cap-mib 15872 \
  --format markdown \
  --write-ledger-snippet /tmp/strata_day1_ledger.md
```

### 3. Persist Verified Results into Ledger & `PROGRESS.md`

After inspecting the KLD (`<= 0.005` target / `<= 0.006` hard cap), Needle (`3/3`), `0-SSD`, and `31 JPY/kWh` telemetry outputs:

```bash
python3 tools/agy_session_logger.py --os-profile "[Linux-ROCm10.2-headless]" --summary "Day-1 Priority 1-5 run"
```

Never overwrite or delete preserved Windows 11 `2026-12-07` records in `docs/NEXT_ACTION_ARCHIVE_2027_01_01.md` or `docs/RX7800XT_MEASURED_LEDGER.md`.
