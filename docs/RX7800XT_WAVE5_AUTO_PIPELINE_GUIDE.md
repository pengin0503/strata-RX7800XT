# RX 7800 XT Wave 5 Auto-Pipeline & `~/Strata` Bring-Up Guide

<!-- docs-status: historical -->
> **履歴 / Historical reference.** 旧 Day-1 Priority 1–5 の再現用。全パイプラインを通常の作業再開時に要求しない。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

**Last Updated**: `2026-12-09`  
**Default Ubuntu Repo Path**: `~/Strata` (branch `rx7800xt-opt`)
**Target Topology**: **ASUS TUF GAMING B650-PLUS WIFI** rear DisplayPort 1.4 (Ryzen 7 9700X iGPU, permanent non-gaming desktop) + **headless RX 7800 XT (`15872 MiB` / `15.50 GiB`)**

---

## 1. Zero-to-Benchmark Bring-Up on Ubuntu 24.04.5 LTS (`~/Strata`)

Once the DisplayPort cable is permanently routed to the **ASUS TUF GAMING B650-PLUS WIFI** rear DP 1.4 port (see [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md)), run:

```bash
# 1. Clone the default branch
git clone https://github.com/pengin0503/strata-RX7800XT.git ~/Strata
cd ~/Strata
git checkout rx7800xt-opt

# 2. Configure strict 0-SSD sysctl + 2 MiB HugePages + mlock unlimited
bash tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh --dry-run
sudo bash tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh --apply

# 3. Mount Windows K:\Models read-only & run cold-start bootstrap
bash tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh
bash tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh
```

> You can also preview the full bring-up sequence anytime via `bash tools/LINUX-QUICKSTART-CLONE-AND-RUN.sh --dry-run`.

---

## 2. Host Memory & HugePages (`SETUP-LINUX-ZERO-SSD-SYSCTL.sh`)

To guarantee zero SSD paging (`0-SSD`) and fast DMA transfers across 32 GB DDR5-5600 RAM:

| Parameter | Value | Purpose |
| :--- | :---: | :--- |
| `vm.swappiness` | `0` | Prevents kernel swapping of host KV/MTP buffers |
| `swapoff -a` | `SwapTotal=0` | Enforces strict `0 B` SSD spill |
| `vm.nr_hugepages` | `2048` (`4096 MiB` of 2 MiB pages) | Reduces TLB misses for pinned host buffers |
| `memlock` (`limits.d`) | `unlimited` | Enables `mlock` for model/KV residency without paging |

Verify immediately after applying:

```bash
bash tools/ZERO-SPILL-AUDIT-LINUX.sh --json
```

---

## 3. Unified Priority 1→5 Pipeline & Automatic Ledger Snippet

Run all 5 priorities in sequence (or dry-run first) using `tools/agy_priority_pipeline_runner.py` (or `/linux-day1-pipeline`):

```bash
# Safe hardware-free dry-run
python3 tools/agy_priority_pipeline_runner.py --dry-run --format markdown

# Live headless RX 7800 XT (15872 MiB) execution
python3 tools/agy_priority_pipeline_runner.py \
  --execute \
  --vram-cap-mib 15872 \
  --format markdown \
  --write-ledger-snippet /tmp/strata_day1_ledger.md
```

The runner automatically chains:
1. **Priority 1**: `ROCM-ENV-DOCTOR-LINUX.sh`, `DETECT-GFX1101-HEADLESS-LINUX.sh`, `ZERO-SPILL-AUDIT-LINUX.sh`
2. **Priority 2–4**: `LINUX-DAY1-FULL-SUITE.sh --stage all` + `agy_bottleneck_hunter.py`
3. **Priority 5**: `LINUX-LONGCTX-NEEDLE-BENCH.sh` (`96K`/`192K`/`256K` + Needle `3/3`)
4. **PR #24 Gate**: `agy_pr24_readiness_report.py` + ready-to-append Markdown snippet for `docs/RX7800XT_MEASURED_LEDGER.md` and `PROGRESS.md`.

---

## 4. Related Guides

- [`NEXT_ACTION.md`](NEXT_ACTION.md) — Dual-OS authoritative runbook & preserved Win11 `2026-12-07` records
- [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md) — ASUS B650 TUF BIOS & permanent DP 1.4 wiring
- [`WIN11_TO_LINUX_TOOL_MATRIX.md`](WIN11_TO_LINUX_TOOL_MATRIX.md) — 98 reusable `.py` tools + Wave 1–4 `.sh` ports

## 5. Detailed Priority 1–5 commands, thermal gate and KLD/A/B guard (merged from Wave 3 operations guide)

The older [`RX7800XT_WAVE3_OPERATIONS_GUIDE.md`](RX7800XT_WAVE3_OPERATIONS_GUIDE.md) covered the same Linux Day-1 → Priority 5 pipeline in more command-level detail. Its unique operational details are consolidated here; that page is now a historical pointer.

**Dual-OS strict separation rule.** Never overwrite the Windows 11 `[Win11-WDDM-ROCm10.2]` `2026-12-07` measurement anchor (`14,848 MiB`, `STRATA_HIP_GRAPH=0`). Record Linux runs under `[Linux-ROCm10.2-headless]` (`15,872 MiB`) or `[Linux-ROCm10.2-display]` (`15,360 MiB`). `amdgpu-install` and `HSA_OVERRIDE_GFX_VERSION` are forbidden. Separating display onto the 9700X iGPU (`gfx1036`) frees `+512 MiB` over dGPU display and `+1,024 MiB` over Win11; wiring/BIOS: [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md).

**Priority 1 pre-flight and Day-1 stages (Stage 1–4):**

```bash
bash tools/ROCM-ENV-DOCTOR-LINUX.sh --json
bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh
bash tools/LINUX-DAY1-FULL-SUITE.sh --dry-run --stage all
bash tools/LINUX-DAY1-FULL-SUITE.sh --execute --stage all --profile headless
```

- Stage 1: headless `gfx1101` detection + ROCm 10.2 Env Doctor.
- Stage 2: clean Linux ROCm 10.2 build check (`engine/src/q4lite/*.cu` unchanged).
- Stage 3: `STRATA_HIP_GRAPH=0` vs `1` sweep (`tools/ROCM-HIPGRAPH-AB-LINUX.sh`).
- Stage 4: 40-layer Verify Window profiling + power/temperature/electricity cost + Win11 A/B report + session record.

**Power, thermal gate and electricity cost (`31 JPY/kWh`):** ROCm 10.2 `amd-smi` ([AMD SMI CLI Docs](https://rocm.docs.amd.com/projects/amdsmi/en/latest/how-to/amdsmi-cli-tool.html)) + `lm-sensors` (`sensors -j`, [sensors-linux-cpu-temperature](https://www.linuxmaster.jp/linux_skill/2026/12/sensors-linux-cpu-temperature.html)), 1-hour / 24-hour / monthly / per-1M-token cost and `tok/J`:

```bash
python3 tools/rocm_power_thermal_cost.py --live --tok-s 135.0 --jpy-per-kwh 31
```

Safe thermal limits (exit 2 on violation): 9700X `Tctl <= 90°C`, iGPU `edge <= 80°C`, RX 7800 XT `edge <= 85°C`, `junction <= 105°C`, `mem <= 95°C`.

**Priority 5 long context (96K / 192K / 256K + Needle 3/3):**

```bash
bash tools/LINUX-LONGCTX-NEEDLE-BENCH.sh \
  --execute --contexts 96k,192k,256k \
  --vram-cap-mib 15872 --needles 3 \
  --json-out /tmp/longctx_summary.json
```

Check `/proc/vmstat` `pswpin`/`pswpout` before and after each context; require **Swap delta = 0** (strict 0-SSD).

**KLD / Needle regression guard and Linux vs Win11 A/B report:**

```bash
python3 tools/agy_kld_regression_guard.py \
  --kld 0.0018 --needle-passed 3 --needle-total 3 \
  --swap-in-delta 0 --swap-out-delta 0 \
  --os-tag "[Linux-ROCm10.2-headless]" --context-len 256k

python3 tools/linux_vs_win11_ab_reporter.py --input /tmp/linux_runs.jsonl --format markdown
python3 tools/agy_pr24_readiness_report.py --format markdown
```
