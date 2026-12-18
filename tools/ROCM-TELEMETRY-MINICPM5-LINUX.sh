#!/usr/bin/env bash
# ==============================================================================
# ROCM-TELEMETRY-MINICPM5-LINUX.sh
# Live hardware & 0-SSD telemetry watcher for MiniCPM5-15B-A2.5B + DSpark
# on RX 7800 XT (gfx1101, 16 GB VRAM, auto-skipping Ryzen iGPU) +
# Ryzen 7 9700X + 32 GB DDR5 on Ubuntu 24.04.5 LTS + ROCm 10.2.0.
# ==============================================================================
set -euo pipefail

FORMAT="table"
INTERVAL="1"
DURATION="0"
ONCE=0
DRY_RUN=0
VRAM_CAP_MIB=15872

usage() {
  cat <<'EOF'
Usage: ROCM-TELEMETRY-MINICPM5-LINUX.sh [OPTIONS]

Live hardware & 0-SSD telemetry watcher for RX 7800 XT (gfx1101, 15872 MiB cap,
auto-skipping Ryzen iGPU) + Ryzen 7 9700X + 32 GB DDR5 (Ubuntu 24.04.5 + ROCm 10.2.0).

Tracks:
  - vram_used_mib / 15872 (RX 7800 XT gfx1101, auto-skipping iGPU)
  - ram_used_mib / mem_total_mib
  - SwapUsed == 0 (zero_ssd_ok)
  - GPU SCLK / MCLK (MHz)
  - GPU edge / junction temperature (C)
  - GPU power draw (W)
  - Active STRATA_MINICPM5_* flags count (out of 12)

Options:
  --format FMT      Output format: table (default) | jsonl | csv
  --interval SEC    Sampling interval in seconds (default: 1)
  --duration SEC    Total watch duration in seconds; 0 = infinite (default: 0)
  --once            Emit a single telemetry sample and exit
  --dry-run         Emit simulated RX 7800 XT (gfx1101) telemetry without live GPU
  -h, --help        Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --format)
      [[ $# -lt 2 ]] && { echo "Error: --format requires an argument" >&2; exit 2; }
      FORMAT="$2"; shift 2 ;;
    --interval)
      [[ $# -lt 2 ]] && { echo "Error: --interval requires an argument" >&2; exit 2; }
      INTERVAL="$2"; shift 2 ;;
    --duration)
      [[ $# -lt 2 ]] && { echo "Error: --duration requires an argument" >&2; exit 2; }
      DURATION="$2"; shift 2 ;;
    --once)
      ONCE=1; shift ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

case "${FORMAT}" in
  table|jsonl|csv) ;;
  *) echo "Error: invalid --format '${FORMAT}' (expected table, jsonl, or csv)" >&2; exit 2 ;;
esac

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is required" >&2
  exit 1
fi

exec python3 - "${FORMAT}" "${INTERVAL}" "${DURATION}" "${ONCE}" "${DRY_RUN}" "${VRAM_CAP_MIB}" <<'PY'
import glob
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone

fmt = sys.argv[1]
interval = float(sys.argv[2])
duration = float(sys.argv[3])
once = int(sys.argv[4]) == 1
dry_run = int(sys.argv[5]) == 1
vram_cap_mib = int(sys.argv[6])

if interval <= 0:
    print("Error: --interval must be > 0", file=sys.stderr)
    sys.exit(2)
if duration < 0:
    print("Error: --duration must be >= 0", file=sys.stderr)
    sys.exit(2)

# In --dry-run without explicit --duration, emit a single sample and exit cleanly.
if dry_run and duration == 0:
    once = True

STRATA_MINICPM5_FLAGS = (
    "STRATA_MINICPM5_RDNA3_FA",
    "STRATA_MINICPM5_MOE_RDNA3",
    "STRATA_MINICPM5_DUAL_STREAM",
    "STRATA_MINICPM5_NT_MALL",
    "STRATA_MINICPM5_PREFETCH_ROUTE",
    "STRATA_MINICPM5_DSPARK",
    "STRATA_MINICPM5_OCTAVE_KV",
    "STRATA_MINICPM5_HOTSET_REBALANCE",
    "STRATA_MINICPM5_ZEN5_COLD_EXPERT",
    "STRATA_MINICPM5_TRUSTKL_TOPK",
    "STRATA_MINICPM5_MONOMOE",
    "STRATA_MINICPM5_OS_TUNE",
)

stop_requested = False


def _handle_signal(_signum, _frame):
    global stop_requested
    stop_requested = True


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


def read_text(path: str):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def read_int(path: str):
    val = read_text(path)
    if val is None:
        return None
    try:
        return int(val, 0)
    except ValueError:
        return None


def find_rx7800xt_card():
    """
    Locate discrete AMD RX 7800 XT (gfx1101 / Navi 32) under /sys/class/drm/card*,
    explicitly skipping Ryzen 7 9700X integrated GPU (<= 4 GiB VRAM).
    """
    candidates = []
    for card_dir in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
        dev_dir = os.path.join(card_dir, "device")
        vendor = read_text(os.path.join(dev_dir, "vendor"))
        if vendor != "0x1002":
            continue
        vram_total_b = read_int(os.path.join(dev_dir, "mem_info_vram_total")) or 0
        pci_dev = (read_text(os.path.join(dev_dir, "device")) or "").lower()
        # Skip Ryzen iGPU (typically 512 MiB - 2 GiB VRAM); dGPU RX 7800 XT has ~16 GiB (>= 8 GiB)
        if vram_total_b < 8 * 1024 * 1024 * 1024:
            continue
        score = 2 if pci_dev == "0x747e" else 1
        candidates.append((score, vram_total_b, os.path.basename(card_dir), dev_dir, pci_dev))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, vram_total_b, card_name, dev_dir, pci_dev = candidates[0]
    hwmon_dirs = sorted(glob.glob(os.path.join(dev_dir, "hwmon", "hwmon*")))
    hwmon_dir = hwmon_dirs[0] if hwmon_dirs else None
    return {
        "card": card_name,
        "dev_dir": dev_dir,
        "hwmon_dir": hwmon_dir,
        "pci_dev": pci_dev,
        "vram_total_mib": vram_total_b // (1024 * 1024),
        "arch": "gfx1101" if pci_dev == "0x747e" else "amdgpu-dgpu",
    }


def parse_active_dpm_mhz(path: str):
    txt = read_text(path)
    if not txt:
        return None
    for line in txt.splitlines():
        if "*" in line:
            # Format: "1: 2124Mhz *"
            parts = line.replace("*", "").strip().split(":")
            if len(parts) >= 2:
                val = parts[1].strip().lower().rstrip("mhz").strip()
                try:
                    return int(float(val))
                except ValueError:
                    return None
    return None


def read_meminfo():
    mem_total_kb = 0
    mem_avail_kb = 0
    swap_total_kb = 0
    swap_free_kb = 0
    txt = read_text("/proc/meminfo") or ""
    for line in txt.splitlines():
        if line.startswith("MemTotal:"):
            mem_total_kb = int(line.split()[1])
        elif line.startswith("MemAvailable:"):
            mem_avail_kb = int(line.split()[1])
        elif line.startswith("SwapTotal:"):
            swap_total_kb = int(line.split()[1])
        elif line.startswith("SwapFree:"):
            swap_free_kb = int(line.split()[1])
    mem_total_mib = mem_total_kb // 1024
    ram_used_mib = max(0, (mem_total_kb - mem_avail_kb) // 1024)
    swap_used_kb = max(0, swap_total_kb - swap_free_kb)
    return mem_total_mib, ram_used_mib, swap_used_kb


def count_active_flags():
    active = 0
    for flag in STRATA_MINICPM5_FLAGS:
        val = os.environ.get(flag, "")
        if val not in ("", "0", "false", "False", "FALSE", "off", "OFF"):
            active += 1
    return active


def collect_sample(gpu_info):
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    active_flags = count_active_flags()

    if dry_run:
        return {
            "timestamp": ts,
            "dry_run": True,
            "gpu_card": "card1",
            "gpu_arch": "gfx1101",
            "vram_used_mib": 14162,
            "vram_cap_mib": vram_cap_mib,
            "vram_total_mib": 16368,
            "ram_used_mib": 12480,
            "mem_total_mib": 32016,
            "swap_used_kb": 0,
            "zero_ssd_ok": True,
            "sclk_mhz": 2124,
            "mclk_mhz": 1218,
            "temp_edge_c": 58.0,
            "temp_junction_c": 69.0,
            "power_w": 185.4,
            "active_flags_count": active_flags,
            "total_flags": len(STRATA_MINICPM5_FLAGS),
        }

    mem_total_mib, ram_used_mib, swap_used_kb = read_meminfo()
    zero_ssd_ok = swap_used_kb == 0

    if gpu_info is None:
        return {
            "timestamp": ts,
            "dry_run": False,
            "gpu_card": "none",
            "gpu_arch": "unavailable",
            "vram_used_mib": None,
            "vram_cap_mib": vram_cap_mib,
            "vram_total_mib": None,
            "ram_used_mib": ram_used_mib,
            "mem_total_mib": mem_total_mib,
            "swap_used_kb": swap_used_kb,
            "zero_ssd_ok": zero_ssd_ok,
            "sclk_mhz": None,
            "mclk_mhz": None,
            "temp_edge_c": None,
            "temp_junction_c": None,
            "power_w": None,
            "active_flags_count": active_flags,
            "total_flags": len(STRATA_MINICPM5_FLAGS),
        }

    dev_dir = gpu_info["dev_dir"]
    hwmon_dir = gpu_info["hwmon_dir"]
    vram_used_b = read_int(os.path.join(dev_dir, "mem_info_vram_used"))
    vram_used_mib = (vram_used_b // (1024 * 1024)) if vram_used_b is not None else None
    sclk_mhz = parse_active_dpm_mhz(os.path.join(dev_dir, "pp_dpm_sclk"))
    mclk_mhz = parse_active_dpm_mhz(os.path.join(dev_dir, "pp_dpm_mclk"))

    temp_edge_c = None
    temp_junction_c = None
    power_w = None
    if hwmon_dir:
        t1 = read_int(os.path.join(hwmon_dir, "temp1_input"))
        t2 = read_int(os.path.join(hwmon_dir, "temp2_input"))
        p_uw = read_int(os.path.join(hwmon_dir, "power1_average"))
        if p_uw is None:
            p_uw = read_int(os.path.join(hwmon_dir, "power1_input"))
        if t1 is not None:
            temp_edge_c = round(t1 / 1000.0, 1)
        if t2 is not None:
            temp_junction_c = round(t2 / 1000.0, 1)
        if p_uw is not None:
            power_w = round(p_uw / 1_000_000.0, 1)

    return {
        "timestamp": ts,
        "dry_run": False,
        "gpu_card": gpu_info["card"],
        "gpu_arch": gpu_info["arch"],
        "vram_used_mib": vram_used_mib,
        "vram_cap_mib": vram_cap_mib,
        "vram_total_mib": gpu_info["vram_total_mib"],
        "ram_used_mib": ram_used_mib,
        "mem_total_mib": mem_total_mib,
        "swap_used_kb": swap_used_kb,
        "zero_ssd_ok": zero_ssd_ok,
        "sclk_mhz": sclk_mhz,
        "mclk_mhz": mclk_mhz,
        "temp_edge_c": temp_edge_c,
        "temp_junction_c": temp_junction_c,
        "power_w": power_w,
        "active_flags_count": active_flags,
        "total_flags": len(STRATA_MINICPM5_FLAGS),
    }


CSV_FIELDS = [
    "timestamp",
    "dry_run",
    "gpu_card",
    "gpu_arch",
    "vram_used_mib",
    "vram_cap_mib",
    "vram_total_mib",
    "ram_used_mib",
    "mem_total_mib",
    "swap_used_kb",
    "zero_ssd_ok",
    "sclk_mhz",
    "mclk_mhz",
    "temp_edge_c",
    "temp_junction_c",
    "power_w",
    "active_flags_count",
    "total_flags",
]


def fmt_val(v, suffix=""):
    return "N/A" if v is None else f"{v}{suffix}"


def print_table_header():
    print(
        f"{'TIMESTAMP':<25} | {'GPU':<15} | {'VRAM (MiB)':<12} | {'RAM (MiB)':<12} | "
        f"{'SWAP_KB':<7} | {'0-SSD':<5} | {'SCLK/MCLK':<11} | {'TEMP E/J':<11} | "
        f"{'PWR(W)':<6} | {'FLAGS':<5}"
    )
    print("-" * 124)


def print_sample(sample, first):
    if fmt == "jsonl":
        print(json.dumps(sample, separators=(",", ":")), flush=True)
        return
    if fmt == "csv":
        if first:
            print(",".join(CSV_FIELDS))
        row = [
            "" if sample[k] is None else ("true" if sample[k] is True else ("false" if sample[k] is False else str(sample[k])))
            for k in CSV_FIELDS
        ]
        print(",".join(row), flush=True)
        return

    # table
    if first:
        print_table_header()
    gpu_str = f"{sample['gpu_card']}({sample['gpu_arch']})"
    vram_str = (
        f"{sample['vram_used_mib']}/{sample['vram_cap_mib']}"
        if sample["vram_used_mib"] is not None
        else f"N/A/{sample['vram_cap_mib']}"
    )
    ram_str = f"{sample['ram_used_mib']}/{sample['mem_total_mib']}"
    zero_str = "OK" if sample["zero_ssd_ok"] else "FAIL"
    clk_str = f"{fmt_val(sample['sclk_mhz'])}/{fmt_val(sample['mclk_mhz'])}"
    tmp_str = f"{fmt_val(sample['temp_edge_c'])}/{fmt_val(sample['temp_junction_c'])}"
    pwr_str = fmt_val(sample["power_w"])
    flg_str = f"{sample['active_flags_count']}/{sample['total_flags']}"
    print(
        f"{sample['timestamp']:<25} | {gpu_str:<15} | {vram_str:<12} | {ram_str:<12} | "
        f"{sample['swap_used_kb']:<7} | {zero_str:<5} | {clk_str:<11} | {tmp_str:<11} | "
        f"{pwr_str:<6} | {flg_str:<5}",
        flush=True,
    )


gpu_info = None if dry_run else find_rx7800xt_card()
start_ts = time.monotonic()
first_row = True

while not stop_requested:
    sample = collect_sample(gpu_info)
    print_sample(sample, first_row)
    first_row = False
    if once:
        break
    elapsed = time.monotonic() - start_ts
    if duration > 0 and elapsed >= duration:
        break
    sleep_for = interval
    if duration > 0:
        sleep_for = min(interval, max(0.0, duration - elapsed))
    if sleep_for > 0:
        time.sleep(sleep_for)
PY
