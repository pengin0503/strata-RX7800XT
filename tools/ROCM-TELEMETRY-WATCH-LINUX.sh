#!/usr/bin/env bash
# ==============================================================================
# ROCM-TELEMETRY-WATCH-LINUX.sh
#
# Wave X3 — Lightweight Live Hardware Telemetry Watcher for:
#   - GPU      : AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, RDNA 3)
#   - CPU/RAM  : AMD Ryzen 7 9700X (8C/16T) + 32 GB DDR5 RAM
#   - OS/Stack : Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 (KFD/AMDGPU)
#
# Collects:
#   - GPU VRAM used/total (MiB) via /sys/class/drm/card*/device/mem_info_vram_*
#     (auto-selecting >= 8 GiB dGPU to skip Ryzen iGPU; fallback: rocm-smi)
#   - GPU busy %, SCLK/MCLK (MHz), edge/junction temp (C), power (W) via sysfs/hwmon
#   - Host RAM MemTotal, MemAvailable, MemUsed, SwapTotal, SwapUsed (MiB) via /proc/meminfo
#   - Strict 0-SSD invariant check: zero_ssd_ok=true iff SwapUsed == 0
#
# Zero external dependencies beyond standard Linux utilities and python3.
# ==============================================================================

set -euo pipefail

INTERVAL="1.0"
DURATION=""
ONCE=0
FORMAT="table"
OUT_FILE=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: tools/ROCM-TELEMETRY-WATCH-LINUX.sh [OPTIONS]

Lightweight live hardware telemetry watcher for AMD Radeon RX 7800 XT (16 GiB)
+ Ryzen 7 9700X + 32 GB DDR5 RAM on Ubuntu 24.04.5 LTS + ROCm 10.2.0.

Options:
  --interval SEC        Sampling interval in seconds (default: 1.0)
  --duration SEC        Stop automatically after SEC seconds (default: run until SIGINT/SIGTERM)
  --once                Collect a single telemetry sample and exit
  --format FMT          Output format: table | csv | jsonl (default: table)
  --out FILE            Also write formatted telemetry output to FILE (flushed per sample)
  --dry-run             Validate options and probe sysfs/rocm-smi/meminfo without polling
  -h, --help            Show this help message and exit

Telemetry Fields:
  - GPU  : vram_used_mib, vram_total_mib, gpu_busy_pct, sclk_mhz, mclk_mhz,
           temp_edge_c, temp_junction_c, power_w (N/A if no dGPU detected)
  - Host : mem_total_mib, mem_available_mib, mem_used_mib,
           swap_total_mib, swap_used_mib (from /proc/meminfo)
  - Gate : zero_ssd_ok (true iff SwapUsed == 0)

Examples:
  tools/ROCM-TELEMETRY-WATCH-LINUX.sh --once
  tools/ROCM-TELEMETRY-WATCH-LINUX.sh --interval 0.5 --duration 30 --format csv --out /tmp/rx7800xt.csv
  tools/ROCM-TELEMETRY-WATCH-LINUX.sh --format jsonl --out /tmp/telemetry.jsonl
  tools/ROCM-TELEMETRY-WATCH-LINUX.sh --dry-run
EOF
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

require_arg() {
  local flag="$1"
  local val="${2:-}"
  if [[ -z "${val}" || "${val}" == -* ]]; then
    die "Option ${flag} requires a value."
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --interval)
      require_arg "$1" "${2:-}"
      INTERVAL="$2"
      shift 2
      ;;
    --interval=*)
      INTERVAL="${1#*=}"
      shift
      ;;
    --duration)
      require_arg "$1" "${2:-}"
      DURATION="$2"
      shift 2
      ;;
    --duration=*)
      DURATION="${1#*=}"
      shift
      ;;
    --once)
      ONCE=1
      shift
      ;;
    --format)
      require_arg "$1" "${2:-}"
      FORMAT="$2"
      shift 2
      ;;
    --format=*)
      FORMAT="${1#*=}"
      shift
      ;;
    --out)
      require_arg "$1" "${2:-}"
      OUT_FILE="$2"
      shift 2
      ;;
    --out=*)
      OUT_FILE="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown option: $1 (use --help for usage)"
      ;;
  esac
done

case "${FORMAT}" in
  table|csv|jsonl) ;;
  *) die "Invalid --format '${FORMAT}'. Expected one of: table, csv, jsonl." ;;
esac

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  die "Required interpreter '${PYTHON_BIN}' not found in PATH."
fi

exec "${PYTHON_BIN}" - "${INTERVAL}" "${DURATION}" "${ONCE}" "${FORMAT}" "${OUT_FILE}" "${DRY_RUN}" <<'PYEOF'
import datetime
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

DGPU_MIN_VRAM_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB threshold to skip Ryzen iGPU
BYTES_PER_MIB = 1024.0 * 1024.0
KIB_PER_MIB = 1024.0

_STOP_REQUESTED = False


def _handle_signal(signum, _frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def _read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _read_int(path):
    txt = _read_text(path)
    if txt is None:
        return None
    try:
        return int(txt)
    except ValueError:
        return None


def _card_sort_key(card_path):
    base = os.path.basename(card_path)
    m = re.match(r"^card(\d+)$", base)
    return int(m.group(1)) if m else 10**9


def find_rocm_smi():
    found = shutil.which("rocm-smi")
    if found:
        return found
    for candidate in ("/opt/rocm/bin/rocm-smi", "/usr/bin/rocm-smi"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def discover_dgpu_sysfs():
    """Auto-select discrete GPU (>= 8 GiB VRAM) under /sys/class/drm/card*."""
    candidates = []
    for card_path in sorted(glob.glob("/sys/class/drm/card*"), key=_card_sort_key):
        base = os.path.basename(card_path)
        if not re.match(r"^card\d+$", base):
            continue
        dev_dir = os.path.join(card_path, "device")
        vram_total = _read_int(os.path.join(dev_dir, "mem_info_vram_total"))
        if vram_total is None:
            continue
        vendor = (_read_text(os.path.join(dev_dir, "vendor")) or "").lower()
        is_amd = (vendor == "0x1002")
        candidates.append((vram_total >= DGPU_MIN_VRAM_BYTES, is_amd, vram_total, base, dev_dir))

    # Keep only >= 8 GiB dGPUs; prefer AMD (0x1002), then largest VRAM
    dgpu_matches = [c for c in candidates if c[0]]
    if not dgpu_matches:
        return None
    dgpu_matches.sort(key=lambda c: (c[1], c[2]), reverse=True)
    _, _, vram_total, card_name, dev_dir = dgpu_matches[0]

    hwmon_dirs = sorted(glob.glob(os.path.join(dev_dir, "hwmon", "hwmon*")))
    hwmon_dir = hwmon_dirs[0] if hwmon_dirs else None

    return {
        "card": card_name,
        "device_dir": dev_dir,
        "hwmon_dir": hwmon_dir,
        "vram_total_bytes": vram_total,
    }


def _parse_dpm_clock_mhz(path):
    txt = _read_text(path)
    if not txt:
        return None
    for line in txt.splitlines():
        if "*" in line:
            m = re.search(r"(\d+)\s*[Mm][Hh][Zz]", line)
            if m:
                return int(m.group(1))
    return None


def _read_hwmon_temps_and_power(hwmon_dir):
    edge_c = None
    junction_c = None
    power_w = None
    sclk_fallback = None
    mclk_fallback = None

    if not hwmon_dir or not os.path.isdir(hwmon_dir):
        return edge_c, junction_c, power_w, sclk_fallback, mclk_fallback

    # Map temp*_label -> temp*_input
    labeled_temps = {}
    for input_path in sorted(glob.glob(os.path.join(hwmon_dir, "temp*_input"))):
        prefix = input_path[: -len("_input")]
        label = (_read_text(prefix + "_label") or "").strip().lower()
        raw_val = _read_int(input_path)
        if raw_val is None:
            continue
        temp_c = round(raw_val / 1000.0, 1)
        if label:
            labeled_temps[label] = temp_c

    if "edge" in labeled_temps:
        edge_c = labeled_temps["edge"]
    else:
        raw_t1 = _read_int(os.path.join(hwmon_dir, "temp1_input"))
        if raw_t1 is not None:
            edge_c = round(raw_t1 / 1000.0, 1)

    if "junction" in labeled_temps:
        junction_c = labeled_temps["junction"]
    elif "hotspot" in labeled_temps:
        junction_c = labeled_temps["hotspot"]
    else:
        raw_t2 = _read_int(os.path.join(hwmon_dir, "temp2_input"))
        if raw_t2 is not None:
            junction_c = round(raw_t2 / 1000.0, 1)

    # Power in microwatts: prefer power1_average, fallback power1_input
    raw_pwr = _read_int(os.path.join(hwmon_dir, "power1_average"))
    if raw_pwr is None:
        raw_pwr = _read_int(os.path.join(hwmon_dir, "power1_input"))
    if raw_pwr is not None:
        power_w = round(raw_pwr / 1_000_000.0, 1)

    # Optional clock fallbacks via hwmon freq*_input (Hz -> MHz)
    raw_f1 = _read_int(os.path.join(hwmon_dir, "freq1_input"))
    if raw_f1 is not None and raw_f1 > 0:
        sclk_fallback = int(round(raw_f1 / 1_000_000.0))
    raw_f2 = _read_int(os.path.join(hwmon_dir, "freq2_input"))
    if raw_f2 is not None and raw_f2 > 0:
        mclk_fallback = int(round(raw_f2 / 1_000_000.0))

    return edge_c, junction_c, power_w, sclk_fallback, mclk_fallback


def _extract_float(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    m = re.search(r"[-+]?\d+(?:\.\d+)?", str(val))
    return float(m.group(0)) if m else None


def read_gpu_rocm_smi(rocm_smi_bin):
    """Fallback telemetry collection via rocm-smi --json."""
    if not rocm_smi_bin:
        return None
    cmd = [
        rocm_smi_bin,
        "--showmeminfo", "vram",
        "--showuse",
        "--showtemp",
        "--showpower",
        "--showclocks",
        "--json",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        data = json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None

    if not isinstance(data, dict):
        return None

    # Pick card with >= 8 GiB VRAM total (skip iGPU)
    best_card = None
    best_total = -1.0
    for card_key, info in data.items():
        if not isinstance(info, dict):
            continue
        total_b = None
        for k, v in info.items():
            kl = k.lower()
            if "vram" in kl and "total" in kl and "used" not in kl:
                total_b = _extract_float(v)
                break
        if total_b is not None and total_b >= DGPU_MIN_VRAM_BYTES and total_b > best_total:
            best_total = total_b
            best_card = (card_key, info)

    if best_card is None:
        return None

    card_key, info = best_card
    vram_used_mib = None
    vram_total_mib = round(best_total / BYTES_PER_MIB, 1)
    gpu_busy_pct = None
    sclk_mhz = None
    mclk_mhz = None
    temp_edge_c = None
    temp_junction_c = None
    power_w = None

    for k, v in info.items():
        kl = k.lower()
        if "vram" in kl and "used" in kl:
            val = _extract_float(v)
            if val is not None:
                vram_used_mib = round(val / BYTES_PER_MIB, 1)
        elif "gpu use" in kl:
            val = _extract_float(v)
            if val is not None:
                gpu_busy_pct = int(round(val))
        elif "sclk" in kl:
            val = _extract_float(v)
            if val is not None:
                sclk_mhz = int(round(val))
        elif "mclk" in kl:
            val = _extract_float(v)
            if val is not None:
                mclk_mhz = int(round(val))
        elif "temperature" in kl and "edge" in kl:
            val = _extract_float(v)
            if val is not None:
                temp_edge_c = round(val, 1)
        elif "temperature" in kl and ("junction" in kl or "hotspot" in kl):
            val = _extract_float(v)
            if val is not None:
                temp_junction_c = round(val, 1)
        elif "power" in kl and ("average" in kl or "socket" in kl or "package" in kl):
            val = _extract_float(v)
            if val is not None:
                power_w = round(val, 1)

    return {
        "gpu_source": "rocm-smi",
        "gpu_card": card_key,
        "vram_used_mib": vram_used_mib,
        "vram_total_mib": vram_total_mib,
        "gpu_busy_pct": gpu_busy_pct,
        "sclk_mhz": sclk_mhz,
        "mclk_mhz": mclk_mhz,
        "temp_edge_c": temp_edge_c,
        "temp_junction_c": temp_junction_c,
        "power_w": power_w,
    }


def read_gpu_metrics(sysfs_gpu, rocm_smi_bin):
    metrics = {
        "gpu_source": "none",
        "gpu_card": None,
        "vram_used_mib": None,
        "vram_total_mib": None,
        "gpu_busy_pct": None,
        "sclk_mhz": None,
        "mclk_mhz": None,
        "temp_edge_c": None,
        "temp_junction_c": None,
        "power_w": None,
    }

    if sysfs_gpu is not None:
        dev_dir = sysfs_gpu["device_dir"]
        hwmon_dir = sysfs_gpu["hwmon_dir"]
        vram_used_b = _read_int(os.path.join(dev_dir, "mem_info_vram_used"))
        vram_total_b = _read_int(os.path.join(dev_dir, "mem_info_vram_total"))
        busy = _read_int(os.path.join(dev_dir, "gpu_busy_percent"))
        sclk = _parse_dpm_clock_mhz(os.path.join(dev_dir, "pp_dpm_sclk"))
        mclk = _parse_dpm_clock_mhz(os.path.join(dev_dir, "pp_dpm_mclk"))
        edge_c, junc_c, power_w, sclk_fb, mclk_fb = _read_hwmon_temps_and_power(hwmon_dir)

        metrics["gpu_source"] = "sysfs"
        metrics["gpu_card"] = sysfs_gpu["card"]
        metrics["vram_used_mib"] = round(vram_used_b / BYTES_PER_MIB, 1) if vram_used_b is not None else None
        metrics["vram_total_mib"] = round(vram_total_b / BYTES_PER_MIB, 1) if vram_total_b is not None else None
        metrics["gpu_busy_pct"] = busy
        metrics["sclk_mhz"] = sclk if sclk is not None else sclk_fb
        metrics["mclk_mhz"] = mclk if mclk is not None else mclk_fb
        metrics["temp_edge_c"] = edge_c
        metrics["temp_junction_c"] = junc_c
        metrics["power_w"] = power_w
        return metrics

    # Fallback to rocm-smi when sysfs dGPU is not available
    smi = read_gpu_rocm_smi(rocm_smi_bin)
    if smi is not None:
        return smi

    return metrics


def read_meminfo():
    vals_kib = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    key = parts[0].rstrip(":")
                    try:
                        vals_kib[key] = int(parts[1])
                    except ValueError:
                        pass
    except OSError:
        return {
            "mem_total_mib": None,
            "mem_available_mib": None,
            "mem_used_mib": None,
            "swap_total_mib": None,
            "swap_used_mib": None,
            "zero_ssd_ok": False,
        }

    mem_total_kib = vals_kib.get("MemTotal")
    mem_avail_kib = vals_kib.get("MemAvailable")
    swap_total_kib = vals_kib.get("SwapTotal", 0)
    swap_free_kib = vals_kib.get("SwapFree", swap_total_kib)

    mem_used_kib = None
    if mem_total_kib is not None and mem_avail_kib is not None:
        mem_used_kib = max(0, mem_total_kib - mem_avail_kib)

    swap_used_kib = max(0, swap_total_kib - swap_free_kib)
    zero_ssd_ok = (swap_used_kib == 0)

    return {
        "mem_total_mib": round(mem_total_kib / KIB_PER_MIB, 1) if mem_total_kib is not None else None,
        "mem_available_mib": round(mem_avail_kib / KIB_PER_MIB, 1) if mem_avail_kib is not None else None,
        "mem_used_mib": round(mem_used_kib / KIB_PER_MIB, 1) if mem_used_kib is not None else None,
        "swap_total_mib": round(swap_total_kib / KIB_PER_MIB, 1),
        "swap_used_mib": round(swap_used_kib / KIB_PER_MIB, 1),
        "zero_ssd_ok": zero_ssd_ok,
    }


def collect_sample(sysfs_gpu, rocm_smi_bin):
    ts = datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")
    gpu = read_gpu_metrics(sysfs_gpu, rocm_smi_bin)
    mem = read_meminfo()
    sample = {"timestamp": ts}
    sample.update(gpu)
    sample.update(mem)
    return sample


def _fmt_num(val, decimals=1):
    if val is None:
        return "N/A"
    if decimals == 0:
        return str(int(round(val)))
    return f"{val:.{decimals}f}"


def _fmt_pair(a, b, decimals=1):
    if a is None and b is None:
        return "N/A"
    return f"{_fmt_num(a, decimals)}/{_fmt_num(b, decimals)}"


CSV_COLUMNS = [
    "timestamp",
    "gpu_source",
    "gpu_card",
    "vram_used_mib",
    "vram_total_mib",
    "gpu_busy_pct",
    "sclk_mhz",
    "mclk_mhz",
    "temp_edge_c",
    "temp_junction_c",
    "power_w",
    "mem_total_mib",
    "mem_available_mib",
    "mem_used_mib",
    "swap_total_mib",
    "swap_used_mib",
    "zero_ssd_ok",
]

TABLE_HEADER = (
    f"{'TIMESTAMP':<25} "
    f"{'VRAM(MiB)':>17} "
    f"{'BUSY%':>6} "
    f"{'SCLK/MCLK(MHz)':>14} "
    f"{'EDGE/JUNC(C)':>13} "
    f"{'PWR(W)':>7} "
    f"{'RAM_USED/TOT(MiB)':>19} "
    f"{'RAM_AVAIL':>10} "
    f"{'SWAP(MiB)':>13} "
    f"{'0-SSD':>16}"
)


def format_table_row(s):
    vram_str = _fmt_pair(s["vram_used_mib"], s["vram_total_mib"], 1)
    busy_str = _fmt_num(s["gpu_busy_pct"], 0)
    clk_str = _fmt_pair(s["sclk_mhz"], s["mclk_mhz"], 0)
    temp_str = _fmt_pair(s["temp_edge_c"], s["temp_junction_c"], 1)
    pwr_str = _fmt_num(s["power_w"], 1)
    ram_str = _fmt_pair(s["mem_used_mib"], s["mem_total_mib"], 1)
    avail_str = _fmt_num(s["mem_available_mib"], 1)
    swap_str = _fmt_pair(s["swap_used_mib"], s["swap_total_mib"], 1)
    zero_ssd_str = f"zero_ssd_ok={'true' if s['zero_ssd_ok'] else 'false'}"
    return (
        f"{s['timestamp']:<25} "
        f"{vram_str:>17} "
        f"{busy_str:>6} "
        f"{clk_str:>14} "
        f"{temp_str:>13} "
        f"{pwr_str:>7} "
        f"{ram_str:>19} "
        f"{avail_str:>10} "
        f"{swap_str:>13} "
        f"{zero_ssd_str:>16}"
    )


def format_csv_row(s):
    out = []
    for col in CSV_COLUMNS:
        v = s[col]
        if v is None:
            out.append("N/A")
        elif isinstance(v, bool):
            out.append("true" if v else "false")
        else:
            out.append(str(v))
    return ",".join(out)


def main():
    interval_raw, duration_raw, once_raw, fmt, out_file, dry_run_raw = sys.argv[1:7]

    try:
        interval = float(interval_raw)
        if interval <= 0:
            raise ValueError
    except ValueError:
        print(f"ERROR: Invalid --interval '{interval_raw}' (must be > 0).", file=sys.stderr)
        return 1

    duration = None
    if duration_raw != "":
        try:
            duration = float(duration_raw)
            if duration < 0:
                raise ValueError
        except ValueError:
            print(f"ERROR: Invalid --duration '{duration_raw}' (must be >= 0).", file=sys.stderr)
            return 1

    once = (once_raw == "1")
    dry_run = (dry_run_raw == "1")

    sysfs_gpu = discover_dgpu_sysfs()
    rocm_smi_bin = find_rocm_smi()

    if dry_run:
        mem_probe = read_meminfo()
        print("[DRY-RUN] ROCM-TELEMETRY-WATCH-LINUX.sh")
        print(f"  interval_sec : {interval}")
        print(f"  duration_sec : {duration if duration is not None else 'unlimited'}")
        print(f"  once         : {once}")
        print(f"  format       : {fmt}")
        print(f"  out_file     : {out_file if out_file else 'stdout-only'}")
        if sysfs_gpu:
            vram_gib = sysfs_gpu["vram_total_bytes"] / (1024.0 ** 3)
            print(f"  gpu_sysfs    : {sysfs_gpu['card']} ({sysfs_gpu['device_dir']}, {vram_gib:.1f} GiB VRAM)")
            print(f"  gpu_hwmon    : {sysfs_gpu['hwmon_dir'] or 'N/A'}")
        else:
            print("  gpu_sysfs    : none (>= 8 GiB dGPU not found under /sys/class/drm/card*)")
        print(f"  rocm_smi     : {rocm_smi_bin or 'not found'}")
        print(f"  proc_meminfo : readable={'yes' if mem_probe['mem_total_mib'] is not None else 'no'} "
              f"(MemTotal={_fmt_num(mem_probe['mem_total_mib'])} MiB, "
              f"SwapUsed={_fmt_num(mem_probe['swap_used_mib'])} MiB, "
              f"zero_ssd_ok={'true' if mem_probe['zero_ssd_ok'] else 'false'})")
        return 0

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    out_fh = None
    if out_file:
        try:
            parent = os.path.dirname(os.path.abspath(out_file))
            if parent and not os.path.isdir(parent):
                os.makedirs(parent, exist_ok=True)
            out_fh = open(out_file, "w", encoding="utf-8")
        except OSError as exc:
            print(f"ERROR: Cannot open --out '{out_file}': {exc}", file=sys.stderr)
            return 1

    def emit(line):
        print(line, flush=True)
        if out_fh is not None:
            out_fh.write(line + "\n")
            out_fh.flush()

    try:
        if fmt == "table":
            emit(TABLE_HEADER)
        elif fmt == "csv":
            emit(",".join(CSV_COLUMNS))

        start_mono = time.monotonic()
        next_tick = start_mono

        while not _STOP_REQUESTED:
            sample = collect_sample(sysfs_gpu, rocm_smi_bin)
            if fmt == "table":
                emit(format_table_row(sample))
            elif fmt == "csv":
                emit(format_csv_row(sample))
            else:
                emit(json.dumps(sample, separators=(",", ":")))

            if once:
                break

            now = time.monotonic()
            if duration is not None and (now - start_mono) >= duration:
                break

            next_tick += interval
            sleep_for = next_tick - time.monotonic()
            if duration is not None:
                remaining = (start_mono + duration) - time.monotonic()
                if remaining <= 0:
                    break
                sleep_for = min(sleep_for, remaining)

            # Sleep in short slices so SIGINT/SIGTERM exits promptly
            while sleep_for > 0 and not _STOP_REQUESTED:
                chunk = min(sleep_for, 0.25)
                time.sleep(chunk)
                sleep_for -= chunk
    finally:
        if out_fh is not None:
            out_fh.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
PYEOF
