#!/usr/bin/env bash
# ==============================================================================
# ROCM-TELEMETRY-WATCH-LINUX.sh
#
# Wave X3 / Wave 3 (Phase 3B-2) — Lightweight Live Hardware Telemetry Watcher for:
#   - GPU      : AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, RDNA 3)
#   - CPU/RAM  : AMD Ryzen 7 9700X (8C/16T) + 32 GB DDR5 RAM
#   - OS/Stack : Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 (KFD/AMDGPU)
#
# Delegates sysfs/hwmon/rocm-smi/proc collection to the SSOT module:
#   tools/rx7800xt_telemetry_common.py
#
# Collects:
#   - GPU VRAM used/total (MiB), GTT used (MiB), busy %, SCLK/MCLK (MHz),
#     edge/junction temp (C), power (W), fan RPM via sysfs/hwmon (fallback: rocm-smi)
#   - Host RAM MemTotal, MemAvailable, MemUsed, SwapTotal, SwapUsed (MiB) via /proc/meminfo
#   - Live /proc/vmstat deltas: pswpin_delta, pswpout_delta, pgmajfault_delta
#   - Optional --pid <PID> process VmRSS / VmHWM (MiB) via /proc/<pid>/status
#   - Strict 0-SSD invariant check: zero_ssd_ok=true iff SwapUsed == 0
#
# Zero external dependencies beyond standard Linux utilities and python3.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

INTERVAL="1.0"
DURATION=""
ONCE=0
FORMAT="table"
OUT_FILE=""
DRY_RUN=0
WATCH_PID=""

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
  --pid PID             Also track VmRSS / VmHWM (MiB) for process PID via /proc/<PID>/status
  --dry-run             Validate options and probe sysfs/rocm-smi/meminfo without polling
  -h, --help            Show this help message and exit

Telemetry Fields:
  - GPU  : vram_used_mib, vram_total_mib, gtt_used_mib, gpu_busy_pct, sclk_mhz,
           mclk_mhz, temp_edge_c, temp_junction_c, power_w, fan_rpm
           (N/A if no dGPU detected)
  - Host : mem_total_mib, mem_available_mib, mem_used_mib,
           swap_total_mib, swap_used_mib (from /proc/meminfo),
           pswpin_delta, pswpout_delta, pgmajfault_delta (from /proc/vmstat)
  - Proc : process_rss_mib, process_hwm_mib (when --pid PID is specified)
  - Gate : zero_ssd_ok (true iff SwapUsed == 0)

Examples:
  tools/ROCM-TELEMETRY-WATCH-LINUX.sh --once
  tools/ROCM-TELEMETRY-WATCH-LINUX.sh --interval 0.5 --duration 30 --format csv --out /tmp/rx7800xt.csv
  tools/ROCM-TELEMETRY-WATCH-LINUX.sh --format jsonl --pid 12345 --out /tmp/telemetry.jsonl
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
    --pid)
      require_arg "$1" "${2:-}"
      WATCH_PID="$2"
      shift 2
      ;;
    --pid=*)
      WATCH_PID="${1#*=}"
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

exec "${PYTHON_BIN}" - "${SCRIPT_DIR}" "${INTERVAL}" "${DURATION}" "${ONCE}" "${FORMAT}" "${OUT_FILE}" "${DRY_RUN}" "${WATCH_PID}" <<'PYEOF'
import datetime
import glob
import json
import os
from pathlib import Path
import signal
import sys
import time

KIB_PER_MIB = 1024.0
_STOP_REQUESTED = False


def _handle_signal(signum, _frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def _load_telemetry_common(tools_dir):
    """Import tools/rx7800xt_telemetry_common.py (SSOT) with clean fallback."""
    if tools_dir and os.path.isdir(tools_dir) and tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        import rx7800xt_telemetry_common as tcommon  # type: ignore
        return tcommon
    except Exception:
        return None


def _fallback_read_mem_and_vmstat():
    """Minimal fallback if rx7800xt_telemetry_common.py is unavailable."""
    vals = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        vals[parts[0].rstrip(":")] = int(parts[1])
                    except ValueError:
                        pass
    except OSError:
        pass

    vm = {"pswpin": 0, "pswpout": 0, "pgmajfault": 0}
    try:
        with open("/proc/vmstat", "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in vm:
                    try:
                        vm[parts[0]] = int(parts[1])
                    except ValueError:
                        pass
    except OSError:
        pass

    mem_tot_kb = vals.get("MemTotal")
    mem_avail_kb = vals.get("MemAvailable")
    swap_tot_kb = vals.get("SwapTotal", 0)
    swap_free_kb = vals.get("SwapFree", swap_tot_kb)
    swap_used_kb = max(0, swap_tot_kb - swap_free_kb)
    return {
        "mem_total_mib": round(mem_tot_kb / KIB_PER_MIB, 2) if mem_tot_kb is not None else None,
        "mem_available_mib": round(mem_avail_kb / KIB_PER_MIB, 2) if mem_avail_kb is not None else None,
        "mem_used_mib": (
            round(max(0, mem_tot_kb - mem_avail_kb) / KIB_PER_MIB, 2)
            if (mem_tot_kb is not None and mem_avail_kb is not None)
            else None
        ),
        "swap_total_mib": round(swap_tot_kb / KIB_PER_MIB, 1),
        "swap_used_mib": round(swap_used_kb / KIB_PER_MIB, 1),
        "zero_ssd_ok": (swap_used_kb == 0),
        "pswpin": vm["pswpin"],
        "pswpout": vm["pswpout"],
        "pgmajfault": vm["pgmajfault"],
    }


def _fallback_read_process_rss_mib(pid):
    status_path = f"/proc/{pid}/status"
    if not os.path.isfile(status_path):
        return (None, None)
    rss_kb = 0
    hwm_kb = 0
    try:
        with open(status_path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        rss_kb = int(parts[1])
                elif line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        hwm_kb = int(parts[1])
    except OSError:
        return (None, None)
    return (round(rss_kb / KIB_PER_MIB, 2), round(hwm_kb / KIB_PER_MIB, 2))


def _read_host_snapshot(tcommon):
    if tcommon is not None:
        snap = tcommon.read_swap_and_fault_snapshot()
        mem_readable = snap.mem_total_mib > 0.0
        return {
            "mem_total_mib": round(snap.mem_total_mib, 1) if mem_readable else None,
            "mem_available_mib": round(snap.mem_avail_mib, 1) if mem_readable else None,
            "mem_used_mib": round(snap.mem_used_mib, 1) if mem_readable else None,
            "swap_total_mib": round(snap.swap_total_kb / KIB_PER_MIB, 1),
            "swap_used_mib": round(snap.swap_used_kb / KIB_PER_MIB, 1),
            "zero_ssd_ok": bool(snap.zero_ssd_ok),
            "pswpin": int(snap.pswpin),
            "pswpout": int(snap.pswpout),
            "pgmajfault": int(snap.pgmajfault),
        }
    return _fallback_read_mem_and_vmstat()


def _read_gpu_dict(tcommon, device_dir):
    if tcommon is not None:
        g = tcommon.read_gpu_telemetry_sample(device_dir, use_rocm_smi_fallback=True)
        src = "none" if g.source == "unavailable" else g.source
        return {
            "gpu_source": src,
            "gpu_card": g.card or None,
            "vram_used_mib": round(g.vram_used_mib, 1) if g.vram_used_mib is not None else None,
            "vram_total_mib": round(g.vram_total_mib, 1) if g.vram_total_mib is not None else None,
            "gtt_used_mib": round(g.gtt_used_mib, 1) if g.gtt_used_mib is not None else None,
            "gpu_busy_pct": int(round(g.gpu_busy_percent)) if g.gpu_busy_percent is not None else None,
            "sclk_mhz": g.sclk_mhz,
            "mclk_mhz": g.mclk_mhz,
            "temp_edge_c": round(g.edge_temp_c, 1) if g.edge_temp_c is not None else None,
            "temp_junction_c": round(g.junction_temp_c, 1) if g.junction_temp_c is not None else None,
            "power_w": round(g.power_w, 1) if g.power_w is not None else None,
            "fan_rpm": g.fan_rpm,
        }
    return {
        "gpu_source": "none",
        "gpu_card": None,
        "vram_used_mib": None,
        "vram_total_mib": None,
        "gtt_used_mib": None,
        "gpu_busy_pct": None,
        "sclk_mhz": None,
        "mclk_mhz": None,
        "temp_edge_c": None,
        "temp_junction_c": None,
        "power_w": None,
        "fan_rpm": None,
    }


def _read_pid_rss(tcommon, watch_pid):
    if watch_pid is None:
        return (None, None)
    if not os.path.isfile(f"/proc/{watch_pid}/status"):
        return (None, None)
    if tcommon is not None:
        rss, hwm = tcommon.read_process_rss_mib(watch_pid)
        return (rss, hwm)
    return _fallback_read_process_rss_mib(watch_pid)


def collect_sample(tcommon, device_dir, baseline_host, watch_pid):
    ts = datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")
    gpu = _read_gpu_dict(tcommon, device_dir)
    host = _read_host_snapshot(tcommon)
    proc_rss, proc_hwm = _read_pid_rss(tcommon, watch_pid)

    pswpin_delta = max(0, host["pswpin"] - baseline_host["pswpin"])
    pswpout_delta = max(0, host["pswpout"] - baseline_host["pswpout"])
    pgmajfault_delta = max(0, host["pgmajfault"] - baseline_host["pgmajfault"])

    sample = {
        "timestamp": ts,
        # Existing 17 keys (exact names preserved for backward compatibility)
        "gpu_source": gpu["gpu_source"],
        "gpu_card": gpu["gpu_card"],
        "vram_used_mib": gpu["vram_used_mib"],
        "vram_total_mib": gpu["vram_total_mib"],
        "gpu_busy_pct": gpu["gpu_busy_pct"],
        "sclk_mhz": gpu["sclk_mhz"],
        "mclk_mhz": gpu["mclk_mhz"],
        "temp_edge_c": gpu["temp_edge_c"],
        "temp_junction_c": gpu["temp_junction_c"],
        "power_w": gpu["power_w"],
        "mem_total_mib": host["mem_total_mib"],
        "mem_available_mib": host["mem_available_mib"],
        "mem_used_mib": host["mem_used_mib"],
        "swap_total_mib": host["swap_total_mib"],
        "swap_used_mib": host["swap_used_mib"],
        "zero_ssd_ok": host["zero_ssd_ok"],
        # Wave 3 Phase 3B-2 default-ON live metrics from rx7800xt_telemetry_common
        "gtt_used_mib": gpu["gtt_used_mib"],
        "fan_rpm": gpu["fan_rpm"],
        "pswpin_delta": pswpin_delta,
        "pswpout_delta": pswpout_delta,
        "pgmajfault_delta": pgmajfault_delta,
        "process_rss_mib": proc_rss,
        "process_hwm_mib": proc_hwm,
    }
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
    "gtt_used_mib",
    "fan_rpm",
    "pswpin_delta",
    "pswpout_delta",
    "pgmajfault_delta",
    "process_rss_mib",
    "process_hwm_mib",
]


def build_table_header(show_pid):
    hdr = (
        f"{'TIMESTAMP':<25} "
        f"{'VRAM(MiB)':>17} "
        f"{'GTT(MiB)':>9} "
        f"{'BUSY%':>6} "
        f"{'SCLK/MCLK(MHz)':>14} "
        f"{'EDGE/JUNC(C)':>13} "
        f"{'PWR(W)':>7} "
        f"{'FAN(RPM)':>8} "
        f"{'RAM_USED/TOT(MiB)':>19} "
        f"{'RAM_AVAIL':>10} "
        f"{'SWAP(MiB)':>13} "
        f"{'FAULTS(i/o/m)':>13} "
        f"{'0-SSD':>16}"
    )
    if show_pid:
        hdr += f" {'PID_RSS/HWM(MiB)':>17}"
    return hdr


def format_table_row(s, show_pid):
    vram_str = _fmt_pair(s["vram_used_mib"], s["vram_total_mib"], 1)
    gtt_str = _fmt_num(s["gtt_used_mib"], 1)
    busy_str = _fmt_num(s["gpu_busy_pct"], 0)
    clk_str = _fmt_pair(s["sclk_mhz"], s["mclk_mhz"], 0)
    temp_str = _fmt_pair(s["temp_edge_c"], s["temp_junction_c"], 1)
    pwr_str = _fmt_num(s["power_w"], 1)
    fan_str = _fmt_num(s["fan_rpm"], 0)
    ram_str = _fmt_pair(s["mem_used_mib"], s["mem_total_mib"], 1)
    avail_str = _fmt_num(s["mem_available_mib"], 1)
    swap_str = _fmt_pair(s["swap_used_mib"], s["swap_total_mib"], 1)
    faults_str = f"{s['pswpin_delta']}/{s['pswpout_delta']}/{s['pgmajfault_delta']}"
    zero_ssd_str = f"zero_ssd_ok={'true' if s['zero_ssd_ok'] else 'false'}"
    row = (
        f"{s['timestamp']:<25} "
        f"{vram_str:>17} "
        f"{gtt_str:>9} "
        f"{busy_str:>6} "
        f"{clk_str:>14} "
        f"{temp_str:>13} "
        f"{pwr_str:>7} "
        f"{fan_str:>8} "
        f"{ram_str:>19} "
        f"{avail_str:>10} "
        f"{swap_str:>13} "
        f"{faults_str:>13} "
        f"{zero_ssd_str:>16}"
    )
    if show_pid:
        pid_str = _fmt_pair(s["process_rss_mib"], s["process_hwm_mib"], 1)
        row += f" {pid_str:>17}"
    return row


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
    (
        tools_dir,
        interval_raw,
        duration_raw,
        once_raw,
        fmt,
        out_file,
        dry_run_raw,
        watch_pid_raw,
    ) = sys.argv[1:9]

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

    watch_pid = None
    if watch_pid_raw != "":
        try:
            watch_pid = int(watch_pid_raw)
            if watch_pid <= 0:
                raise ValueError
        except ValueError:
            print(f"ERROR: Invalid --pid '{watch_pid_raw}' (must be a positive integer).", file=sys.stderr)
            return 1

    once = (once_raw == "1")
    dry_run = (dry_run_raw == "1")

    tcommon = _load_telemetry_common(tools_dir)
    device_dir = tcommon.find_dgpu_drm_device() if tcommon is not None else None
    rocm_smi_bin = tcommon.find_rocm_smi_bin() if tcommon is not None else None
    baseline_host = _read_host_snapshot(tcommon)

    if dry_run:
        print("[DRY-RUN] ROCM-TELEMETRY-WATCH-LINUX.sh")
        print(f"  telemetry_common : {getattr(tcommon, '__file__', 'fallback (rx7800xt_telemetry_common.py unavailable)')}")
        print(f"  interval_sec     : {interval}")
        print(f"  duration_sec     : {duration if duration is not None else 'unlimited'}")
        print(f"  once             : {once}")
        print(f"  format           : {fmt}")
        print(f"  out_file         : {out_file if out_file else 'stdout-only'}")
        print(f"  watch_pid        : {watch_pid if watch_pid is not None else 'none'}")
        if device_dir is not None:
            card_name = device_dir.parent.name if device_dir.name == "device" else device_dir.name
            vram_tot_path = device_dir / "mem_info_vram_total"
            vram_gib_str = "N/A"
            try:
                vram_b = int(vram_tot_path.read_text(encoding="utf-8").strip())
                vram_gib_str = f"{vram_b / (1024.0 ** 3):.1f} GiB VRAM"
            except (OSError, ValueError):
                pass
            hwmon_dirs = sorted(glob.glob(str(device_dir / "hwmon" / "hwmon*")))
            hwmon_dir = hwmon_dirs[0] if hwmon_dirs else "N/A"
            print(f"  gpu_sysfs        : {card_name} ({device_dir}, {vram_gib_str})")
            print(f"  gpu_hwmon        : {hwmon_dir}")
        else:
            print("  gpu_sysfs        : none (>= 8 GiB dGPU not found under /sys/class/drm/card*)")
        print(f"  rocm_smi         : {rocm_smi_bin or 'not found'}")
        print(
            f"  proc_meminfo     : readable={'yes' if baseline_host['mem_total_mib'] is not None else 'no'} "
            f"(MemTotal={_fmt_num(baseline_host['mem_total_mib'])} MiB, "
            f"SwapUsed={_fmt_num(baseline_host['swap_used_mib'])} MiB, "
            f"zero_ssd_ok={'true' if baseline_host['zero_ssd_ok'] else 'false'})"
        )
        print(
            f"  proc_vmstat      : pswpin={baseline_host['pswpin']}, "
            f"pswpout={baseline_host['pswpout']}, pgmajfault={baseline_host['pgmajfault']}"
        )
        if watch_pid is not None:
            rss, hwm = _read_pid_rss(tcommon, watch_pid)
            print(f"  pid_status       : pid={watch_pid}, VmRSS={_fmt_num(rss)} MiB, VmHWM={_fmt_num(hwm)} MiB")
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

    show_pid = watch_pid is not None
    try:
        if fmt == "table":
            emit(build_table_header(show_pid))
        elif fmt == "csv":
            emit(",".join(CSV_COLUMNS))

        start_mono = time.monotonic()
        next_tick = start_mono

        while not _STOP_REQUESTED:
            sample = collect_sample(tcommon, device_dir, baseline_host, watch_pid)
            if fmt == "table":
                emit(format_table_row(sample, show_pid))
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
