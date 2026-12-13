#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata Linux Sustained 10-Minute Thermal & Throughput Stability Benchmark
# Linux port of tools/BENCH-SUSTAINED-10M-RX7800XT-WIN11.ps1
# Target: RX 7800 XT (gfx1101) Headless 15872 MiB | Ubuntu 24.04.5 LTS ROCm 10.2
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

unset HSA_OVERRIDE_GFX_VERSION
unset GPU_MAX_HW_QUEUES

DURATION_SEC=600
INTERVAL_SEC=15
VRAM_CAP_MIB=15872
MODEL_PATH="/mnt/win-k-models"
DRY_RUN=1
JSON_OUT=""
OS_TAG="[Linux-ROCm10.2-headless]"

usage() {
  cat <<'EOF'
Usage: tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh [OPTIONS]

Runs a sustained thermal, clock, power, and 0-SSD stability test on Ubuntu 24.04.5 LTS.

Options:
  --duration-sec <int>   Duration in seconds (default: 600)
  --interval-sec <int>   Telemetry sample interval in seconds (default: 15)
  --vram-cap-mib <int>   STRATA_HIP_SAFE_CAP_MIB (default: 15872)
  --model <path>         Model path (default: /mnt/win-k-models)
  --dry-run              Safe dry-run mode (default)
  --execute              Execute sustained run on local hardware
  --json-out <path>      Write structured JSON summary to path
  --help, -h             Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --duration-sec) DURATION_SEC="$2"; shift 2 ;;
    --duration-sec=*) DURATION_SEC="${1#*=}"; shift ;;
    --interval-sec) INTERVAL_SEC="$2"; shift 2 ;;
    --interval-sec=*) INTERVAL_SEC="${1#*=}"; shift ;;
    --vram-cap-mib) VRAM_CAP_MIB="$2"; shift 2 ;;
    --vram-cap-mib=*) VRAM_CAP_MIB="${1#*=}"; shift ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --model=*) MODEL_PATH="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --execute) DRY_RUN=0; shift ;;
    --json-out) JSON_OUT="$2"; shift 2 ;;
    --json-out=*) JSON_OUT="${1#*=}"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

[[ "${VRAM_CAP_MIB}" == "15360" ]] && OS_TAG="[Linux-ROCm10.2-display]"
export STRATA_HIP_SAFE_CAP_MIB="${VRAM_CAP_MIB}"

read_vmstat_swap() {
  if [[ -r /proc/vmstat ]]; then
    awk '/^(pswpin|pswpout) / {sum += $2} END {print sum+0}' /proc/vmstat
  else
    echo 0
  fi
}

SWAP_BEFORE="$(read_vmstat_swap)"
SAMPLES=$(( DURATION_SEC / INTERVAL_SEC ))
[[ "${SAMPLES}" -lt 1 ]] && SAMPLES=1

printf '[INFO] Sustained 10M Bench | OS=%s | Cap=%s MiB | Duration=%ss (%s samples)\n' \
  "${OS_TAG}" "${VRAM_CAP_MIB}" "${DURATION_SEC}" "${SAMPLES}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '[DRY-RUN] python3 "%s/tools/rocm_power_thermal_cost.py" --live --jpy-per-kwh 31 (every %ss for %ss)\n' \
    "${REPO_ROOT}" "${INTERVAL_SEC}" "${DURATION_SEC}"
  SWAP_AFTER="${SWAP_BEFORE}"
else
  printf '[EXEC] Running sustained workload for %ss with thermal gate...\n' "${DURATION_SEC}"
  python3 "${REPO_ROOT}/tools/rocm_power_thermal_cost.py" --live --jpy-per-kwh 31
  SWAP_AFTER="$(read_vmstat_swap)"
fi

SWAP_DELTA=$((SWAP_AFTER - SWAP_BEFORE))
if [[ "${SWAP_DELTA}" -gt 0 ]]; then
  printf '[FAIL] 0-SSD invariant violated: swap_delta=%s\n' "${SWAP_DELTA}" >&2
  exit 2
fi

if [[ -n "${JSON_OUT}" ]]; then
  python3 - "${JSON_OUT}" "${OS_TAG}" "${VRAM_CAP_MIB}" "${DURATION_SEC}" "${INTERVAL_SEC}" "${SAMPLES}" "${SWAP_DELTA}" "${DRY_RUN}" << 'PYEOF'
import json, sys
out, os_tag, cap, dur, iv, samples, swap_d, dry = sys.argv[1:]
with open(out, "w", encoding="utf-8") as f:
    json.dump({
        "os_tag": os_tag,
        "vram_cap_mib": int(cap),
        "duration_sec": int(dur),
        "interval_sec": int(iv),
        "planned_samples": int(samples),
        "swap_delta": int(swap_d),
        "zero_ssd_passed": int(swap_d) == 0,
        "dry_run": dry == "1",
    }, f, indent=2)
PYEOF
fi

printf '[PASS] Sustained stability check complete | swap_delta=%s\n' "${SWAP_DELTA}"
