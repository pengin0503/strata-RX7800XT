#!/usr/bin/env bash
# Launch-only rocprofv3 wrapper for AMD gfx1101 (RX 7800 XT) M10 (PMC counters) and M13 (rocpd HIP/kernel trace).
# - Un-gates RDNA3 hardware counters by setting power_dpm_force_performance_level to profile_standard (STABLE_STD).
# - Runs M10 (GL2C_HIT GL2C_MISS FETCH_SIZE WRITE_SIZE SQ_WAVES GRBM_COUNT) and/or
#   M13 (--hip-trace --kernel-trace --stats --output-format rocpd).
# - Passes profiler output into tools/rocpd_compact_summarizer.py for compact JSON summary (<= 400 tokens/run).
# - Guarantees EXIT/INT/TERM trap restoration of power_dpm_force_performance_level to auto.

set -euo pipefail

# Hard locks enforced unconditionally
export STRATA_HC_Q8=0
export STRATA_KV_FP8=0
unset STRATA_DRIVE_TEMP || true

DRY_RUN=0
MODE="both"
OUT_DIR="./artifacts/rocprofv3_gfx1101"
CARD="card1"
TOKENS=""
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUMMARIZER="${SCRIPT_DIR}/rocpd_compact_summarizer.py"
CMD=()

STATE_MODIFIED_DPM=0
ORIG_DPM_LEVEL="auto"

M10_COUNTERS=(GL2C_HIT GL2C_MISS FETCH_SIZE WRITE_SIZE SQ_WAVES GRBM_COUNT)

usage() {
  cat <<'EOF'
Usage: RUN-ROCPROFV3-GFX1101-M10-M13.sh [OPTIONS] [--] <command> [args...]

Options:
  --dry-run              Print planned profile_standard un-gate, rocprofv3 commands, summarizer pipeline, and restore trap.
  --mode m10|m13|both    Select profiling mode: m10 (PMC counters), m13 (rocpd trace/stats), or both (default: both).
  --out-dir <dir>        Output directory for rocprofv3 artifacts and compact summary JSON (default: ./artifacts/rocprofv3_gfx1101).
  --card <cardN>         DRM card name under /sys/class/drm/ (default: card1).
  --tokens <int>         Optional generated token count forwarded to rocpd_compact_summarizer.py (--tokens).
  --summarizer <path>    Path to rocpd_compact_summarizer.py (default: tools/rocpd_compact_summarizer.py).
  -h, --help             Show this help message.

Notes:
  - Keep Tier 1/2 rocprofv3 runs strictly separate from Tier 0 tok/s latency measurements.
  - Restores power_dpm_force_performance_level to auto on EXIT/INT/TERM.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --mode)
      [[ $# -ge 2 ]] || { echo "ERROR: --mode requires a value (m10|m13|both)" >&2; exit 2; }
      MODE="$2"
      shift 2
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --out-dir requires a value" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --card)
      [[ $# -ge 2 ]] || { echo "ERROR: --card requires a value" >&2; exit 2; }
      CARD="$2"
      shift 2
      ;;
    --tokens)
      [[ $# -ge 2 ]] || { echo "ERROR: --tokens requires an integer" >&2; exit 2; }
      TOKENS="$2"
      shift 2
      ;;
    --summarizer)
      [[ $# -ge 2 ]] || { echo "ERROR: --summarizer requires a value" >&2; exit 2; }
      SUMMARIZER="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      CMD=("$@")
      break
      ;;
    *)
      CMD=("$@")
      break
      ;;
  esac
done

case "$MODE" in
  m10|m13|both) ;;
  *)
    echo "ERROR: Invalid --mode '${MODE}'. Expected one of: m10, m13, both." >&2
    exit 2
    ;;
esac

if [[ ! "$CARD" =~ ^card[0-9]+$ ]]; then
  echo "ERROR: Invalid --card '${CARD}'. Expected cardN (e.g., card1)." >&2
  exit 2
fi
if [[ -n "$TOKENS" && ! "$TOKENS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: Invalid --tokens '${TOKENS}'. Expected positive integer." >&2
  exit 2
fi

DPM_LEVEL_PATH="/sys/class/drm/${CARD}/device/power_dpm_force_performance_level"

write_sysfs() {
  local path="$1"
  local value="$2"
  case "$path" in
    *pp_od_clk_voltage*|/opt/rocm*)
      echo "ERROR: Refusing write to protected path: ${path}" >&2
      return 1
      ;;
  esac
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] echo '${value}' > ${path}"
    return 0
  fi
  if [[ -w "$path" ]]; then
    printf '%s\n' "$value" > "$path"
  elif command -v sudo >/dev/null 2>&1; then
    printf '%s\n' "$value" | sudo tee "$path" >/dev/null
  else
    echo "ERROR: Cannot write to ${path} (insufficient permissions and sudo unavailable)" >&2
    return 1
  fi
}

restore_dpm() {
  local exit_code=$?
  trap - EXIT INT TERM
  set +e

  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run][trap] Restore ${DPM_LEVEL_PATH} -> auto"
    exit "$exit_code"
  fi

  if [[ "$STATE_MODIFIED_DPM" -eq 1 && -e "$DPM_LEVEL_PATH" ]]; then
    write_sysfs "$DPM_LEVEL_PATH" "${ORIG_DPM_LEVEL:-auto}" || echo "WARN: Failed to restore ${DPM_LEVEL_PATH} to ${ORIG_DPM_LEVEL:-auto}" >&2
  fi

  exit "$exit_code"
}

trap restore_dpm EXIT INT TERM

SUMMARIZER_EXTRA=()
if [[ -n "$TOKENS" ]]; then
  SUMMARIZER_EXTRA+=(--tokens "$TOKENS")
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  CMD_PREVIEW="${CMD[*]:-<command> [args...]}"
  echo "[dry-run] Mode: ${MODE} | OutDir: ${OUT_DIR} | Card: ${CARD}"
  echo "[dry-run] Enable STABLE_STD (profile_standard) to un-gate gfx1101 PMC/trace counters:"
  write_sysfs "$DPM_LEVEL_PATH" "profile_standard"
  if [[ "$MODE" == "m10" || "$MODE" == "both" ]]; then
    echo "[dry-run] M10 PMC run: rocprofv3 --pmc ${M10_COUNTERS[*]} -d ${OUT_DIR}/m10 --output-format csv -- ${CMD_PREVIEW}"
  fi
  if [[ "$MODE" == "m13" || "$MODE" == "both" ]]; then
    echo "[dry-run] M13 rocpd run: rocprofv3 --hip-trace --kernel-trace --stats --output-format rocpd -d ${OUT_DIR}/m13 -- ${CMD_PREVIEW}"
  fi
  if [[ "$MODE" == "m10" ]]; then
    echo "[dry-run] Summarize via: python3 ${SUMMARIZER} ${OUT_DIR}/m10/<counter_collection.csv> ${SUMMARIZER_EXTRA[*]:-} > ${OUT_DIR}/compact_summary.json"
  elif [[ "$MODE" == "m13" ]]; then
    echo "[dry-run] Summarize via: python3 ${SUMMARIZER} ${OUT_DIR}/m13/<results.db> ${SUMMARIZER_EXTRA[*]:-} > ${OUT_DIR}/compact_summary.json"
  else
    echo "[dry-run] Summarize M10 via: python3 ${SUMMARIZER} ${OUT_DIR}/m10/<counter_collection.csv> ${SUMMARIZER_EXTRA[*]:-} > ${OUT_DIR}/compact_summary_m10.json"
    echo "[dry-run] Summarize M13 via: python3 ${SUMMARIZER} ${OUT_DIR}/m13/<results.db> ${SUMMARIZER_EXTRA[*]:-} > ${OUT_DIR}/compact_summary_m13.json"
  fi
  exit 0
fi

if [[ ${#CMD[@]} -eq 0 ]]; then
  echo "ERROR: No command specified. Pass a command after options or use --dry-run." >&2
  usage >&2
  exit 2
fi

if ! command -v rocprofv3 >/dev/null 2>&1; then
  echo "ERROR: rocprofv3 not found in PATH. Ensure ROCm 10.2 SDK is installed and on PATH." >&2
  exit 127
fi

mkdir -p "${OUT_DIR}"

# 1. Enable STABLE_STD (profile_standard) before invoking rocprofv3
if [[ -e "$DPM_LEVEL_PATH" ]]; then
  ORIG_DPM_LEVEL="$(cat "$DPM_LEVEL_PATH" 2>/dev/null || echo "auto")"
  write_sysfs "$DPM_LEVEL_PATH" "profile_standard"
  STATE_MODIFIED_DPM=1
else
  echo "WARN: ${DPM_LEVEL_PATH} not found; proceeding without profile_standard un-gate." >&2
fi

# 2. Run M10 PMC counters if requested
if [[ "$MODE" == "m10" || "$MODE" == "both" ]]; then
  mkdir -p "${OUT_DIR}/m10"
  rocprofv3 --pmc "${M10_COUNTERS[@]}" -d "${OUT_DIR}/m10" --output-format csv -- "${CMD[@]}"
fi

# 3. Run M13 HIP/kernel trace + stats in rocpd format if requested
if [[ "$MODE" == "m13" || "$MODE" == "both" ]]; then
  mkdir -p "${OUT_DIR}/m13"
  rocprofv3 --hip-trace --kernel-trace --stats --output-format rocpd -d "${OUT_DIR}/m13" -- "${CMD[@]}"
fi

# 4. Pass profiler artifact(s) into compact summarizer (<= 400 tokens/run JSON)
if [[ -f "$SUMMARIZER" ]]; then
  SUMMARIZED_ANY=0
  if [[ "$MODE" == "m10" || "$MODE" == "both" ]]; then
    M10_INPUT="$(find "${OUT_DIR}/m10" -maxdepth 3 -type f -name '*.csv' -print -quit 2>/dev/null || true)"
    if [[ -n "$M10_INPUT" ]]; then
      M10_OUT="${OUT_DIR}/compact_summary.json"
      [[ "$MODE" == "both" ]] && M10_OUT="${OUT_DIR}/compact_summary_m10.json"
      python3 "$SUMMARIZER" "$M10_INPUT" "${SUMMARIZER_EXTRA[@]}" | tee "$M10_OUT"
      SUMMARIZED_ANY=1
    else
      echo "WARN: No M10 CSV artifact found under ${OUT_DIR}/m10." >&2
    fi
  fi
  if [[ "$MODE" == "m13" || "$MODE" == "both" ]]; then
    M13_INPUT="$(find "${OUT_DIR}/m13" -maxdepth 3 -type f \( -name '*.db' -o -name '*.rocpd' \) -print -quit 2>/dev/null || true)"
    if [[ -n "$M13_INPUT" ]]; then
      M13_OUT="${OUT_DIR}/compact_summary.json"
      [[ "$MODE" == "both" ]] && M13_OUT="${OUT_DIR}/compact_summary_m13.json"
      python3 "$SUMMARIZER" "$M13_INPUT" "${SUMMARIZER_EXTRA[@]}" | tee "$M13_OUT"
      SUMMARIZED_ANY=1
    else
      echo "WARN: No M13 rocpd DB artifact found under ${OUT_DIR}/m13." >&2
    fi
  fi
  if [[ "$SUMMARIZED_ANY" -eq 0 ]]; then
    echo "WARN: No rocpd DB or CSV artifact found under ${OUT_DIR}; skipping compact JSON summarization." >&2
  fi
else
  echo "WARN: Summarizer not found at ${SUMMARIZER}; skipping compact JSON summarization." >&2
fi
