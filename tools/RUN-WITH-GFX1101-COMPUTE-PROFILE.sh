#!/usr/bin/env bash
# Launch-only AMD gfx1101 (RX 7800 XT) COMPUTE power profile + Ryzen 7 9700X CCD pinning wrapper.
# - Sets amdgpu pp_power_profile_mode to 5 (COMPUTE) and amd_pstate EPP to performance for process lifetime only.
# - Pins workload to single-CCD cores (default: 0-7) via taskset and adjusts scheduling priority via nice (default: -10).
# - Explicitly leaves proven-stable 1050 mV undervolt (pp_od_clk_voltage / power1_cap) completely untouched.
# - Guarantees EXIT/INT/TERM trap restoration to original pp_power_profile_mode, power_dpm_force_performance_level,
#   and original per-CPU energy_performance_preference values.

set -euo pipefail

export STRATA_HC_Q8=0
export STRATA_KV_FP8=0
: "${STRATA_HIP_SAFE_CAP_MIB:=15360}"
export STRATA_HIP_SAFE_CAP_MIB
unset STRATA_DRIVE_TEMP GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION || true

DRY_RUN=0
CARD="card1"
CARD_EXPLICIT=0
GPU_PROFILE_ONLY=0
SYSFS_FIXTURE=""
CORES="0-7"
NICE_VAL="-10"
CMD=()

# Restoration state
STATE_MODIFIED_DPM=0
STATE_MODIFIED_PROFILE=0
STATE_MODIFIED_EPP=0
ORIG_DPM_LEVEL="auto"
ORIG_PROFILE_MODE="0"
declare -A ORIG_EPP_MAP=()

usage() {
  cat <<'EOF'
Usage: RUN-WITH-GFX1101-COMPUTE-PROFILE.sh [OPTIONS] [--] <command> [args...]

Options:
  --dry-run            Print planned sysfs transitions, pinning command, and restore actions without modifying system state.
  --card <cardN>       DRM card name under /sys/class/drm/ (default: card1).
  --gpu-profile-only   Require an explicit card and change only its GPU profile for the command.
                       For Swift A/B: no CPU EPP, affinity, or niceness change; restore the actual original profile.
  --sysfs-fixture DIR  Read mock sysfs from DIR for --gpu-profile-only --dry-run only.
  --cores <list>       CPU core list for taskset -c (default: 0-7, single Zen 5 CCD).
  --nice <int>         Priority increment for nice -n (default: -10).
  -h, --help           Show this help message.

Notes:
  - Leaves proven-stable 1050 mV undervolt (pp_od_clk_voltage / power1_cap) untouched.
  - Defaults STRATA_HIP_SAFE_CAP_MIB to 15360 (display cap) if unset; preserves 15872 if caller set headless cap.
  - Restores original pp_power_profile_mode, power_dpm_force_performance_level, and amd_pstate EPP on EXIT/INT/TERM.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --card)
      [[ $# -ge 2 ]] || { echo "ERROR: --card requires a value" >&2; exit 2; }
      CARD="$2"
      CARD_EXPLICIT=1
      shift 2
      ;;
    --gpu-profile-only)
      GPU_PROFILE_ONLY=1
      shift
      ;;
    --sysfs-fixture)
      [[ $# -ge 2 && -n "$2" ]] || { echo "ERROR: --sysfs-fixture requires a path" >&2; exit 2; }
      SYSFS_FIXTURE="$2"
      shift 2
      ;;
    --cores)
      [[ $# -ge 2 ]] || { echo "ERROR: --cores requires a value" >&2; exit 2; }
      CORES="$2"
      shift 2
      ;;
    --nice)
      [[ $# -ge 2 ]] || { echo "ERROR: --nice requires a value" >&2; exit 2; }
      NICE_VAL="$2"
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

if [[ ! "$CARD" =~ ^card[0-9]+$ ]]; then
  echo "ERROR: Invalid --card '${CARD}'. Expected cardN (e.g., card1)." >&2
  exit 2
fi
if [[ ! "$CORES" =~ ^[0-9]+([-,][0-9]+)*$ ]]; then
  echo "ERROR: Invalid --cores '${CORES}'. Expected CPU list (e.g., 0-7)." >&2
  exit 2
fi
if [[ ! "$NICE_VAL" =~ ^-?[0-9]+$ ]]; then
  echo "ERROR: Invalid --nice '${NICE_VAL}'. Expected integer (e.g., -10)." >&2
  exit 2
fi

if [[ -n "$SYSFS_FIXTURE" && ( "$DRY_RUN" -ne 1 || "$GPU_PROFILE_ONLY" -ne 1 ) ]]; then
  echo "ERROR: --sysfs-fixture is for --gpu-profile-only --dry-run only" >&2
  exit 2
fi
SYSFS_ROOT="${SYSFS_FIXTURE:-/sys}"
DPM_LEVEL_PATH="${SYSFS_ROOT}/class/drm/${CARD}/device/power_dpm_force_performance_level"
PROFILE_MODE_PATH="${SYSFS_ROOT}/class/drm/${CARD}/device/pp_power_profile_mode"

write_sysfs() {
  local path="$1"
  local value="$2"
  case "$path" in
    *pp_od_clk_voltage*|*power1_cap*|/opt/rocm*)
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
    if [[ "$GPU_PROFILE_ONLY" -eq 1 ]]; then
      printf '%s\n' "$value" | sudo -n tee "$path" >/dev/null
    else
      printf '%s\n' "$value" | sudo tee "$path" >/dev/null
    fi
  else
    echo "ERROR: Cannot write to ${path} (insufficient permissions and sudo unavailable)" >&2
    return 1
  fi
}

if [[ "$GPU_PROFILE_ONLY" -eq 1 ]]; then
  if [[ "$CARD_EXPLICIT" -ne 1 || ! -r "$DPM_LEVEL_PATH" || ! -r "$PROFILE_MODE_PATH" ]]; then
    echo "ERROR: choose one explicit DRM card with readable AMD profile controls" >&2
    exit 2
  fi
  dev_dir="${DPM_LEVEL_PATH%/*}"
  if [[ ! -r "$dev_dir/vendor" || ! -r "$dev_dir/device" ]]; then
    echo "ERROR: $CARD is not the AMD Navi32 device selected for this Swift experiment" >&2
    exit 2
  fi
  vendor_id="$(tr -d '[:space:]' < "$dev_dir/vendor" | tr '[:upper:]' '[:lower:]')"
  device_id="$(tr -d '[:space:]' < "$dev_dir/device" | tr '[:upper:]' '[:lower:]')"
  if [[ "$vendor_id" != "0x1002" || "$device_id" != "0x747e" ]]; then
    echo "ERROR: $CARD is not the AMD Navi32 device selected for this Swift experiment" >&2
    exit 2
  fi
  table="$(<"$PROFILE_MODE_PATH")"
  orig_dpm="$(tr -d '[:space:]' < "$DPM_LEVEL_PATH")"
  mapfile -t originals < <(awk '/\*/ && $1 ~ /^[0-9]+$/ {print $1}' <<< "$table")
  mapfile -t computes < <(awk '$1 ~ /^[0-9]+$/ && $2 ~ /^COMPUTE(\*?:?|:?\*?)$/ {print $1}' <<< "$table")
  if [[ ${#originals[@]} -ne 1 || ${#computes[@]} -ne 1 || ! "$orig_dpm" =~ ^[a-z_]+$ ]]; then
    echo "ERROR: cannot identify a single active and COMPUTE mode and restorable DPM mode" >&2
    exit 2
  fi
  echo "GPU profile ${originals[0]} -> ${computes[0]} -> ${originals[0]} ($CARD)"
  echo "DPM $orig_dpm -> manual -> $orig_dpm"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    if [[ ${#CMD[@]} -gt 0 ]]; then printf 'Command:'; printf ' %q' "${CMD[@]}"; printf '\n'; fi
    exit 0
  fi
  if [[ ${#CMD[@]} -eq 0 ]]; then
    echo "ERROR: pass a Swift command after --" >&2
    exit 2
  fi
  GPU_DPM_MODIFIED=0
  GPU_PROFILE_MODIFIED=0
  restore_gpu_profile_only() {
    local rc=$? restored=0
    trap - EXIT INT TERM
    set +e
    if [[ "$GPU_PROFILE_MODIFIED" -eq 1 ]]; then
      if ! write_sysfs "$PROFILE_MODE_PATH" "${originals[0]}"; then
        echo "ERROR: failed to restore original GPU power profile" >&2
        restored=1
      fi
    fi
    if [[ "$GPU_DPM_MODIFIED" -eq 1 ]]; then
      if ! write_sysfs "$DPM_LEVEL_PATH" "$orig_dpm"; then
        echo "ERROR: failed to restore original GPU DPM setting" >&2
        restored=1
      fi
    fi
    if [[ "$rc" -eq 0 ]]; then rc="$restored"; fi
    exit "$rc"
  }
  trap restore_gpu_profile_only EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  write_sysfs "$DPM_LEVEL_PATH" "manual"
  GPU_DPM_MODIFIED=1
  write_sysfs "$PROFILE_MODE_PATH" "${computes[0]}"
  GPU_PROFILE_MODIFIED=1
  after="$(<"$PROFILE_MODE_PATH")"
  if ! awk -v id="${computes[0]}" '$1 == id && /\*/ {ok=1} END {exit !ok}' <<< "$after"; then
    echo "ERROR: COMPUTE profile did not become active" >&2
    exit 1
  fi
  "${CMD[@]}"
  exit $?
fi

restore_state() {
  local exit_code=$? restored=0
  trap - EXIT INT TERM
  set +e

  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run][trap] Restore ${PROFILE_MODE_PATH} -> ${ORIG_PROFILE_MODE:-0} (original)"
    echo "[dry-run][trap] Restore ${DPM_LEVEL_PATH} -> ${ORIG_DPM_LEVEL:-auto}"
    echo "[dry-run][trap] Restore /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference -> original EPP"
    exit "$exit_code"
  fi

  if [[ "$STATE_MODIFIED_PROFILE" -eq 1 && -e "$PROFILE_MODE_PATH" ]]; then
    if ! write_sysfs "$PROFILE_MODE_PATH" "${ORIG_PROFILE_MODE:-0}"; then
      echo "WARN: Failed to restore ${PROFILE_MODE_PATH} to ${ORIG_PROFILE_MODE:-0}" >&2
      restored=1
    fi
  fi

  if [[ "$STATE_MODIFIED_DPM" -eq 1 && -e "$DPM_LEVEL_PATH" ]]; then
    if ! write_sysfs "$DPM_LEVEL_PATH" "${ORIG_DPM_LEVEL:-auto}"; then
      echo "WARN: Failed to restore ${DPM_LEVEL_PATH} to ${ORIG_DPM_LEVEL:-auto}" >&2
      restored=1
    fi
  fi

  if [[ "$STATE_MODIFIED_EPP" -eq 1 ]]; then
    local epp_path orig_val
    for epp_path in "${!ORIG_EPP_MAP[@]}"; do
      orig_val="${ORIG_EPP_MAP[$epp_path]}"
      if [[ -e "$epp_path" && -n "$orig_val" ]]; then
        if ! write_sysfs "$epp_path" "$orig_val"; then
          echo "WARN: Failed to restore ${epp_path} to ${orig_val}" >&2
          restored=1
        fi
      fi
    done
  fi

  if [[ "$exit_code" -eq 0 ]]; then exit_code="$restored"; fi
  exit "$exit_code"
}

trap restore_state EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Target DRM card: ${CARD} (1050 mV undervolt left untouched; pp_od_clk_voltage NOT modified)"
  echo "[dry-run] Enable manual DPM + COMPUTE power profile (mode 5):"
  write_sysfs "$DPM_LEVEL_PATH" "manual"
  write_sysfs "$PROFILE_MODE_PATH" "5"
  echo "[dry-run] Switch amd_pstate EPP -> performance on /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference"
  if [[ ${#CMD[@]} -gt 0 ]]; then
    echo "[dry-run] Launch command: taskset -c ${CORES} nice -n ${NICE_VAL} ${CMD[*]}"
  else
    echo "[dry-run] Launch command template: taskset -c ${CORES} nice -n ${NICE_VAL} <command> [args...]"
  fi
  exit 0
fi

if [[ ${#CMD[@]} -eq 0 ]]; then
  echo "ERROR: No command specified. Pass a command after options or use --dry-run." >&2
  usage >&2
  exit 2
fi

# 1. Switch GPU power profile to COMPUTE (5) without touching 1050 mV undervolt (pp_od_clk_voltage)
if [[ -e "$DPM_LEVEL_PATH" && -e "$PROFILE_MODE_PATH" ]]; then
  ORIG_DPM_LEVEL="$(tr -d '[:space:]' < "$DPM_LEVEL_PATH" 2>/dev/null || echo "auto")"
  [[ -n "$ORIG_DPM_LEVEL" ]] || ORIG_DPM_LEVEL="auto"
  if [[ -r "$PROFILE_MODE_PATH" ]]; then
    mapfile -t _orig_profiles < <(awk '/\*/ && $1 ~ /^[0-9]+$/ {print $1}' < "$PROFILE_MODE_PATH" 2>/dev/null || true)
    if [[ ${#_orig_profiles[@]} -eq 1 ]]; then
      ORIG_PROFILE_MODE="${_orig_profiles[0]}"
    fi
  fi
  write_sysfs "$DPM_LEVEL_PATH" "manual"
  STATE_MODIFIED_DPM=1
  write_sysfs "$PROFILE_MODE_PATH" "5"
  STATE_MODIFIED_PROFILE=1
else
  echo "WARN: ${DPM_LEVEL_PATH} or ${PROFILE_MODE_PATH} not found; skipping GPU COMPUTE profile switch." >&2
fi

# 2. Switch amd_pstate EPP to performance (saving original per-CPU EPP)
shopt -s nullglob
EPP_PATHS=(/sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference)
shopt -u nullglob

if [[ ${#EPP_PATHS[@]} -gt 0 ]]; then
  for epp_path in "${EPP_PATHS[@]}"; do
    orig_epp_val="$(tr -d '[:space:]' < "$epp_path" 2>/dev/null || echo "balance_performance")"
    [[ -n "$orig_epp_val" ]] || orig_epp_val="balance_performance"
    write_sysfs "$epp_path" "performance"
    ORIG_EPP_MAP["$epp_path"]="$orig_epp_val"
    STATE_MODIFIED_EPP=1
  done
else
  echo "WARN: amd_pstate energy_performance_preference sysfs nodes not found; skipping EPP switch." >&2
fi

# 3. Execute workload pinned to single CCD with nice priority
if nice -n "$NICE_VAL" true 2>/dev/null; then
  taskset -c "$CORES" nice -n "$NICE_VAL" -- "${CMD[@]}"
else
  echo "WARN: Insufficient privileges for nice -n ${NICE_VAL}; running taskset -c ${CORES} without negative nice." >&2
  taskset -c "$CORES" -- "${CMD[@]}"
fi
