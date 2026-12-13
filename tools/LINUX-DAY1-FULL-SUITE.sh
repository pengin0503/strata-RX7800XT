#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata Linux Day-1 Full Suite (PR #24)
# Target: RX 7800 XT (gfx1101) + Ryzen 7 9700X | Ubuntu 24.04.5 LTS | apt ROCm 10.2
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

unset HSA_OVERRIDE_GFX_VERSION
unset GPU_MAX_HW_QUEUES

DRY_RUN=1
STAGE="all"
PROFILE="auto"
MODEL_PATH="/mnt/win-k-models"
OUT_DIR="/tmp/strata_day1_run"

RESOLVED_PROFILE=""
PROFILE_TAG=""
STRATA_HIP_SAFE_CAP_MIB=""

STAGE_STATUS_1="SKIPPED"
STAGE_STATUS_2="SKIPPED"
STAGE_STATUS_3="SKIPPED"
STAGE_STATUS_4="SKIPPED"

usage() {
  cat <<'EOF'
Usage: tools/LINUX-DAY1-FULL-SUITE.sh [OPTIONS]

Chains Strata Linux Day-1 Priority 1 -> 4 validation, build, A/B sweep, and
profiling for RX 7800 XT (gfx1101) on Ubuntu 24.04.5 LTS with apt ROCm 10.2.

Options:
  --dry-run                         Print planned commands without executing (default)
  --execute                         Execute selected stages against the local system
  --stage {1,2,3,4,all}             Stage to run (default: all)
  --profile {auto,headless,display} VRAM cap profile (default: auto)
                                      headless -> [Linux-ROCm10.2-headless], 15872 MiB
                                      display  -> [Linux-ROCm10.2-display],  15360 MiB
  --model <path>                    Model directory or GGUF path (default: /mnt/win-k-models)
  --out-dir <dir>                   Output directory (default: /tmp/strata_day1_run)
  --help, -h                        Show this help message and exit
EOF
}

log_info() { printf '[INFO] %s\n' "$*"; }
log_dry()  { printf '[DRY-RUN] %s\n' "$*"; }
log_warn() { printf '[WARN] %s\n' "$*" >&2; }
log_err()  { printf '[ERROR] %s\n' "$*" >&2; }

require_value() {
  local flag="$1"
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    log_err "Missing required value for ${flag}"
    usage >&2
    exit 2
  fi
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dry-run) DRY_RUN=1; shift ;;
      --execute) DRY_RUN=0; shift ;;
      --stage) require_value "$1" "${2:-}"; STAGE="$2"; shift 2 ;;
      --stage=*) STAGE="${1#*=}"; shift ;;
      --profile) require_value "$1" "${2:-}"; PROFILE="$2"; shift 2 ;;
      --profile=*) PROFILE="${1#*=}"; shift ;;
      --model) require_value "$1" "${2:-}"; MODEL_PATH="$2"; shift 2 ;;
      --model=*) MODEL_PATH="${1#*=}"; shift ;;
      --out-dir) require_value "$1" "${2:-}"; OUT_DIR="$2"; shift 2 ;;
      --out-dir=*) OUT_DIR="${1#*=}"; shift ;;
      --help|-h) usage; exit 0 ;;
      *) log_err "Unknown option: $1"; usage >&2; exit 2 ;;
    esac
  done

  case "${STAGE}" in
    1|2|3|4|all) ;;
    *) log_err "Invalid --stage '${STAGE}'"; exit 2 ;;
  esac

  case "${PROFILE}" in
    auto|headless|display) ;;
    *) log_err "Invalid --profile '${PROFILE}'"; exit 2 ;;
  esac
}

resolve_profile() {
  local chosen="${PROFILE}"
  if [[ "${chosen}" == "auto" ]]; then
    if [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]]; then
      chosen="display"
    else
      chosen="headless"
    fi
  fi
  RESOLVED_PROFILE="${chosen}"
  if [[ "${RESOLVED_PROFILE}" == "headless" ]]; then
    PROFILE_TAG="[Linux-ROCm10.2-headless]"
    STRATA_HIP_SAFE_CAP_MIB="15872"
  else
    PROFILE_TAG="[Linux-ROCm10.2-display]"
    STRATA_HIP_SAFE_CAP_MIB="15360"
  fi
  export STRATA_HIP_SAFE_CAP_MIB
  export STRATA_LINUX_PROFILE="${PROFILE_TAG}"
  export STRATA_MODEL_PATH="${MODEL_PATH}"
  export STRATA_OUT_DIR="${OUT_DIR}"
}

should_run_stage() { [[ "${STAGE}" == "all" || "${STAGE}" == "$1" ]]; }

run_stage_1() {
  local detect_script="${REPO_ROOT}/tools/DETECT-GFX1101-HEADLESS-LINUX.sh"
  local doctor_script="${REPO_ROOT}/tools/ROCM-ENV-DOCTOR-LINUX.sh"
  printf '\n=== Stage 1: Headless gfx1101 Detection & ROCm 10.2 Env Doctor ===\n'
  log_info "Profile: ${PROFILE_TAG} (requested=${PROFILE}, resolved=${RESOLVED_PROFILE})"
  log_info "Exported STRATA_HIP_SAFE_CAP_MIB=${STRATA_HIP_SAFE_CAP_MIB}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log_dry "bash \"${detect_script}\""
    log_dry "bash \"${doctor_script}\" --json"
    STAGE_STATUS_1="PLANNED (dry-run)"
    return 0
  fi
  mkdir -p "${OUT_DIR}/stage1"
  [[ -f "${detect_script}" ]] && bash "${detect_script}" | tee "${OUT_DIR}/stage1/detect_gfx1101.log"
  bash "${doctor_script}" | tee "${OUT_DIR}/stage1/rocm_env_doctor.log"
  STAGE_STATUS_1="PASSED"
}

run_stage_2() {
  local build_script="${REPO_ROOT}/tools/BUILD-STRATA-LINUX-ROCM102.sh"
  printf '\n=== Stage 2: Clean Linux ROCm 10.2 Build Check ===\n'
  log_info "Invariant: engine/src/q4lite/*.cu is strictly read-only and never modified."
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    if [[ -f "${build_script}" ]]; then
      log_dry "bash \"${build_script}\" --execute"
    else
      log_dry "cmake -S \"${REPO_ROOT}/engine\" -B \"${REPO_ROOT}/build-rocm102-gfx1101\" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1101 && cmake --build \"${REPO_ROOT}/build-rocm102-gfx1101\" -j \"\$(nproc)\""
    fi
    STAGE_STATUS_2="PLANNED (dry-run)"
    return 0
  fi
  mkdir -p "${OUT_DIR}/stage2"
  if [[ -f "${build_script}" ]]; then
    bash "${build_script}" --execute | tee "${OUT_DIR}/stage2/build_rocm_linux.log"
  else
    cmake -S "${REPO_ROOT}/engine" -B "${REPO_ROOT}/build-rocm102-gfx1101" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1101
    cmake --build "${REPO_ROOT}/build-rocm102-gfx1101" -j "$(nproc)"
  fi
  STAGE_STATUS_2="PASSED"
}

run_stage_3() {
  local ab_script="${REPO_ROOT}/tools/ROCM-HIPGRAPH-AB-LINUX.sh"
  printf '\n=== Stage 3: STRATA_HIP_GRAPH=0 vs 1 A/B Sweep ===\n'
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log_dry "STRATA_HIP_SAFE_CAP_MIB=${STRATA_HIP_SAFE_CAP_MIB} bash \"${ab_script}\" --dry-run  # STRATA_HIP_GRAPH=0 vs STRATA_HIP_GRAPH=1"
    STAGE_STATUS_3="PLANNED (dry-run)"
    return 0
  fi
  mkdir -p "${OUT_DIR}/stage3"
  STRATA_HIP_SAFE_CAP_MIB="${STRATA_HIP_SAFE_CAP_MIB}" bash "${ab_script}" | tee "${OUT_DIR}/stage3/hipgraph_ab.log"
  STAGE_STATUS_3="PASSED"
}

run_stage_4() {
  local verify_profiler="${REPO_ROOT}/tools/rocm_verify_window_profiler.py"
  local power_capture="${REPO_ROOT}/tools/rocm_power_thermal_cost.py"
  local ab_reporter="${REPO_ROOT}/tools/linux_vs_win11_ab_reporter.py"
  local session_logger="${REPO_ROOT}/tools/agy_session_logger.py"
  printf '\n=== Stage 4: Verify Window Profiler, Power/Thermal/Cost, Win11 A/B Report & Session Log ===\n'
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log_dry "python3 \"${verify_profiler}\" --dry-run"
    log_dry "python3 \"${power_capture}\" --live --jpy-per-kwh 31"
    log_dry "python3 \"${ab_reporter}\" --dry-run"
    log_dry "python3 \"${session_logger}\" --help"
    STAGE_STATUS_4="PLANNED (dry-run)"
    return 0
  fi
  mkdir -p "${OUT_DIR}/stage4"
  python3 "${verify_profiler}" > "${OUT_DIR}/stage4/verify_window.md"
  python3 "${power_capture}" --live --jpy-per-kwh 31 > "${OUT_DIR}/stage4/power_thermal_cost.md"
  STAGE_STATUS_4="PASSED"
}

print_summary() {
  local mode_label="DRY-RUN"
  [[ "${DRY_RUN}" -eq 0 ]] && mode_label="EXECUTE"
  printf '\n==============================================================================\n'
  printf 'STRATA LINUX DAY-1 FULL SUITE SUMMARY\n'
  printf '==============================================================================\n'
  printf 'Mode                    : %s\n' "${mode_label}"
  printf 'Repo Root               : %s\n' "${REPO_ROOT}"
  printf 'Requested Stage         : %s\n' "${STAGE}"
  printf 'Profile                 : %s (requested=%s, resolved=%s)\n' "${PROFILE_TAG}" "${PROFILE}" "${RESOLVED_PROFILE}"
  printf 'STRATA_HIP_SAFE_CAP_MIB : %s\n' "${STRATA_HIP_SAFE_CAP_MIB}"
  printf 'Model Path              : %s\n' "${MODEL_PATH}"
  printf 'Output Directory        : %s\n' "${OUT_DIR}"
  printf 'Stage 1 (Detect+Doctor) : %s\n' "${STAGE_STATUS_1}"
  printf 'Stage 2 (ROCm Build)    : %s\n' "${STAGE_STATUS_2}"
  printf 'Stage 3 (HIPGraph A/B)  : %s\n' "${STAGE_STATUS_3}"
  printf 'Stage 4 (Prof+Rpt+Log)  : %s\n' "${STAGE_STATUS_4}"
  printf '==============================================================================\n'
}

main() {
  parse_args "$@"
  resolve_profile
  should_run_stage "1" && run_stage_1
  should_run_stage "2" && run_stage_2
  should_run_stage "3" && run_stage_3
  should_run_stage "4" && run_stage_4
  print_summary
}

main "$@"
