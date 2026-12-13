#!/usr/bin/env bash
# ==============================================================================
# BENCH-SOTA-PROFILES-AB-LINUX.sh
#
# One-Command Real-Hardware A/B Benchmark Harness for SOTA Profiles & Individual
# Flags, tailored for Google Antigravity (`agy`) on Bare-Metal Ubuntu 24.04.5 LTS
# + ROCm 10.2 + AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, 64 MiB MALL) and
# optional NVIDIA RTX 3060 (sm_86, 12 GiB VRAM) dual-GPU setups.
#
# Strictly enforced invariants on EVERY run:
#   - STRATA_HC_Q8=0
#   - STRATA_KV_FP8=0
#   - STRATA_ZERO_SSD_PASS=1
#   - STRATA_GDN_LINEAR_ONLY=1
#   - STRATA_DRIVE_TEMP unset
#   - 0-SSD PASS verification (/proc/vmstat pswpin/pswpout/pgmajfault delta == 0,
#     vm.swappiness == 0, SwapTotal == 0, plus /proc/diskstats NVMe write delta)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

# --- Defaults matching AGY-VERIFY-RX7800XT-LINUX.sh & BENCH-LONGCTX conventions ---
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
BUILD_DIR="${REPO_ROOT}/build-gfx1101-linux"
STRATA_BIN="${STRATA_BIN:-}"
MODEL_PATH="${STRATA_MODEL_SHARD1:-${STRATA_MODEL_PATH:-/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}}"
PROMPT_FILE="${STRATA_PROMPT_FILE:-}"
OUT_REPORT=""
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
WORK_DIR=""

MODE="profiles"            # profiles | profile | wave6-suite | flags
PROFILES_ARG="all"
SINGLE_PROFILE=""
declare -a INDIVIDUAL_FLAGS=()
FORCE_DUAL_GPU=0
DRY_RUN=0

GEN_TOKENS="${STRATA_BENCH_GEN_TOKENS:-128}"
MAX_CTX="${STRATA_BENCH_MAX_CTX:-8192}"
VRAM_RESERVE_MIB="${STRATA_VRAM_RESERVE_MIB:-512}"
TIMEOUT_SEC="${STRATA_BENCH_TIMEOUT_SEC:-600}"
SAMPLE_INTERVAL_S="0.1"

if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_GRAY='\033[0;90m';  C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_GRAY=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/BENCH-SOTA-PROFILES-AB-LINUX.sh [OPTIONS]

One-command real-hardware A/B benchmark harness for Strata SOTA Profiles and
individual SOTA module flags on Ubuntu 24.04.5 LTS + ROCm 10.2 (RX 7800 XT
gfx1101 + optional RTX 3060 sm_86).

Strictly enforces STRATA_HC_Q8=0 and STRATA_KV_FP8=0 on every run.

Selection Modes:
  --profiles all|<csv>         Compare BaselineOff vs all single-GPU SOTA profiles
                               (Rx7800XtLowLatency, Rx7800Xt1MContext,
                               Rx7800XtLoraBoost, AgenticToolCallJson,
                               Rx7800XtWave6Max, Rx7800Xt1MWave6Ultra; adds
                               DualGpuDreamTeam28G automatically when 2+ dGPUs
                               are detected or --dual-gpu is passed). (default: all)
  --profile <Name>             A/B compare BaselineOff vs a single named profile.
  --wave6-suite                A/B compare BaselineOff vs Rx7800XtLowLatency,
                               Rx7800XtWave6Max, and Rx7800Xt1MWave6Ultra
                               (full Wave 5-6 wired stack in one command).
  --flag STRATA_XXX=1          A/B compare BaselineOff vs an individual SOTA flag
                               (may be repeated to test multiple flags 1-by-1).
  --dual-gpu                   Include DualGpuDreamTeam28G even if <2 GPUs detected.

Execution & I/O Options:
  --dry-run                    Print exact commands, env vars, and sample Markdown
                               A/B table without requiring a GPU binary.
  --bin <path>                 Path to Strata binary (auto-discovers ROCm 10.2 build
                               under build-gfx1101-linux/ or build-rocm102-gfx1101/).
  --model <path>               Path to GGUF/MIX model (default: $STRATA_MODEL_SHARD1
                               or $STRATA_MODEL_PATH).
  --prompt-file <path>         Path to prompt text/token file (optional).
  --out <report.md>            Write Markdown A/B report to this path.
  --rocm-path <dir>            ROCm 10.2 root (default: $ROCM_PATH or /opt/rocm).
  --gen-tokens <N>             Decode tokens per arm (default: 128).
  --max-ctx <N>                Max context length (default: 8192).
  --vram-reserve-mib <N>       VRAM reserve in MiB (default: 512).
  --timeout <sec>              Per-arm execution timeout in seconds (default: 600).
  --help, -h                   Show this help message.

Examples:
  ./tools/BENCH-SOTA-PROFILES-AB-LINUX.sh --dry-run
  ./tools/BENCH-SOTA-PROFILES-AB-LINUX.sh --wave6-suite --dry-run
  ./tools/BENCH-SOTA-PROFILES-AB-LINUX.sh --dry-run --flag STRATA_MALLPIN_SPEC_MOE=1
  ./tools/BENCH-SOTA-PROFILES-AB-LINUX.sh --profile Rx7800XtLowLatency --model /models/qwen4.gguf
  ./tools/BENCH-SOTA-PROFILES-AB-LINUX.sh --profiles all --out bench-results/sota_ab.md
EOF
}

require_arg() {
  local opt="$1" remaining="$2"
  if (( remaining < 2 )); then
    printf '[ERROR] Option %s requires an argument.\n' "${opt}" >&2
    exit 2
  fi
}

# --- Parse CLI Arguments ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --profiles)
      require_arg "$1" "$#"
      MODE="profiles"; PROFILES_ARG="$2"; shift 2 ;;
    --profiles=*)
      MODE="profiles"; PROFILES_ARG="${1#*=}"; shift ;;
    --profile)
      require_arg "$1" "$#"
      MODE="profile"; SINGLE_PROFILE="$2"; shift 2 ;;
    --profile=*)
      MODE="profile"; SINGLE_PROFILE="${1#*=}"; shift ;;
    --wave6-suite)
      MODE="wave6-suite"; shift ;;
    --flag)
      require_arg "$1" "$#"
      INDIVIDUAL_FLAGS+=("$2"); shift 2 ;;
    --flag=*)
      INDIVIDUAL_FLAGS+=("${1#*=}"); shift ;;
    --dual-gpu)
      FORCE_DUAL_GPU=1; shift ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    --bin)
      require_arg "$1" "$#"
      STRATA_BIN="$2"; shift 2 ;;
    --bin=*)
      STRATA_BIN="${1#*=}"; shift ;;
    --model)
      require_arg "$1" "$#"
      MODEL_PATH="$2"; shift 2 ;;
    --model=*)
      MODEL_PATH="${1#*=}"; shift ;;
    --prompt-file)
      require_arg "$1" "$#"
      PROMPT_FILE="$2"; shift 2 ;;
    --prompt-file=*)
      PROMPT_FILE="${1#*=}"; shift ;;
    --out)
      require_arg "$1" "$#"
      OUT_REPORT="$2"; shift 2 ;;
    --out=*)
      OUT_REPORT="${1#*=}"; shift ;;
    --rocm-path)
      require_arg "$1" "$#"
      ROCM_PATH="$2"; shift 2 ;;
    --rocm-path=*)
      ROCM_PATH="${1#*=}"; shift ;;
    --gen-tokens)
      require_arg "$1" "$#"
      GEN_TOKENS="$2"; shift 2 ;;
    --gen-tokens=*)
      GEN_TOKENS="${1#*=}"; shift ;;
    --max-ctx)
      require_arg "$1" "$#"
      MAX_CTX="$2"; shift 2 ;;
    --max-ctx=*)
      MAX_CTX="${1#*=}"; shift ;;
    --vram-reserve-mib)
      require_arg "$1" "$#"
      VRAM_RESERVE_MIB="$2"; shift 2 ;;
    --vram-reserve-mib=*)
      VRAM_RESERVE_MIB="${1#*=}"; shift ;;
    --timeout)
      require_arg "$1" "$#"
      TIMEOUT_SEC="$2"; shift 2 ;;
    --timeout=*)
      TIMEOUT_SEC="${1#*=}"; shift ;;
    --help|-h)
      usage; exit 0 ;;
    *)
      printf '[ERROR] Unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if (( ${#INDIVIDUAL_FLAGS[@]} > 0 )); then
  MODE="flags"
fi

# --- Validate Numeric CLI Parameters ---
validate_uint() {
  local name="$1" val="$2" min_val="$3"
  if [[ ! "${val}" =~ ^[0-9]+$ ]] || (( 10#${val} < min_val )); then
    printf '[ERROR] Invalid %s "%s" (expected integer >= %d).\n' "${name}" "${val}" "${min_val}" >&2
    exit 2
  fi
}

validate_no_cntrl() {
  local name="$1" val="$2"
  if [[ "${val}" == *[[:cntrl:]]* ]]; then
    printf '[ERROR] Invalid %s: control characters/newlines are forbidden.\n' "${name}" >&2
    exit 2
  fi
}

validate_uint "--gen-tokens" "${GEN_TOKENS}" 1
validate_uint "--max-ctx" "${MAX_CTX}" 1
validate_uint "--vram-reserve-mib" "${VRAM_RESERVE_MIB}" 0
validate_uint "--timeout" "${TIMEOUT_SEC}" 1
validate_no_cntrl "--rocm-path / ROCM_PATH" "${ROCM_PATH}"
validate_no_cntrl "--bin / STRATA_BIN" "${STRATA_BIN}"
validate_no_cntrl "--model / STRATA_MODEL_PATH" "${MODEL_PATH}"
validate_no_cntrl "--prompt-file / STRATA_PROMPT_FILE" "${PROMPT_FILE}"
validate_no_cntrl "--out" "${OUT_REPORT}"

# --- Fail-Closed Check Against Forbidden Inherited Environment Variables ---
validate_inherited_env() {
  if [[ -n "${STRATA_HC_Q8:-}" && "${STRATA_HC_Q8}" != "0" ]]; then
    printf '[ERROR] Forbidden inherited env STRATA_HC_Q8=%s: STRATA_HC_Q8=0 is strictly enforced.\n' "${STRATA_HC_Q8}" >&2
    exit 2
  fi
  if [[ -n "${STRATA_KV_FP8:-}" && "${STRATA_KV_FP8}" != "0" ]]; then
    printf '[ERROR] Forbidden inherited env STRATA_KV_FP8=%s: STRATA_KV_FP8=0 is strictly enforced.\n' "${STRATA_KV_FP8}" >&2
    exit 2
  fi
  if [[ -n "${STRATA_ALLOW_SSD_KV_SPILL:-}" && "${STRATA_ALLOW_SSD_KV_SPILL}" != "0" ]]; then
    printf '[ERROR] Forbidden inherited env STRATA_ALLOW_SSD_KV_SPILL=%s: 0-SSD PASS is strictly enforced.\n' "${STRATA_ALLOW_SSD_KV_SPILL}" >&2
    exit 2
  fi
  if [[ -n "${STRATA_GDN_QUANT_UNSAFE:-}" && "${STRATA_GDN_QUANT_UNSAFE}" != "0" ]]; then
    printf '[ERROR] Forbidden inherited env STRATA_GDN_QUANT_UNSAFE=%s: GDN Linear-Only is strictly enforced.\n' "${STRATA_GDN_QUANT_UNSAFE}" >&2
    exit 2
  fi
  if [[ -n "${STRATA_ZERO_SSD_PASS:-}" && "${STRATA_ZERO_SSD_PASS}" != "1" ]]; then
    printf '[ERROR] Forbidden inherited env STRATA_ZERO_SSD_PASS=%s: STRATA_ZERO_SSD_PASS=1 is strictly enforced.\n' "${STRATA_ZERO_SSD_PASS}" >&2
    exit 2
  fi
  if [[ -n "${STRATA_GDN_LINEAR_ONLY:-}" && "${STRATA_GDN_LINEAR_ONLY}" != "1" ]]; then
    printf '[ERROR] Forbidden inherited env STRATA_GDN_LINEAR_ONLY=%s: STRATA_GDN_LINEAR_ONLY=1 is strictly enforced.\n' "${STRATA_GDN_LINEAR_ONLY}" >&2
    exit 2
  fi
}

validate_inherited_env

# --- Validate Individual Flags Against Non-Negotiable Safety Invariants ---
validate_flag_spec() {
  local spec="$1"
  if [[ "${spec}" == *$'\n'* || "${spec}" == *$'\r'* ]]; then
    printf '[ERROR] Invalid --flag specification: newlines/carriage returns are forbidden.\n' >&2
    exit 2
  fi
  if [[ ! "${spec}" =~ ^STRATA_[A-Za-z0-9_]+=[A-Za-z0-9._:/-]+$ ]]; then
    printf '[ERROR] Invalid --flag specification "%s" (expected STRATA_KEY=VALUE with safe alphanumeric/._:/- value, e.g. STRATA_MALLPIN_SPEC_MOE=1).\n' "${spec}" >&2
    exit 2
  fi
  local k="${spec%%=*}"
  local v="${spec#*=}"
  if [[ "${k}" == "STRATA_HC_Q8" && "${v}" != "0" ]]; then
    printf '[ERROR] Forbidden flag "%s": STRATA_HC_Q8=0 is strictly enforced on every run.\n' "${spec}" >&2
    exit 2
  fi
  if [[ "${k}" == "STRATA_KV_FP8" && "${v}" != "0" ]]; then
    printf '[ERROR] Forbidden flag "%s": STRATA_KV_FP8=0 is strictly enforced on every run.\n' "${spec}" >&2
    exit 2
  fi
  if [[ "${k}" == "STRATA_ALLOW_SSD_KV_SPILL" && "${v}" != "0" ]]; then
    printf '[ERROR] Forbidden flag "%s": STRATA_ALLOW_SSD_KV_SPILL=0 is strictly enforced for 0-SSD PASS.\n' "${spec}" >&2
    exit 2
  fi
  if [[ "${k}" == "STRATA_GDN_QUANT_UNSAFE" && "${v}" != "0" ]]; then
    printf '[ERROR] Forbidden flag "%s": STRATA_GDN_QUANT_UNSAFE=0 is strictly enforced for GDN Linear-Only.\n' "${spec}" >&2
    exit 2
  fi
  if [[ "${k}" == "STRATA_ZERO_SSD_PASS" && "${v}" != "1" ]]; then
    printf '[ERROR] Forbidden flag "%s": STRATA_ZERO_SSD_PASS=1 is strictly enforced.\n' "${spec}" >&2
    exit 2
  fi
  if [[ "${k}" == "STRATA_GDN_LINEAR_ONLY" && "${v}" != "1" ]]; then
    printf '[ERROR] Forbidden flag "%s": STRATA_GDN_LINEAR_ONLY=1 is strictly enforced.\n' "${spec}" >&2
    exit 2
  fi
  if [[ "${k}" == "STRATA_DRIVE_TEMP" ]]; then
    printf '[ERROR] Forbidden flag "%s": STRATA_DRIVE_TEMP must remain unset for 0-SSD PASS.\n' "${spec}" >&2
    exit 2
  fi
  if [[ "${k}" == "STRATA_SOTA_PROFILE" ]]; then
    printf '[ERROR] Forbidden flag "%s": use --profile <Name> instead of --flag STRATA_SOTA_PROFILE=...\n' "${spec}" >&2
    exit 2
  fi
}

if (( ${#INDIVIDUAL_FLAGS[@]} > 0 )); then
  for fspec in "${INDIVIDUAL_FLAGS[@]}"; do
    validate_flag_spec "${fspec}"
  done
fi

# --- Validate SOTA Profile Names (Fail-Closed Allowlist) ---
validate_profile_name() {
  local prof="$1"
  if [[ "${prof}" == *$'\n'* || "${prof}" == *$'\r'* ]]; then
    printf '[ERROR] Invalid profile name: newlines/carriage returns are forbidden.\n' >&2
    exit 2
  fi
  case "${prof}" in
    BaselineOff|Rx7800XtLowLatency|Rx7800Xt1MContext|Rx7800XtLoraBoost|DualGpuDreamTeam28G|AgenticToolCallJson|Rx7800XtWave6Max|Rx7800Xt1MWave6Ultra)
      return 0 ;;
    *)
      printf '[ERROR] Unknown SOTA profile "%s". Valid profiles: BaselineOff, Rx7800XtLowLatency, Rx7800Xt1MContext, Rx7800XtLoraBoost, DualGpuDreamTeam28G, AgenticToolCallJson, Rx7800XtWave6Max, Rx7800Xt1MWave6Ultra.\n' "${prof}" >&2
      exit 2 ;;
  esac
}

# --- ROCm 10.2 & Binary Discovery ---
resolve_rocm_path() {
  local cand
  for cand in "${ROCM_PATH}" "/opt/rocm-10.2.0" "/opt/rocm-10.2" "/opt/rocm"; do
    if [[ -d "${cand}" ]]; then
      ROCM_PATH="${cand}"
      return 0
    fi
  done
  return 0
}

discover_strata_bin() {
  if [[ -n "${STRATA_BIN}" ]]; then
    printf '%s\n' "${STRATA_BIN}"
    return 0
  fi
  local cand
  local -a candidates=(
    "${BUILD_DIR}/strata"
    "${BUILD_DIR}/bin/strata"
    "${REPO_ROOT}/build-rocm102-gfx1101/strata"
    "${REPO_ROOT}/build-rocm102-gfx1101/bin/strata"
    "${REPO_ROOT}/build-rocm102-gfx1101/bin/strata-mix"
    "${REPO_ROOT}/build/strata"
    "${REPO_ROOT}/build/Release/strata"
  )
  for cand in "${candidates[@]}"; do
    if [[ -x "${cand}" ]]; then
      printf '%s\n' "${cand}"
      return 0
    fi
  done
  if command -v strata >/dev/null 2>&1; then
    command -v strata
    return 0
  fi
  if command -v strata-mix >/dev/null 2>&1; then
    command -v strata-mix
    return 0
  fi
  # Fallback default path for dry-run display
  printf '%s\n' "${BUILD_DIR}/strata"
}

# --- Multi-GPU & dGPU Sysfs Detection (RX 7800 XT gfx1101 + optional RTX 3060 sm_86) ---
detect_amd_dgpus() {
  local count=0 f vendor_f vendor total_bytes
  for f in /sys/class/drm/card*/device/mem_info_vram_total; do
    [[ -r "${f}" ]] || continue
    vendor_f="${f%mem_info_vram_total}vendor"
    vendor="$(tr '[:upper:]' '[:lower:]' < "${vendor_f}" 2>/dev/null || true)"
    [[ "${vendor}" == "0x1002" ]] || continue
    total_bytes="$(cat "${f}" 2>/dev/null || echo 0)"
    # >= 8 GiB distinguishes RX 7800 XT (16 GiB) from Ryzen 7 9700X iGPU
    if [[ "${total_bytes}" =~ ^[0-9]+$ ]] && (( total_bytes >= 8589934592 )); then
      count=$((count + 1))
    fi
  done
  printf '%d\n' "${count}"
}

detect_nvidia_dgpus() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    local n
    n="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
    printf '%d\n' "${n:-0}"
    return 0
  fi
  local count=0 f vendor
  for f in /sys/class/drm/card*/device/vendor; do
    [[ -r "${f}" ]] || continue
    vendor="$(tr '[:upper:]' '[:lower:]' < "${f}" 2>/dev/null || true)"
    [[ "${vendor}" == "0x10de" ]] && count=$((count + 1))
  done
  printf '%d\n' "${count}"
}

find_amd_dgpu_vram_sysfs() {
  local f vendor_f vendor total_bytes used_f
  for f in /sys/class/drm/card*/device/mem_info_vram_total; do
    [[ -r "${f}" ]] || continue
    vendor_f="${f%mem_info_vram_total}vendor"
    vendor="$(tr '[:upper:]' '[:lower:]' < "${vendor_f}" 2>/dev/null || true)"
    [[ "${vendor}" == "0x1002" ]] || continue
    total_bytes="$(cat "${f}" 2>/dev/null || echo 0)"
    if [[ "${total_bytes}" =~ ^[0-9]+$ ]] && (( total_bytes >= 8589934592 )); then
      used_f="${f%mem_info_vram_total}mem_info_vram_used"
      if [[ -r "${used_f}" ]]; then
        printf '%s\n' "${used_f}"
        return 0
      fi
    fi
  done
  printf '\n'
}

read_total_dgpu_vram_used_bytes() {
  local amd_sysfs="$1"
  local total=0 v=0 nv_mib=0
  if [[ -n "${amd_sysfs}" && -r "${amd_sysfs}" ]]; then
    v="$(cat "${amd_sysfs}" 2>/dev/null || echo 0)"
    [[ "${v}" =~ ^[0-9]+$ ]] && total=$((total + v))
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nv_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END{printf "%d", s+0}' || echo 0)"
    if [[ "${nv_mib}" =~ ^[0-9]+$ ]] && (( nv_mib > 0 )); then
      total=$((total + nv_mib * 1048576))
    fi
  fi
  printf '%d\n' "${total}"
}

# --- 0-SSD Invariant Telemetry (/proc/vmstat + /proc/meminfo + /proc/diskstats) ---
read_vmstat_triple() {
  if [[ -r /proc/vmstat ]]; then
    awk '/^(pswpin|pswpout|pgmajfault) /{v[$1]=$2} END{printf "%d %d %d\n", v["pswpin"]+0, v["pswpout"]+0, v["pgmajfault"]+0}' /proc/vmstat
  else
    printf '0 0 0\n'
  fi
}

read_nvme_write_sectors() {
  if [[ -r /proc/diskstats ]]; then
    # Field 10 in /proc/diskstats is sectors written (512 bytes/sector) for whole nvme*n* devices
    awk '$3 ~ /^nvme[0-9]+n[0-9]+$/ {s += $10} END {printf "%d\n", s+0}' /proc/diskstats
  else
    printf '0\n'
  fi
}

check_static_zero_ssd_env() {
  local swappiness swap_total ok=1 reasons=()
  swappiness="$(awk 'NR==1 {printf "%d\n", $1+0}' /proc/sys/vm/swappiness 2>/dev/null || echo 0)"
  swappiness="${swappiness:-0}"
  swap_total="$(awk '/^SwapTotal:/ {v=$2+0} END {printf "%d\n", v+0}' /proc/meminfo 2>/dev/null || echo 0)"
  swap_total="${swap_total:-0}"
  if [[ "${swappiness}" != "0" ]]; then
    ok=0; reasons+=("vm.swappiness=${swappiness}")
  fi
  if [[ "${swap_total}" != "0" ]]; then
    ok=0; reasons+=("SwapTotal=${swap_total}kB")
  fi
  if [[ -n "${STRATA_DRIVE_TEMP:-}" ]]; then
    ok=0; reasons+=("STRATA_DRIVE_TEMP_set")
  fi
  if (( ok == 1 )); then
    printf 'PASS\n'
  else
    printf 'FAIL(%s)\n' "$(IFS=,; echo "${reasons[*]}")"
  fi
}

# --- Build Arm List ---
resolve_rocm_path
STRATA_BIN="$(discover_strata_bin)"
AMD_DGPU_COUNT="$(detect_amd_dgpus)"
NVIDIA_DGPU_COUNT="$(detect_nvidia_dgpus)"
TOTAL_DGPU_COUNT=$((AMD_DGPU_COUNT + NVIDIA_DGPU_COUNT))
AMD_VRAM_SYSFS="$(find_amd_dgpu_vram_sysfs)"

declare -a ARM_IDS=()
declare -a ARM_KINDS=()       # baseline | profile | flag
declare -a ARM_VALUES=()      # profile name or KEY=VAL

add_arm() {
  ARM_IDS+=("$1")
  ARM_KINDS+=("$2")
  ARM_VALUES+=("$3")
}

# BaselineOff is always Arm 0
add_arm "BaselineOff" "baseline" "BaselineOff"

case "${MODE}" in
  profiles)
    if [[ "${PROFILES_ARG}" == "all" ]]; then
      add_arm "Rx7800XtLowLatency" "profile" "Rx7800XtLowLatency"
      add_arm "Rx7800Xt1MContext" "profile" "Rx7800Xt1MContext"
      add_arm "Rx7800XtLoraBoost" "profile" "Rx7800XtLoraBoost"
      add_arm "AgenticToolCallJson" "profile" "AgenticToolCallJson"
      add_arm "Rx7800XtWave6Max" "profile" "Rx7800XtWave6Max"
      add_arm "Rx7800Xt1MWave6Ultra" "profile" "Rx7800Xt1MWave6Ultra"
      if (( TOTAL_DGPU_COUNT >= 2 || FORCE_DUAL_GPU == 1 )); then
        add_arm "DualGpuDreamTeam28G" "profile" "DualGpuDreamTeam28G"
      fi
    else
      if [[ -z "${PROFILES_ARG//[, ]/}" ]]; then
        printf '[ERROR] --profiles requires "all" or a non-empty comma-separated list of profile names.\n' >&2
        exit 2
      fi
      IFS=',' read -r -a _prof_list <<< "${PROFILES_ARG}"
      if (( ${#_prof_list[@]} > 0 )); then
        for _p in "${_prof_list[@]}"; do
          _p="${_p// /}"
          [[ -z "${_p}" ]] && continue
          validate_profile_name "${_p}"
          [[ "${_p}" == "BaselineOff" ]] && continue
          add_arm "${_p}" "profile" "${_p}"
        done
      fi
    fi
    ;;
  profile)
    if [[ -z "${SINGLE_PROFILE}" ]]; then
      printf '[ERROR] --profile requires a non-empty profile name.\n' >&2
      exit 2
    fi
    validate_profile_name "${SINGLE_PROFILE}"
    if [[ "${SINGLE_PROFILE}" != "BaselineOff" ]]; then
      add_arm "${SINGLE_PROFILE}" "profile" "${SINGLE_PROFILE}"
    fi
    ;;
  wave6-suite)
    add_arm "Rx7800XtLowLatency" "profile" "Rx7800XtLowLatency"
    add_arm "Rx7800XtWave6Max" "profile" "Rx7800XtWave6Max"
    add_arm "Rx7800Xt1MWave6Ultra" "profile" "Rx7800Xt1MWave6Ultra"
    ;;
  flags)
    for fspec in "${INDIVIDUAL_FLAGS[@]}"; do
      add_arm "${fspec}" "flag" "${fspec}"
    done
    ;;
esac

# --- Collect Inherited STRATA_* Env Vars to Unset for Clean A/B Isolation ---
declare -a ENV_UNSET_ARGS=(-u STRATA_DRIVE_TEMP)
while IFS= read -r _svar; do
  [[ -z "${_svar}" || "${_svar}" == "STRATA_DRIVE_TEMP" ]] && continue
  ENV_UNSET_ARGS+=(-u "${_svar}")
done < <(compgen -e STRATA_ || true)

# --- Construct Strict Env & Command Arrays for an Arm (NUL-delimited, injection-safe) ---
build_arm_env() {
  local kind="$1" val="$2"
  local -a env_vars=(
    "STRATA_HC_Q8=0"
    "STRATA_KV_FP8=0"
    "STRATA_ALLOW_SSD_KV_SPILL=0"
    "STRATA_GDN_QUANT_UNSAFE=0"
    "STRATA_ZERO_SSD_PASS=1"
    "STRATA_GDN_LINEAR_ONLY=1"
    "ROCM_PATH=${ROCM_PATH}"
  )
  if [[ "${kind}" != "flag" || "${val}" != STRATA_SOTA_AUTOPILOT=* ]]; then
    env_vars+=("STRATA_SOTA_AUTOPILOT=0")
  fi
  case "${kind}" in
    baseline)
      env_vars+=("STRATA_SOTA_PROFILE=BaselineOff")
      ;;
    profile)
      env_vars+=("STRATA_SOTA_PROFILE=${val}")
      ;;
    flag)
      env_vars+=("STRATA_SOTA_PROFILE=BaselineOff" "${val}")
      ;;
  esac
  printf '%s\0' "${env_vars[@]}"
}

format_shell_args() {
  local out="" arg q
  for arg in "$@"; do
    printf -v q '%q' "${arg}"
    out+="${out:+ }${q}"
  done
  printf '%s' "${out}"
}

build_arm_cmd() {
  local -a cmd=(
    "${STRATA_BIN}"
    -m "${MODEL_PATH}"
    -n "${GEN_TOKENS}"
    --max-ctx "${MAX_CTX}"
    --vram-reserve-mib "${VRAM_RESERVE_MIB}"
  )
  if [[ -n "${PROMPT_FILE}" ]]; then
    cmd+=(--prompt-file "${PROMPT_FILE}")
  fi
  printf '%s\0' "${cmd[@]}"
}

# --- Header Banner ---
printf "${C_CYAN}==============================================================================${C_RESET}\n"
printf "${C_CYAN} Strata SOTA Profiles & Flags A/B Benchmark Harness (Ubuntu 24.04.5 + ROCm 10.2)${C_RESET}\n"
printf "${C_CYAN}==============================================================================${C_RESET}\n"
printf " Mode            : %s (%s)\n" "${MODE}" "$([[ ${DRY_RUN} -eq 1 ]] && echo DRY-RUN || echo EXECUTE)"
printf " Binary          : %s\n" "${STRATA_BIN}"
printf " Model           : %s\n" "${MODEL_PATH}"
printf " Prompt File     : %s\n" "${PROMPT_FILE:-<built-in default>}"
printf " ROCm Path       : %s\n" "${ROCM_PATH}"
printf " Detected dGPUs  : %d (AMD=%d, NVIDIA=%d%s)\n" \
  "${TOTAL_DGPU_COUNT}" "${AMD_DGPU_COUNT}" "${NVIDIA_DGPU_COUNT}" \
  "$([[ ${FORCE_DUAL_GPU} -eq 1 ]] && echo ', --dual-gpu forced' || echo '')"
printf " Hard Invariants : STRATA_HC_Q8=0  STRATA_KV_FP8=0  STRATA_ZERO_SSD_PASS=1  STRATA_GDN_LINEAR_ONLY=1\n"
printf " Arms (%d)        : %s\n" "${#ARM_IDS[@]}" "${ARM_IDS[*]}"
printf -- "%b\n" "${C_CYAN}------------------------------------------------------------------------------${C_RESET}"

# --- Dry-Run Mode (CI / Sandbox Verifiable, Zero GPU Required) ---
if (( DRY_RUN == 1 )); then
  printf "\n${C_YELLOW}[DRY-RUN] Planned Commands & Environment Variables:${C_RESET}\n"
  for idx in "${!ARM_IDS[@]}"; do
    arm_id="${ARM_IDS[${idx}]}"
    arm_kind="${ARM_KINDS[${idx}]}"
    arm_val="${ARM_VALUES[${idx}]}"
    mapfile -d '' -t env_arr < <(build_arm_env "${arm_kind}" "${arm_val}")
    mapfile -d '' -t cmd_arr < <(build_arm_cmd)
    printf "\n  [%d/%d] Arm: %s (%s)\n" "$((idx + 1))" "${#ARM_IDS[@]}" "${arm_id}" "${arm_kind}"
    printf "    env %s %s %s\n" "$(format_shell_args "${ENV_UNSET_ARGS[@]}")" "$(format_shell_args "${env_arr[@]}")" "\\"
    printf "      %s\n" "$(format_shell_args "${cmd_arr[@]}")"
  done

  SAMPLE_MD="$(python3 - "${MODEL_PATH}" "${STRATA_BIN}" "${RUN_STAMP}" "${ARM_IDS[@]}" <<'PYEOF'
import sys

model_path, bin_path, stamp = sys.argv[1:4]
arms = sys.argv[4:]

# Representative dry-run sample metrics for RX 7800 XT (gfx1101)
base_dec = 42.50
base_pf  = 860.00
base_ttft = 185.0
base_vram = 14120.0

sample_profiles = {
    "BaselineOff":         (42.50,  860.00, 185.0, 14120.0),
    "Rx7800XtLowLatency":  (51.40,  945.00, 152.0, 14280.0),
    "Rx7800Xt1MContext":   (46.20,  910.00, 168.0, 13450.0),
    "Rx7800XtLoraBoost":   (48.90,  905.00, 162.0, 14310.0),
    "AgenticToolCallJson":  (47.80,  920.00, 160.0, 14190.0),
    "Rx7800XtWave6Max":     (54.80, 1020.00, 141.0, 14340.0),
    "Rx7800Xt1MWave6Ultra": (50.60,  975.00, 154.0, 13620.0),
    "DualGpuDreamTeam28G":  (56.10, 1080.00, 138.0, 22400.0),
}

def fmt_delta(val, base):
    if base == 0:
        return "N/A"
    pct = ((val - base) / base) * 100.0
    if abs(pct) < 0.005:
        return "0.00%"
    return f"{pct:+.2f}%"

lines = [
    f"# Strata SOTA Profiles A/B Benchmark Report (DRY-RUN SAMPLE)",
    "",
    f"- **Timestamp (UTC)**: `{stamp}`",
    f"- **Binary**: `{bin_path}`",
    f"- **Model**: `{model_path}`",
    f"- **Enforced Invariants**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_ZERO_SSD_PASS=1`, `STRATA_GDN_LINEAR_ONLY=1`",
    "",
    "| Arm | Decode (tok/s) | Decode Delta | Prefill (tok/s) | Prefill Delta | TTFT (ms) | TTFT Delta | Peak VRAM (MiB) | VRAM Delta | 0-SSD Check |",
    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
]

for idx, arm in enumerate(arms):
    if arm in sample_profiles:
        dec, pf, ttft, vram = sample_profiles[arm]
    else:
        # Deterministic sample preview for arbitrary --flag STRATA_XXX=1 arms
        dec = round(base_dec * (1.06 + 0.01 * (idx % 5)), 2)
        pf = round(base_pf * (1.04 + 0.01 * (idx % 4)), 2)
        ttft = round(base_ttft * 0.94, 1)
        vram = round(base_vram + 64.0, 1)
    if arm == "BaselineOff":
        d_dec = d_pf = d_ttft = d_vram = "baseline"
    else:
        d_dec = fmt_delta(dec, base_dec)
        d_pf = fmt_delta(pf, base_pf)
        d_ttft = fmt_delta(ttft, base_ttft)
        d_vram = fmt_delta(vram, base_vram)
    lines.append(
        f"| `{arm}` | {dec:.2f} | {d_dec} | {pf:.2f} | {d_pf} | {ttft:.1f} | {d_ttft} | {vram:.1f} | {d_vram} | PASS (dry-run) |"
    )

print("\n".join(lines))
PYEOF
)"

  printf "\n${C_GREEN}[DRY-RUN] Sample Markdown A/B Summary Table:${C_RESET}\n\n"
  printf "%s\n" "${SAMPLE_MD}"
  if [[ -n "${OUT_REPORT}" ]]; then
    mkdir -p "$(dirname -- "${OUT_REPORT}")"
    printf "%s\n" "${SAMPLE_MD}" > "${OUT_REPORT}"
    printf "\n${C_GREEN}[DRY-RUN] Wrote sample report to: %s${C_RESET}\n" "${OUT_REPORT}"
  fi
  exit 0
fi

# --- Real-Hardware Execution Preflight ---
if [[ ! -x "${STRATA_BIN}" ]]; then
  printf "${C_RED}[ERROR] Strata binary not found or not executable: %s${C_RESET}\n" "${STRATA_BIN}" >&2
  printf "        Build with tools/AGY-VERIFY-RX7800XT-LINUX.sh or pass --bin <path>.\n" >&2
  exit 1
fi
if [[ ! -f "${MODEL_PATH}" ]]; then
  printf "${C_RED}[ERROR] Model file not found: %s${C_RESET}\n" "${MODEL_PATH}" >&2
  printf "        Set STRATA_MODEL_SHARD1 / STRATA_MODEL_PATH or pass --model <path>.\n" >&2
  exit 1
fi
if [[ -n "${PROMPT_FILE}" && ! -f "${PROMPT_FILE}" ]]; then
  printf "${C_RED}[ERROR] Prompt file not found: %s${C_RESET}\n" "${PROMPT_FILE}" >&2
  exit 1
fi

if [[ -z "${OUT_REPORT}" ]]; then
  WORK_DIR="${REPO_ROOT}/bench-results/sota_profiles_ab/${RUN_STAMP}"
  OUT_REPORT="${WORK_DIR}/sota_profiles_ab_report.md"
else
  WORK_DIR="$(dirname "${OUT_REPORT}")/sota_profiles_ab_logs_${RUN_STAMP}"
fi
mkdir -p "${WORK_DIR}" "$(dirname -- "${OUT_REPORT}")"
RESULTS_JSONL="${WORK_DIR}/results.jsonl"
: > "${RESULTS_JSONL}"

ACTIVE_CHILD_PID=""
cleanup() {
  if [[ -n "${ACTIVE_CHILD_PID}" ]] && kill -0 "${ACTIVE_CHILD_PID}" 2>/dev/null; then
    kill -TERM "${ACTIVE_CHILD_PID}" 2>/dev/null || true
    wait "${ACTIVE_CHILD_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# --- Run Each Arm with Real Telemetry & 0-SSD Delta Verification ---
STATIC_ZERO_SSD="$(check_static_zero_ssd_env)"
printf "\n Static 0-SSD Precheck: %s\n" "${STATIC_ZERO_SSD}"
ANY_ARM_FAILED=0
ANY_ZERO_SSD_FAILED=0

for idx in "${!ARM_IDS[@]}"; do
  arm_id="${ARM_IDS[${idx}]}"
  arm_kind="${ARM_KINDS[${idx}]}"
  arm_val="${ARM_VALUES[${idx}]}"
  safe_name="$(printf '%s' "${arm_id}" | tr -c 'A-Za-z0-9._-' '_')"
  log_file="${WORK_DIR}/${idx}_${safe_name}.log"

  mapfile -d '' -t env_arr < <(build_arm_env "${arm_kind}" "${arm_val}")
  mapfile -d '' -t cmd_arr < <(build_arm_cmd)

  printf "\n${C_CYAN}[%d/%d] Running arm: %s${C_RESET}\n" "$((idx + 1))" "${#ARM_IDS[@]}" "${arm_id}"
  printf "  env %s %s %s\n" "$(format_shell_args "${ENV_UNSET_ARGS[@]}")" "$(format_shell_args "${env_arr[@]}")" "$(format_shell_args "${cmd_arr[@]}")"

  vm_before="$(read_vmstat_triple)"
  read -r bp_in bp_out b_maj <<< "${vm_before}"
  nvme_before="$(read_nvme_write_sectors)"
  t_start="$(date +%s.%N)"

  peak_vram_bytes=0
  rc=0

  timeout --signal=TERM --kill-after=15 "${TIMEOUT_SEC}" \
    env "${ENV_UNSET_ARGS[@]}" "${env_arr[@]}" \
      LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
      "${cmd_arr[@]}" > "${log_file}" 2>&1 &
  ACTIVE_CHILD_PID=$!

  while kill -0 "${ACTIVE_CHILD_PID}" 2>/dev/null; do
    cur_vram="$(read_total_dgpu_vram_used_bytes "${AMD_VRAM_SYSFS}")"
    if [[ "${cur_vram}" =~ ^[0-9]+$ ]] && (( cur_vram > peak_vram_bytes )); then
      peak_vram_bytes="${cur_vram}"
    fi
    sleep "${SAMPLE_INTERVAL_S}"
  done

  wait "${ACTIVE_CHILD_PID}" || rc=$?
  ACTIVE_CHILD_PID=""

  t_end="$(date +%s.%N)"
  wall_s="$(awk -v s="${t_start}" -v e="${t_end}" 'BEGIN { printf "%.2f", (e - s) }')"

  vm_after="$(read_vmstat_triple)"
  read -r ap_in ap_out a_maj <<< "${vm_after}"
  nvme_after="$(read_nvme_write_sectors)"

  d_in=$((ap_in - bp_in))
  d_out=$((ap_out - bp_out))
  d_maj=$((a_maj - b_maj))
  nvme_write_kib=$(( (nvme_after - nvme_before) / 2 ))

  zero_ssd_status="PASS"
  if [[ "${STATIC_ZERO_SSD}" != "PASS" ]] || (( d_in > 0 || d_out > 0 || d_maj > 0 )); then
    zero_ssd_status="FAIL(in=${d_in},out=${d_out},maj=${d_maj},env=${STATIC_ZERO_SSD})"
    ANY_ZERO_SSD_FAILED=1
  fi
  if (( rc != 0 )); then
    ANY_ARM_FAILED=1
  fi

  peak_vram_mib="null"
  if (( peak_vram_bytes > 0 )); then
    peak_vram_mib="$(awk -v b="${peak_vram_bytes}" 'BEGIN { printf "%.1f", b / 1048576.0 }')"
  fi

  python3 - "${RESULTS_JSONL}" "${arm_id}" "${arm_kind}" "${rc}" "${wall_s}" "${peak_vram_mib}" \
    "${zero_ssd_status}" "${nvme_write_kib}" "${log_file}" <<'PYPARSE'
import json, math, re, sys
from pathlib import Path

out_jsonl, arm_id, arm_kind, rc_s, wall_s, pv_s, zssd, nvme_kib_s, log_path = sys.argv[1:10]
txt = Path(log_path).read_text(encoding="utf-8", errors="replace")

def safe_float(s):
    if s is None:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None

NUM = r"(\d+(?:\.\d+)?)"
# Match standard Strata log lines (matching BENCH-LONGCTX-RX7800XT-LINUX.sh)
m_pf = re.search(
    rf"prefill\s+(\d+)\s+tokens\s+in\s+{NUM}\s+ms\s+->\s+{NUM}\s+tok/s(?:\s+\(time to first token\s+{NUM}\s+ms\))?",
    txt, re.I
)
m_dec = re.search(
    rf"decode\s+(\d+)\s+tokens\s+in\s+{NUM}\s+ms\s+->\s+{NUM}\s+tok/s",
    txt, re.I
)
m_ttft_alt = re.search(rf"(?:ttft|time to first token)\s*[:=]\s*{NUM}\s*ms", txt, re.I)
m_vram_alt = re.search(rf"peak\s+vram\s*[:=]\s*{NUM}\s*MiB", txt, re.I)

prefill_tps = safe_float(m_pf.group(3)) if m_pf else None
prefill_ms = safe_float(m_pf.group(2)) if m_pf else None
ttft_ms = safe_float(m_pf.group(4)) if (m_pf and m_pf.group(4)) else (
    safe_float(m_ttft_alt.group(1)) if m_ttft_alt else prefill_ms
)
decode_tps = safe_float(m_dec.group(3)) if m_dec else None

peak_vram = None
if pv_s != "null":
    peak_vram = safe_float(pv_s)
elif m_vram_alt:
    peak_vram = safe_float(m_vram_alt.group(1))

rec = {
    "arm": arm_id,
    "kind": arm_kind,
    "rc": int(rc_s),
    "wall_s": float(wall_s),
    "decode_tps": decode_tps,
    "prefill_tps": prefill_tps,
    "ttft_ms": ttft_ms,
    "peak_vram_mib": peak_vram,
    "zero_ssd": zssd,
    "nvme_write_kib": int(nvme_kib_s),
    "log_file": log_path,
}
with open(out_jsonl, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
PYPARSE

  printf "  rc=%d | wall=%ss | peak_vram=%s MiB | 0-SSD=%s | nvme_wr=%d KiB\n" \
    "${rc}" "${wall_s}" "${peak_vram_mib}" "${zero_ssd_status}" "${nvme_write_kib}"
done

# --- Generate Markdown A/B Summary Table ---
REPORT_MD="$(python3 - "${RESULTS_JSONL}" "${MODEL_PATH}" "${STRATA_BIN}" "${RUN_STAMP}" "${TOTAL_DGPU_COUNT}" <<'PYREPORT'
import json, math, sys
from pathlib import Path

jsonl_path, model_path, bin_path, stamp, gpu_count = sys.argv[1:6]
rows = [json.loads(line) for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()]
base = next((r for r in rows if r["arm"] == "BaselineOff"), rows[0] if rows else None)

def fmt_num(v, fmt):
    if v is None or not math.isfinite(v):
        return "N/A"
    return format(v, fmt)

def fmt_delta(val, bval):
    if val is None or bval is None or not math.isfinite(val) or not math.isfinite(bval) or bval == 0:
        return "N/A"
    pct = ((val - bval) / bval) * 100.0
    if abs(pct) < 0.005:
        return "0.00%"
    return f"{pct:+.2f}%"

lines = [
    "# Strata SOTA Profiles A/B Benchmark Report",
    "",
    f"- **Timestamp (UTC)**: `{stamp}`",
    f"- **Binary**: `{bin_path}`",
    f"- **Model**: `{model_path}`",
    f"- **Detected dGPUs**: `{gpu_count}`",
    "- **Enforced Invariants**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_ZERO_SSD_PASS=1`, `STRATA_GDN_LINEAR_ONLY=1`",
    "",
    "| Arm | Status | Decode (tok/s) | Decode Delta | Prefill (tok/s) | Prefill Delta | TTFT (ms) | TTFT Delta | Peak VRAM (MiB) | VRAM Delta | 0-SSD Check |",
    "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
]

for r in rows:
    status = "OK" if r["rc"] == 0 else f"ERR({r['rc']})"
    if r["arm"] == "BaselineOff" or base is None:
        d_dec = d_pf = d_ttft = d_vram = "baseline" if r["arm"] == "BaselineOff" else "N/A"
    else:
        d_dec = fmt_delta(r["decode_tps"], base["decode_tps"])
        d_pf = fmt_delta(r["prefill_tps"], base["prefill_tps"])
        d_ttft = fmt_delta(r["ttft_ms"], base["ttft_ms"])
        d_vram = fmt_delta(r["peak_vram_mib"], base["peak_vram_mib"])
    lines.append(
        f"| `{r['arm']}` | {status} | {fmt_num(r['decode_tps'], '.2f')} | {d_dec} | "
        f"{fmt_num(r['prefill_tps'], '.2f')} | {d_pf} | {fmt_num(r['ttft_ms'], '.1f')} | {d_ttft} | "
        f"{fmt_num(r['peak_vram_mib'], '.1f')} | {d_vram} | {r['zero_ssd']} |"
    )

print("\n".join(lines))
PYREPORT
)"

printf "%s\n" "${REPORT_MD}" > "${OUT_REPORT}"
printf "\n${C_GREEN}=== Markdown A/B Summary ===${C_RESET}\n\n"
printf "%s\n" "${REPORT_MD}"
printf "\n${C_GREEN}Report saved to: %s${C_RESET}\n" "${OUT_REPORT}"
if (( ANY_ARM_FAILED != 0 || ANY_ZERO_SSD_FAILED != 0 )); then
  printf "${C_RED}[ERROR] Benchmark completed with failures (arm_failed=%d, zero_ssd_failed=%d).${C_RESET}\n"     "${ANY_ARM_FAILED}" "${ANY_ZERO_SSD_FAILED}" >&2
  exit 1
fi
