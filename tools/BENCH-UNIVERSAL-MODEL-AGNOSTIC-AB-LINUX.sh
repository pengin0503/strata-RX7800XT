#!/usr/bin/env bash
# ==============================================================================
# BENCH-UNIVERSAL-MODEL-AGNOSTIC-AB-LINUX.sh
#
# Standalone Executable `agy` A/B Benchmark Harness for 100% Model-Agnostic
# Universal Profiles on Ubuntu 24.04.5 LTS + ROCm 10.2.
#
# Works on ANY future Dense, MoE, or Hybrid GGUF model (AMD Radeon RX 7800 XT
# gfx1101 16 GiB VRAM / 64 MiB MALL single-GPU, plus optional NVIDIA RTX 3060
# sm_86 12 GiB VRAM for 28 GiB Dual-GPU mode via --dual-gpu).
#
# 100% Model-Agnostic Guarantee (aligned with sota_universal_profile_bridge.hpp):
#   - UniversalFast (14 modules) and UniversalLongCtx (8 modules) apply ONLY
#     architecture-independent hardware, scheduler, prefix-cache, KV-cache,
#     attention, and draftless speculative flags across Waves 1-8.
#   - ZERO MoE, GDN, MLA/NSA, Softcap, PLE, or LoRA-specific optimization flags.
#
# Strictly Enforced Safety Invariants on EVERY Arm:
#   - STRATA_HC_Q8=0
#   - STRATA_KV_FP8=0
#   - STRATA_ZERO_SSD_PASS=1
#   - STRATA_GDN_LINEAR_ONLY=1
#   - STRATA_ALLOW_SSD_KV_SPILL=0
#   - STRATA_GDN_QUANT_UNSAFE=0
#   - env -u STRATA_DRIVE_TEMP
#   - 0-SSD PASS verification (/proc/vmstat pswpin/pswpout delta == 0,
#     SwapTotal == 0, sampled workload VmSwap == 0; major faults and writes diagnostic)
#     STRATA_BENCH_SWAP_PSS=1 additionally samples SwapPss (page-table walks; diagnostic runs only).
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

# --- Defaults ---
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
BUILD_DIR="${REPO_ROOT}/build-gfx1101-linux"
STRATA_BIN="${STRATA_BIN:-}"
MODEL_PATH="${STRATA_MODEL_SHARD1:-${STRATA_MODEL_PATH:-/models/universal-model.gguf}}"
PROMPT_FILE="${STRATA_PROMPT_FILE:-}"
OUT_REPORT=""
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
WORK_DIR=""

PROFILES_ARG="all"
PROFILES_EXPLICIT=0
declare -a EXTRA_FLAGS=()
DUAL_GPU_MODE=0
DRY_RUN=0

GEN_TOKENS="${STRATA_BENCH_GEN_TOKENS:-128}"
MAX_CTX="${STRATA_BENCH_MAX_CTX:-8192}"
VRAM_RESERVE_MIB="${STRATA_VRAM_RESERVE_MIB:-512}"
TIMEOUT_SEC="${STRATA_BENCH_TIMEOUT_SEC:-600}"
SAMPLE_INTERVAL_S="0.1"
CHECK_SWAP_PSS="${STRATA_BENCH_SWAP_PSS:-0}"
[[ "$CHECK_SWAP_PSS" == 0 || "$CHECK_SWAP_PSS" == 1 ]] || { echo "STRATA_BENCH_SWAP_PSS must be 0 or 1" >&2; exit 1; }

if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_GRAY='\033[0;90m';  C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_GRAY=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/BENCH-UNIVERSAL-MODEL-AGNOSTIC-AB-LINUX.sh [OPTIONS]

Standalone executable `agy` A/B benchmark harness for 100% Model-Agnostic
Universal Profiles (Dense / MoE / Hybrid GGUF models) on Ubuntu 24.04.5 LTS
+ ROCm 10.2 (RX 7800 XT 16 GiB single-GPU or RX 7800 XT + RTX 3060 28 GiB).

Strictly enforces on EVERY run:
  STRATA_HC_Q8=0  STRATA_KV_FP8=0  STRATA_ZERO_SSD_PASS=1
  STRATA_GDN_LINEAR_ONLY=1  STRATA_ALLOW_SSD_KV_SPILL=0
  STRATA_GDN_QUANT_UNSAFE=0  (and unsets STRATA_DRIVE_TEMP)

Profile & Flag Options:
  --profiles <csv>             Comma-separated universal profiles to benchmark:
                               BaselineOff, UniversalFast, UniversalLongCtx, or
                               all (default: all). BaselineOff is always Arm 0.
  --dual-gpu                   Enable RX 7800 XT + RTX 3060 28 GiB dual-GPU mode
                               (adds STRATA_HETERO_ZEROBUBBLE=1 to non-baseline
                               universal arms).
  --flag KEY=VAL               Repeatable STRATA_* flag. When used without
                               --profiles, benchmarks BaselineOff vs each flag
                               1-by-1; when combined with --profiles, appends
                               the flag(s) to non-baseline profile arms.

Execution & I/O Options:
  --dry-run                    Print exact commands, env tables, and sample
                               Markdown A/B table without requiring a GPU binary.
  --bin <path>                 Path to Strata binary (auto-discovers ROCm 10.2
                               build under build-gfx1101-linux/ or PATH).
                               Adapters must exec the measured binary and set
                               REAL_BIN to its path in the caller's environment.
  STRATA_BENCH_SWAP_PSS=1      Optional diagnostic: sample SwapPss too; can
                               perturb timing. VmSwap is always sampled.
  --model <path>               Path to any GGUF model (Dense / MoE / Hybrid).
  --prompt-file <path>         Path to prompt text/token file (optional).
  --gen-tokens <N>             Decode tokens per arm (default: 128).
  --max-ctx <N>                Max context length (default: 8192).
  --vram-reserve-mib <N>       VRAM reserve in MiB (default: 512).
  --timeout <N>                Per-arm execution timeout in seconds (default: 600).
  --output <md_path>           Write Markdown A/B comparison table to this path
                               (alias: --out <md_path>).
  --rocm-path <dir>            ROCm 10.2 root (default: $ROCM_PATH or /opt/rocm).
  --help, -h                   Show this help message.

Examples:
  ./tools/BENCH-UNIVERSAL-MODEL-AGNOSTIC-AB-LINUX.sh --dry-run
  ./tools/BENCH-UNIVERSAL-MODEL-AGNOSTIC-AB-LINUX.sh --dual-gpu --dry-run
  ./tools/BENCH-UNIVERSAL-MODEL-AGNOSTIC-AB-LINUX.sh --profiles UniversalFast,UniversalLongCtx --model /models/any.gguf --output bench-results/universal_ab.md
  ./tools/BENCH-UNIVERSAL-MODEL-AGNOSTIC-AB-LINUX.sh --dry-run --flag STRATA_ADAPTIVE_ATTN_AUTOTUNE=1 --flag STRATA_UNIFIED_MAX_FLATGEMM=1
EOF
}

require_arg() {
  local opt="$1" remaining="$2"
  if (( remaining < 2 )); then
    printf '[ERROR] Option %s requires an argument.\n' "${opt}" >&2
    exit 2
  fi
}

reject_control_chars() {
  local label="$1" val="$2"
  if [[ "${val}" == *$'\n'* || "${val}" == *$'\r'* || "${val}" =~ [[:cntrl:]] ]]; then
    printf '[ERROR] Invalid %s: control characters / newlines are forbidden.\n' "${label}" >&2
    exit 2
  fi
}

# --- Parse CLI Arguments ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --profiles)
      require_arg "$1" "$#"
      PROFILES_ARG="$2"; PROFILES_EXPLICIT=1; shift 2 ;;
    --profiles=*)
      PROFILES_ARG="${1#*=}"; PROFILES_EXPLICIT=1; shift ;;
    --dual-gpu)
      DUAL_GPU_MODE=1; shift ;;
    --flag)
      require_arg "$1" "$#"
      EXTRA_FLAGS+=("$2"); shift 2 ;;
    --flag=*)
      EXTRA_FLAGS+=("${1#*=}"); shift ;;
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
    --output|--out)
      require_arg "$1" "$#"
      OUT_REPORT="$2"; shift 2 ;;
    --output=*|--out=*)
      OUT_REPORT="${1#*=}"; shift ;;
    --rocm-path)
      require_arg "$1" "$#"
      ROCM_PATH="$2"; shift 2 ;;
    --rocm-path=*)
      ROCM_PATH="${1#*=}"; shift ;;
    --help|-h)
      usage; exit 0 ;;
    *)
      printf '[ERROR] Unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2 ;;
  esac
done

# --- Validate String & Numeric CLI Parameters ---
reject_control_chars "--profiles" "${PROFILES_ARG}"
reject_control_chars "--bin" "${STRATA_BIN}"
reject_control_chars "--model" "${MODEL_PATH}"
reject_control_chars "--prompt-file" "${PROMPT_FILE}"
reject_control_chars "--output" "${OUT_REPORT}"
reject_control_chars "--rocm-path" "${ROCM_PATH}"

validate_uint() {
  local name="$1" val="$2" min_val="$3"
  if [[ ! "${val}" =~ ^[0-9]+$ ]] || (( 10#${val} < 10#${min_val} )); then
    printf '[ERROR] Invalid %s "%s" (expected integer >= %d).\n' "${name}" "${val}" "${min_val}" >&2
    exit 2
  fi
}

validate_uint "--gen-tokens" "${GEN_TOKENS}" 1
validate_uint "--max-ctx" "${MAX_CTX}" 1
validate_uint "--vram-reserve-mib" "${VRAM_RESERVE_MIB}" 0
validate_uint "--timeout" "${TIMEOUT_SEC}" 1
GEN_TOKENS="$((10#${GEN_TOKENS}))"
MAX_CTX="$((10#${MAX_CTX}))"
VRAM_RESERVE_MIB="$((10#${VRAM_RESERVE_MIB}))"
TIMEOUT_SEC="$((10#${TIMEOUT_SEC}))"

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
    printf '[ERROR] Forbidden inherited env STRATA_ALLOW_SSD_KV_SPILL=%s: STRATA_ALLOW_SSD_KV_SPILL=0 is strictly enforced.\n' "${STRATA_ALLOW_SSD_KV_SPILL}" >&2
    exit 2
  fi
  if [[ -n "${STRATA_GDN_QUANT_UNSAFE:-}" && "${STRATA_GDN_QUANT_UNSAFE}" != "0" ]]; then
    printf '[ERROR] Forbidden inherited env STRATA_GDN_QUANT_UNSAFE=%s: STRATA_GDN_QUANT_UNSAFE=0 is strictly enforced.\n' "${STRATA_GDN_QUANT_UNSAFE}" >&2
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
  if [[ -n "${STRATA_DRIVE_TEMP:-}" ]]; then
    printf '[ERROR] Forbidden inherited env STRATA_DRIVE_TEMP=%s: STRATA_DRIVE_TEMP must remain unset for 0-SSD PASS.\n' "${STRATA_DRIVE_TEMP}" >&2
    exit 2
  fi
}

validate_inherited_env

# Scrub all ambient exported STRATA_* env vars before launching each arm so
# BaselineOff and every profile arm are 100% isolated from caller shell state.
declare -a SCRUB_STRATA_ARGS=(-u STRATA_DRIVE_TEMP)
while IFS= read -r _strata_env_name; do
  [[ "${_strata_env_name}" == STRATA_* ]] || continue
  [[ "${_strata_env_name}" == "STRATA_DRIVE_TEMP" ]] && continue
  SCRUB_STRATA_ARGS+=(-u "${_strata_env_name}")
done < <(compgen -e)

# --- Fail-Closed Validation for Repeatable --flag KEY=VAL ---
validate_flag_spec() {
  local spec="$1"
  if [[ "${spec}" == *$'\n'* || "${spec}" == *$'\r'* || "${spec}" =~ [[:cntrl:]] ]]; then
    printf '[ERROR] Invalid --flag specification: newlines/carriage returns/control characters are forbidden.\n' >&2
    exit 2
  fi
  if [[ ! "${spec}" =~ ^STRATA_[A-Za-z0-9_]+=[^[:cntrl:]]+$ ]]; then
    printf '[ERROR] Invalid --flag specification "%s" (expected STRATA_KEY=VALUE, e.g. STRATA_ADAPTIVE_ATTN_AUTOTUNE=1).\n' "${spec}" >&2
    exit 2
  fi
  local k="${spec%%=*}"
  local v="${spec#*=}"
  if [[ "${k}" == "STRATA_HC_Q8" && "${v}" != "0" ]]; then
    printf '[ERROR] Forbidden flag "%s": STRATA_HC_Q8=0 is strictly enforced.\n' "${spec}" >&2
    exit 2
  fi
  if [[ "${k}" == "STRATA_KV_FP8" && "${v}" != "0" ]]; then
    printf '[ERROR] Forbidden flag "%s": STRATA_KV_FP8=0 is strictly enforced.\n' "${spec}" >&2
    exit 2
  fi
  if [[ "${k}" == "STRATA_ALLOW_SSD_KV_SPILL" && "${v}" != "0" ]]; then
    printf '[ERROR] Forbidden flag "%s": STRATA_ALLOW_SSD_KV_SPILL=0 is strictly enforced.\n' "${spec}" >&2
    exit 2
  fi
  if [[ "${k}" == "STRATA_GDN_QUANT_UNSAFE" && "${v}" != "0" ]]; then
    printf '[ERROR] Forbidden flag "%s": STRATA_GDN_QUANT_UNSAFE=0 is strictly enforced.\n' "${spec}" >&2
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
  if [[ "${k}" == "STRATA_SOTA_PROFILE" || "${k}" == "STRATA_SOTA_UNIVERSAL_PROFILE" ]]; then
    printf '[ERROR] Forbidden flag "%s": use --profiles <csv> instead of overriding profile env directly.\n' "${spec}" >&2
    exit 2
  fi
}

if (( ${#EXTRA_FLAGS[@]} > 0 )); then
  for fspec in "${EXTRA_FLAGS[@]}"; do
    validate_flag_spec "${fspec}"
  done
fi

# --- Fail-Closed Profile Allowlist (100% Model-Agnostic Universal Profiles Only) ---
validate_profile_name() {
  local prof="$1"
  if [[ "${prof}" == *$'\n'* || "${prof}" == *$'\r'* || "${prof}" =~ [[:cntrl:]] ]]; then
    printf '[ERROR] Invalid profile name: control characters / newlines are forbidden.\n' >&2
    exit 2
  fi
  case "${prof}" in
    BaselineOff|UniversalFast|UniversalLongCtx)
      return 0 ;;
    *)
      printf '[ERROR] Unknown universal profile "%s". Valid profiles: BaselineOff, UniversalFast, UniversalLongCtx, all.\n' "${prof}" >&2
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
    total_bytes="$(cat -- "${f}" 2>/dev/null || echo 0)"
    # >= 8 GiB distinguishes RX 7800 XT (16 GiB) from Ryzen 7 9700X iGPU
    if [[ "${total_bytes}" =~ ^[0-9]+$ ]] && (( 10#${total_bytes} >= 8589934592 )); then
      count=$((count + 1))
    fi
  done
  printf '%d\n' "${count}"
}

detect_nvidia_dgpus() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    local n
    n="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
    [[ "${n}" =~ ^[0-9]+$ ]] || n=0
    printf '%d\n' "$((10#${n}))"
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
    total_bytes="$(cat -- "${f}" 2>/dev/null || echo 0)"
    if [[ "${total_bytes}" =~ ^[0-9]+$ ]] && (( 10#${total_bytes} >= 8589934592 )); then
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
    v="$(cat -- "${amd_sysfs}" 2>/dev/null || echo 0)"
    [[ "${v}" =~ ^[0-9]+$ ]] && total=$((total + 10#${v}))
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nv_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END{printf "%d", s+0}' || echo 0)"
    if [[ "${nv_mib}" =~ ^[0-9]+$ ]] && (( 10#${nv_mib} > 0 )); then
      total=$((total + 10#${nv_mib} * 1048576))
    fi
  fi
  printf '%d\n' "${total}"
}

# --- 0-SSD Invariant Telemetry (/proc/vmstat + /proc/meminfo + /proc/diskstats) ---
read_vmstat_triple() {
  # Keep decimal text: awk %d can saturate at 2^31-1. Missing, duplicated
  # or malformed counters are never observations of zero.
  awk '
    $1 ~ /^(pswpin|pswpout|pgmajfault)$/ {
      if (++seen[$1] != 1 || NF != 2 || $2 !~ /^[0-9]+$/) bad=1
      v[$1]=$2
    }
    END {
      if (bad || !seen["pswpin"] || !seen["pswpout"] || !seen["pgmajfault"]) exit 1
      printf "%s %s %s\n",v["pswpin"],v["pswpout"],v["pgmajfault"]
    }' "${1:-/proc/vmstat}" 2>/dev/null || printf 'UNREADABLE\n'
}

read_nvme_write_sectors() {
  awk '$3 ~ /^nvme[0-9]+n[0-9]+$/ && $10 ~ /^[0-9]+$/ {s += $10; found=1}
       END {if (!found) exit 1; printf "%.0f\n",s}' /proc/diskstats 2>/dev/null || printf 'null\n'
}

check_static_zero_ssd_env() {
  # SwapTotal includes zram. With no configured swap, swappiness cannot
  # cause paging to swap. Do not touch or require global tuning knobs.
  local swap_total
  swap_total="$(awk '$1=="SwapTotal:" && $2 ~ /^[0-9]+$/ && $3=="kB" {print $2}' "${1:-/proc/meminfo}" 2>/dev/null || true)"
  if [[ -n "${STRATA_DRIVE_TEMP:-}" ]]; then
    printf 'FAIL(STRATA_DRIVE_TEMP_set)\n'
  elif [[ "${swap_total}" == 0 ]]; then
    printf 'PASS\n'
  elif [[ "${swap_total}" =~ ^[0-9]+$ ]]; then
    printf 'FAIL(SwapTotal=%skB)\n' "${swap_total}"
  else
    printf 'UNMEASURED\n'
  fi
}

read_workload_swap() {
  # $1 is timeout, NOT the engine. Require one direct workload (an
  # adapter must exec the binary). Ignore ambiguous startup/wrapper PIDs.
  local parent=$1 proc=${2:-/proc} check_pss=${3:-0} pid="" other="" child vm=null pss=null rss=null
  local expected="$4" key value unit rest owner=""
  if [[ -r "$proc/$parent/task/$parent/children" ]]; then
    read -r pid other 2>/dev/null < "$proc/$parent/task/$parent/children" || true  # no trailing newline
  elif [[ "$proc" == /proc ]]; then
    # Some Linux kernels omit /proc/.../children. Still verify PPid and the executable below.
    pid="$(pgrep -P "$parent" 2>/dev/null || true)"
  fi
  if [[ ! "$pid" =~ ^[0-9]+$ || -n "$other" ]]; then printf 'null null null\n'; return; fi
  child="$proc/$pid"
  if [[ ! "$child/exe" -ef "$expected" ]]; then printf 'null null null\n'; return; fi
  while read -r key value unit rest; do
    case "$key" in
      PPid:) owner=$value ;;
      VmHWM:|VmRSS:)
        if [[ "$unit" == kB && "$value" =~ ^[0-9]+$ ]] && (( 10#$value > ${rss/null/0} )); then
          rss=$((10#$value))
        fi ;;
      VmSwap:) [[ "$unit" == kB && "$value" =~ ^[0-9]+$ ]] && vm=$value ;;
    esac
  done 2>/dev/null < "$child/status" || true
  if [[ "$owner" != "$parent" || ! "$child/exe" -ef "$expected" ]]; then printf 'null null null\n'; return; fi
  if [[ "$check_pss" == 1 ]]; then
    pss="$(awk '$1=="SwapPss:" && $2 ~ /^[0-9]+$/ && $3=="kB" {print $2}' "$child/smaps_rollup" 2>/dev/null || true)"
    [[ "$pss" =~ ^[0-9]+$ ]] || pss=null
  fi
  printf '%s %s %s\n' "$vm" "$pss" "$rss"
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

has_arm() {
  local target="$1" existing
  if (( ${#ARM_IDS[@]} > 0 )); then
    for existing in "${ARM_IDS[@]}"; do
      [[ "${existing}" == "${target}" ]] && return 0
    done
  fi
  return 1
}

add_arm() {
  if ! has_arm "$1"; then
    ARM_IDS+=("$1")
    ARM_KINDS+=("$2")
    ARM_VALUES+=("$3")
  fi
}

# BaselineOff is always Arm 0
add_arm "BaselineOff" "baseline" "BaselineOff"

MODE="profiles"
if (( ${#EXTRA_FLAGS[@]} > 0 && PROFILES_EXPLICIT == 0 )); then
  MODE="flags"
fi

case "${MODE}" in
  profiles)
    if [[ "${PROFILES_ARG}" == "all" ]]; then
      add_arm "UniversalFast" "profile" "UniversalFast"
      add_arm "UniversalLongCtx" "profile" "UniversalLongCtx"
    else
      if [[ -z "${PROFILES_ARG//[, ]/}" ]]; then
        printf '[ERROR] --profiles requires "all" or a non-empty comma-separated list of universal profiles.\n' >&2
        exit 2
      fi
      IFS=',' read -r -a _prof_list <<< "${PROFILES_ARG}"
      if (( ${#_prof_list[@]} > 0 )); then
        for _p in "${_prof_list[@]}"; do
          _p="${_p//[[:space:]]/}"
          [[ -z "${_p}" ]] && continue
          if [[ "${_p}" == "all" ]]; then
            add_arm "UniversalFast" "profile" "UniversalFast"
            add_arm "UniversalLongCtx" "profile" "UniversalLongCtx"
            continue
          fi
          validate_profile_name "${_p}"
          [[ "${_p}" == "BaselineOff" ]] && continue
          add_arm "${_p}" "profile" "${_p}"
        done
      fi
    fi
    ;;
  flags)
    if (( ${#EXTRA_FLAGS[@]} > 0 )); then
      for fspec in "${EXTRA_FLAGS[@]}"; do
        add_arm "${fspec}" "flag" "${fspec}"
      done
    fi
    ;;
esac

# --- 100% Model-Agnostic Universal Env Table Builder ---
# Mirrors engine/include/strata/core/sota_universal_profile_bridge.hpp verbatim:
#   - BaselineOff      -> 0 universal optimization flags
#   - UniversalFast    -> 14 model-agnostic flags (Waves 1-8)
#   - UniversalLongCtx -> 8 model-agnostic flags (Waves 1-8)
# Guarantees ZERO MoE / GDN / MLA / Softcap / PLE / LoRA-specific optimization flags.
build_arm_env() {
  local kind="$1" val="$2"
  local -a env_vars=(
    # Mandatory non-negotiable safety invariants (always first)
    "STRATA_HC_Q8=0"
    "STRATA_KV_FP8=0"
    "STRATA_ZERO_SSD_PASS=1"
    "STRATA_GDN_LINEAR_ONLY=1"
    "STRATA_ALLOW_SSD_KV_SPILL=0"
    "STRATA_GDN_QUANT_UNSAFE=0"
    "ROCM_PATH=${ROCM_PATH}"
    "STRATA_SOTA_PROFILE=BaselineOff"
  )

  if [[ "${kind}" != "flag" || "${val}" != STRATA_SOTA_AUTOPILOT=* ]]; then
    env_vars+=("STRATA_SOTA_AUTOPILOT=0")
  fi

  case "${kind}" in
    baseline)
      env_vars+=("STRATA_SOTA_UNIVERSAL_PROFILE=baseline_off")
      ;;
    profile)
      case "${val}" in
        UniversalFast)
          # Exact 14-module 100% Model-Agnostic UniversalFast table (Waves 1-8)
          # ZERO MoE / GDN / MLA / Softcap flags!
          env_vars+=(
            "STRATA_SOTA_UNIVERSAL_PROFILE=universal_fast"
            "STRATA_RADIX_PREFIX_CACHE=1"
            "STRATA_PAGED_KV_MANAGER=1"
            "STRATA_CHUNKED_PREFILL_SCHED=1"
            "STRATA_OVERLAP_SCHEDULER=1"
            "STRATA_ITER_BATCH_SCHED=1"
            "STRATA_CASCADE_PREFIX_ATTN=1"
            "STRATA_UNIFIED_MAX_FLATGEMM=1"
            "STRATA_HIP_GRAPH_BUCKET=1"
            "STRATA_ZERO_COPY_PINNED_STREAM=1"
            "STRATA_ADAPTIVE_ATTN_AUTOTUNE=1"
            "STRATA_DRAFTLESS_UNIVERSAL_SPEC=1"
            "STRATA_RETRIEVAL_SUFFIX_DRAFT=1"
            "STRATA_SPEC_KV_COW_ROLLBACK=1"
            "STRATA_THERMAL_SUSTAIN_GOV=1"
          )
          if (( DUAL_GPU_MODE == 1 )); then
            # RX 7800 XT (16 GiB) + RTX 3060 (12 GiB) = 28 GiB Model-Agnostic Dual-GPU Mode
            env_vars+=("STRATA_HETERO_ZEROBUBBLE=1")
          fi
          ;;
        UniversalLongCtx)
          # Exact 8-module 100% Model-Agnostic UniversalLongCtx table (Waves 1-8)
          # ZERO MoE / GDN / MLA / Softcap flags!
          env_vars+=(
            "STRATA_SOTA_UNIVERSAL_PROFILE=universal_long_ctx"
            "STRATA_SNAPKV_HEAVY_HITTER=1"
            "STRATA_MULTITURN_RAM_KV_VAULT=1"
            "STRATA_CASCADE_PREFIX_ATTN=1"
            "STRATA_PAGED_KV_MANAGER=1"
            "STRATA_FLASH_SPLITKV_PLANNER=1"
            "STRATA_ADAPTIVE_ATTN_AUTOTUNE=1"
            "STRATA_ZERO_COPY_PINNED_STREAM=1"
            "STRATA_THERMAL_SUSTAIN_GOV=1"
          )
          if (( DUAL_GPU_MODE == 1 )); then
            # RX 7800 XT (16 GiB) + RTX 3060 (12 GiB) = 28 GiB Model-Agnostic Dual-GPU Mode
            env_vars+=("STRATA_HETERO_ZEROBUBBLE=1")
          fi
          ;;
        *)
          printf '[ERROR] Internal error: unhandled profile "%s".\n' "${val}" >&2
          exit 2 ;;
      esac
      if (( ${#EXTRA_FLAGS[@]} > 0 )); then
        env_vars+=("${EXTRA_FLAGS[@]}")
      fi
      ;;
    flag)
      env_vars+=("STRATA_SOTA_UNIVERSAL_PROFILE=baseline_off")
      if (( DUAL_GPU_MODE == 1 )); then
        env_vars+=("STRATA_HETERO_ZEROBUBBLE=1")
      fi
      env_vars+=("${val}")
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
GPU_TOPOLOGY_LABEL="Single-GPU (RX 7800 XT 16 GiB)"
if (( DUAL_GPU_MODE == 1 )); then
  GPU_TOPOLOGY_LABEL="Dual-GPU 28 GiB (RX 7800 XT 16 GiB + RTX 3060 12 GiB)"
fi

printf "${C_CYAN}==============================================================================${C_RESET}\n"
printf "${C_CYAN} Strata 100%% Model-Agnostic Universal Profiles A/B Harness (Ubuntu 24.04.5)${C_RESET}\n"
printf "${C_CYAN}==============================================================================${C_RESET}\n"
printf " Mode            : %s (%s)\n" "${MODE}" "$([[ ${DRY_RUN} -eq 1 ]] && echo DRY-RUN || echo EXECUTE)"
printf " GPU Topology    : %s\n" "${GPU_TOPOLOGY_LABEL}"
printf " Detected dGPUs  : %d (AMD=%d, NVIDIA=%d)\n" "${TOTAL_DGPU_COUNT}" "${AMD_DGPU_COUNT}" "${NVIDIA_DGPU_COUNT}"
printf " Binary          : %s\n" "${STRATA_BIN}"
printf " Model           : %s\n" "${MODEL_PATH}"
printf " Prompt File     : %s\n" "${PROMPT_FILE:-<built-in default>}"
printf " ROCm Path       : %s\n" "${ROCM_PATH}"
printf " Gen / Ctx / TO  : gen=%s tok | max-ctx=%s | timeout=%ss\n" "${GEN_TOKENS}" "${MAX_CTX}" "${TIMEOUT_SEC}"
printf " Hard Invariants : STRATA_HC_Q8=0  STRATA_KV_FP8=0  STRATA_ZERO_SSD_PASS=1  STRATA_GDN_LINEAR_ONLY=1  STRATA_ALLOW_SSD_KV_SPILL=0  STRATA_GDN_QUANT_UNSAFE=0\n"
printf " Model-Agnostic  : ZERO MoE / GDN / MLA / Softcap optimization flags\n"
printf " Arms (%d)        : %s\n" "${#ARM_IDS[@]}" "${ARM_IDS[*]}"
printf -- "%b\n" "${C_CYAN}------------------------------------------------------------------------------${C_RESET}"

# --- Dry-Run Mode (CI / Sandbox Verifiable, Zero GPU Required) ---
if (( DRY_RUN == 1 )); then
  printf "\n${C_YELLOW}[DRY-RUN] Planned Commands & 100%% Model-Agnostic Environment Tables:${C_RESET}\n"
  for idx in "${!ARM_IDS[@]}"; do
    arm_id="${ARM_IDS[${idx}]}"
    arm_kind="${ARM_KINDS[${idx}]}"
    arm_val="${ARM_VALUES[${idx}]}"
    mapfile -d '' -t env_arr < <(build_arm_env "${arm_kind}" "${arm_val}")
    mapfile -d '' -t cmd_arr < <(build_arm_cmd)
    printf "\n  [%d/%d] Arm: %s (%s)\n" "$((idx + 1))" "${#ARM_IDS[@]}" "${arm_id}" "${arm_kind}"
    printf "    env %s %s %s\n" "$(format_shell_args "${SCRUB_STRATA_ARGS[@]}")" "$(format_shell_args "${env_arr[@]}")" "\\"
    printf "      %s\n" "$(format_shell_args "${cmd_arr[@]}")"
  done

  SAMPLE_MD="$(python3 - "${MODEL_PATH}" "${STRATA_BIN}" "${RUN_STAMP}" "${DUAL_GPU_MODE}" "${GPU_TOPOLOGY_LABEL}" "${ARM_IDS[@]}" <<'PYEOF'
import sys

model_path, bin_path, stamp, dual_gpu_s, topo_label = sys.argv[1:6]
dual_gpu = (dual_gpu_s == "1")
arms = sys.argv[6:]

if dual_gpu:
    base_dec, base_pf, base_ttft, base_vram = 44.20, 910.00, 178.0, 21800.0
    sample_profiles = {
        "BaselineOff":      (44.20,  910.00, 178.0, 21800.0),
        "UniversalFast":    (58.60, 1140.00, 134.0, 22450.0),
        "UniversalLongCtx": (52.10, 1065.00, 149.0, 20120.0),
    }
else:
    base_dec, base_pf, base_ttft, base_vram = 42.50, 860.00, 185.0, 14120.0
    sample_profiles = {
        "BaselineOff":      (42.50,  860.00, 185.0, 14120.0),
        "UniversalFast":    (53.40,  995.00, 146.0, 14290.0),
        "UniversalLongCtx": (48.20,  940.00, 160.0, 13380.0),
    }

def fmt_delta(val, base):
    if base == 0:
        return "N/A"
    pct = ((val - base) / base) * 100.0
    if abs(pct) < 0.005:
        return "0.00%"
    return f"{pct:+.2f}%"

lines = [
    "# Strata 100% Model-Agnostic Universal Profiles A/B Benchmark Report (DRY-RUN SAMPLE)",
    "",
    f"- **Timestamp (UTC)**: `{stamp}`",
    f"- **GPU Topology**: `{topo_label}`",
    f"- **Binary**: `{bin_path}`",
    f"- **Model**: `{model_path}`",
    "- **Enforced Invariants**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_ZERO_SSD_PASS=1`, `STRATA_GDN_LINEAR_ONLY=1`, `STRATA_ALLOW_SSD_KV_SPILL=0`, `STRATA_GDN_QUANT_UNSAFE=0`, `STRATA_DRIVE_TEMP` unset",
    "- **Model-Agnostic Scope**: Dense / MoE / Hybrid GGUF (ZERO MoE/GDN/MLA/Softcap flags)",
    "",
    "| Arm | Status | Decode (tok/s) | Decode Delta | Prefill (tok/s) | Prefill Delta | TTFT (ms) | TTFT Delta | Peak VRAM (MiB) | VRAM Delta | 0-SSD PASS |",
    "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
]

for idx, arm in enumerate(arms):
    if arm in sample_profiles:
        dec, pf, ttft, vram = sample_profiles[arm]
    else:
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
        f"| `{arm}` | DRY-RUN | {dec:.2f} | {d_dec} | {pf:.2f} | {d_pf} | {ttft:.1f} | {d_ttft} | {vram:.1f} | {d_vram} | PASS (dry-run) |"
    )

print("\n".join(lines))
PYEOF
)"

  printf "\n${C_GREEN}[DRY-RUN] Sample Markdown A/B Summary Table:${C_RESET}\n\n"
  printf "%s\n" "${SAMPLE_MD}"
  if [[ -n "${OUT_REPORT}" ]]; then
    mkdir -p -- "$(dirname -- "${OUT_REPORT}")"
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
  WORK_DIR="${REPO_ROOT}/bench-results/universal_model_agnostic_ab/${RUN_STAMP}"
  OUT_REPORT="${WORK_DIR}/universal_model_agnostic_ab_report.md"
else
  WORK_DIR="$(dirname -- "${OUT_REPORT}")/universal_model_agnostic_ab_logs_${RUN_STAMP}"
fi
mkdir -p -- "${WORK_DIR}" "$(dirname -- "${OUT_REPORT}")"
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
if [[ "$STATIC_ZERO_SSD" != PASS ]]; then
  printf '[ERROR] No-swap precheck failed or unavailable; no workload started.
' >&2
  exit 1
fi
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
  printf "  env %s %s %s\n" "$(format_shell_args "${SCRUB_STRATA_ARGS[@]}")" "$(format_shell_args "${env_arr[@]}")" "$(format_shell_args "${cmd_arr[@]}")"

  vm_before="$(read_vmstat_triple)"
  if [[ "$vm_before" == UNREADABLE || "$(check_static_zero_ssd_env)" != PASS ]]; then
    printf '[ERROR] No-swap evidence unavailable before %s; stopping.
' "$arm_id" >&2
    exit 1
  fi
  peak_vm=null
  peak_pss=null
  peak_rss=null
  sample_tick=0
  nvme_before="$(read_nvme_write_sectors)"
  t_start="$(date +%s.%N)"

  peak_vram_bytes=0
  rc=0

  timeout --signal=TERM --kill-after=15 "${TIMEOUT_SEC}" \
    env "${SCRUB_STRATA_ARGS[@]}" "${env_arr[@]}" \
      LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
      "${cmd_arr[@]}" > "${log_file}" 2>&1 &
  ACTIVE_CHILD_PID=$!

  while kill -0 "${ACTIVE_CHILD_PID}" 2>/dev/null; do
    cur_vram="$(read_total_dgpu_vram_used_bytes "${AMD_VRAM_SYSFS}")"
    if [[ "${cur_vram}" =~ ^[0-9]+$ ]] && (( 10#${cur_vram} > 10#${peak_vram_bytes} )); then
      peak_vram_bytes="$((10#${cur_vram}))"
    fi
    # Read cheap VmSwap on every poll; only walk page tables when requested.
    sample_pss=0
    if [[ "$CHECK_SWAP_PSS" == 1 ]] && (( sample_tick == 1 || sample_tick % 10 == 0 )); then sample_pss=1; fi
    read -r vm pss rss <<< "$(read_workload_swap "$ACTIVE_CHILD_PID" /proc "$sample_pss" "${REAL_BIN:-$STRATA_BIN}")"
    if [[ "$vm" != null && ( "$peak_vm" == null || "$vm" -gt "$peak_vm" ) ]]; then peak_vm=$vm; fi
    if [[ "$pss" != null && ( "$peak_pss" == null || "$pss" -gt "$peak_pss" ) ]]; then peak_pss=$pss; fi
    if [[ "$rss" != null && ( "$peak_rss" == null || "$rss" -gt "$peak_rss" ) ]]; then peak_rss=$rss; fi
    sample_tick=$((sample_tick + 1))
    sleep "${SAMPLE_INTERVAL_S}"
  done

  wait "${ACTIVE_CHILD_PID}" || rc=$?
  ACTIVE_CHILD_PID=""

  t_end="$(date +%s.%N)"
  wall_s="$(awk -v s="${t_start}" -v e="${t_end}" 'BEGIN { printf "%.2f", (e - s) }')"

  vm_after="$(read_vmstat_triple)"
  nvme_after="$(read_nvme_write_sectors)"

  nvme_write_kib=null
  if [[ "${nvme_before}" =~ ^[0-9]+$ && "${nvme_after}" =~ ^[0-9]+$ ]] && (( 10#${nvme_after} >= 10#${nvme_before} )); then
    nvme_write_kib=$(( (10#${nvme_after} - 10#${nvme_before}) / 2 ))
  fi

  zero_ssd_status="$(check_static_zero_ssd_env)"
  if (( rc != 0 )); then
    ANY_ARM_FAILED=1
  fi

  peak_vram_mib="null"
  if (( peak_vram_bytes > 0 )); then
    peak_vram_mib="$(awk -v b="${peak_vram_bytes}" 'BEGIN { printf "%.1f", b / 1048576.0 }')"
  fi

  screen_status="$(python3 - "${RESULTS_JSONL}" "${arm_id}" "${arm_kind}" "${rc}" "${wall_s}" "${peak_vram_mib}" \
    "${zero_ssd_status}" "${nvme_write_kib}" "${log_file}" \
    "$vm_before" "$vm_after" "$peak_vm" "$peak_pss" "$CHECK_SWAP_PSS" "$peak_rss" <<'PYPARSE'
import json, math, re, sys
from pathlib import Path

out_jsonl, arm_id, arm_kind, rc_s, wall_s, pv_s, zssd, nvme_kib_s, log_path = sys.argv[1:10]
vm_before, vm_after, vm_peak, pss_peak, check_pss, rss_peak = sys.argv[10:16]

def counters(raw):
    parts = raw.split()
    if len(parts) == 3 and all(re.fullmatch("[0-9]+", x) for x in parts):
        return tuple(map(int, parts))
    return None

before, after = counters(vm_before), counters(vm_after)
d_in = d_out = d_maj = None
if before and after:
    d_in, d_out, d_maj = (a - b for a, b in zip(after, before))
vm = int(vm_peak) if vm_peak.isdigit() else None
pss = int(pss_peak) if pss_peak.isdigit() else None
# Global counters cannot identify the responsible process. Any swap
# activity contaminates the trial. File-backed major faults, e.g. cold
# mmap PLE reads, are I/O diagnostics and not proof of paging to swap.
if zssd == "PASS":
    if vm or pss or (d_in is not None and (d_in > 0 or d_out > 0)):
        zssd = "FAIL(swap activity)"
    elif d_in is None or min(d_in, d_out, d_maj) < 0 or vm is None or (check_pss == "1" and pss is None):
        zssd = "UNMEASURED"

txt = Path(log_path).read_text(encoding="utf-8", errors="replace")

def safe_float(s):
    if s is None:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None

NUM = r"(\d+(?:\.\d+)?)"
m_pf = re.search(
    rf"prefill\s+(\d+)\s+tokens\s+in\s+{NUM}\s+ms\s+->\s+{NUM}\s+tok/s(?:\s+\(time to first token\s+{NUM}\s+ms\))?",
    txt, re.I
)
m_dec = re.search(
    rf"decode\s+(\d+)\s+tokens\s+in\s+{NUM}\s+ms\s+->\s+{NUM}\s+tok/s",
    txt, re.I
)
m_pf_alt = re.search(rf"prefill\s*[:=]\s*{NUM}\s*tok/s", txt, re.I)
m_dec_alt = re.search(rf"decode\s*[:=]\s*{NUM}\s*tok/s", txt, re.I)
m_ttft_alt = re.search(rf"(?:ttft|time to first token)\s*[:=]\s*{NUM}\s*ms", txt, re.I)
m_vram_alt = re.search(rf"peak\s+vram\s*[:=]\s*{NUM}\s*MiB", txt, re.I)

prefill_tps = safe_float(m_pf.group(3)) if m_pf else (safe_float(m_pf_alt.group(1)) if m_pf_alt else None)
# Prompt processing is not first-token latency. Require a direct observation.
ttft_ms = safe_float(m_pf.group(4)) if (m_pf and m_pf.group(4)) else (
    safe_float(m_ttft_alt.group(1)) if m_ttft_alt else None
)
decode_tps = safe_float(m_dec.group(3)) if m_dec else (safe_float(m_dec_alt.group(1)) if m_dec_alt else None)

peak_vram = None
if pv_s != "null":
    peak_vram = safe_float(pv_s)
elif m_vram_alt:
    peak_vram = safe_float(m_vram_alt.group(1))

if int(rc_s):
    status = f"ERR({int(rc_s)})"
elif zssd == "UNMEASURED":
    status = "UNMEASURED"
elif zssd != "PASS":
    status = "FAIL"
elif any(v is None or v <= 0 for v in (prefill_tps, decode_tps, ttft_ms, peak_vram)):
    status = "UNMEASURED"
else:
    status = "SCREENED"

rec = {
    "screen_status": status,
    "arm": arm_id,
    "kind": arm_kind,
    "rc": int(rc_s),
    "wall_s": safe_float(wall_s),
    "decode_tps": decode_tps,
    "prefill_tps": prefill_tps,
    "ttft_ms": ttft_ms,
    "peak_vram_mib": peak_vram,
    "zero_ssd": zssd,
    "nvme_write_kib": int(nvme_kib_s) if nvme_kib_s.isdigit() else None,
    "pswpin_delta": d_in,
    "pswpout_delta": d_out,
    "pgmajfault_delta": d_maj,
    "peak_process_rss_kib": int(rss_peak) if rss_peak.isdigit() else None,
    "peak_vmswap_kib": vm,
    "peak_swappss_kib": pss,
    "swappss_requested": check_pss == "1",
    "log_file": log_path,
}
with open(out_jsonl, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(status)
PYPARSE
)"
  if [[ "$screen_status" == FAIL ]]; then
    ANY_ZERO_SSD_FAILED=1
  elif [[ "${screen_status}" == "UNMEASURED" ]]; then
    printf '[ERROR] Missing/invalid decode, prefill, TTFT, peak VRAM or no-swap evidence for %s.\n' "${arm_id}" >&2
    ANY_ARM_FAILED=1
  fi

  printf "  rc=%d | wall=%ss | peak_vram=%s MiB | status=%s | nvme_wr=%s KiB\n" \
    "${rc}" "${wall_s}" "${peak_vram_mib}" "${screen_status}" "${nvme_write_kib}"
done

# --- Generate Markdown A/B Comparison Table ---
REPORT_MD="$(python3 - "${RESULTS_JSONL}" "${MODEL_PATH}" "${STRATA_BIN}" "${RUN_STAMP}" "${TOTAL_DGPU_COUNT}" "${GPU_TOPOLOGY_LABEL}" <<'PYREPORT'
import json, math, sys
from pathlib import Path

jsonl_path, model_path, bin_path, stamp, gpu_count, topo_label = sys.argv[1:7]
rows = [json.loads(line) for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()]
base = next((r for r in rows if r["arm"] == "BaselineOff"), rows[0] if rows else None)

def fmt_num(v, fmt):
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
        return "N/A"
    return format(v, fmt)

def fmt_delta(val, bval):
    if (
        val is None or bval is None
        or not isinstance(val, (int, float)) or not isinstance(bval, (int, float))
        or not math.isfinite(val) or not math.isfinite(bval) or bval == 0
    ):
        return "N/A"
    pct = ((val - bval) / bval) * 100.0
    if abs(pct) < 0.005:
        return "0.00%"
    return f"{pct:+.2f}%"

lines = [
    "# Strata 100% Model-Agnostic Universal Profiles A/B Benchmark Report",
    "",
    "SwapPss is opt-in (STRATA_BENCH_SWAP_PSS=1); use exec adapters so the measured process is the engine.",
    "SCREENED is not adoption: verify path activation, accepted tokens, RAM, KLD, Needle, stability and spill separately.",
    "",
    f"- **Timestamp (UTC)**: `{stamp}`",
    f"- **GPU Topology**: `{topo_label}`",
    f"- **Detected dGPUs**: `{gpu_count}`",
    f"- **Binary**: `{bin_path}`",
    f"- **Model**: `{model_path}`",
    "- **Enforced Invariants**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_ZERO_SSD_PASS=1`, `STRATA_GDN_LINEAR_ONLY=1`, `STRATA_ALLOW_SSD_KV_SPILL=0`, `STRATA_GDN_QUANT_UNSAFE=0`, `STRATA_DRIVE_TEMP` unset",
    "- **Model-Agnostic Scope**: Dense / MoE / Hybrid GGUF (ZERO MoE/GDN/MLA/Softcap flags)",
    "",
    "| Arm | Status | Decode (tok/s) | Decode Delta | Prefill (tok/s) | Prefill Delta | TTFT (ms) | TTFT Delta | Peak VRAM (MiB) | VRAM Delta | 0-SSD PASS |",
    "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
]

for r in rows:
    status = r["screen_status"]
    if status != "SCREENED" or base is None or base["screen_status"] != "SCREENED":
        d_dec = d_pf = d_ttft = d_vram = "N/A"
    elif r["arm"] == "BaselineOff":
        d_dec = d_pf = d_ttft = d_vram = "baseline"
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

lines.extend(["", "Host swap deltas cover all processes. Workload KiB are sampled peaks, not continuous monitoring.",
              "RSS includes shared/file-backed pages; sampled VmHWM with VmRSS fallback may miss the final peak.",
              "Major faults and NVMe writes are diagnostics, not proof of swap or of deliberate PLE placement.", "",
              "| Arm | pswpin Δ | pswpout Δ | Major faults Δ | VmSwap KiB | SwapPss KiB | RSS KiB | NVMe writes KiB |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
for r in rows:
    vals = [r[k] for k in ("pswpin_delta", "pswpout_delta", "pgmajfault_delta", "peak_vmswap_kib", "peak_swappss_kib", "peak_process_rss_kib", "nvme_write_kib")]
    lines.append("| " + r["arm"] + " | " + " | ".join("UNMEASURED" if v is None else str(v) for v in vals) + " |")

print("\n".join(lines))
PYREPORT
)"

printf "%s\n" "${REPORT_MD}" > "${OUT_REPORT}"
printf "\n${C_GREEN}=== Markdown A/B Summary ===${C_RESET}\n\n"
printf "%s\n" "${REPORT_MD}"
printf "\n${C_GREEN}Report saved to: %s${C_RESET}\n" "${OUT_REPORT}"

if (( ANY_ARM_FAILED != 0 || ANY_ZERO_SSD_FAILED != 0 )); then
  printf "${C_RED}[ERROR] Benchmark completed with failures (arm_failed=%d, zero_ssd_failed=%d).${C_RESET}\n" \
    "${ANY_ARM_FAILED}" "${ANY_ZERO_SSD_FAILED}" >&2
  exit 1
fi
