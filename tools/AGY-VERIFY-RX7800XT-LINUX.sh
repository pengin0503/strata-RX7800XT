#!/usr/bin/env bash
# ==============================================================================
# AGY-VERIFY-RX7800XT-LINUX.sh
#
# 1-Command Turnkey Automated Verification Runner for Google Antigravity (`agy`)
# on Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0:
#   - Hardware: AMD Radeon RX 7800 XT (gfx1101, 60 CUs, Wave32, 64 MiB MALL,
#               16 GiB VRAM) + AMD Ryzen 7 9700X (8C/16T Zen 5) + 32 GB DDR5
#   - OS/Stack: Bare-Metal Ubuntu 24.04.5 LTS HWE + ROCm 10.2.0 (KFD/AMDGPU)
#
# 6-Stage End-to-End Verification Pipeline:
#   (1) Preflight      : /dev/kfd, rocminfo (gfx1101), ulimit -l, THP madvise,
#                        MemAvailable, ROCm 10.2.0 & env hygiene
#   (2) CMake Build    : Release HIP build (-DSTRATA_ENABLE_HIP=ON
#                        -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DSTRATA_BUILD_TESTS=ON
#                        -DSTRATA_GDN_MMA=ON)
#   (3) Unit Tests     : ctest --output-on-failure
#   (4) hipBLASLt Tune : tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh --stage-to-build
#   (5) Long-Ctx Bench : tools/BENCH-LONGCTX-RX7800XT-LINUX.sh
#                        --record-baseline --arms WaveSTMatrix --fail-on-reject
#   (5b) KLD Gate      : python3 tools/verify_kld_gate.py vs base_w9
#                        (Gold <= 0.001, Silver <= 0.005, REJECT > 0.005)
#   (6) Summary Report : Markdown (agy_verify_report.md) + JSON
#                        (agy_verify_summary.json)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TUNE_SCRIPT="${SCRIPT_DIR}/TUNE-HIPBLASLT-GFX1101-LINUX.sh"
BENCH_SCRIPT="${SCRIPT_DIR}/BENCH-LONGCTX-RX7800XT-LINUX.sh"
KLD_GATE_SCRIPT="${SCRIPT_DIR}/verify_kld_gate.py"
source "${SCRIPT_DIR}/agy_verify_stage_guard.sh"

# --- Defaults ---
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
ENGINE_SRC="${REPO_ROOT}/engine"
BUILD_DIR="${REPO_ROOT}/build-gfx1101-linux"
TARGET_ARCH="gfx1101"
EXPECTED_HIPBLASLT_VER="100500"

RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${REPO_ROOT}/bench-results/agy_verify_rx7800xt_linux/${RUN_STAMP}"
LOG_DIR=""
TUNE_OUT_DIR=""
BENCH_OUT_DIR=""
KLD_OUT_DIR=""
KLD_STAGE_DIR=""
KLD_GATE_JSON=""
KLD_GATE_MD=""

BUILD_JOBS=8
CTEST_JOBS=4
CTEST_TIMEOUT=300
CTEST_REGEX=""

MIN_MEM_AVAIL_GIB=18
MIN_MEMLOCK_KIB=16777216   # 16 GiB

TUNE_MODE="auto"
TUNE_TOKENS=""
INSTALL_TUNING_TO_REPO=0

BENCH_ARMS="WaveSTMatrix"
BENCH_CONTEXTS=""
BENCH_WORKLOADS=""
BENCH_MODEL_SHARD1=""
BENCH_PLE_PATH=""
DEFAULT_FIXED_BASE_DIR="${REPO_ROOT}/bench-results/opt_sweep_phase2/base_w9"
BENCH_FIXED_BASE_DIR=""
KLD_GOLD_THRESHOLD="0.001"
KLD_SILVER_THRESHOLD="0.005"
BENCH_GEN_TOKENS=""
BENCH_MTP=""
BENCH_EXPERT_PROFILE=""
BENCH_NATIVE_HEAD_GGUF=""
BENCH_SCRIPT_BAN_FILE=""
BENCH_USE_FULL_RAM_PLE=0

DO_REBUILD=0
ENABLE_KV_FP8=0
SKIP_BUILD=0
SKIP_CTEST=0
SKIP_TUNE=0
SKIP_BENCH=0
SKIP_KLD_GATE=0
STRICT_PREFLIGHT=0
CONTINUE_ON_ERROR=0
SSD_WRITE_DEVICE="${STRATA_SSD_WRITE_DEVICE:-}"
SSD_WRITE_BUDGET_GIB="${STRATA_SSD_WRITE_BUDGET_GIB:-}"
SSD_WRITE_BASELINE=""
DRY_RUN=0
WRITE_REPORT=0

if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_GRAY='\033[0;90m';  C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_GRAY=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/AGY-VERIFY-RX7800XT-LINUX.sh [OPTIONS]

1-command turnkey automated verification runner for Google Antigravity (`agy`)
on bare-metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 (RX 7800 XT gfx1101 + Ryzen 7 9700X).

Build & Pipeline Options:
  --build-dir DIR              CMake build directory (default: <repo>/build-gfx1101-linux)
  --rocm-path DIR              ROCm 10.2.0 root (default: $ROCM_PATH or /opt/rocm)
  --jobs N                     Parallel build jobs (default: 8 for Ryzen 7 9700X)
  --rebuild                    Clean build directory before CMake configure
  --enable-kv-fp8              Pass -DSTRATA_ENABLE_KV_FP8=ON in Stage 2 CMake
                               (default: OFF to activate #8089 +11.7-25% & -690 MiB VRAM on gfx1101)
  --skip-build                 Skip Stage 2 (reuse existing build directory)
  --skip-ctest                 Skip Stage 3 (ctest --output-on-failure)
  --skip-tune                  Skip Stage 4 (TUNE-HIPBLASLT-GFX1101-LINUX.sh)
  --skip-bench                 Skip Stage 5 (BENCH-LONGCTX-RX7800XT-LINUX.sh)
  --skip-kld-gate              Skip Stage 5b (python3 tools/verify_kld_gate.py vs base_w9)
  --continue-on-error          Continue remaining stages even if an earlier stage fails
  --ssd-write-device NAME      Monitor whole Linux block device (e.g. nvme0n1)
  --ssd-write-budget-gib N      Stop before/after stages at N GiB host writes; not a hard cap
                               Both options required together (or STRATA_SSD_WRITE_DEVICE /
                               STRATA_SSD_WRITE_BUDGET_GIB); never overridden by --continue-on-error

Preflight Threshold Options:
  --min-mem-avail-gib N        Minimum MemAvailable in GiB (default: 18)
  --min-memlock-kib N          Minimum ulimit -l in KiB if not unlimited (default: 16777216)
  --strict-preflight           Treat preflight warnings (THP, ulimit -l, MemAvailable) as fatal

CTest Options:
  --ctest-jobs N               Parallel ctest workers (default: 4)
  --ctest-timeout N            Per-test timeout in seconds (default: 300)
  --ctest-regex REGEX          Optional ctest -R filter expression

hipBLASLt Tuning Options:
  --tune-mode MODE             auto | batch | isolated (default: auto)
  --tune-tokens LIST           Optional comma-separated token buckets for tuning
  --install-tuning-to-repo     Also pass --install-to-repo to TUNE-HIPBLASLT-GFX1101-LINUX.sh

Long-Context Benchmark Pass-Through Options:
  --arms LIST                  Benchmark arms/matrix (default: WaveSTMatrix)
  --contexts LIST              Optional comma-separated contexts (e.g. 32k,64k,128k,256k)
  --workloads LIST             Optional comma-separated workloads (code_niah,ja_long)
  --model-shard1 PATH          Path to Qwen4-35B-A3B GSQ-RCO IQ3_XXS shard 1 GGUF
  --ple-path PATH              Path to Q5_1 PLE/engram file
  --fixed-base-dir DIR         Fixed-Baseline KLD reference directory (default: .../base_w9)
  --kld-gold-threshold VAL     GOLD KLD gate max threshold (default: 0.001)
  --kld-silver-threshold VAL   SILVER KLD gate max threshold (default: 0.005)
  --gen-tokens N               Generated tokens per arm
  --mtp PATH                   Optional packed MTP drafter path
  --expert-profile PATH        Optional expert frequency profile (.bin)
  --native-head-gguf PATH      Optional JA native output head GGUF
  --script-ban-file PATH       Optional static -inf script ban list
  --use-full-ram-ple           Pass --use-full-ram-ple to BENCH-LONGCTX-RX7800XT-LINUX.sh

Output & Dry-Run Options:
  --out-dir DIR                Output directory for logs and Markdown/JSON summary reports
                               (default: <repo>/bench-results/agy_verify_rx7800xt_linux/<UTC>)
  --dry-run                    Run preflight checks and print/dry-run all stages without
                               building, running GPU kernels, or writing repo files
  --write-report               Write Markdown + JSON summary report even during --dry-run
  -h, --help                   Show this help message
EOF
}

require_arg() {
  local flag="$1" remaining="$2"
  if [[ "${remaining}" -lt 2 ]]; then
    echo -e "${C_RED}Error: ${flag} requires a value.${C_RESET}" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir)              require_arg "$1" "$#"; BUILD_DIR="$2"; shift 2 ;;
    --rocm-path)              require_arg "$1" "$#"; ROCM_PATH="$2"; shift 2 ;;
    --jobs)                   require_arg "$1" "$#"; BUILD_JOBS="$2"; shift 2 ;;
    --rebuild)                DO_REBUILD=1; shift ;;
    --enable-kv-fp8)          ENABLE_KV_FP8=1; shift ;;
    --skip-build)             SKIP_BUILD=1; shift ;;
    --skip-ctest)             SKIP_CTEST=1; shift ;;
    --skip-tune)              SKIP_TUNE=1; shift ;;
    --skip-bench)             SKIP_BENCH=1; shift ;;
    --skip-kld-gate)          SKIP_KLD_GATE=1; shift ;;
    --continue-on-error)      CONTINUE_ON_ERROR=1; shift ;;
    --ssd-write-device)       require_arg "$1" "$#"; SSD_WRITE_DEVICE="$2"; shift 2 ;;
    --ssd-write-budget-gib)   require_arg "$1" "$#"; SSD_WRITE_BUDGET_GIB="$2"; shift 2 ;;
    --min-mem-avail-gib)      require_arg "$1" "$#"; MIN_MEM_AVAIL_GIB="$2"; shift 2 ;;
    --min-memlock-kib)        require_arg "$1" "$#"; MIN_MEMLOCK_KIB="$2"; shift 2 ;;
    --strict-preflight)       STRICT_PREFLIGHT=1; shift ;;
    --ctest-jobs)             require_arg "$1" "$#"; CTEST_JOBS="$2"; shift 2 ;;
    --ctest-timeout)          require_arg "$1" "$#"; CTEST_TIMEOUT="$2"; shift 2 ;;
    --ctest-regex)            require_arg "$1" "$#"; CTEST_REGEX="$2"; shift 2 ;;
    --tune-mode)              require_arg "$1" "$#"; TUNE_MODE="$2"; shift 2 ;;
    --tune-tokens)            require_arg "$1" "$#"; TUNE_TOKENS="$2"; shift 2 ;;
    --install-tuning-to-repo) INSTALL_TUNING_TO_REPO=1; shift ;;
    --arms)                   require_arg "$1" "$#"; BENCH_ARMS="$2"; shift 2 ;;
    --contexts)               require_arg "$1" "$#"; BENCH_CONTEXTS="$2"; shift 2 ;;
    --workloads)              require_arg "$1" "$#"; BENCH_WORKLOADS="$2"; shift 2 ;;
    --model-shard1)           require_arg "$1" "$#"; BENCH_MODEL_SHARD1="$2"; shift 2 ;;
    --ple-path)               require_arg "$1" "$#"; BENCH_PLE_PATH="$2"; shift 2 ;;
    --fixed-base-dir)         require_arg "$1" "$#"; BENCH_FIXED_BASE_DIR="$2"; shift 2 ;;
    --kld-gold-threshold)     require_arg "$1" "$#"; KLD_GOLD_THRESHOLD="$2"; shift 2 ;;
    --kld-silver-threshold)   require_arg "$1" "$#"; KLD_SILVER_THRESHOLD="$2"; shift 2 ;;
    --gen-tokens)             require_arg "$1" "$#"; BENCH_GEN_TOKENS="$2"; shift 2 ;;
    --mtp)                    require_arg "$1" "$#"; BENCH_MTP="$2"; shift 2 ;;
    --expert-profile)         require_arg "$1" "$#"; BENCH_EXPERT_PROFILE="$2"; shift 2 ;;
    --native-head-gguf)       require_arg "$1" "$#"; BENCH_NATIVE_HEAD_GGUF="$2"; shift 2 ;;
    --script-ban-file)        require_arg "$1" "$#"; BENCH_SCRIPT_BAN_FILE="$2"; shift 2 ;;
    --use-full-ram-ple)       BENCH_USE_FULL_RAM_PLE=1; shift ;;
    --out-dir)                require_arg "$1" "$#"; OUT_DIR="$2"; shift 2 ;;
    --dry-run)                DRY_RUN=1; shift ;;
    --write-report)           WRITE_REPORT=1; shift ;;
    -h|--help)                usage; exit 0 ;;
    *) echo -e "${C_RED}Unknown option: $1${C_RESET}" >&2; usage >&2; exit 2 ;;
  esac
done

for num_opt in "${BUILD_JOBS}" "${CTEST_JOBS}" "${CTEST_TIMEOUT}" "${MIN_MEM_AVAIL_GIB}" "${MIN_MEMLOCK_KIB}"; do
  if ! [[ "${num_opt}" =~ ^[0-9]+$ ]] || [[ "${num_opt}" -lt 1 ]]; then
    echo -e "${C_RED}Error: numeric option value '${num_opt}' must be a positive integer.${C_RESET}" >&2
    exit 2
  fi
done

if [[ -n "${SSD_WRITE_DEVICE}" || -n "${SSD_WRITE_BUDGET_GIB}" ]]; then
  if ! [[ "${SSD_WRITE_DEVICE}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ && "${SSD_WRITE_BUDGET_GIB}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: specify a whole block device name and a positive integer SSD write budget in GiB together." >&2
    exit 2
  fi
fi

case "${TUNE_MODE}" in
  auto|batch|isolated) ;;
  *) echo -e "${C_RED}Invalid --tune-mode '${TUNE_MODE}' (expected auto|batch|isolated)${C_RESET}" >&2; exit 2 ;;
esac

if ! python3 - "${KLD_GOLD_THRESHOLD}" "${KLD_SILVER_THRESHOLD}" <<'PYEOF'
import math, sys
try:
    g = float(sys.argv[1])
    s = float(sys.argv[2])
except ValueError:
    sys.exit(1)
if not (math.isfinite(g) and math.isfinite(s) and 0.0 <= g <= s):
    sys.exit(1)
PYEOF
then
  echo -e "${C_RED}Error: KLD thresholds must satisfy 0 <= --kld-gold-threshold (${KLD_GOLD_THRESHOLD}) <= --kld-silver-threshold (${KLD_SILVER_THRESHOLD}).${C_RESET}" >&2
  exit 2
fi

LOG_DIR="${OUT_DIR}/logs"
TUNE_OUT_DIR="${OUT_DIR}/hipblaslt_tuning"
BENCH_OUT_DIR="${OUT_DIR}/longctx_bench"
KLD_OUT_DIR="${OUT_DIR}/kld_gate"
KLD_STAGE_DIR="${KLD_OUT_DIR}/candidates"
KLD_GATE_JSON="${KLD_OUT_DIR}/kld_gate_report.json"
KLD_GATE_MD="${KLD_OUT_DIR}/kld_gate_report.md"
RESOLVED_FIXED_BASE_DIR="${BENCH_FIXED_BASE_DIR:-${DEFAULT_FIXED_BASE_DIR}}"
REPORT_MD="${OUT_DIR}/agy_verify_report.md"
REPORT_JSON="${OUT_DIR}/agy_verify_summary.json"

STATE_BASE="${TMPDIR:-/tmp}"
if [[ -d /dev/shm && -w /dev/shm ]]; then
  STATE_BASE="/dev/shm"
fi
STATE_DIR="$(mktemp -d "${STATE_BASE}/agy_verify_state.XXXXXX")"
PREFLIGHT_TSV="${STATE_DIR}/preflight.tsv"
STAGES_TSV="${STATE_DIR}/stages.tsv"
: > "${PREFLIGHT_TSV}"
: > "${STAGES_TSV}"

cleanup_state() {
  local rc=$?
  local pids
  pids="$(jobs -pr 2>/dev/null || true)"
  if [[ -n "${pids}" ]]; then
    local pid
    for pid in ${pids}; do
      kill -TERM "${pid}" 2>/dev/null || true
    done
    sleep 0.2
    for pid in ${pids}; do
      kill -KILL "${pid}" 2>/dev/null || true
    done
  fi
  rm -rf "${STATE_DIR}"
  return "${rc}"
}
trap cleanup_state EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

RUN_START_EPOCH="$(date +%s)"
OVERALL_FAILED=0
PREFLIGHT_FAIL_COUNT=0
PREFLIGHT_WARN_COUNT=0

sanitize_tsv() {
  printf '%s' "$1" | tr '\t\r\n' '   '
}

record_preflight() {
  local check_id="$1" status="$2" observed="$3" detail="$4"
  printf '%s\t%s\t%s\t%s\n' \
    "$(sanitize_tsv "${check_id}")" \
    "$(sanitize_tsv "${status}")" \
    "$(sanitize_tsv "${observed}")" \
    "$(sanitize_tsv "${detail}")" >> "${PREFLIGHT_TSV}"
  case "${status}" in
    PASS) echo -e "  ${C_GREEN}[PASS]${C_RESET} ${check_id}: ${observed} (${detail})" ;;
    WARN)
      PREFLIGHT_WARN_COUNT=$((PREFLIGHT_WARN_COUNT + 1))
      echo -e "  ${C_YELLOW}[WARN]${C_RESET} ${check_id}: ${observed} (${detail})"
      ;;
    FAIL)
      PREFLIGHT_FAIL_COUNT=$((PREFLIGHT_FAIL_COUNT + 1))
      echo -e "  ${C_RED}[FAIL]${C_RESET} ${check_id}: ${observed} (${detail})" >&2
      ;;
  esac
}

record_stage() {
  local stage_id="$1" name="$2" status="$3" rc="$4" dur_s="$5" cmd_str="$6" log_file="$7"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(sanitize_tsv "${stage_id}")" \
    "$(sanitize_tsv "${name}")" \
    "$(sanitize_tsv "${status}")" \
    "$(sanitize_tsv "${rc}")" \
    "$(sanitize_tsv "${dur_s}")" \
    "$(sanitize_tsv "${cmd_str}")" \
    "$(sanitize_tsv "${log_file}")" >> "${STAGES_TSV}"
}

format_cmd() {
  local out="" arg
  for arg in "$@"; do
    out+="$(printf '%q ' "${arg}")"
  done
  printf '%s' "${out% }"
}

detect_hip_compiler() {
  if [[ -x "${ROCM_PATH}/lib/llvm/bin/clang++" ]]; then
    echo "${ROCM_PATH}/lib/llvm/bin/clang++"
  elif [[ -x "${ROCM_PATH}/llvm/bin/clang++" ]]; then
    echo "${ROCM_PATH}/llvm/bin/clang++"
  elif command -v hipcc >/dev/null 2>&1; then
    command -v hipcc
  elif [[ ${DRY_RUN} -eq 1 ]]; then
    echo "${ROCM_PATH}/lib/llvm/bin/clang++"
  else
    return 1
  fi
}

resolve_rocm_path() {
  local cand pkg_dir
  for cand in "${ROCM_PATH:-}" "/opt/rocm" /opt/rocm-10.2* /opt/rocm-*; do
    [[ -n "${cand}" && -d "${cand}" ]] || continue
    if [[ -x "${cand}/bin/rocminfo" || -d "${cand}/lib" ]]; then
      ROCM_PATH="${cand}"
      return 0
    fi
  done
  if command -v dpkg-query >/dev/null 2>&1; then
    pkg_dir="$(dpkg-query -L amdrocm10.2-gfx1101 2>/dev/null | awk '/^\/opt\/rocm[^\/]*\// { split($0, a, "/"); print "/" a[2] "/" a[3]; exit }' || true)"
    if [[ -n "${pkg_dir}" && -d "${pkg_dir}" ]]; then
      ROCM_PATH="${pkg_dir}"
      return 0
    fi
  fi
  return 0
}

detect_gfx1101_hip_device() {
  if [[ -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
    printf '%s' "${HIP_VISIBLE_DEVICES}"
    return 0
  fi
  local rocminfo_bin=""
  if [[ -x "${ROCM_PATH}/bin/rocminfo" ]]; then
    rocminfo_bin="${ROCM_PATH}/bin/rocminfo"
  elif command -v rocminfo >/dev/null 2>&1; then
    rocminfo_bin="$(command -v rocminfo)"
  fi
  if [[ -n "${rocminfo_bin}" ]]; then
    local idx
    idx="$("${rocminfo_bin}" 2>/dev/null | awk '
      function flush_agent() {
        if (in_agent && is_gpu) {
          if (arch == "gfx1101") { print gpu_idx; found=1; exit 0 }
          gpu_idx++
        }
      }
      /^[[:space:]]*Agent[[:space:]]+[0-9]+/ { flush_agent(); in_agent=1; is_gpu=0; arch="" }
      in_agent && /^[[:space:]]*Device Type:[[:space:]]*GPU/ { is_gpu=1 }
      in_agent && /^[[:space:]]*Name:[[:space:]]*gfx[0-9a-z]+/ { if (arch == "") arch=$2 }
      END { if (!found) flush_agent() }
    ' || true)"
    if [[ "${idx}" =~ ^[0-9]+$ ]]; then
      printf '%s' "${idx}"
      return 0
    fi
  fi
  printf '0'
}

# ==============================================================================
# Stage 1: Preflight (/dev/kfd, rocminfo, ulimit -l, THP madvise, MemAvailable)
# ==============================================================================
stage_1_preflight() {
  local t0 t1 dur status rc
  t0="$(date +%s)"
  echo -e "${C_CYAN}=== [Stage 1/6] Preflight: Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 (${TARGET_ARCH}) ===${C_RESET}"

  resolve_rocm_path
  if [[ -d "${ROCM_PATH}" ]]; then
    export ROCM_PATH
    export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/lib/llvm/bin:${PATH}"
    export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  fi

  # 1a. OS & Kernel
  local os_pretty="unknown" kernel_rel
  kernel_rel="$(uname -r 2>/dev/null || echo unknown)"
  if [[ -r /etc/os-release ]]; then
    os_pretty="$(. /etc/os-release 2>/dev/null && printf '%s' "${PRETTY_NAME:-unknown}")"
  fi
  if [[ "$(uname -s)" == "Linux" ]]; then
    if [[ "${os_pretty}" == *"24.04"* ]]; then
      record_preflight "os_release" "PASS" "${os_pretty} (kernel ${kernel_rel})" "Ubuntu 24.04 LTS detected"
    else
      record_preflight "os_release" "WARN" "${os_pretty} (kernel ${kernel_rel})" "Expected Ubuntu 24.04.5 LTS"
    fi
  else
    record_preflight "os_release" "FAIL" "$(uname -s)" "Bare-metal Linux required"
  fi

  # 1b. /dev/kfd
  if [[ -e /dev/kfd ]]; then
    if [[ -r /dev/kfd && -w /dev/kfd ]]; then
      record_preflight "dev_kfd" "PASS" "/dev/kfd rw" "AMDGPU/KFD device accessible by $(id -un)"
    else
      if [[ ${DRY_RUN} -eq 1 ]]; then
        record_preflight "dev_kfd" "WARN" "/dev/kfd not rw" "Run: sudo usermod -aG render,video $(id -un)"
      else
        record_preflight "dev_kfd" "FAIL" "/dev/kfd not rw" "Run: sudo usermod -aG render,video $(id -un) && newgrp render"
      fi
    fi
  else
    if [[ ${DRY_RUN} -eq 1 ]]; then
      record_preflight "dev_kfd" "WARN" "missing" "Expected on non-GPU host during --dry-run"
    else
      record_preflight "dev_kfd" "FAIL" "missing" "Bare-metal AMDGPU/KFD driver required"
    fi
  fi

  # 1c. rocminfo (gfx1101) & ROCm 10.2.0
  local rocm_ver="unknown"
  if [[ -r "${ROCM_PATH}/.info/version" ]]; then
    rocm_ver="$(head -n1 "${ROCM_PATH}/.info/version" | tr -d '\r\n')"
  fi
  if command -v rocminfo >/dev/null 2>&1; then
    local rocminfo_out=""
    rocminfo_out="$(rocminfo 2>/dev/null || true)"
    if grep -q "${TARGET_ARCH}" <<< "${rocminfo_out}"; then
      record_preflight "rocminfo" "PASS" "${TARGET_ARCH} (ROCm ${rocm_ver})" "Native RX 7800 XT detected via rocminfo"
    else
      if [[ ${DRY_RUN} -eq 1 ]]; then
        record_preflight "rocminfo" "WARN" "no ${TARGET_ARCH} (ROCm ${rocm_ver})" "Dry-run continues; verify HIP_VISIBLE_DEVICES=0"
      else
        record_preflight "rocminfo" "FAIL" "no ${TARGET_ARCH} (ROCm ${rocm_ver})" "rocminfo did not report ${TARGET_ARCH}"
      fi
    fi
  elif [[ -d /sys/class/kfd/kfd/topology/nodes ]] && grep -rn "gfx_target_version 110001" /sys/class/kfd/kfd/topology/nodes/*/properties >/dev/null 2>&1; then
    record_preflight "rocminfo" "WARN" "KFD sysfs gfx_target_version=110001" "rocminfo binary not in PATH; add ${ROCM_PATH}/bin"
  else
    if [[ ${DRY_RUN} -eq 1 ]]; then
      record_preflight "rocminfo" "WARN" "not found (ROCm ${rocm_ver})" "Expected on non-GPU host during --dry-run"
    else
      record_preflight "rocminfo" "FAIL" "not found" "Install ROCm 10.2.0 or pass --rocm-path"
    fi
  fi

  # 1d. ulimit -l (locked memory for pinned HIP/KFD buffers & Host-DMA)
  local memlock_val
  memlock_val="$(ulimit -l 2>/dev/null || echo unknown)"
  if [[ "${memlock_val}" == "unlimited" ]]; then
    record_preflight "ulimit_l" "PASS" "unlimited" "Sufficient for KFD pinned memory & Host-DMA"
  elif [[ "${memlock_val}" =~ ^[0-9]+$ ]]; then
    if [[ "${memlock_val}" -ge "${MIN_MEMLOCK_KIB}" ]]; then
      record_preflight "ulimit_l" "PASS" "${memlock_val} KiB" "Meets >= ${MIN_MEMLOCK_KIB} KiB threshold"
    else
      local ul_status="WARN"
      [[ ${STRICT_PREFLIGHT} -eq 1 && ${DRY_RUN} -eq 0 ]] && ul_status="FAIL"
      record_preflight "ulimit_l" "${ul_status}" "${memlock_val} KiB" "Below ${MIN_MEMLOCK_KIB} KiB; set '* soft/hard memlock unlimited' in /etc/security/limits.conf"
    fi
  else
    record_preflight "ulimit_l" "WARN" "${memlock_val}" "Could not parse ulimit -l"
  fi

  # 1e. THP (Transparent Huge Pages) == madvise
  local thp_file="/sys/kernel/mm/transparent_hugepage/enabled"
  if [[ -r "${thp_file}" ]]; then
    local thp_val
    thp_val="$(cat "${thp_file}" 2>/dev/null || echo unknown)"
    if [[ "${thp_val}" == *"[madvise]"* ]]; then
      record_preflight "thp_madvise" "PASS" "${thp_val}" "THP configured to madvise"
    else
      local thp_status="WARN"
      [[ ${STRICT_PREFLIGHT} -eq 1 && ${DRY_RUN} -eq 0 ]] && thp_status="FAIL"
      record_preflight "thp_madvise" "${thp_status}" "${thp_val}" "Expected [madvise]; run: echo madvise | sudo tee ${thp_file}"
    fi
  else
    record_preflight "thp_madvise" "WARN" "unreadable (${thp_file})" "THP sysfs unavailable"
  fi

  # 1f. MemAvailable (/proc/meminfo)
  if [[ -r /proc/meminfo ]]; then
    local mem_avail_kb mem_total_kb mem_avail_gib mem_total_gib
    mem_avail_kb="$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo || true)"
    mem_total_kb="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo || true)"
    if [[ "${mem_avail_kb}" =~ ^[0-9]+$ ]]; then
      mem_avail_gib="$(awk -v kb="${mem_avail_kb}" 'BEGIN {printf "%.2f", kb / 1048576.0}')"
      mem_total_gib="$(awk -v kb="${mem_total_kb:-0}" 'BEGIN {printf "%.2f", kb / 1048576.0}')"
      local min_kb=$(( MIN_MEM_AVAIL_GIB * 1048576 ))
      if [[ "${mem_avail_kb}" -ge "${min_kb}" ]]; then
        record_preflight "mem_available" "PASS" "${mem_avail_gib} GiB / ${mem_total_gib} GiB" "Meets >= ${MIN_MEM_AVAIL_GIB} GiB headroom for Q5_1 PLE + Host-DMA"
      else
        local mem_status="WARN"
        [[ ${STRICT_PREFLIGHT} -eq 1 && ${DRY_RUN} -eq 0 ]] && mem_status="FAIL"
        record_preflight "mem_available" "${mem_status}" "${mem_avail_gib} GiB / ${mem_total_gib} GiB" "Below ${MIN_MEM_AVAIL_GIB} GiB; close background apps or drop caches"
      fi
    else
      record_preflight "mem_available" "WARN" "unparsed" "Could not read MemAvailable from /proc/meminfo"
    fi
  else
    record_preflight "mem_available" "WARN" "missing /proc/meminfo" "Unable to inspect host memory"
  fi

  # 1g. Toolchain & Child Scripts
  local missing_tools=()
  for bin in cmake ctest python3; do
    command -v "${bin}" >/dev/null 2>&1 || missing_tools+=("${bin}")
  done
  if [[ ${#missing_tools[@]} -eq 0 ]]; then
    record_preflight "toolchain" "PASS" "cmake, ctest, python3" "All required build/report tools present"
  else
    if [[ ${DRY_RUN} -eq 1 ]]; then
      record_preflight "toolchain" "WARN" "missing: ${missing_tools[*]}" "Dry-run continues"
    else
      record_preflight "toolchain" "FAIL" "missing: ${missing_tools[*]}" "Install required tools before running"
    fi
  fi

  if [[ -x "${TUNE_SCRIPT}" && -x "${BENCH_SCRIPT}" && -f "${KLD_GATE_SCRIPT}" ]]; then
    record_preflight "child_scripts" "PASS" "TUNE + BENCH + verify_kld_gate.py" "All companion Linux verification scripts found"
  else
    record_preflight "child_scripts" "FAIL" "missing or non-executable" "Expected ${TUNE_SCRIPT}, ${BENCH_SCRIPT}, and ${KLD_GATE_SCRIPT}"
  fi

  # 1h. Environment hygiene (gfx1101 native, avoid TheRock #9306 queue hazard)
  local hygiene_cleared=0
  if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    unset HSA_OVERRIDE_GFX_VERSION
    hygiene_cleared=1
    record_preflight "env_hygiene_hsa" "WARN" "unset HSA_OVERRIDE_GFX_VERSION" "Cleared override for native ${TARGET_ARCH}"
  fi
  if [[ -n "${GPU_MAX_HW_QUEUES:-}" ]]; then
    unset GPU_MAX_HW_QUEUES
    hygiene_cleared=1
    record_preflight "env_hygiene_queues" "WARN" "unset GPU_MAX_HW_QUEUES" "Cleared TheRock #9306 queue hazard"
  fi
  export HIP_VISIBLE_DEVICES="$(detect_gfx1101_hip_device)"
  export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES}}"
  if [[ ${hygiene_cleared} -eq 0 ]]; then
    record_preflight "env_hygiene" "PASS" "clean" "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES}, no hazardous overrides"
  fi

  # 1i. HIP_FORCE_DEV_KERNARG check (warn if explicitly set to 0)
  if [[ "${HIP_FORCE_DEV_KERNARG:-}" == "0" ]]; then
    record_preflight "hip_force_dev_kernarg" "WARN" "HIP_FORCE_DEV_KERNARG=0" "Explicitly disabled; leave unset or 1 on ROCm 10.2.0 gfx1101 to avoid kernel-arg dispatch overhead"
  else
    record_preflight "hip_force_dev_kernarg" "PASS" "${HIP_FORCE_DEV_KERNARG:-unset (default)}" "Not forced to 0 (safe for ROCm 10.2.0 gfx1101)"
  fi

  t1="$(date +%s)"; dur=$((t1 - t0))
  if [[ ${PREFLIGHT_FAIL_COUNT} -gt 0 ]]; then
    status="FAIL"; rc=1; OVERALL_FAILED=1
  elif [[ ${DRY_RUN} -eq 1 ]]; then
    status="DRY_RUN"; rc=0
  else
    status="PASS"; rc=0
  fi
  record_stage "01_preflight" "Preflight (/dev/kfd, rocminfo, ulimit -l, THP, MemAvailable)" "${status}" "${rc}" "${dur}" "internal:stage_1_preflight" ""
  return "${rc}"
}

# ==============================================================================
# Stage 2: Release HIP CMake Build (gfx1101 + Tests + GDN MMA)
# ==============================================================================
stage_2_cmake_build() {
  local t0 t1 dur log_file="${LOG_DIR}/02_cmake_build.log"
  t0="$(date +%s)"
  echo -e "\n${C_CYAN}=== [Stage 2/6] Release HIP CMake Build (${TARGET_ARCH}, Tests=ON, GDN_MMA=ON) ===${C_RESET}"

  if [[ ${SKIP_BUILD} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}[SKIP]${C_RESET} --skip-build specified; reusing ${BUILD_DIR}"
    record_stage "02_cmake_build" "Release HIP CMake Build" "SKIPPED" "0" "0" "skipped (--skip-build)" ""
    return 0
  fi

  local hip_compiler=""
  if ! hip_compiler="$(detect_hip_compiler)"; then
    echo -e "  ${C_RED}[FAIL]${C_RESET} ROCm clang++/hipcc not found under ${ROCM_PATH}." >&2
    t1="$(date +%s)"; dur=$((t1 - t0))
    OVERALL_FAILED=1
    record_stage "02_cmake_build" "Release HIP CMake Build" "FAIL" "1" "${dur}" "detect_hip_compiler(${ROCM_PATH})" "${log_file}"
    return 1
  fi

  local generator_args=()
  command -v ninja >/dev/null 2>&1 && generator_args=(-G Ninja)

  local cmake_cfg=(
    cmake
    -S "${ENGINE_SRC}"
    -B "${BUILD_DIR}"
    "${generator_args[@]}"
    -DCMAKE_BUILD_TYPE=Release
    -DSTRATA_GEOMETRY=q4_lite
    -DSTRATA_ENABLE_HIP=ON
    -DSTRATA_ENABLE_CUDA=OFF
    -DCMAKE_HIP_ARCHITECTURES="${TARGET_ARCH}"
    -DCMAKE_PREFIX_PATH="${ROCM_PATH}"
    -DCMAKE_HIP_COMPILER="${hip_compiler}"
    -DSTRATA_BUILD_TESTS=ON
    -DSTRATA_GDN_MMA=ON
    -DSTRATA_NATIVE_EXPERTS=ON
    -DSTRATA_OWN_CPU_QUANT=ON
    -DSTRATA_Q6K_EXPERTS=ON
    -DSTRATA_ENABLE_KV_FP8="$( [[ ${ENABLE_KV_FP8} -eq 1 ]] && echo ON || echo OFF )"
  )
  local cmake_bld=(cmake --build "${BUILD_DIR}" -j "${BUILD_JOBS}")
  local full_cmd="$(format_cmd "${cmake_cfg[@]}") && $(format_cmd "${cmake_bld[@]}")"

  if [[ ${DRY_RUN} -eq 1 ]]; then
    [[ ${DO_REBUILD} -eq 1 ]] && echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} rm -rf \"${BUILD_DIR}\""
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} $(format_cmd "${cmake_cfg[@]}")"
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} $(format_cmd "${cmake_bld[@]}")"
    t1="$(date +%s)"; dur=$((t1 - t0))
    record_stage "02_cmake_build" "Release HIP CMake Build" "DRY_RUN" "0" "${dur}" "${full_cmd}" "${log_file}"
    return 0
  fi

  mkdir -p "${LOG_DIR}"
  [[ ${DO_REBUILD} -eq 1 && -d "${BUILD_DIR}" ]] && rm -rf "${BUILD_DIR}"

  local rc=0
  {
    echo ">>> $(format_cmd "${cmake_cfg[@]}")" &&
    "${cmake_cfg[@]}" &&
    echo ">>> $(format_cmd "${cmake_bld[@]}")" &&
    "${cmake_bld[@]}"
  } 2>&1 | tee "${log_file}" || rc=${PIPESTATUS[0]}

  t1="$(date +%s)"; dur=$((t1 - t0))
  if [[ ${rc} -eq 0 ]]; then
    echo -e "  ${C_GREEN}[PASS]${C_RESET} CMake build completed in ${dur}s (${BUILD_DIR})"
    record_stage "02_cmake_build" "Release HIP CMake Build" "PASS" "0" "${dur}" "${full_cmd}" "${log_file}"
  else
    echo -e "  ${C_RED}[FAIL]${C_RESET} CMake build exited with code ${rc} (log: ${log_file})" >&2
    OVERALL_FAILED=1
    record_stage "02_cmake_build" "Release HIP CMake Build" "FAIL" "${rc}" "${dur}" "${full_cmd}" "${log_file}"
  fi
  return "${rc}"
}

# ==============================================================================
# Stage 3: ctest --output-on-failure
# ==============================================================================
stage_3_ctest() {
  local t0 t1 dur log_file="${LOG_DIR}/03_ctest.log"
  t0="$(date +%s)"
  echo -e "\n${C_CYAN}=== [Stage 3/6] CTest Suite (ctest --output-on-failure) ===${C_RESET}"

  if [[ ${SKIP_CTEST} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}[SKIP]${C_RESET} --skip-ctest specified"
    record_stage "03_ctest" "CTest (--output-on-failure)" "SKIPPED" "0" "0" "skipped (--skip-ctest)" ""
    return 0
  fi

  local ctest_cmd=(
    ctest
    --test-dir "${BUILD_DIR}"
    --output-on-failure
    --timeout "${CTEST_TIMEOUT}"
    -j "${CTEST_JOBS}"
  )
  [[ -n "${CTEST_REGEX}" ]] && ctest_cmd+=(-R "${CTEST_REGEX}")
  local cmd_str="$(format_cmd "${ctest_cmd[@]}")"

  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} ${cmd_str}"
    t1="$(date +%s)"; dur=$((t1 - t0))
    record_stage "03_ctest" "CTest (--output-on-failure)" "DRY_RUN" "0" "${dur}" "${cmd_str}" "${log_file}"
    return 0
  fi

  mkdir -p "${LOG_DIR}"
  local rc=0
  "${ctest_cmd[@]}" 2>&1 | tee "${log_file}" || rc=${PIPESTATUS[0]}

  t1="$(date +%s)"; dur=$((t1 - t0))
  if [[ ${rc} -eq 0 ]]; then
    echo -e "  ${C_GREEN}[PASS]${C_RESET} ctest passed in ${dur}s"
    record_stage "03_ctest" "CTest (--output-on-failure)" "PASS" "0" "${dur}" "${cmd_str}" "${log_file}"
  else
    echo -e "  ${C_RED}[FAIL]${C_RESET} ctest exited with code ${rc} (log: ${log_file})" >&2
    OVERALL_FAILED=1
    record_stage "03_ctest" "CTest (--output-on-failure)" "FAIL" "${rc}" "${dur}" "${cmd_str}" "${log_file}"
  fi
  return "${rc}"
}

# ==============================================================================
# Stage 4: tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh --stage-to-build
# ==============================================================================
stage_4_tune_hipblaslt() {
  local t0 t1 dur log_file="${LOG_DIR}/04_tune_hipblaslt.log"
  t0="$(date +%s)"
  echo -e "\n${C_CYAN}=== [Stage 4/6] hipBLASLt Calibration (TUNE-HIPBLASLT-GFX1101-LINUX.sh --stage-to-build) ===${C_RESET}"

  if [[ ${SKIP_TUNE} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}[SKIP]${C_RESET} --skip-tune specified"
    record_stage "04_tune_hipblaslt" "hipBLASLt Tune (--stage-to-build)" "SKIPPED" "0" "0" "skipped (--skip-tune)" ""
    return 0
  fi

  local tune_cmd=(
    "${TUNE_SCRIPT}"
    --build-dir "${BUILD_DIR}"
    --rocm-path "${ROCM_PATH}"
    --out-dir "${TUNE_OUT_DIR}"
    --mode "${TUNE_MODE}"
    --stage-to-build
  )
  [[ -n "${TUNE_TOKENS}" ]] && tune_cmd+=(--tokens "${TUNE_TOKENS}")
  [[ ${INSTALL_TUNING_TO_REPO} -eq 1 ]] && tune_cmd+=(--install-to-repo)
  [[ ${DRY_RUN} -eq 1 ]] && tune_cmd+=(--dry-run)
  local cmd_str="$(format_cmd "${tune_cmd[@]}")"

  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} ${cmd_str}"
    local rc=0
    "${tune_cmd[@]}" || rc=$?
    t1="$(date +%s)"; dur=$((t1 - t0))
    if [[ ${rc} -eq 0 ]]; then
      record_stage "04_tune_hipblaslt" "hipBLASLt Tune (--stage-to-build)" "DRY_RUN" "0" "${dur}" "${cmd_str}" "${log_file}"
    else
      OVERALL_FAILED=1
      record_stage "04_tune_hipblaslt" "hipBLASLt Tune (--stage-to-build)" "FAIL" "${rc}" "${dur}" "${cmd_str}" "${log_file}"
    fi
    return "${rc}"
  fi

  mkdir -p "${LOG_DIR}"
  local rc=0
  "${tune_cmd[@]}" 2>&1 | tee "${log_file}" || rc=${PIPESTATUS[0]}

  t1="$(date +%s)"; dur=$((t1 - t0))
  if [[ ${rc} -eq 0 ]]; then
    echo -e "  ${C_GREEN}[PASS]${C_RESET} hipBLASLt tuning staged to ${BUILD_DIR}/tuning in ${dur}s"
    record_stage "04_tune_hipblaslt" "hipBLASLt Tune (--stage-to-build)" "PASS" "0" "${dur}" "${cmd_str}" "${log_file}"
  else
    echo -e "  ${C_RED}[FAIL]${C_RESET} hipBLASLt tuning exited with code ${rc} (log: ${log_file})" >&2
    OVERALL_FAILED=1
    record_stage "04_tune_hipblaslt" "hipBLASLt Tune (--stage-to-build)" "FAIL" "${rc}" "${dur}" "${cmd_str}" "${log_file}"
  fi
  return "${rc}"
}

# ==============================================================================
# Stage 5: tools/BENCH-LONGCTX-RX7800XT-LINUX.sh --record-baseline --arms WaveSTMatrix --fail-on-reject
# ==============================================================================
stage_5_bench_longctx() {
  local t0 t1 dur log_file="${LOG_DIR}/05_bench_longctx.log"
  t0="$(date +%s)"
  echo -e "\n${C_CYAN}=== [Stage 5/6] Long-Context WaveSTMatrix Benchmark & Fixed-Baseline KLD Gate ===${C_RESET}"

  if [[ ${SKIP_BENCH} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}[SKIP]${C_RESET} --skip-bench specified"
    record_stage "05_bench_longctx" "Long-Ctx Bench (${BENCH_ARMS})" "SKIPPED" "0" "0" "skipped (--skip-bench)" ""
    return 0
  fi

  local bench_cmd=(
    "${BENCH_SCRIPT}"
    --build-dir "${BUILD_DIR}"
    --rocm-path "${ROCM_PATH}"
    --out-dir "${BENCH_OUT_DIR}"
    --record-baseline
    --arms "${BENCH_ARMS}"
    --fail-on-reject
  )
  [[ -n "${BENCH_CONTEXTS}" ]]         && bench_cmd+=(--contexts "${BENCH_CONTEXTS}")
  [[ -n "${BENCH_WORKLOADS}" ]]        && bench_cmd+=(--workloads "${BENCH_WORKLOADS}")
  [[ -n "${BENCH_MODEL_SHARD1}" ]]     && bench_cmd+=(--model-shard1 "${BENCH_MODEL_SHARD1}")
  [[ -n "${BENCH_PLE_PATH}" ]]         && bench_cmd+=(--ple-path "${BENCH_PLE_PATH}")
  [[ -n "${BENCH_FIXED_BASE_DIR}" ]]   && bench_cmd+=(--fixed-base-dir "${BENCH_FIXED_BASE_DIR}")
  [[ -n "${BENCH_GEN_TOKENS}" ]]       && bench_cmd+=(--gen-tokens "${BENCH_GEN_TOKENS}")
  [[ -n "${BENCH_MTP}" ]]              && bench_cmd+=(--mtp "${BENCH_MTP}")
  [[ -n "${BENCH_EXPERT_PROFILE}" ]]   && bench_cmd+=(--expert-profile "${BENCH_EXPERT_PROFILE}")
  [[ -n "${BENCH_NATIVE_HEAD_GGUF}" ]] && bench_cmd+=(--native-head-gguf "${BENCH_NATIVE_HEAD_GGUF}")
  [[ -n "${BENCH_SCRIPT_BAN_FILE}" ]]  && bench_cmd+=(--script-ban-file "${BENCH_SCRIPT_BAN_FILE}")
  [[ ${BENCH_USE_FULL_RAM_PLE} -eq 1 ]] && bench_cmd+=(--use-full-ram-ple)
  [[ ${DRY_RUN} -eq 1 ]]               && bench_cmd+=(--dry-run)
  local cmd_str="$(format_cmd "${bench_cmd[@]}")"

  echo -e "  ${C_GRAY}[MTP Check] On gfx1101 with --mtp active, verify draft_n_accepted > 0 (PolyStrata #433 guard).${C_RESET}"

  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} ${cmd_str}"
    local rc=0
    "${bench_cmd[@]}" || rc=$?
    t1="$(date +%s)"; dur=$((t1 - t0))
    if [[ ${rc} -eq 0 ]]; then
      record_stage "05_bench_longctx" "Long-Ctx Bench (${BENCH_ARMS})" "DRY_RUN" "0" "${dur}" "${cmd_str}" "${log_file}"
    else
      OVERALL_FAILED=1
      record_stage "05_bench_longctx" "Long-Ctx Bench (${BENCH_ARMS})" "FAIL" "${rc}" "${dur}" "${cmd_str}" "${log_file}"
    fi
    return "${rc}"
  fi

  mkdir -p "${LOG_DIR}"
  local rc=0
  "${bench_cmd[@]}" 2>&1 | tee "${log_file}" || rc=${PIPESTATUS[0]}

  t1="$(date +%s)"; dur=$((t1 - t0))
  if [[ ${rc} -eq 0 ]]; then
    echo -e "  ${C_GREEN}[PASS]${C_RESET} Long-context WaveSTMatrix benchmark & KLD gate passed in ${dur}s"
    record_stage "05_bench_longctx" "Long-Ctx Bench (${BENCH_ARMS})" "PASS" "0" "${dur}" "${cmd_str}" "${log_file}"
  else
    echo -e "  ${C_RED}[FAIL]${C_RESET} Long-context benchmark exited with code ${rc} (log: ${log_file})" >&2
    OVERALL_FAILED=1
    record_stage "05_bench_longctx" "Long-Ctx Bench (${BENCH_ARMS})" "FAIL" "${rc}" "${dur}" "${cmd_str}" "${log_file}"
  fi
  return "${rc}"
}

# ==============================================================================
# Stage 5b: Fixed-Baseline KLD Gate (python3 tools/verify_kld_gate.py vs base_w9)
# ==============================================================================
stage_5b_verify_kld_gate() {
  local t0 t1 dur log_file="${LOG_DIR}/05b_kld_gate.log"
  t0="$(date +%s)"
  echo -e "\n${C_CYAN}=== [Stage 5b/6] Fixed-Baseline KLD Gate (verify_kld_gate.py vs base_w9) ===${C_RESET}"

  if [[ ${SKIP_KLD_GATE} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}[SKIP]${C_RESET} --skip-kld-gate specified"
    record_stage "05b_kld_gate" "Fixed-Baseline KLD Gate (verify_kld_gate.py)" "SKIPPED" "0" "0" "skipped (--skip-kld-gate)" ""
    return 0
  fi

  if [[ ${SKIP_BENCH} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}[SKIP]${C_RESET} --skip-bench specified; skipping KLD gate"
    record_stage "05b_kld_gate" "Fixed-Baseline KLD Gate (verify_kld_gate.py)" "SKIPPED" "0" "0" "skipped (--skip-bench)" ""
    return 0
  fi

  local kld_cmd=(
    python3
    "${KLD_GATE_SCRIPT}"
    --baseline "${RESOLVED_FIXED_BASE_DIR}"
    --candidates-dir "${KLD_STAGE_DIR}"
    --gold-threshold "${KLD_GOLD_THRESHOLD}"
    --silver-threshold "${KLD_SILVER_THRESHOLD}"
    --fail-on-reject
    --out-json "${KLD_GATE_JSON}"
    --out-md "${KLD_GATE_MD}"
  )
  local cmd_str="$(format_cmd "${kld_cmd[@]}")"

  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} ${cmd_str}"
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} python3 ${KLD_GATE_SCRIPT} --self-test"
    local rc=0
    python3 "${KLD_GATE_SCRIPT}" --self-test || rc=$?
    t1="$(date +%s)"; dur=$((t1 - t0))
    if [[ ${rc} -eq 0 ]]; then
      echo -e "  ${C_GREEN}[DRY_RUN]${C_RESET} verify_kld_gate.py --self-test passed (Gold <= ${KLD_GOLD_THRESHOLD}, Silver <= ${KLD_SILVER_THRESHOLD}, REJECT > ${KLD_SILVER_THRESHOLD})"
      record_stage "05b_kld_gate" "Fixed-Baseline KLD Gate (verify_kld_gate.py)" "DRY_RUN" "0" "${dur}" "${cmd_str}" "${log_file}"
    else
      echo -e "  ${C_RED}[FAIL]${C_RESET} verify_kld_gate.py --self-test failed (rc=${rc})" >&2
      OVERALL_FAILED=1
      record_stage "05b_kld_gate" "Fixed-Baseline KLD Gate (verify_kld_gate.py)" "FAIL" "${rc}" "${dur}" "${cmd_str}" "${log_file}"
    fi
    return "${rc}"
  fi

  mkdir -p "${LOG_DIR}" "${KLD_OUT_DIR}"

  if [[ ! -d "${RESOLVED_FIXED_BASE_DIR}" ]]; then
    echo -e "  ${C_RED}[FAIL]${C_RESET} Fixed baseline directory not found: ${RESOLVED_FIXED_BASE_DIR}" >&2
    t1="$(date +%s)"; dur=$((t1 - t0))
    OVERALL_FAILED=1
    record_stage "05b_kld_gate" "Fixed-Baseline KLD Gate (verify_kld_gate.py)" "FAIL" "2" "${dur}" "${cmd_str}" "${log_file}"
    return 2
  fi

  # Stage candidate arm logit dumps from Stage 5 into <KLD_STAGE_DIR>/<arm>/<case>.logits
  # so verify_kld_gate.py matches each arm directly against base_w9/<ctx>_<workload>.logits.
  rm -rf "${KLD_STAGE_DIR}"
  mkdir -p "${KLD_STAGE_DIR}"

  local staged_count=0
  staged_count="$(python3 - "${BENCH_OUT_DIR}" "${RESOLVED_FIXED_BASE_DIR}" "${KLD_STAGE_DIR}" <<'PYEOF'
import json
import os
import sys
from pathlib import Path

bench_dir = Path(sys.argv[1])
base_dir = Path(sys.argv[2])
stage_dir = Path(sys.argv[3])
exts = (".logits", ".bin", ".f32")

staged = 0

def link_file(arm: str, case_name: str, src_path: Path) -> bool:
    global staged
    if not src_path.is_file() or src_path.stat().st_size == 0:
        return False
    arm_dir = stage_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    dst = arm_dir / case_name
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src_path.resolve(), dst)
    staged += 1
    return True

summary_json = bench_dir / "longctx_summary.json"
if summary_json.is_file():
    try:
        raw = json.loads(summary_json.read_text(encoding="utf-8"))
        for rec in raw.get("records", []):
            arm = str(rec.get("arm", "")).strip()
            ctx = str(rec.get("ctx", "")).strip()
            workload = str(rec.get("workload", "")).strip()
            logits_s = str(rec.get("logits_file", "")).strip()
            if not arm or arm == "base_w9" or not ctx or not workload or not logits_s:
                continue
            src_p = Path(logits_s)
            if src_p.is_file():
                ext = src_p.suffix or ".logits"
                link_file(arm, f"{ctx}_{workload}{ext}", src_p)
    except Exception:
        pass

if staged == 0 and bench_dir.is_dir():
    # Fallback 1: existing arm subdirectories under bench_dir
    for entry in sorted(bench_dir.iterdir()):
        if not entry.is_dir() or entry.name == "base_w9":
            continue
        for f in sorted(entry.iterdir()):
            if f.is_file() and f.suffix.lower() in exts:
                link_file(entry.name, f.name, f)

if staged == 0 and bench_dir.is_dir() and base_dir.is_dir():
    # Fallback 2: flat <ctx>_<workload>_<arm>.logits matched against base_w9 stems
    base_stems = sorted(
        [p.stem for p in base_dir.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=len,
        reverse=True,
    )
    for f in sorted(bench_dir.iterdir()):
        if not f.is_file() or f.suffix.lower() not in exts:
            continue
        for stem in base_stems:
            prefix = stem + "_"
            if f.stem.startswith(prefix):
                arm = f.stem[len(prefix):]
                if arm and arm != "base_w9":
                    link_file(arm, f"{stem}{f.suffix}", f)
                break

print(staged)
PYEOF
  )"

  if [[ "${staged_count}" == "0" ]]; then
    if [[ "${BENCH_ARMS}" == "base_w9" ]]; then
      echo -e "  ${C_YELLOW}[SKIP]${C_RESET} Baseline-only run (--arms base_w9); no candidate arms to gate against base_w9."
      t1="$(date +%s)"; dur=$((t1 - t0))
      record_stage "05b_kld_gate" "Fixed-Baseline KLD Gate (verify_kld_gate.py)" "SKIPPED" "0" "${dur}" "skipped (baseline-only run)" ""
      return 0
    fi
    echo -e "  ${C_RED}[FAIL]${C_RESET} No candidate arm logit dumps found under ${BENCH_OUT_DIR} to verify against ${RESOLVED_FIXED_BASE_DIR}." >&2
    t1="$(date +%s)"; dur=$((t1 - t0))
    OVERALL_FAILED=1
    record_stage "05b_kld_gate" "Fixed-Baseline KLD Gate (verify_kld_gate.py)" "FAIL" "2" "${dur}" "${cmd_str}" "${log_file}"
    return 2
  fi

  local rc=0
  "${kld_cmd[@]}" 2>&1 | tee "${log_file}" || rc=${PIPESTATUS[0]}

  local overall_grade="UNKNOWN"
  if [[ -f "${KLD_GATE_JSON}" ]]; then
    overall_grade="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1], encoding="utf-8")); print(d.get("summary",{}).get("overall_grade","UNKNOWN"))' "${KLD_GATE_JSON}" 2>/dev/null || echo "UNKNOWN")"
  fi

  t1="$(date +%s)"; dur=$((t1 - t0))
  if [[ ${rc} -eq 0 ]]; then
    echo -e "  ${C_GREEN}[PASS]${C_RESET} Fixed-Baseline KLD Gate passed (overall=${overall_grade}, staged=${staged_count} dumps, ${dur}s)"
    record_stage "05b_kld_gate" "Fixed-Baseline KLD Gate (verify_kld_gate.py)" "PASS" "0" "${dur}" "${cmd_str}" "${log_file}"
  else
    echo -e "  ${C_RED}[FAIL]${C_RESET} Fixed-Baseline KLD Gate failed (overall=${overall_grade}, rc=${rc}, log: ${log_file})" >&2
    OVERALL_FAILED=1
    record_stage "05b_kld_gate" "Fixed-Baseline KLD Gate (verify_kld_gate.py)" "FAIL" "${rc}" "${dur}" "${cmd_str}" "${log_file}"
  fi
  return "${rc}"
}

# ==============================================================================
# Stage 6: Markdown + JSON Summary Report
# ==============================================================================
stage_6_write_report() {
  local run_end_epoch total_dur_s
  run_end_epoch="$(date +%s)"
  total_dur_s=$((run_end_epoch - RUN_START_EPOCH))

  echo -e "\n${C_CYAN}=== [Stage 6/6] Summary Report (Markdown + JSON) ===${C_RESET}"

  if [[ ${DRY_RUN} -eq 1 && ${WRITE_REPORT} -eq 0 ]]; then
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} Would write JSON report -> ${REPORT_JSON}"
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} Would write Markdown report -> ${REPORT_MD}"
    echo -e "  ${C_GRAY}[INFO]${C_RESET} Pass --write-report with --dry-run (and optionally --out-dir /tmp/...) to materialize dry-run reports."
    return 0
  fi

  mkdir -p "${OUT_DIR}"

  local git_sha="unknown" git_branch="unknown"
  if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git_sha="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    git_branch="$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
  fi

  python3 - \
    "${PREFLIGHT_TSV}" \
    "${STAGES_TSV}" \
    "${REPORT_JSON}" \
    "${REPORT_MD}" \
    "${REPO_ROOT}" \
    "${BUILD_DIR}" \
    "${ROCM_PATH}" \
    "${BENCH_OUT_DIR}" \
    "${LOG_DIR}" \
    "${EXPECTED_HIPBLASLT_VER}" \
    "${RUN_STAMP}" \
    "${total_dur_s}" \
    "${DRY_RUN}" \
    "${OVERALL_FAILED}" \
    "${git_sha}" \
    "${git_branch}" \
    "${KLD_GATE_JSON}" \
    "${KLD_GATE_MD}" \
    "${RESOLVED_FIXED_BASE_DIR}" \
    "${KLD_GOLD_THRESHOLD}" \
    "${KLD_SILVER_THRESHOLD}" <<'PYEOF'
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    preflight_tsv_s,
    stages_tsv_s,
    report_json_s,
    report_md_s,
    repo_root_s,
    build_dir_s,
    rocm_path_s,
    bench_out_dir_s,
    log_dir_s,
    expected_hipblaslt_ver,
    run_stamp,
    total_dur_s,
    dry_run_s,
    overall_failed_s,
    git_sha,
    git_branch,
    kld_gate_json_s,
    kld_gate_md_s,
    resolved_fixed_base_dir_s,
    kld_gold_threshold_s,
    kld_silver_threshold_s,
) = sys.argv[1:22]

dry_run = dry_run_s == "1"
overall_failed = overall_failed_s == "1"
total_dur = int(total_dur_s)

preflight_checks = []
with open(preflight_tsv_s, "r", encoding="utf-8") as f:
    for line in f:
        line = line.rstrip("\n")
        if not line:
            continue
        parts = line.split("\t")
        while len(parts) < 4:
            parts.append("")
        preflight_checks.append({
            "check_id": parts[0],
            "status": parts[1],
            "observed": parts[2],
            "detail": parts[3],
        })

stages = []
with open(stages_tsv_s, "r", encoding="utf-8") as f:
    for line in f:
        line = line.rstrip("\n")
        if not line:
            continue
        parts = line.split("\t")
        while len(parts) < 7:
            parts.append("")
        stages.append({
            "stage_id": parts[0],
            "name": parts[1],
            "status": parts[2],
            "rc": int(parts[3]) if parts[3].lstrip("-").isdigit() else None,
            "duration_s": int(parts[4]) if parts[4].isdigit() else 0,
            "command": parts[5],
            "log_file": parts[6] or None,
        })

# Parse CTest summary if log exists
ctest_summary = None
ctest_log = Path(log_dir_s) / "03_ctest.log"
if ctest_log.is_file():
    text = ctest_log.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"(\d+)% tests passed,\s*(\d+)\s+tests failed out of\s*(\d+)", text)
    if m:
        pct, failed, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
        ctest_summary = {
            "total": total,
            "passed": total - failed,
            "failed": failed,
            "pass_pct": pct,
        }

# Inspect staged hipBLASLt tuning table
staged_table = Path(build_dir_s) / "tuning" / f"gfx1101-hipblaslt-{expected_hipblaslt_ver}.txt"
tuning_summary = {
    "staged_path": str(staged_table),
    "exists": staged_table.is_file(),
    "entries": None,
}
if staged_table.is_file():
    lines = [ln.strip() for ln in staged_table.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    # Subtract header line (STRATA_HIPBLASLT_TUNING_V1/V2) if present
    data_rows = [ln for ln in lines if not ln.startswith("STRATA_HIPBLASLT_TUNING")]
    tuning_summary["entries"] = len(data_rows)

# Inspect longctx_summary.json if present
bench_summary = None
bench_json = Path(bench_out_dir_s) / "longctx_summary.json"
if bench_json.is_file():
    try:
        raw = json.loads(bench_json.read_text(encoding="utf-8"))
        recs = raw.get("records", [])
        tiers = {}
        for r in recs:
            t = r.get("kld_tier", "UNKNOWN")
            tiers[t] = tiers.get(t, 0) + 1
        bench_summary = {
            "summary_json": str(bench_json),
            "report_md": str(Path(bench_out_dir_s) / "longctx_report.md"),
            "fixed_base_dir": raw.get("fixed_base_dir"),
            "record_count": len(recs),
            "kld_tier_counts": tiers,
            "records": recs,
        }
    except Exception as exc:
        bench_summary = {"summary_json": str(bench_json), "parse_error": str(exc)}

# Inspect verify_kld_gate.py report if present
kld_stage = next((st for st in stages if st["stage_id"] == "05b_kld_gate"), None)
kld_gate_json = Path(kld_gate_json_s)
kld_gate_summary = {
    "status": kld_stage["status"] if kld_stage else "NOT_RUN",
    "baseline": resolved_fixed_base_dir_s,
    "thresholds": {
        "gold_max_kl": float(kld_gold_threshold_s),
        "silver_max_kl": float(kld_silver_threshold_s),
    },
    "report_json": str(kld_gate_json),
    "report_md": kld_gate_md_s,
    "overall_grade": None,
    "gate_passed": None,
    "summary": None,
    "arms": [],
}
if kld_gate_json.is_file():
    try:
        kld_raw = json.loads(kld_gate_json.read_text(encoding="utf-8"))
        kld_sum = kld_raw.get("summary") or {}
        kld_gate_summary.update({
            "status": "PASS" if kld_sum.get("gate_passed") else "REJECT",
            "baseline": kld_raw.get("baseline", resolved_fixed_base_dir_s),
            "thresholds": kld_raw.get("thresholds", kld_gate_summary["thresholds"]),
            "overall_grade": kld_sum.get("overall_grade"),
            "gate_passed": kld_sum.get("gate_passed"),
            "summary": kld_sum,
            "arms": kld_raw.get("arms", []),
        })
    except Exception as exc:
        kld_gate_summary["parse_error"] = str(exc)

if kld_gate_summary["overall_grade"]:
    kld_gate_verdict = kld_gate_summary["overall_grade"]
else:
    kld_gate_verdict = kld_gate_summary["status"]

# Inspect Stage 5 records for MTP draft_n_accepted > 0 (PolyStrata #433 guard)
mtp_acceptance_check = {
    "policy": "Verify draft_n_accepted > 0 on gfx1101 when MTP is enabled (PolyStrata #433)",
    "status": "REMINDER",
    "draft_n_total": 0,
    "draft_n_accepted_total": 0,
    "zero_accept_runs": [],
}
if bench_summary and "records" in bench_summary:
    for rec in bench_summary["records"]:
        dn = rec.get("draft_n")
        da = rec.get("draft_n_accepted")
        if isinstance(dn, (int, float)) and dn > 0:
            mtp_acceptance_check["draft_n_total"] += int(dn)
            da_i = int(da) if isinstance(da, (int, float)) else 0
            mtp_acceptance_check["draft_n_accepted_total"] += da_i
            if da_i <= 0:
                mtp_acceptance_check["zero_accept_runs"].append(rec.get("run_id") or rec.get("arm") or "unknown")
    if mtp_acceptance_check["draft_n_total"] > 0:
        if mtp_acceptance_check["zero_accept_runs"] or mtp_acceptance_check["draft_n_accepted_total"] <= 0:
            mtp_acceptance_check["status"] = "WARN_ZERO_ACCEPT"
        else:
            mtp_acceptance_check["status"] = "PASS" 

if overall_failed:
    verdict = "FAIL"
elif dry_run:
    verdict = "DRY_RUN"
else:
    verdict = "PASS"

summary_obj = {
    "schema_version": "strata.agy_verify_rx7800xt_linux.v1",
    "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "run_stamp": run_stamp,
    "verdict": verdict,
    "kld_gate_verdict": kld_gate_verdict,
    "dry_run": dry_run,
    "total_duration_s": total_dur,
    "environment": {
        "hostname": platform.node(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "repo_root": repo_root_s,
        "git_branch": git_branch,
        "git_sha": git_sha,
        "build_dir": build_dir_s,
        "rocm_path": rocm_path_s,
        "target_arch": "gfx1101",
        "target_hardware": "AMD Radeon RX 7800 XT (16 GiB) + Ryzen 7 9700X + 32 GB DDR5",
        "target_stack": "Ubuntu 24.04.5 LTS + ROCm 10.2.0",
    },
    "preflight": preflight_checks,
    "stages": stages,
    "ctest": ctest_summary,
    "hipblaslt_tuning": tuning_summary,
    "longctx_benchmark": bench_summary,
    "kld_gate": kld_gate_summary,
    "mtp_acceptance_check": mtp_acceptance_check,
}

Path(report_json_s).write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

# Render Markdown report
md = [
    "# Antigravity (`agy`) Bare-Metal Verification Report — RX 7800 XT (`gfx1101`)",
    "",
    f"- **Verdict**: **{verdict}**",
    f"- **KLD Gate Verdict (vs base_w9)**: **{kld_gate_verdict}** (`GOLD <= {kld_gold_threshold_s}`, `SILVER <= {kld_silver_threshold_s}`, `REJECT > {kld_silver_threshold_s}`)",
    f"- **Generated (UTC)**: `{summary_obj['generated_utc']}` (total duration: `{total_dur}s`)",
    f"- **Target Stack**: Ubuntu 24.04.5 LTS + ROCm 10.2.0 (`{rocm_path_s}`)",
    f"- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`) + Ryzen 7 9700X + 32 GB DDR5",
    f"- **Repository**: `{repo_root_s}` (`{git_branch}` @ `{git_sha}`)",
    f"- **Build Dir**: `{build_dir_s}`",
    "",
    "## Stage Summary",
    "",
    "| Stage | Name | Status | Exit Code | Duration (s) | Log |",
    "|---|---|---|---:|---:|---|",
]
for st in stages:
    rc_s = "-" if st["rc"] is None else str(st["rc"])
    log_s = f"`{st['log_file']}`" if st["log_file"] else "-"
    md.append(f"| `{st['stage_id']}` | {st['name']} | **{st['status']}** | {rc_s} | {st['duration_s']} | {log_s} |")

md += [
    "",
    "## Stage 1: Preflight Checks",
    "",
    "| Check | Status | Observed | Notes |",
    "|---|---|---|---|",
]
for pf in preflight_checks:
    md.append(f"| `{pf['check_id']}` | **{pf['status']}** | `{pf['observed']}` | {pf['detail']} |")

md += ["", "## Stage 3–5 Artifacts", ""]
if ctest_summary:
    md.append(f"- **CTest**: {ctest_summary['passed']}/{ctest_summary['total']} passed ({ctest_summary['pass_pct']}%), {ctest_summary['failed']} failed.")
else:
    md.append("- **CTest**: no parsed test results (skipped, failed early, or dry-run).")

if tuning_summary["exists"]:
    md.append(f"- **hipBLASLt Staged Table**: `{tuning_summary['staged_path']}` ({tuning_summary['entries']} rows).")
else:
    md.append(f"- **hipBLASLt Staged Table**: not staged at `{tuning_summary['staged_path']}`.")

if bench_summary and "records" in bench_summary:
    tiers_s = ", ".join(f"{k}={v}" for k, v in sorted(bench_summary["kld_tier_counts"].items())) or "none"
    md.append(f"- **Long-Context Benchmark**: {bench_summary['record_count']} runs ({tiers_s}) — `{bench_summary['report_md']}`.")
    md += [
        "",
        "### Long-Context WaveSTMatrix Results",
        "",
        "| Ctx | Workload | Arm | Status | KLD vs base_w9 | Gate | Prefill (tok/s) | Decode (tok/s) | Peak VRAM (MiB) |",
        "|---|---|---|---|---:|---|---:|---:|---:|",
    ]
    def fmt(v):
        return "-" if v is None else str(v)
    for r in bench_summary["records"]:
        md.append(
            f"| {r.get('ctx', '-')} | {r.get('workload', '-')} | `{r.get('arm', '-')}` | "
            f"{r.get('status', '-')} | {fmt(r.get('kld_vs_base_w9'))} | **{r.get('kld_tier', '-')}** | "
            f"{fmt(r.get('prefill_tps'))} | {fmt(r.get('decode_tps'))} | {fmt(r.get('peak_vram_mib'))} |"
        )
else:
    md.append(f"- **Long-Context Benchmark**: no `longctx_summary.json` found under `{bench_out_dir_s}`.")

md += [
    "",
    "### Fixed-Baseline KLD Gate (`verify_kld_gate.py` vs `base_w9`)",
    "",
    f"- **Gate Verdict**: **{kld_gate_verdict}** (status: `{kld_gate_summary['status']}`)",
    f"- **Baseline (`base_w9`)**: `{kld_gate_summary['baseline']}`",
    f"- **Thresholds**: `GOLD <= {kld_gate_summary['thresholds']['gold_max_kl']}`, `SILVER <= {kld_gate_summary['thresholds']['silver_max_kl']}`, `REJECT > {kld_gate_summary['thresholds']['silver_max_kl']}`",
]
if kld_gate_summary.get("summary"):
    ks = kld_gate_summary["summary"]
    md.append(
        f"- **Arms Evaluated**: {ks.get('total_arms', 0)} "
        f"(GOLD={ks.get('gold_arms', 0)}, SILVER={ks.get('silver_arms', 0)}, REJECT={ks.get('reject_arms', 0)}) "
        f"— `{kld_gate_summary['report_md']}`"
    )
    md += [
        "",
        "| Arm | Case | Shape | KL(base\|\|cand) | Max KL | Top-1 Agree | Top-5 Agree | Max \|ΔLogit\| | Exact | Grade |",
        "|---|---|---|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for arm in kld_gate_summary.get("arms", []):
        for c in arm.get("cases", []):
            shape = f"{c.get('rows', '-')}x{c.get('vocab_size', '-')}"
            exact_str = "YES" if c.get("byte_exact") else "NO"
            md.append(
                f"| `{c.get('arm', '-')}` | `{c.get('case', '-')}` | `{shape}` | "
                f"{c.get('kl_mean', 0.0):.6f} | {c.get('kl_max', 0.0):.6f} | "
                f"{c.get('top1_agreement', 0.0) * 100.0:.2f}% | {c.get('top5_agreement', 0.0) * 100.0:.2f}% | "
                f"{c.get('max_abs_logit_diff', 0.0):.6f} | {exact_str} | **{c.get('grade', '-')}** |"
            )
elif kld_gate_summary.get("parse_error"):
    md.append(f"- **Parse Error**: `{kld_gate_summary['parse_error']}`")
elif kld_gate_summary["status"] == "DRY_RUN":
    md.append("- **Dry-Run Check**: `python3 tools/verify_kld_gate.py --self-test` passed; live gate executes automatically after Stage 5 on bare-metal Linux.")
else:
    md.append(f"- **Report**: no `kld_gate_report.json` generated at `{kld_gate_summary['report_json']}` (status: `{kld_gate_summary['status']}`).")

md += [
    "",
    "### MTP Acceptance Guard (`gfx1101`, `PolyStrata #433`)",
    "",
    f"- **Status**: **{mtp_acceptance_check['status']}** — {mtp_acceptance_check['policy']}",
]
if mtp_acceptance_check["draft_n_total"] > 0:
    rate = (100.0 * mtp_acceptance_check["draft_n_accepted_total"] / mtp_acceptance_check["draft_n_total"])
    md.append(
        f"- **Observed Draft Acceptance**: `{mtp_acceptance_check['draft_n_accepted_total']}/{mtp_acceptance_check['draft_n_total']}` ({rate:.1f}%)"
    )
    if mtp_acceptance_check["zero_accept_runs"]:
        md.append(f"- **WARNING (`PolyStrata #433`)**: 0% MTP acceptance detected in run(s): `{', '.join(mtp_acceptance_check['zero_accept_runs'])}`")
else:
    md.append("- **Reminder**: When running with `--mtp` or `/v1/chat/completions`, verify `timings.draft_n_accepted > 0` (also logged automatically by `tools/BENCH-JAPANESE-QUALITY-LINUX.sh`).")

Path(report_md_s).write_text("\n".join(md) + "\n", encoding="utf-8")
PYEOF

  echo -e "  ${C_GREEN}[OK]${C_RESET} JSON report     : ${REPORT_JSON}"
  echo -e "  ${C_GREEN}[OK]${C_RESET} Markdown report : ${REPORT_MD}"
}

# ==============================================================================
# Main Execution Orchestrator
# ==============================================================================
# Stage wrapper and optional SSD budget are in agy_verify_stage_guard.sh.

main() {
  echo -e "${C_CYAN}==============================================================================${C_RESET}"
  echo -e "${C_CYAN}  AGY-VERIFY-RX7800XT-LINUX.sh | Turnkey Bare-Metal Linux Verification Runner ${C_RESET}"
  echo -e "${C_CYAN}  Target: Ubuntu 24.04.5 LTS + ROCm 10.2.0 | RX 7800 XT (gfx1101) + 9700X    ${C_RESET}"
  echo -e "${C_CYAN}==============================================================================${C_RESET}"
  [[ ${DRY_RUN} -eq 1 ]] && echo -e "${C_YELLOW}[MODE] --dry-run active (no builds, no GPU kernels executed)${C_RESET}"

  local halted=0
  ssd_budget_start || halted=1
  [[ ${halted} -eq 0 ]] && { run_stage_guarded stage_1_preflight || halted=1; }
  [[ ${halted} -eq 0 ]] && { run_stage_guarded stage_2_cmake_build    || halted=1; }
  [[ ${halted} -eq 0 ]] && { run_stage_guarded stage_3_ctest          || halted=1; }
  [[ ${halted} -eq 0 ]] && { run_stage_guarded stage_4_tune_hipblaslt || halted=1; }
  [[ ${halted} -eq 0 ]] && { run_stage_guarded stage_5_bench_longctx     || halted=1; }
  [[ ${halted} -eq 0 ]] && { run_stage_guarded stage_5b_verify_kld_gate  || halted=1; }

  # Always emit the summary report (even when a stage failed)
  stage_6_write_report

  if [[ ${OVERALL_FAILED} -ne 0 ]]; then
    echo -e "\n${C_RED}[VERDICT] FAIL — one or more verification stages failed.${C_RESET}" >&2
    exit 1
  elif [[ ${DRY_RUN} -eq 1 ]]; then
    echo -e "\n${C_GREEN}[VERDICT] DRY_RUN OK — all 6 verification stages validated.${C_RESET}"
    exit 0
  else
    echo -e "\n${C_GREEN}[VERDICT] PASS — all verification stages succeeded.${C_RESET}"
    exit 0
  fi
}

main
