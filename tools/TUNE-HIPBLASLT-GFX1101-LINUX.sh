#!/usr/bin/env bash
# ==============================================================================
# TUNE-HIPBLASLT-GFX1101-LINUX.sh
#
# Turnkey Bare-Metal Linux ROCm 10.2 hipBLASLt Calibration Script for:
#   - Model:    Qwen4-35B-A3B (`q4_lite`: hidden=2048, hc=4/8192, hc_lr=256,
#               GDN 30L ssm_k=16 ssm_v=32 d=128, QSA 10L 16:2 hdim=256,
#               256 experts, n_ff=512, idx 4x128)
#   - Hardware: AMD Radeon RX 7800 XT (gfx1101, 60 CUs, Wave32, 64 MiB MALL,
#               16 GiB VRAM) on bare-metal Linux ROCm 10.2 (KFD/AMDGPU)
#   - Output:   gfx1101-hipblaslt-100500.txt (STRATA_HIPBLASLT_TUNING_V1)
#               Unlocking +30-80% dense prefill speedup over plain hipBLASEx
#
# References:
#   - engine/cmake/strata_gpu_engine.cmake  (target: tune_hipblaslt)
#   - terminal/tools/hip/tune_hipblaslt.cpp (CLI: --shapes-file/--case/--tokens)
#   - engine/src/prefill/hipblaslt_tuning.hpp (STRATA_HIPBLASLT_TUNING_V1/V2)
#   - engine/src/prefill/gemm.cu            (STRATA_HIPBLASLT_TUNING / own_tuning_dir)
#   - docs/AMD_HIP.md                       (Tuning table calibration workflow)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# --- Defaults ---
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
ENGINE_SRC="${REPO_ROOT}/engine"
BUILD_DIR="${REPO_ROOT}/build-gfx1101-linux"
TUNE_BIN=""
TARGET_ARCH="gfx1101"
EXPECTED_HIPBLASLT_VER="100500"

OUT_DIR="${REPO_ROOT}/bench-results/hipblaslt_tuning"
OUT_FILE=""
LOG_DIR=""

TOKENS="2048,4096,8192"
WORKSPACE_MIB=32
BUILD_JOBS=8
RUN_MODE="auto"            # auto | batch | isolated

DO_BUILD=0
DO_REBUILD=0
BUILD_ONLY=0
INCLUDE_SMOKE_ROWS=1
INCLUDE_FLASH_NEXT=0
INSTALL_TO_REPO=0
STAGE_TO_BUILD=0
DRY_RUN=0

if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_GRAY='\033[0;90m';  C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_GRAY=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh [OPTIONS]

Build Options:
  --build                      Configure & build Release gfx1101 `tune_hipblaslt` target
  --rebuild                    Clean build directory and rebuild `tune_hipblaslt` from scratch
  --build-only                 Only run preflight + CMake build of `tune_hipblaslt`, then exit
  --build-dir DIR              CMake build directory (default: <repo>/build-gfx1101-linux)
  --rocm-path DIR              ROCm 10.2 installation root (default: $ROCM_PATH or /opt/rocm)
  --jobs N                     Parallel build jobs (default: 8 for Ryzen 7 9700X)
  --tune-bin PATH              Explicit path to `tune_hipblaslt` binary
                               (default: <build-dir>/tune_hipblaslt)

Calibration Options:
  --tokens LIST                Comma-separated prefill token buckets (default: 2048,4096,8192)
  --workspace-mib N            hipBLASLt workspace cap in MiB (default: 32; gfx1101 MALL=64)
  --mode MODE                  auto | batch | isolated (default: auto)
                               - batch:    single `tune_hipblaslt --shapes-file` run (fastest)
                               - isolated: 1-case-per-process safe wrapper (Strata #1233)
                               - auto:     try batch first; fall back to isolated on failure
  --no-smoke-rows              Omit the 2 `prefill_hipblaslt_gemm` smoke-test rows
  --include-flash-next         Also calibrate Flash-Next 2560-dim rows alongside Qwen4-35B-A3B

Output & Installation Options:
  --out-dir DIR                Working/output directory (default: <repo>/bench-results/hipblaslt_tuning)
  --out-file PATH              Output table path (default: <out-dir>/gfx1101-hipblaslt-100500.txt)
  --log-dir DIR                Directory for calibration logs (default: <out-dir>/logs)
  --install-to-repo            Copy validated table to terminal/tools/hip/gfx1101-hipblaslt-100500.txt
  --stage-to-build             Copy validated table to <build-dir>/tuning/gfx1101-hipblaslt-100500.txt
  --dry-run                    Print preflight, build commands, shape matrix, and tuning commands
                               without building or executing GPU kernels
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

OUT_FILE_EXPLICIT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build)               DO_BUILD=1; shift ;;
    --rebuild)             DO_BUILD=1; DO_REBUILD=1; shift ;;
    --build-only)          DO_BUILD=1; BUILD_ONLY=1; shift ;;
    --build-dir)           require_arg "$1" "$#"; BUILD_DIR="$2"; shift 2 ;;
    --rocm-path)           require_arg "$1" "$#"; ROCM_PATH="$2"; shift 2 ;;
    --jobs)                require_arg "$1" "$#"; BUILD_JOBS="$2"; shift 2 ;;
    --tune-bin)            require_arg "$1" "$#"; TUNE_BIN="$2"; shift 2 ;;
    --tokens)              require_arg "$1" "$#"; TOKENS="$2"; shift 2 ;;
    --workspace-mib)       require_arg "$1" "$#"; WORKSPACE_MIB="$2"; shift 2 ;;
    --mode)                require_arg "$1" "$#"; RUN_MODE="$2"; shift 2 ;;
    --no-smoke-rows)       INCLUDE_SMOKE_ROWS=0; shift ;;
    --include-flash-next)  INCLUDE_FLASH_NEXT=1; shift ;;
    --out-dir)             require_arg "$1" "$#"; OUT_DIR="$2"; shift 2 ;;
    --out-file)            require_arg "$1" "$#"; OUT_FILE="$2"; OUT_FILE_EXPLICIT=1; shift 2 ;;
    --log-dir)             require_arg "$1" "$#"; LOG_DIR="$2"; shift 2 ;;
    --install-to-repo)     INSTALL_TO_REPO=1; shift ;;
    --stage-to-build)      STAGE_TO_BUILD=1; shift ;;
    --dry-run)             DRY_RUN=1; shift ;;
    -h|--help)             usage; exit 0 ;;
    *) echo -e "${C_RED}Unknown option: $1${C_RESET}" >&2; usage >&2; exit 2 ;;
  esac
done

case "${RUN_MODE}" in
  auto|batch|isolated) ;;
  *) echo -e "${C_RED}Invalid --mode '${RUN_MODE}' (expected auto|batch|isolated)${C_RESET}" >&2; exit 2 ;;
esac

if ! [[ "${WORKSPACE_MIB}" =~ ^[0-9]+$ ]] || [[ "${WORKSPACE_MIB}" -lt 1 ]]; then
  echo -e "${C_RED}Invalid --workspace-mib '${WORKSPACE_MIB}' (must be positive integer)${C_RESET}" >&2
  exit 2
fi
if [[ "${WORKSPACE_MIB}" -gt 64 ]]; then
  echo -e "${C_YELLOW}Warning: --workspace-mib ${WORKSPACE_MIB} exceeds RX 7800 XT 64 MiB MALL budget.${C_RESET}"
fi

if ! [[ "${TOKENS}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo -e "${C_RED}Invalid --tokens '${TOKENS}' (expected comma-separated positive integers)${C_RESET}" >&2
  exit 2
fi

[[ -n "${TUNE_BIN}" ]] || TUNE_BIN="${BUILD_DIR}/tune_hipblaslt"
[[ -n "${LOG_DIR}" ]]  || LOG_DIR="${OUT_DIR}/logs"

detect_gfx1101_hip_device() {
  if [[ -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
    printf '%s' "${HIP_VISIBLE_DEVICES}"
    return 0
  fi
  if command -v rocminfo >/dev/null 2>&1; then
    local idx
    idx="$(rocminfo 2>/dev/null | awk '
      function flush_agent() {
        if (in_agent && is_gpu) {
          if (arch == "gfx1101") { print gpu_idx; found=1; exit 0 }
          gpu_idx++
        }
      }
      /^[[:space:]]*Agent[[:space:]]+[0-9]+/ { flush_agent(); in_agent=1; is_gpu=0; arch="" }
      in_agent && /^[[:space:]]*Device Type:[[:space:]]*GPU/ { is_gpu=1 }
      in_agent && /^[[:space:]]*Name:[[:space:]]*gfx[0-9a-z]+/ { arch=$2 }
      END { if (!found) flush_agent() }
    ' || true)"
    if [[ "${idx}" =~ ^[0-9]+$ ]]; then
      printf '%s' "${idx}"
      return 0
    fi
  fi
  printf '0'
}


DETECTED_HIPBLASLT_VER=""

# ------------------------------------------------------------------------------
# Detect hipBLASLt version from ROCm header (1.5.0 -> 100500)
# ------------------------------------------------------------------------------
detect_hipblaslt_header_version() {
  local hdr="${ROCM_PATH}/include/hipblaslt/hipblaslt-version.h"
  if [[ -r "${hdr}" ]]; then
    local maj min pat
    maj="$(grep -E '#define[[:space:]]+HIPBLASLT_VERSION_MAJOR[[:space:]]+[0-9]+' "${hdr}" | awk '{print $3}' | head -n1 || true)"
    min="$(grep -E '#define[[:space:]]+HIPBLASLT_VERSION_MINOR[[:space:]]+[0-9]+' "${hdr}" | awk '{print $3}' | head -n1 || true)"
    pat="$(grep -E '#define[[:space:]]+HIPBLASLT_VERSION_PATCH[[:space:]]+[0-9]+' "${hdr}" | awk '{print $3}' | head -n1 || true)"
    if [[ -n "${maj}" && -n "${min}" && -n "${pat}" ]]; then
      DETECTED_HIPBLASLT_VER=$(( maj * 100000 + min * 100 + pat ))
      return 0
    fi
  fi
  return 1
}

# ------------------------------------------------------------------------------
# Preflight Check (/dev/kfd, ROCm 10.2, gfx1101, env hygiene)
# ------------------------------------------------------------------------------
preflight_check() {
  echo -e "${C_CYAN}=== [Preflight] Bare-Metal Linux ROCm 10.2 / RX 7800 XT (${TARGET_ARCH}) ===${C_RESET}"

  if [[ "$(uname -s)" != "Linux" ]]; then
    echo -e "${C_RED}Error: This script targets bare-metal Linux ROCm only (detected: $(uname -s)).${C_RESET}" >&2
    exit 1
  fi

  if [[ -d "${ROCM_PATH}" ]]; then
    export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/lib/llvm/bin:${PATH}"
    export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  fi

  # 1. /dev/kfd kernel fusion driver check
  if [[ -e /dev/kfd ]]; then
    if [[ -r /dev/kfd && -w /dev/kfd ]]; then
      echo -e "  ${C_GREEN}[OK]${C_RESET} /dev/kfd is present and read/write accessible."
    else
      if [[ ${DRY_RUN} -eq 1 ]]; then
        echo -e "  ${C_YELLOW}[WARN]${C_RESET} /dev/kfd exists but is not rw for $(id -un) (dry-run continues; run: sudo usermod -aG render,video \$USER)."
      else
        echo -e "  ${C_RED}[FAIL]${C_RESET} /dev/kfd is not read/write accessible for $(id -un)." >&2
        echo -e "         Fix: sudo usermod -aG render,video $(id -un) && newgrp render" >&2
        exit 1
      fi
    fi
  else
    if [[ ${DRY_RUN} -eq 1 ]]; then
      echo -e "  ${C_YELLOW}[WARN]${C_RESET} /dev/kfd not found (expected on non-GPU/container hosts during --dry-run)."
    else
      echo -e "  ${C_RED}[FAIL]${C_RESET} /dev/kfd not found. Bare-metal Linux AMDGPU/KFD kernel driver is required." >&2
      exit 1
    fi
  fi

  # 2. /dev/dri/renderD* check
  if compgen -G "/dev/dri/renderD*" >/dev/null 2>&1; then
    echo -e "  ${C_GREEN}[OK]${C_RESET} DRI render node(s): $(ls /dev/dri/renderD* 2>/dev/null | tr '\n' ' ')"
  else
    echo -e "  ${C_YELLOW}[WARN]${C_RESET} No /dev/dri/renderD* nodes detected."
  fi

  # 3. GPU arch sanity check (rocminfo or KFD sysfs)
  if command -v rocminfo >/dev/null 2>&1; then
    if rocminfo 2>/dev/null | grep -q "${TARGET_ARCH}"; then
      echo -e "  ${C_GREEN}[OK]${C_RESET} rocminfo detected native ${TARGET_ARCH} (RX 7800 XT)."
    else
      echo -e "  ${C_YELLOW}[WARN]${C_RESET} rocminfo did not report ${TARGET_ARCH}; verify GPU selection (HIP_VISIBLE_DEVICES=0)."
    fi
  elif [[ -d /sys/class/kfd/kfd/topology/nodes ]]; then
    if grep -rn "gfx_target_version 110001" /sys/class/kfd/kfd/topology/nodes/*/properties >/dev/null 2>&1; then
      echo -e "  ${C_GREEN}[OK]${C_RESET} KFD topology reports gfx_target_version 110001 (${TARGET_ARCH})."
    else
      echo -e "  ${C_GRAY}[INFO]${C_RESET} rocminfo unavailable; KFD sysfs did not match gfx_target_version 110001."
    fi
  else
    echo -e "  ${C_GRAY}[INFO]${C_RESET} rocminfo / KFD sysfs unavailable (skipping live GPU probe)."
  fi

  # 4. ROCm 10.2 & hipBLASLt 1.5.0 (100500) check
  if [[ -d "${ROCM_PATH}" ]]; then
    echo -e "  ${C_GREEN}[OK]${C_RESET} ROCM_PATH=${ROCM_PATH}"
    if detect_hipblaslt_header_version; then
      echo -e "  ${C_GREEN}[OK]${C_RESET} hipBLASLt header version: ${DETECTED_HIPBLASLT_VER} (expected ${EXPECTED_HIPBLASLT_VER} for ROCm 10.2)"
      if [[ "${DETECTED_HIPBLASLT_VER}" != "${EXPECTED_HIPBLASLT_VER}" ]]; then
        echo -e "  ${C_YELLOW}[WARN]${C_RESET} hipBLASLt version ${DETECTED_HIPBLASLT_VER} != ${EXPECTED_HIPBLASLT_VER}; solution IDs are version-scoped."
      fi
    else
      echo -e "  ${C_YELLOW}[WARN]${C_RESET} ${ROCM_PATH}/include/hipblaslt/hipblaslt-version.h not found."
    fi
  else
    if [[ ${DRY_RUN} -eq 1 ]]; then
      echo -e "  ${C_YELLOW}[WARN]${C_RESET} ROCM_PATH=${ROCM_PATH} not present on this host (dry-run continues)."
    else
      echo -e "  ${C_RED}[FAIL]${C_RESET} ROCM_PATH=${ROCM_PATH} does not exist. Install ROCm 10.2 or pass --rocm-path." >&2
      exit 1
    fi
  fi

  # 5. Environment hygiene (gfx1101 native, no TheRock #9306 queue hazard)
  if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    echo -e "  ${C_YELLOW}[WARN]${C_RESET} HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION} is set; unsetting for native ${TARGET_ARCH}."
    unset HSA_OVERRIDE_GFX_VERSION
  fi
  if [[ -n "${GPU_MAX_HW_QUEUES:-}" ]]; then
    echo -e "  ${C_YELLOW}[WARN]${C_RESET} GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES} is set; unsetting (TheRock #9306 hazard)."
    unset GPU_MAX_HW_QUEUES
  fi
  if [[ ${OUT_FILE_EXPLICIT} -eq 0 ]]; then
    local resolved_ver="${DETECTED_HIPBLASLT_VER:-${EXPECTED_HIPBLASLT_VER}}"
    OUT_FILE="${OUT_DIR}/${TARGET_ARCH}-hipblaslt-${resolved_ver}.txt"
  fi
  export HIP_VISIBLE_DEVICES="$(detect_gfx1101_hip_device)"
  echo -e "  ${C_GRAY}[INFO]${C_RESET} HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES}  WORKSPACE_MIB=${WORKSPACE_MIB}  TOKENS=${TOKENS}  MODE=${RUN_MODE}"
}

# ------------------------------------------------------------------------------
# Build `tune_hipblaslt` target from engine/
# ------------------------------------------------------------------------------
build_tune_hipblaslt() {
  echo -e "\n${C_CYAN}=== [Build] Configuring & Building tune_hipblaslt (HIP / ${TARGET_ARCH} / Release) ===${C_RESET}"
  local hip_compiler=""
  if [[ -x "${ROCM_PATH}/lib/llvm/bin/clang++" ]]; then
    hip_compiler="${ROCM_PATH}/lib/llvm/bin/clang++"
  elif [[ -x "${ROCM_PATH}/llvm/bin/clang++" ]]; then
    hip_compiler="${ROCM_PATH}/llvm/bin/clang++"
  elif command -v hipcc >/dev/null 2>&1; then
    hip_compiler="$(command -v hipcc)"
  elif [[ ${DRY_RUN} -eq 1 ]]; then
    hip_compiler="${ROCM_PATH}/lib/llvm/bin/clang++"
  else
    echo -e "${C_RED}Error: ROCm clang++/hipcc not found under ${ROCM_PATH}.${C_RESET}" >&2
    exit 1
  fi

  local generator_args=()
  command -v ninja >/dev/null 2>&1 && generator_args=(-G Ninja)

  local cmake_args=(
    -S "${ENGINE_SRC}" -B "${BUILD_DIR}" "${generator_args[@]}"
    -DCMAKE_BUILD_TYPE=Release
    -DSTRATA_GEOMETRY=q4_lite
    -DSTRATA_ENABLE_HIP=ON
    -DSTRATA_ENABLE_CUDA=OFF
    -DCMAKE_HIP_ARCHITECTURES="${TARGET_ARCH}"
    -DCMAKE_PREFIX_PATH="${ROCM_PATH}"
    -DCMAKE_HIP_COMPILER="${hip_compiler}"
    -DSTRATA_BUILD_TESTS=OFF
  )

  if [[ ${DRY_RUN} -eq 1 ]]; then
    [[ ${DO_REBUILD} -eq 1 ]] && echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} rm -rf \"${BUILD_DIR}\""
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} cmake ${cmake_args[*]}"
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} cmake --build \"${BUILD_DIR}\" --target tune_hipblaslt -j \"${BUILD_JOBS}\""
    return 0
  fi

  [[ ${DO_REBUILD} -eq 1 && -d "${BUILD_DIR}" ]] && rm -rf "${BUILD_DIR}"
  export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/lib/llvm/bin:${PATH}"
  export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

  cmake "${cmake_args[@]}"
  cmake --build "${BUILD_DIR}" --target tune_hipblaslt -j "${BUILD_JOBS}"

  if [[ ! -x "${TUNE_BIN}" ]]; then
    echo -e "${C_RED}Error: tune_hipblaslt binary was not produced at ${TUNE_BIN}.${C_RESET}" >&2
    echo -e "       Check CMake output to confirm STRATA_HIPBLASLT_AVAILABLE=ON." >&2
    exit 1
  fi
  echo -e "${C_GREEN}[Build] Ready: ${TUNE_BIN}${C_RESET}"
}

# ------------------------------------------------------------------------------
# Qwen4-35B-A3B (`q4_lite`) Dense Prefill Shape Definitions
# Format per row: "dtype N K ldy comment"
# Heaviest shape is placed FIRST per docs/AMD_HIP.md (GPU clock ramp-up).
# ------------------------------------------------------------------------------
build_shape_list() {
  SHAPES=(
    # --- Qwen4-35B-A3B (q4_lite) FP16 dense prefill projections ---
    "f16 8192 2048 8192 qwen4_gdn_qkv_and_qsa_q_proj"
    "bf16 8192 2048 8192 qwen4_wide_bf16_8192x2048"
    "f16 4096 2048 4096 qwen4_gdn_z_proj"
    "f16 2048 4096 2048 qwen4_gdn_out_and_qsa_o_proj"
    "f16 512 2048 512 qwen4_qsa_kv_idx_q_and_shexp_gate_up"
    "f16 2048 512 2048 qwen4_shexp_down_proj"

    # --- Qwen4-35B-A3B (q4_lite) BF16 hyper-connections, PLE, router, GDN ---
    "bf16 256 8192 256 qwen4_hc_down"
    "bf16 8192 256 8192 qwen4_hc_up"
    "bf16 4 8192 4 qwen4_hc_inject"
    "bf16 1 2048 1 qwen4_hc_single_row"
    "bf16 2048 2048 2048 qwen4_ple_value_proj"
    "bf16 256 2048 256 qwen4_moe_router"
    "bf16 128 2048 128 qwen4_idx_k_proj"
    "bf16 32 2048 64 qwen4_gdn_ba_gate_beta"
    "bf16 512 2048 512 qwen4_idx_q_bf16"
  )

  # Optional: 2 rows required by engine/tests/hip/prefill_hipblaslt_gemm.cpp smoke test
  if [[ ${INCLUDE_SMOKE_ROWS} -eq 1 ]]; then
    SHAPES+=(
      "bf16 48 2560 96 smoke_prefill_hipblaslt_gemm_bf16"
      "f16 512 2560 512 smoke_prefill_hipblaslt_gemm_f16"
    )
  fi

  # Optional: Flash-Next 2560-dim rows (for multi-model table compatibility)
  if [[ ${INCLUDE_FLASH_NEXT} -eq 1 ]]; then
    SHAPES+=(
      "f16 10240 2560 10240 flash_next_qkv_f16"
      "bf16 10240 2560 10240 flash_next_qkv_bf16"
      "f16 12288 2560 12288 flash_next_qsa_q_f16"
      "f16 6144 2560 6144 flash_next_gdn_z_f16"
      "f16 2560 6144 2560 flash_next_out_f16"
      "f16 640 2560 640 flash_next_shexp_up_f16"
      "f16 2560 640 2560 flash_next_shexp_down_f16"
      "bf16 320 10240 320 flash_next_hc_down_bf16"
      "bf16 10240 320 10240 flash_next_hc_up_bf16"
      "bf16 2560 2560 2560 flash_next_ple_bf16"
    )
  fi
}

write_shapes_json() {
  local json_path="$1"
  local idx=0 total="${#SHAPES[@]}"
  {
    echo "["
    for entry in "${SHAPES[@]}"; do
      idx=$((idx + 1))
      read -r dtype n k ldy label <<< "${entry}"
      local comma=","
      [[ ${idx} -eq ${total} ]] && comma=""
      printf '  {"dtype": "%s", "N": %s, "K": %s, "ldy": %s, "label": "%s"}%s\n' \
        "${dtype}" "${n}" "${k}" "${ldy}" "${label}" "${comma}"
    done
    echo "]"
  } > "${json_path}"
}

# ------------------------------------------------------------------------------
# Batch Execution Mode (single `tune_hipblaslt --shapes-file` process)
# ------------------------------------------------------------------------------
run_batch_mode() {
  local shapes_json="$1"
  local batch_log="$2"
  local cmd=(
    "${TUNE_BIN}"
    --workspace-mib "${WORKSPACE_MIB}"
    --shapes-file "${shapes_json}"
    --tokens "${TOKENS}"
    --tuning-out "${OUT_FILE}"
  )

  echo -e "\n${C_CYAN}=== [Tune:Batch] Running tune_hipblaslt (${#SHAPES[@]} shapes x tokens [${TOKENS}]) ===${C_RESET}"
  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} LD_LIBRARY_PATH=\"${ROCM_PATH}/lib:${ROCM_PATH}/lib64\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}\" ${cmd[*]}"
    return 0
  fi

  export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  if "${cmd[@]}" 2>&1 | tee "${batch_log}"; then
    return 0
  else
    return 1
  fi
}

# ------------------------------------------------------------------------------
# Isolated Execution Mode (1 case per process — Strata #1233 safe fallback)
# ------------------------------------------------------------------------------
run_isolated_mode() {
  local iso_dir="$1"
  local combined_log="$2"

  echo -e "\n${C_CYAN}=== [Tune:Isolated] Running 1-case-per-process safe calibration (Strata #1233) ===${C_RESET}"
  IFS=',' read -r -a token_arr <<< "${TOKENS}"

  if [[ ${DRY_RUN} -eq 1 ]]; then
    local sample_entry="${SHAPES[0]}"
    read -r dtype n k ldy label <<< "${sample_entry}"
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} Total isolated invocations: $(( ${#SHAPES[@]} * ${#token_arr[@]} ))"
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} Example: \"${TUNE_BIN}\" --workspace-mib \"${WORKSPACE_MIB}\" --case \"${dtype},${token_arr[0]},${n},${k},${ldy}\" --tuning-out \"${iso_dir}/case_001.txt\""
    return 0
  fi

  mkdir -p "${iso_dir}"
  : > "${combined_log}"
  export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

  local header_line=""
  local passed=0 failed=0 idx=0
  local merged_rows="${iso_dir}/merged_rows.txt"
  : > "${merged_rows}"

  for entry in "${SHAPES[@]}"; do
    read -r dtype n k ldy label <<< "${entry}"
    for t in "${token_arr[@]}"; do
      idx=$((idx + 1))
      local case_spec="${dtype},${t},${n},${k},${ldy}"
      local case_out="${iso_dir}/case_${idx}_${dtype}_T${t}_N${n}_K${k}.txt"
      local case_log="${iso_dir}/case_${idx}.log"
      rm -f "${case_out}"

      echo -e "  ${C_GRAY}[${idx}]${C_RESET} ${label} (${case_spec}) ..."
      if "${TUNE_BIN}" --workspace-mib "${WORKSPACE_MIB}" --case "${case_spec}" --tuning-out "${case_out}" > "${case_log}" 2>&1; then
        cat "${case_log}" >> "${combined_log}"
        if [[ -s "${case_out}" ]]; then
          if [[ -z "${header_line}" ]]; then
            header_line="$(grep -E '^STRATA_HIPBLASLT_TUNING_V[12][[:space:]]' "${case_out}" | head -n1 || true)"
          fi
          local row
          row="$(grep -E '^(f16|bf16)[[:space:]]' "${case_out}" | head -n1 || true)"
          if [[ -n "${row}" ]]; then
            echo "${row}" >> "${merged_rows}"
            passed=$((passed + 1))
            local spd
            spd="$(grep -oE 'speedup_vs_blas=[0-9.]+x' "${case_log}" | head -n1 || true)"
            echo -e "      ${C_GREEN}OK${C_RESET} ${row}  ${spd}"
          else
            failed=$((failed + 1))
            echo -e "      ${C_YELLOW}SKIP (no valid heuristic row)${C_RESET}"
          fi
        else
          failed=$((failed + 1))
          echo -e "      ${C_YELLOW}SKIP (empty tuning output)${C_RESET}"
        fi
      else
        cat "${case_log}" >> "${combined_log}"
        failed=$((failed + 1))
        echo -e "      ${C_YELLOW}SKIP (isolated failure; continuing)${C_RESET}"
      fi
    done
  done

  if [[ ${passed} -eq 0 || -z "${header_line}" ]]; then
    echo -e "${C_RED}Error: 0 cases succeeded in isolated mode. See ${combined_log}.${C_RESET}" >&2
    return 1
  fi

  {
    echo "# solution IDs are scoped to this hipBLASLt version and device architecture"
    echo "${header_line}"
    # Deduplicate by (dtype, N, K, ldy, T) preserving first valid winner
    awk '!seen[$1,$2,$3,$4,$5]++ { print }' "${merged_rows}"
  } > "${OUT_FILE}"

  echo -e "${C_GREEN}[Tune:Isolated] Merged ${passed} passed cases (${failed} skipped) -> ${OUT_FILE}${C_RESET}"
  return 0
}

# ------------------------------------------------------------------------------
# Validate Generated Table & Summarize Speedups
# ------------------------------------------------------------------------------
validate_and_summarize() {
  local table_path="$1"
  local log_path="$2"

  echo -e "\n${C_CYAN}=== [Verify] Validating Generated Tuning Table ===${C_RESET}"
  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}DRYRUN:${C_RESET} Would validate header, row syntax, duplicate keys, and speedup_vs_blas summary for ${table_path}"
    return 0
  fi

  if [[ ! -s "${table_path}" ]]; then
    echo -e "${C_RED}[FAIL] Tuning table is missing or empty: ${table_path}${C_RESET}" >&2
    exit 1
  fi

  local header
  header="$(grep -E '^STRATA_HIPBLASLT_TUNING_V[12][[:space:]]' "${table_path}" | head -n1 || true)"
  if [[ -z "${header}" ]]; then
    echo -e "${C_RED}[FAIL] Missing STRATA_HIPBLASLT_TUNING_V1/V2 header in ${table_path}${C_RESET}" >&2
    exit 1
  fi

  local row_count dup_count
  row_count="$(grep -cE '^(f16|bf16)[[:space:]]+[0-9]+[[:space:]]+[0-9]+[[:space:]]+[0-9]+[[:space:]]+[0-9]+[[:space:]]+[0-9]+' "${table_path}" || true)"
  dup_count="$(awk '/^(f16|bf16)[[:space:]]/ { k=$1" "$2" "$3" "$4" "$5; if (++c[k] > 1) d++ } END { print d+0 }' "${table_path}")"

  echo -e "  ${C_GREEN}[OK]${C_RESET} Header: ${header}"
  echo -e "  ${C_GREEN}[OK]${C_RESET} Rows:   ${row_count}  (duplicate keys: ${dup_count})"

  if [[ "${row_count}" -eq 0 || "${dup_count}" -ne 0 ]]; then
    echo -e "${C_RED}[FAIL] Invalid row count (${row_count}) or duplicate keys (${dup_count}).${C_RESET}" >&2
    exit 1
  fi

  if [[ -s "${log_path}" ]]; then
    local speedups
    speedups="$(grep -oE 'speedup_vs_blas=[0-9.]+' "${log_path}" | cut -d= -f2 | sort -n || true)"
    if [[ -n "${speedups}" ]]; then
      local min_s max_s med_s cnt
      cnt="$(echo "${speedups}" | wc -l | tr -d ' ')"
      min_s="$(echo "${speedups}" | head -n1)"
      max_s="$(echo "${speedups}" | tail -n1)"
      med_s="$(echo "${speedups}" | awk -v n="${cnt}" 'NR == int((n+1)/2) { print }')"
      echo -e "  ${C_GREEN}[OK]${C_RESET} Measured GEMM speedup vs hipblasGemmEx (${cnt} shapes): min=${min_s}x  median=${med_s}x  max=${max_s}x"
    fi
  fi

  # Optional installation targets
  if [[ ${INSTALL_TO_REPO} -eq 1 ]]; then
    local repo_dst="${REPO_ROOT}/terminal/tools/hip/$(basename "${table_path}")"
    cp -f "${table_path}" "${repo_dst}"
    echo -e "  ${C_GREEN}[INSTALLED]${C_RESET} Copied to ${repo_dst}"
  fi
  if [[ ${STAGE_TO_BUILD} -eq 1 ]]; then
    local build_dst_dir="${BUILD_DIR}/tuning"
    mkdir -p "${build_dst_dir}"
    cp -f "${table_path}" "${build_dst_dir}/$(basename "${table_path}")"
    echo -e "  ${C_GREEN}[STAGED]${C_RESET} Copied to ${build_dst_dir}/$(basename "${table_path}")"
  fi
}

# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
preflight_check

if [[ ${DO_BUILD} -eq 1 ]]; then
  build_tune_hipblaslt
  if [[ ${BUILD_ONLY} -eq 1 ]]; then
    echo -e "${C_GREEN}Done (--build-only).${C_RESET}"
    exit 0
  fi
elif [[ ${DRY_RUN} -eq 0 && ! -x "${TUNE_BIN}" ]]; then
  echo -e "${C_YELLOW}tune_hipblaslt not found at ${TUNE_BIN}; building automatically...${C_RESET}"
  build_tune_hipblaslt
fi

build_shape_list

SHAPES_JSON="${OUT_DIR}/qwen4_35b_a3b_gfx1101_shapes.json"
BATCH_LOG="${LOG_DIR}/tune_hipblaslt_batch.log"
ISO_LOG="${LOG_DIR}/tune_hipblaslt_isolated.log"
ISO_DIR="${OUT_DIR}/isolated_cases"

if [[ ${DRY_RUN} -eq 1 ]]; then
  echo -e "\n${C_CYAN}=== [Dry-Run] Resolved Configuration & Shape Matrix ===${C_RESET}"
  echo "  REPO_ROOT      = ${REPO_ROOT}"
  echo "  ROCM_PATH      = ${ROCM_PATH}"
  echo "  BUILD_DIR      = ${BUILD_DIR}"
  echo "  TUNE_BIN       = ${TUNE_BIN}"
  echo "  OUT_FILE       = ${OUT_FILE}"
  echo "  SHAPES_JSON    = ${SHAPES_JSON}"
  echo "  TOKENS         = ${TOKENS}"
  echo "  WORKSPACE_MIB  = ${WORKSPACE_MIB}"
  echo "  RUN_MODE       = ${RUN_MODE}"
  echo "  SHAPES_COUNT   = ${#SHAPES[@]} (smoke_rows=${INCLUDE_SMOKE_ROWS}, flash_next=${INCLUDE_FLASH_NEXT})"
  echo -e "\n  Shapes:"
  for entry in "${SHAPES[@]}"; do
    read -r dtype n k ldy label <<< "${entry}"
    printf "    %-4s  N=%-5s K=%-5s ldy=%-5s  # %s\n" "${dtype}" "${n}" "${k}" "${ldy}" "${label}"
  done
else
  mkdir -p "${OUT_DIR}" "${LOG_DIR}"
  write_shapes_json "${SHAPES_JSON}"
  echo -e "${C_GRAY}[Shapes] Wrote ${#SHAPES[@]} shapes to ${SHAPES_JSON}${C_RESET}"
fi

ACTIVE_LOG="${BATCH_LOG}"
case "${RUN_MODE}" in
  batch)
    run_batch_mode "${SHAPES_JSON}" "${BATCH_LOG}"
    ;;
  isolated)
    ACTIVE_LOG="${ISO_LOG}"
    run_isolated_mode "${ISO_DIR}" "${ISO_LOG}"
    ;;
  auto)
    if ! run_batch_mode "${SHAPES_JSON}" "${BATCH_LOG}"; then
      echo -e "${C_YELLOW}[Tune:Auto] Batch run exited non-zero; falling back to isolated 1-case-per-process mode...${C_RESET}"
      ACTIVE_LOG="${ISO_LOG}"
      run_isolated_mode "${ISO_DIR}" "${ISO_LOG}"
    fi
    ;;
esac

validate_and_summarize "${OUT_FILE}" "${ACTIVE_LOG}"

echo -e "\n${C_CYAN}=== [Next Step] A/B Verify Dense Prefill Speedup (+30-80%) & Zero Fallbacks ===${C_RESET}"
cat <<EOF
  # 1. Verify zero fallbacks and inspect selected solutions:
  STRATA_HIPBLASLT_TUNING="${OUT_FILE}" STRATA_HIPBLASLT_TABLE=on STRATA_HIPBLASLT_VERBOSE=1 \\
    "${BUILD_DIR}/strata" --native <shard1.gguf> --prefill 4096 --tokens-file <tokens.txt> --max-new 16

  # 2. Compare against plain hipBLASEx baseline:
  STRATA_HIPBLASLT_TABLE=off \\
    "${BUILD_DIR}/strata" --native <shard1.gguf> --prefill 4096 --tokens-file <tokens.txt> --max-new 16

  # 3. Auto-load in engine builds without setting STRATA_HIPBLASLT_TUNING:
  #    Re-run with --stage-to-build (copies to ${BUILD_DIR}/tuning/$(basename "${OUT_FILE}"))
  #    and/or --install-to-repo (copies to terminal/tools/hip/$(basename "${OUT_FILE}")).
EOF
