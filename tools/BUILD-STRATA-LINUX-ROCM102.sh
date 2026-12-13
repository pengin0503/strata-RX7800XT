#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata Ubuntu 24.04.5 LTS + apt ROCm 10.2 (gfx1101) Build & Verify Script
# Builds HIP/ROCm gfx1101 ONLY (never CUDA, SYCL, or Metal).
# Default mode is --dry-run (hardware-free). Pass --execute on Ubuntu ~/Strata.
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

BUILD_DIR="${REPO_ROOT}/build-rocm102-gfx1101"
BUILD_TYPE="Release"
JOBS="$(nproc 2>/dev/null || echo 8)"
DRY_RUN=1
CLEAN=0
USE_CCACHE=1
USE_ZNVER5=0
ENABLE_NEW_DTAGS=0
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"

unset HSA_OVERRIDE_GFX_VERSION
unset GPU_MAX_HW_QUEUES

usage() {
  cat <<'EOF'
Usage: tools/BUILD-STRATA-LINUX-ROCM102.sh [OPTIONS]

Configures and builds Strata for AMD Radeon RX 7800 XT (gfx1101) on Ubuntu
24.04.5 LTS using apt ROCm 10.2 packages (amdrocm10.2-gfx1101).

Options:
  --build-dir <path>    Build directory (default: <repo>/build-rocm102-gfx1101)
  --jobs <int>          Parallel build jobs (default: nproc)
  --clean               Remove build directory before configuring
  --no-ccache           Disable ccache launcher
  --znver5              Opt-in Ryzen 7 9700X AVX-512 host tuning (-march=znver5)
  --enable-new-dtags    Opt-in DT_RUNPATH (-Wl,--enable-new-dtags) for per-process ROCm overlay A/B
  --dry-run             Print planned cmake/build commands (default)
  --execute             Execute CMake configure + build
  --help, -h            Show help
EOF
}

require_arg() {
  if [[ $# -lt 2 || -z "$2" ]]; then
    printf '[ERROR] Option %s requires a value\n' "$1" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) require_arg "$1" "${2:-}"; BUILD_DIR="$2"; shift 2 ;;
    --build-dir=*) BUILD_DIR="${1#*=}"; shift ;;
    --jobs) require_arg "$1" "${2:-}"; JOBS="$2"; shift 2 ;;
    --jobs=*) JOBS="${1#*=}"; shift ;;
    --clean) CLEAN=1; shift ;;
    --no-ccache) USE_CCACHE=0; shift ;;
    --znver5) USE_ZNVER5=1; shift ;;
    --enable-new-dtags) ENABLE_NEW_DTAGS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --execute) DRY_RUN=0; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

CMAKE_ARGS=(
  -S "${REPO_ROOT}/engine"
  -B "${BUILD_DIR}"
  -G Ninja
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
  -DSTRATA_ENABLE_HIP=ON
  -DSTRATA_ENABLE_CUDA=OFF
  -DCMAKE_HIP_ARCHITECTURES=gfx1101
  -DAMDGPU_TARGETS=gfx1101
  -DGPU_TARGETS=gfx1101
  -DCMAKE_PREFIX_PATH="${ROCM_PATH}"
)

if [[ "${USE_CCACHE}" -eq 1 ]] && command -v ccache >/dev/null 2>&1; then
  CMAKE_ARGS+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

if [[ "${USE_ZNVER5}" -eq 1 ]]; then
  CMAKE_ARGS+=(
    "-DCMAKE_C_FLAGS=-march=znver5"
    "-DCMAKE_CXX_FLAGS=-march=znver5"
  )
fi

if [[ "${ENABLE_NEW_DTAGS}" -eq 1 ]]; then
  CMAKE_ARGS+=(
    "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--enable-new-dtags"
    "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--enable-new-dtags"
  )
fi

printf '[INFO] Strata Linux ROCm 10.2 Build | Arch=gfx1101 | BuildDir=%s | Jobs=%s | Znver5=%s | NewDtags=%s | Mode=%s\n' \
  "${BUILD_DIR}" "${JOBS}" "${USE_ZNVER5}" "${ENABLE_NEW_DTAGS}" "$([[ "${DRY_RUN}" -eq 1 ]] && echo DRY-RUN || echo EXECUTE)"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  [[ "${CLEAN}" -eq 1 ]] && printf '[DRY-RUN] rm -rf "%s"\n' "${BUILD_DIR}"
  printf '[DRY-RUN] cmake'
  printf ' %q' "${CMAKE_ARGS[@]}"
  printf '\n'
  printf '[DRY-RUN] cmake --build "%s" -j "%s"\n' "${BUILD_DIR}" "${JOBS}"
  printf '[PASS] Build dry-run complete (gfx1101 only)\n'
  exit 0
fi

[[ "${CLEAN}" -eq 1 ]] && rm -rf "${BUILD_DIR}"
cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" -j "${JOBS}"
printf '[PASS] Strata ROCm 10.2 gfx1101 build complete in %s\n' "${BUILD_DIR}"
