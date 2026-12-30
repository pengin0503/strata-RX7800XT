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
USE_ZNVER5=1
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
  if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
    printf '[ERROR] Option %s requires a value\n' "$1" >&2
    exit 2
  fi
}

validate_clean_dir() {
  local target="$1"
  if [[ -z "${target}" ]]; then
    printf '[ERROR] Refusing to --clean an empty build directory\n' >&2
    exit 2
  fi
  local norm
  norm="$(realpath -m -- "${target}" 2>/dev/null || printf '%s' "${target}")"
  local home_norm=""
  if [[ -n "${HOME:-}" ]]; then
    home_norm="$(realpath -m -- "${HOME}" 2>/dev/null || printf '%s' "${HOME}")"
  fi
  if [[ "${norm}" == "/" || ( -n "${home_norm}" && "${norm}" == "${home_norm}" ) || "${norm}" == "${REPO_ROOT}" ]]; then
    printf '[ERROR] Refusing unsafe --clean target: %s\n' "${norm}" >&2
    exit 2
  fi
  case "${REPO_ROOT}/" in
    "${norm}/"*)
      printf '[ERROR] Refusing to --clean ancestor of repository root: %s\n' "${norm}" >&2
      exit 2
      ;;
  esac
  # Only CMake's cache for *this* source checkout proves that a nonempty
  # path is a disposable build tree. A typo must not erase sources/models.
  if [[ -L "$target" || -e "$norm" && ! -d "$norm" ]]; then
    echo "[ERROR] Refusing symlink/non-directory clean target: $target" >&2; exit 2
  fi
  if [[ -d "$norm" && -n "$(find "$norm" -mindepth 1 -maxdepth 1 -printf x -quit)" ]]; then
    if [[ "$norm" == "$REPO_ROOT/engine" || -L "$norm/CMakeCache.txt" ]] ||
       ! grep -Fxq -- "CMAKE_HOME_DIRECTORY:INTERNAL=$REPO_ROOT/engine" "$norm/CMakeCache.txt" 2>/dev/null ||
       ! grep -Fxq -- "CMAKE_CACHEFILE_DIR:INTERNAL=$norm" "$norm/CMakeCache.txt" 2>/dev/null; then
      echo "[ERROR] Refusing nonempty non-project-build directory: $norm" >&2; exit 2
    fi
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) require_arg "$1" "${2:-}"; BUILD_DIR="$2"; shift 2 ;;
    --build-dir=*)
      BUILD_DIR="${1#*=}"
      if [[ -z "${BUILD_DIR}" ]]; then
        printf '[ERROR] Option --build-dir requires a non-empty value\n' >&2
        exit 2
      fi
      shift
      ;;
    --jobs) require_arg "$1" "${2:-}"; JOBS="$2"; shift 2 ;;
    --jobs=*)
      JOBS="${1#*=}"
      if [[ -z "${JOBS}" ]]; then
        printf '[ERROR] Option --jobs requires a non-empty value\n' >&2
        exit 2
      fi
      shift
      ;;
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

if ! [[ "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
  printf '[ERROR] Invalid --jobs value: %s (must be a positive integer)\n' "${JOBS}" >&2
  exit 2
fi

if [[ "${CLEAN}" -eq 1 ]]; then
  validate_clean_dir "${BUILD_DIR}"
fi

GENERATOR="Ninja"
if ! command -v ninja >/dev/null 2>&1; then
  GENERATOR="Unix Makefiles"
fi

CMAKE_ARGS=(
  -S "${REPO_ROOT}/engine"
  -B "${BUILD_DIR}"
  -G "${GENERATOR}"
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
  -DCMAKE_CXX_STANDARD=23
  -DCMAKE_HIP_STANDARD=23
  -DSTRATA_ENABLE_HIP=ON
  -DSTRATA_ENABLE_CUDA=OFF
  -DCMAKE_HIP_ARCHITECTURES=gfx1101
  -DAMDGPU_TARGETS=gfx1101
  -DGPU_TARGETS=gfx1101
  -DCMAKE_PREFIX_PATH="${ROCM_PATH}"
)

if [[ "${USE_CCACHE}" -eq 1 ]] && command -v ccache >/dev/null 2>&1; then
  CMAKE_ARGS+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
else
  CMAKE_ARGS+=(-DCMAKE_C_COMPILER_LAUNCHER= -DCMAKE_CXX_COMPILER_LAUNCHER=)
fi

if [[ "${USE_ZNVER5}" -eq 1 ]]; then
  CMAKE_ARGS+=(
    "-DSTRATA_HOST_ZEN5=ON"
  )
fi

if [[ "${ENABLE_NEW_DTAGS}" -eq 1 ]]; then
  CMAKE_ARGS+=(
    "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--enable-new-dtags"
    "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--enable-new-dtags"
  )
else
  for key in CMAKE_EXE_LINKER_FLAGS CMAKE_SHARED_LINKER_FLAGS; do
    if [[ -f "$BUILD_DIR/CMakeCache.txt" ]] && grep -Eq "^${key}:[^=]+=-Wl,--enable-new-dtags$" "$BUILD_DIR/CMakeCache.txt"; then
      CMAKE_ARGS+=("-U$key")
    fi
  done
fi

printf '[INFO] Strata Linux ROCm 10.2 Build | Arch=gfx1101 | Generator=%s | BuildDir=%s | Jobs=%s | Znver5=%s | NewDtags=%s | Mode=%s\n' \
  "${GENERATOR}" "${BUILD_DIR}" "${JOBS}" "${USE_ZNVER5}" "${ENABLE_NEW_DTAGS}" "$([[ "${DRY_RUN}" -eq 1 ]] && echo DRY-RUN || echo EXECUTE)"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  if [[ "${CLEAN}" -eq 1 ]]; then
    printf '[DRY-RUN] rm -rf %q\n' "${BUILD_DIR}"
  fi
  printf '[DRY-RUN] cmake'
  printf ' %q' "${CMAKE_ARGS[@]}"
  printf '\n'
  printf '[DRY-RUN] cmake --build %q -j %q\n' "${BUILD_DIR}" "${JOBS}"
  printf '[PASS] Build dry-run complete (gfx1101 only)\n'
  exit 0
fi

if ! command -v cmake >/dev/null 2>&1; then
  printf '[ERROR] Required tool cmake not found in PATH\n' >&2
  exit 127
fi

if [[ "${CLEAN}" -eq 1 ]]; then
  rm -rf -- "${BUILD_DIR}"
fi
cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" -j "${JOBS}"
printf '[PASS] Strata ROCm 10.2 gfx1101 build complete in %s\n' "${BUILD_DIR}"
