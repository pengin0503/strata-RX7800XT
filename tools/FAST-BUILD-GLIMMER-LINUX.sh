#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Muse Glimmer 1.5 30B — Fast Standalone Incremental Build & Audit (RX 7800 XT)
# Uses Ninja + ccache + ROCm ld.lld + BUILD_RPATH in build-glimmer-ninja (~2s incremental).
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
BUILD_DIR="${GLIMMER_FAST_BUILD_DIR:-${REPO_ROOT}/build-glimmer-ninja}"

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/llvm/bin:${PATH}"
unset HSA_OVERRIDE_GFX_VERSION GPU_MAX_HW_QUEUES STRATA_DRIVE_TEMP

targets=("$@")
if [[ ${#targets[@]} == 0 ]]; then targets=(strata-glimmer); fi
target_args=()
for target in "${targets[@]}"; do target_args+=(--target "$target"); done
launcher=""
if command -v ccache >/dev/null 2>&1; then launcher="$(command -v ccache)"; fi
jobs="${STRATA_BUILD_JOBS:-${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}}"
exec python3 "${SCRIPT_DIR}/cmake_target_loop.py" \
    --source "${REPO_ROOT}/engine/src/glimmer" --build-dir "${BUILD_DIR}" --jobs "$jobs" \
    --define CMAKE_BUILD_TYPE=Release --define CMAKE_CXX_STANDARD=23 --define CMAKE_HIP_STANDARD=23 \
    --define GLIMMER_ENABLE_HIP=ON --define GLIMMER_ENABLE_ZEN5_AVX512=ON \
    --define CMAKE_HIP_ARCHITECTURES=gfx1101 --define "CMAKE_PREFIX_PATH=${ROCM_PATH}" \
    --define "CMAKE_CXX_COMPILER_LAUNCHER=${launcher}" --define "CMAKE_HIP_COMPILER_LAUNCHER=${launcher}" \
    --define "CMAKE_EXE_LINKER_FLAGS=-B${ROCM_PATH}/llvm/bin -fuse-ld=lld" "${target_args[@]}"
