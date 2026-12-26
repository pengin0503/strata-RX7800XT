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

TARGET="${1:-strata-glimmer}"

if [[ ! -f "${BUILD_DIR}/build.ninja" ]]; then
  cmake -S "${REPO_ROOT}/engine/src/glimmer" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=23 \
    -DCMAKE_HIP_STANDARD=23 \
    -DGLIMMER_ENABLE_HIP=ON \
    -DGLIMMER_ENABLE_ZEN5_AVX512=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
    -DCMAKE_PREFIX_PATH="${ROCM_PATH}" \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
    -DCMAKE_EXE_LINKER_FLAGS="-B${ROCM_PATH}/llvm/bin -fuse-ld=lld"
fi

T0=$(date +%s.%N)
cmake --build "${BUILD_DIR}" --target "${TARGET}" -j"$(nproc)"
T1=$(date +%s.%N)
python3 -c "print(f'[FAST-BUILD-GLIMMER] target=${TARGET} elapsed={float(${T1})-float(${T0}):.2f}s')"
