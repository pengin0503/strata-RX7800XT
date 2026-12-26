#!/usr/bin/env bash
# ============================================================================
# Muse Glimmer 1.5 30B — Ubuntu 24.04 + ROCm 10.2 (gfx1101 / RX 7800 XT)
# Non-destructive build, verification, and synthetic benchmark harness.
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
BUILD_DIR="${GLIMMER_BUILD_DIR:-${REPO_ROOT}/build_glimmer_rocm102}"
GGUF_PATH="${1:-}"

echo "=== [1/5] Host & ROCm 10.2 Environment Check ==="
uname -a
if command -v hipcc >/dev/null 2>&1; then
  hipcc --version
else
  echo "ERROR: hipcc not found in PATH. Install amdrocm10.2-gfx1101 or export PATH=/opt/rocm/bin:\$PATH." >&2
  exit 1
fi

if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --showproductname --showmeminfo vram || true
fi

echo "=== [2/5] Configure & Build (gfx1101, Wave32, Release) ==="
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
cmake -S "${REPO_ROOT}/engine" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_STANDARD=23 \
  -DCMAKE_HIP_STANDARD=23 \
  -DSTRATA_BUILD_GLIMMER=ON \
  -DSTRATA_HOST_ZEN5=ON \
  -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DCMAKE_PREFIX_PATH="${ROCM_PATH}"

cmake --build "${BUILD_DIR}" --target glimmer_test_suite strata-glimmer -j"$(nproc)"

echo "=== [3/5] Unit & Integration Test Suite (ctest + --self-test) ==="
ctest --test-dir "${BUILD_DIR}" -R glimmer --output-on-failure || "${BUILD_DIR}/src/glimmer/glimmer_test_suite"
"${BUILD_DIR}/src/glimmer/strata-glimmer" --self-test

echo "=== [4/5] Residency Plan Matrix (--vision auto, -ctk q8_0 -ctv q4_0) ==="
"${BUILD_DIR}/src/glimmer/strata-glimmer" --plan-only --vision auto -ctk q8_0 -ctv q4_0
"${BUILD_DIR}/src/glimmer/strata-glimmer" --plan-only --gpu rtx3060 --vision off

echo "=== [5/5] Synthetic Benchmark & Optional Real GGUF Check ==="
"${BUILD_DIR}/src/glimmer/strata-glimmer" --bench --bench-prompt 16 --bench-gen 32 --bench-repeat 3
"${BUILD_DIR}/src/glimmer/strata-glimmer" --bench --bench-json --bench-prompt 16 --bench-gen 32 --bench-repeat 3

if [[ -n "${GGUF_PATH}" ]]; then
  echo "=== [Extra] Inspecting Real GGUF: ${GGUF_PATH} ==="
  "${BUILD_DIR}/src/glimmer/strata-glimmer" --plan-only --model "${GGUF_PATH}" --vision auto -ctk q8_0 -ctv q4_0
fi

echo "=== ROCm 10.2 gfx1101 Verification Complete ==="
