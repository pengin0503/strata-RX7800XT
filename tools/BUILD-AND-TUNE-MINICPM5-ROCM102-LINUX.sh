#!/usr/bin/env bash
# ==============================================================================
# BUILD-AND-TUNE-MINICPM5-ROCM102-LINUX.sh
# Builds strata-llama for gfx1101 (ROCm 10.2.0, GGML_VULKAN=OFF) and runs
# hipBLASLt 1.5.0 (100500) offline auto-tuning sweep for MiniCPM5-15B-A2.5B +
# 428M DSpark GEMM shapes across prefill batch sizes M in {128, 512, 2048}.
# ==============================================================================
set -euo pipefail

MODE="all"
LLAMA_DIR="engine/third_party/strata-llama"
BUILD_DIR="build-minicpm5-rocm102"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
HIPBLASLT_ARCH="gfx1101"
HIPBLASLT_VERSION="100500"  # hipBLASLt 1.5.0 (ROCm 10.2.0)
OUT_FILE="minicpm5_gfx1101_rocm102.txt"
JOBS="$(nproc 2>/dev/null || echo 8)"
STAGE_TO_BUILD=0
DRY_RUN=0
BATCH_SIZES=(128 512 2048)

usage() {
  cat <<EOF
Usage: $0 [OPTIONS]

Options:
  --mode build|tune|all   Execution mode (default: all)
  --build-only            Alias for --mode build
  --tune-only             Alias for --mode tune
  --stage-to-build        Stage tuning table to <build-dir>/tuning/gfx1101-hipblaslt-100500.txt
  --llama-dir PATH        strata-llama source directory (default: ${LLAMA_DIR})
  --build-dir PATH        CMake build directory (default: ${BUILD_DIR})
  --out-file PATH         Output hipBLASLt tuning file (default: ${OUT_FILE})
  --rocm-path PATH        ROCm installation root (default: ${ROCM_PATH})
  --jobs N                Parallel build jobs (default: ${JOBS})
  --dry-run               Print commands without executing
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)           MODE="$2"; shift 2 ;;
    --build-only)     MODE="build"; shift ;;
    --tune-only)      MODE="tune"; shift ;;
    --stage-to-build) STAGE_TO_BUILD=1; shift ;;
    --llama-dir)      LLAMA_DIR="$2"; shift 2 ;;
    --build-dir)      BUILD_DIR="$2"; shift 2 ;;
    --out-file)       OUT_FILE="$2"; shift 2 ;;
    --rocm-path)      ROCM_PATH="$2"; shift 2 ;;
    --jobs)           JOBS="$2"; shift 2 ;;
    --dry-run)        DRY_RUN=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case "${MODE}" in
  build|tune|all) ;;
  *) echo "Invalid --mode '${MODE}' (expected build|tune|all)" >&2; exit 2 ;;
esac

run_cmd() {
  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo "[DRY-RUN] $*"
  else
    "$@"
  fi
}

resolve_hipblaslt_bench() {
  if command -v hipblaslt-bench >/dev/null 2>&1; then
    command -v hipblaslt-bench
  elif [[ -x "${ROCM_PATH}/bin/hipblaslt-bench" ]]; then
    echo "${ROCM_PATH}/bin/hipblaslt-bench"
  else
    echo "hipblaslt-bench"
  fi
}

if [[ "${MODE}" == "build" || "${MODE}" == "all" ]]; then
  run_cmd cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON \
    -DGGML_VULKAN=OFF \
    -DGGML_HIP_GRAPHS=ON \
    -DGGML_CUDA_FA=ON \
    -DSTRATA_MINICPM5_RDNA3=ON \
    -DAMDGPU_TARGETS="${HIPBLASLT_ARCH}" \
    -DGPU_TARGETS="${HIPBLASLT_ARCH}" \
    -DCMAKE_HIP_ARCHITECTURES="${HIPBLASLT_ARCH}"
  run_cmd cmake --build "${BUILD_DIR}" --target llama-server llama-bench llama-perplexity -j "${JOBS}"
fi

if [[ "${MODE}" == "tune" || "${MODE}" == "all" ]]; then
  BENCH_BIN="$(resolve_hipblaslt_bench)"
  if [[ ${DRY_RUN} -eq 0 ]] && ! command -v "${BENCH_BIN}" >/dev/null 2>&1 && [[ ! -x "${BENCH_BIN}" ]]; then
    echo "Error: hipblaslt-bench not found in PATH or ${ROCM_PATH}/bin (ROCm 10.2.0 / hipBLASLt 1.5.0 required)." >&2
    exit 1
  fi

  # MiniCPM5-15B-A2.5B + 428M DSpark exact GEMM shapes: N_out(m) x K_in(k)
  # Prefill batch sizes M in {128, 512, 2048} map to hipblaslt-bench -n (with --transA T --transB N).
  SHAPES=(
    "2048 2048"    # 2048x2048: hidden residual / DSpark attention q_proj & o_proj
    "4096 2048"    # 2048x4096: target q_proj (32 x 128)
    "2048 4096"    # 4096x2048: target o_proj
    "256 2048"     # 2048x256:  k_proj / v_proj (2 x 128)
    "512 2048"     # 2048x512:  MoE expert gate/up (n_ff_exp=512)
    "2048 512"     # 512x2048:  MoE expert down_proj
    "1024 2048"    # 2048x1024: MoE expert fused gate_up
    "8192 2048"    # 2048x8192: gated q_proj / L0 dense gate & up / DSpark MLP
    "2048 8192"    # 8192x2048: L0 dense down_proj / DSpark MLP down
    "160 2048"     # 2048x160:  MoE router (160 experts)
    "130560 2048"  # 2048x130560: untied lm_head
    "256 130560"   # 428M DSpark markov_w1 (vocab=130560, rank=256)
    "130560 256"   # 428M DSpark markov_w2 (rank=256, vocab=130560)
  )

  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo "[DRY-RUN] export HIPBLASLT_TUNING_FILE=${OUT_FILE}"
  else
    : > "${OUT_FILE}"
    export HIPBLASLT_TUNING_FILE="${OUT_FILE}"
  fi

  for pair in "${SHAPES[@]}"; do
    read -r N_OUT K_IN <<< "${pair}"
    for M_BATCH in "${BATCH_SIZES[@]}"; do
      run_cmd "${BENCH_BIN}" --api_method c --transA T --transB N \
        -m "${N_OUT}" -n "${M_BATCH}" -k "${K_IN}" \
        --a_type f16_r --b_type f16_r --c_type f32_r --d_type f32_r --compute_type f32_r \
        --requested_solution -1 --rotating 64 --cold_iters 10 --iters 50
    done
  done
  echo "[OK] hipBLASLt 1.5.0 (${HIPBLASLT_ARCH}) tuning sweep complete -> ${OUT_FILE}"
fi

if [[ ${STAGE_TO_BUILD} -eq 1 ]]; then
  STAGE_TUNING_DIR="${BUILD_DIR}/tuning"
  STAGE_TUNING_FILE="${STAGE_TUNING_DIR}/${HIPBLASLT_ARCH}-hipblaslt-${HIPBLASLT_VERSION}.txt"
  if [[ ${DRY_RUN} -eq 0 && ! -f "${OUT_FILE}" ]]; then
    echo "Error: tuning file '${OUT_FILE}' not found; run with --tune-only or --mode all first." >&2
    exit 1
  fi
  run_cmd mkdir -p "${STAGE_TUNING_DIR}"
  run_cmd cp -f "${OUT_FILE}" "${STAGE_TUNING_FILE}"
  echo "[OK] Staged hipBLASLt tuning table -> ${STAGE_TUNING_FILE}"
fi
