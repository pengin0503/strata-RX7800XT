#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata RX 7800 XT (gfx1101) + RTX 3060 (sm_86) 1-Command KFD Build & A/B Runner
#
# - Enforces Linux hard invariants:
#     * unset GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION STRATA_DRIVE_TEMP
#     * 0-HIP / 0-ROCr native KFD execution (RX 7800 XT) + optional CUDA sm_86 FFN
# - Incremental Ninja rebuild of build-kfd-native-hsaco + build-kfd-native
# - Uses single-load 14-prompt mode (--batch-jsonl) by default (~5-8x faster)
# - Emits paired JSON + Markdown A/B diff via tools/kfd_unified_bench.py --compare-ab
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

unset GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION STRATA_DRIVE_TEMP

MODE="q4km-vs-iq3s"
SKIP_BUILD=0
DRY_RUN=0
ISOLATED=0
CTX=4096
MAX_TOKENS=128
VARIANT="prefill64"
MODEL_DIR="${STRATA_GLIMMER_MODEL_DIR:-${HOME}/muse-glimmer-1.5}"
OUT_DIR=""
BUILD_KFD_DIR="${STRATA_KFD_BUILD_DIR:-${REPO_ROOT}/build-kfd-native}"
BUILD_HSACO_DIR="${STRATA_KFD_HSACO_BUILD_DIR:-${REPO_ROOT}/build-kfd-native-hsaco}"
PORT=18088

usage() {
  cat <<'EOF'
Usage: tools/RUN-KFD-2GPU-AB-LINUX.sh [OPTIONS]

Modes (--mode):
  q4km-vs-iq3s   (default) 2-GPU Q4_K_M (auto k=22) vs 1-GPU IQ3_S baseline (14-prompt single-load)
  quick-ab       2-GPU IQ3_S (k=17) vs 1-GPU IQ3_S baseline (14-prompt single-load)
  df2-q8-vs-q4   2-GPU Q4_K_M with DFlash-2 Q8_0 vs INT4-Q4_K drafter
  serve-bench    Multi-turn --serve OpenAI SSE Prefix KV Reuse & TTFT/ITL p50/p95 benchmark
  full           Run q4km-vs-iq3s + df2-q8-vs-q4 + serve-bench sequentially

Options:
  --mode <MODE>        Benchmark matrix mode (default: q4km-vs-iq3s)
  --skip-build         Skip incremental HSACO + strata-glimmer-kfd rebuild
  --isolated           Use legacy 14-process isolated mode instead of single-load --batch-jsonl
  --ctx <N>            Context length (default: 4096)
  --max-tokens <N>     Max generated tokens per prompt (default: 128)
  --variant <NAME>     Prefill variant (default: prefill64; e.g. prefill128/prefill512)
  --model-dir <DIR>    Base directory for Muse-Glimmer-1.5 GGUFs (default: ~/muse-glimmer-1.5)
  --out-dir <DIR>      Output directory for JSON + Markdown reports
  --port <PORT>        Loopback port for --serve-bench (default: 18088)
  --dry-run            Print exact commands without building or executing on hardware
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="${2:?missing value for --mode}"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --isolated) ISOLATED=1; shift ;;
    --ctx) CTX="${2:?missing value for --ctx}"; shift 2 ;;
    --max-tokens) MAX_TOKENS="${2:?missing value for --max-tokens}"; shift 2 ;;
    --variant) VARIANT="${2:?missing value for --variant}"; shift 2 ;;
    --model-dir) MODEL_DIR="${2:?missing value for --model-dir}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?missing value for --out-dir}"; shift 2 ;;
    --port) PORT="${2:?missing value for --port}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${MODE}" in
  q4km-vs-iq3s|quick-ab|df2-q8-vs-q4|serve-bench|full) ;;
  *) echo "Invalid --mode '${MODE}'" >&2; usage >&2; exit 2 ;;
esac

STAMP="$(date +%Y%m%d-%H%M%S)"
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="/tmp/strata-kfd-ab-${STAMP}"
fi

IQ3S_GGUF="${MODEL_DIR}/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf"
Q4KM_GGUF="${MODEL_DIR}/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf"
DF2_Q4K_GGUF="${MODEL_DIR}/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DF2_Q8_GGUF="${MODEL_DIR}/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"
KFD_BIN="${BUILD_KFD_DIR}/strata-glimmer-kfd"

run_cmd() {
  printf '+ '
  printf '%q ' "$@"
  printf '\n'
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

build_kfd_and_hsaco() {
  if [[ "${SKIP_BUILD}" -eq 1 ]]; then
    echo "[RUN-KFD-AB] Skipping rebuild (--skip-build)"
    return 0
  fi

  local gen_args=()
  if command -v ninja >/dev/null 2>&1; then
    gen_args=(-G Ninja)
  fi

  local cuda_flag="-DSTRATA_KFD_ENABLE_CUDA_SM86=OFF"
  if command -v nvcc >/dev/null 2>&1 || [[ -x /usr/local/cuda/bin/nvcc ]]; then
    cuda_flag="-DSTRATA_KFD_ENABLE_CUDA_SM86=ON"
  fi

  if [[ ! -f "${BUILD_HSACO_DIR}/CMakeCache.txt" ]]; then
    run_cmd cmake -S "${REPO_ROOT}/engine/src/kfd_native" -B "${BUILD_HSACO_DIR}" "${gen_args[@]}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_BUILD_OFFLINE_HSACO=ON \
      -DSTRATA_KFD_ENABLE_CUDA_SM86=OFF
  fi
  run_cmd cmake --build "${BUILD_HSACO_DIR}" --target glimmer_hsaco_offline -j"$(nproc)"

  if [[ ! -f "${BUILD_KFD_DIR}/CMakeCache.txt" ]]; then
    run_cmd cmake -S "${REPO_ROOT}/engine/src/kfd_native" -B "${BUILD_KFD_DIR}" "${gen_args[@]}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_BUILD_OFFLINE_HSACO=OFF \
      "${cuda_flag}"
  fi
  run_cmd cmake --build "${BUILD_KFD_DIR}" --target strata-glimmer-kfd -j"$(nproc)"
}

bench_common_flags() {
  local -n _arr=$1
  _arr=(
    python3 "${REPO_ROOT}/tools/kfd_unified_bench.py"
    --bin "${KFD_BIN}"
    --variant "${VARIANT}"
    --ctx "${CTX}"
    --max-tokens "${MAX_TOKENS}"
  )
  if [[ "${ISOLATED}" -eq 1 ]]; then
    _arr+=(--isolated)
  fi
}

run_pair_ab() {
  local tag="$1"
  local base_model="$2"
  local base_df2="$3"
  local base_gpu2="$4"
  local cand_model="$5"
  local cand_df2="$6"
  local cand_gpu2="$7"

  local base_json="${OUT_DIR}/${tag}_base.json"
  local cand_json="${OUT_DIR}/${tag}_cand.json"
  local diff_md="${OUT_DIR}/${tag}_ab_diff.md"

  local cmd_base=()
  bench_common_flags cmd_base
  cmd_base+=(--model "${base_model}" --df2-model "${base_df2}" --gpu2 "${base_gpu2}" --out "${base_json}")

  local cmd_cand=()
  bench_common_flags cmd_cand
  cmd_cand+=(--model "${cand_model}" --df2-model "${cand_df2}" --gpu2 "${cand_gpu2}" --out "${cand_json}")

  echo "=== [A/B: ${tag}] Baseline ==="
  run_cmd "${cmd_base[@]}"
  echo "=== [A/B: ${tag}] Candidate ==="
  run_cmd "${cmd_cand[@]}"
  echo "=== [A/B: ${tag}] Paired Markdown Diff ==="
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '+ python3 %q --compare-ab %q %q > %q\n' \
      "${REPO_ROOT}/tools/kfd_unified_bench.py" "${base_json}" "${cand_json}" "${diff_md}"
  else
    python3 "${REPO_ROOT}/tools/kfd_unified_bench.py" --compare-ab "${base_json}" "${cand_json}" | tee "${diff_md}"
  fi
}

run_serve_bench() {
  local serve_json="${OUT_DIR}/serve_prefix_reuse.json"
  echo "=== [Serve Bench] Multi-Turn OpenAI SSE Prefix KV Reuse ==="
  run_cmd python3 "${REPO_ROOT}/tools/kfd_unified_bench.py" \
    --serve-bench \
    --bin "${KFD_BIN}" \
    --model "${Q4KM_GGUF}" \
    --df2-model "${DF2_Q4K_GGUF}" \
    --gpu2 auto \
    --ctx "${CTX}" \
    --max-tokens "${MAX_TOKENS}" \
    --port "${PORT}" \
    --out "${serve_json}"
}

echo "[RUN-KFD-AB] repo=${REPO_ROOT} mode=${MODE} ctx=${CTX} max_tokens=${MAX_TOKENS} isolated=${ISOLATED} dry_run=${DRY_RUN}"
echo "[RUN-KFD-AB] out_dir=${OUT_DIR}"
if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${OUT_DIR}"
fi

build_kfd_and_hsaco

case "${MODE}" in
  q4km-vs-iq3s)
    run_pair_ab "q4km_2gpu_vs_iq3s_1gpu" \
      "${IQ3S_GGUF}" "${DF2_Q4K_GGUF}" "off" \
      "${Q4KM_GGUF}" "${DF2_Q4K_GGUF}" "cuda"
    ;;
  quick-ab)
    run_pair_ab "iq3s_2gpu_vs_1gpu" \
      "${IQ3S_GGUF}" "${DF2_Q4K_GGUF}" "off" \
      "${IQ3S_GGUF}" "${DF2_Q4K_GGUF}" "cuda"
    ;;
  df2-q8-vs-q4)
    run_pair_ab "df2_q8_vs_q4k_q4km_2gpu" \
      "${Q4KM_GGUF}" "${DF2_Q4K_GGUF}" "cuda" \
      "${Q4KM_GGUF}" "${DF2_Q8_GGUF}" "cuda"
    ;;
  serve-bench)
    run_serve_bench
    ;;
  full)
    run_pair_ab "q4km_2gpu_vs_iq3s_1gpu" \
      "${IQ3S_GGUF}" "${DF2_Q4K_GGUF}" "off" \
      "${Q4KM_GGUF}" "${DF2_Q4K_GGUF}" "cuda"
    run_pair_ab "df2_q8_vs_q4k_q4km_2gpu" \
      "${Q4KM_GGUF}" "${DF2_Q4K_GGUF}" "cuda" \
      "${Q4KM_GGUF}" "${DF2_Q8_GGUF}" "cuda"
    run_serve_bench
    ;;
esac

echo "[RUN-KFD-AB] Complete. Reports in: ${OUT_DIR}"
