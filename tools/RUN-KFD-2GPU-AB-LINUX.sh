#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata RX 7800 XT (gfx1101) + RTX 3060 (sm_86) 1-Command KFD Build & A/B Runner
#
# - Enforces Linux hard invariants:
#     * unset GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION STRATA_DRIVE_TEMP
#     * 0-HIP / 0-ROCr native KFD execution (RX 7800 XT) + optional CUDA sm_86 FFN
# - Incremental rebuild of build-kfd-native-hsaco + build-kfd-native
# - Runs the fixed prompt suite in one model load by default
# - Emits paired JSON + Markdown A/B diff via tools/kfd_unified_bench.py --compare-ab
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

unset GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION STRATA_DRIVE_TEMP

MODE="q4km-vs-iq3s"
SKIP_BUILD=0
RECONFIGURE=0
DRY_RUN=0
ISOLATED=0
SHARE_MIDDLE=0
INCLUDE_WRAP=0
CTX=4096
VARIANT="prefill64"
MODEL_DIR="${STRATA_GLIMMER_MODEL_DIR:-${HOME}/muse-glimmer-1.5}"
OUT_DIR=""
BUILD_KFD_DIR="${STRATA_KFD_BUILD_DIR:-${REPO_ROOT}/build-kfd-native}"
BUILD_HSACO_DIR="${STRATA_KFD_HSACO_BUILD_DIR:-${REPO_ROOT}/build-kfd-native-hsaco}"
BENCH_SCRIPT="${REPO_ROOT}/tools/kfd_unified_bench.py"

usage() {
  cat <<'EOF'
Usage: tools/RUN-KFD-2GPU-AB-LINUX.sh [OPTIONS]

Modes (--mode):
  q4km-vs-iq3s   (default) 2-GPU Q4_K_M vs 1-GPU IQ3_S baseline
  quick-ab       2-GPU IQ3_S vs 1-GPU IQ3_S baseline
  df2-q8-vs-q4   2-GPU Q4_K_M with DFlash-2 Q8_0 vs INT4-Q4_K drafter
  serve-bench    Prompt suite plus multi-turn SSE prefix KV reuse and TTFT/ITL
  full           Run q4km-vs-iq3s + df2-q8-vs-q4 + serve-bench sequentially

Options:
  --mode <MODE>        Benchmark matrix mode
  --skip-build         Skip incremental HSACO + strata-glimmer-kfd rebuild
  --reconfigure        Force CMake configure (unchanged warm configurations are skipped)
  --share-middle       In full screening, reuse the just-measured identical middle arm
                       (4 rather than 5 suites; not independent A/B qualification)
  --isolated           Start a separate process for each prompt (default: one model load)
  --include-wrap       Add the SWA wrap prompt to the default 13-prompt suite
  --ctx <N>            Context length (default: 4096)
  --variant <NAME>     Prefill variant (default: prefill64; e.g. prefill128/prefill512)
  --model-dir <DIR>    Base directory for Muse-Glimmer-1.5 GGUFs (default: ~/muse-glimmer-1.5)
  --out-dir <DIR>      Output directory for JSON + Markdown reports
  --dry-run            Print exact commands without building or executing on hardware
  -h, --help           Show this help

The unified benchmark fixes token budgets per prompt suite and chooses the
loopback port automatically. A/B builds require a CUDA toolkit for RTX 3060.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="${2:?missing value for --mode}"; shift 2 ;;
    --share-middle) SHARE_MIDDLE=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --reconfigure) RECONFIGURE=1; shift ;;
    --isolated) ISOLATED=1; shift ;;
    --include-wrap) INCLUDE_WRAP=1; shift ;;
    --ctx) CTX="${2:?missing value for --ctx}"; shift 2 ;;
    --variant) VARIANT="${2:?missing value for --variant}"; shift 2 ;;
    --model-dir) MODEL_DIR="${2:?missing value for --model-dir}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?missing value for --out-dir}"; shift 2 ;;
    --max-tokens|--max-tokens=*) echo "--max-tokens is unsupported. The benchmark uses fixed token budgets per suite." >&2; exit 2 ;;
    --port|--port=*) echo "--port is unsupported. The benchmark chooses a loopback port automatically." >&2; exit 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${MODE}" in
  q4km-vs-iq3s|quick-ab|df2-q8-vs-q4|serve-bench|full) ;;
  *) echo "Invalid --mode '${MODE}'" >&2; usage >&2; exit 2 ;;
esac

# Reject impossible matrices before either compilation or GPU model loading.
[[ "$CTX" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid --ctx: $CTX" >&2; exit 2; }
case "$VARIANT" in default|prefill1|prefill16|prefill32|prefill64|prefill128|prefill256|prefill512) ;;
  *) echo "Invalid --variant: $VARIANT" >&2; exit 2 ;; esac
if [[ "$SHARE_MIDDLE" == 1 && "$MODE" != full ]]; then
  echo "--share-middle requires --mode full" >&2; exit 2
fi
if [[ "$(realpath -m -- "$BUILD_HSACO_DIR")" == "$(realpath -m -- "$BUILD_KFD_DIR")" ]]; then
  echo "HSACO and native builds must not share the same CMake cache" >&2; exit 2
fi
JOBS="${STRATA_BUILD_JOBS:-${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}}"
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "invalid build job count: $JOBS" >&2; exit 2; }

STAMP="$(date +%Y%m%d-%H%M%S)"
if [[ -z "${OUT_DIR}" ]]; then
  if [[ "$DRY_RUN" == 1 ]]; then
    OUT_DIR="/tmp/strata-kfd-ab-${STAMP}-DRY"
  else
    OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/strata-kfd-ab-${STAMP}-XXXXXXXX")"
  fi
fi

IQ3S_GGUF="${MODEL_DIR}/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf"
Q4KM_GGUF="${MODEL_DIR}/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf"
DF2_Q4K_GGUF="${MODEL_DIR}/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DF2_Q8_GGUF="${MODEL_DIR}/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"
if [[ "$DRY_RUN" == 0 ]]; then
  required_models=("$DF2_Q4K_GGUF")
  case "$MODE" in
    quick-ab) required_models+=("$IQ3S_GGUF") ;;
    serve-bench) required_models+=("$Q4KM_GGUF") ;;
    q4km-vs-iq3s) required_models+=("$IQ3S_GGUF" "$Q4KM_GGUF") ;;
    df2-q8-vs-q4) required_models+=("$Q4KM_GGUF" "$DF2_Q8_GGUF") ;;
    full) required_models+=("$IQ3S_GGUF" "$Q4KM_GGUF" "$DF2_Q8_GGUF") ;;
  esac
  for model in "${required_models[@]}"; do
    if [[ ! -f "$model" || ! -r "$model" || ! -s "$model" ]]; then
      echo "Missing, empty or unreadable model: $model" >&2; exit 2
    fi
  done
fi
BENCH_CMD=(
  python3 "${BENCH_SCRIPT}"
  --binary "${BUILD_KFD_DIR}/strata-glimmer-kfd"
  --hsaco-dir "${BUILD_HSACO_DIR}/hsaco"
  --variant "${VARIANT}"
  --ctx "${CTX}"
)
if [[ "${ISOLATED}" -eq 1 ]]; then
  BENCH_CMD+=(--isolated)
fi
if [[ "${INCLUDE_WRAP}" -eq 1 ]]; then
  BENCH_CMD+=(--include-wrap)
fi

print_cmd() {
  printf '+ %q' "$1"
  shift
  printf ' %q' "$@"
}

run_cmd() {
  print_cmd "$@"
  printf '\n'
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

configure_kfd() {
  local build_dir="$1"
  shift
  local gen_args=()
  if [[ ! -f "${build_dir}/CMakeCache.txt" ]] && command -v ninja >/dev/null 2>&1; then
    gen_args=(-G Ninja)
  fi
  run_cmd cmake -S "${REPO_ROOT}/engine/src/kfd_native" -B "${build_dir}" "${gen_args[@]}" \
    -DCMAKE_BUILD_TYPE=Release "$@"
}

build_kfd_and_hsaco() {
  if [[ "${SKIP_BUILD}" -eq 1 ]]; then
    echo "[RUN-KFD-AB] Skipping rebuild (--skip-build)"
    return 0
  fi

  local cuda_args=(-DSTRATA_KFD_ENABLE_CUDA_SM86=OFF)
  if [[ "${MODE}" != "serve-bench" || -n "${CUDACXX:-}" || -x /usr/local/cuda/bin/nvcc ]] ||
      command -v nvcc >/dev/null 2>&1; then
    cuda_args=(-DSTRATA_KFD_ENABLE_CUDA_SM86=ON)
  fi

  if [[ "$DRY_RUN" == 1 ]]; then
    # Display the conservative command plan without probing or modifying caches.
    configure_kfd "${BUILD_HSACO_DIR}" -DSTRATA_BUILD_OFFLINE_HSACO=ON -DSTRATA_KFD_ENABLE_CUDA_SM86=OFF
    configure_kfd "${BUILD_KFD_DIR}" -DSTRATA_BUILD_OFFLINE_HSACO=OFF "${cuda_args[@]}"
    run_cmd cmake --build "${BUILD_HSACO_DIR}" --target glimmer_hsaco_offline -j"$JOBS"
    run_cmd cmake --build "${BUILD_KFD_DIR}" --target strata-glimmer-kfd -j"$JOBS"
  else
    local force=()
    if [[ "$RECONFIGURE" == 1 ]]; then force=(--reconfigure); fi
    local helper=(python3 "${SCRIPT_DIR}/cmake_target_loop.py" --source "${REPO_ROOT}/engine/src/kfd_native"
                  --jobs "$JOBS" --define CMAKE_BUILD_TYPE=Release "${force[@]}")
    run_cmd "${helper[@]}" --build-dir "$BUILD_HSACO_DIR" --define STRATA_BUILD_OFFLINE_HSACO=ON \
      --define STRATA_KFD_ENABLE_CUDA_SM86=OFF --target glimmer_hsaco_offline
    run_cmd "${helper[@]}" --build-dir "$BUILD_KFD_DIR" --define STRATA_BUILD_OFFLINE_HSACO=OFF \
      --define "${cuda_args[0]#-D}" --target strata-glimmer-kfd
  fi
}

# This script explicitly selects historical artifacts, unlike the generic
# benchmark runner. Pin only the recipe's chosen weight/draft inputs.
run_bench_pinned_recipe() {
  local model="$1" draft="$2"
  shift 2
  local expect=()
  if [[ "$model" == "$IQ3S_GGUF" ]]; then expect+=(--expected-model-sha256 pinned); fi
  if [[ "$draft" == "$DF2_Q4K_GGUF" ]]; then expect+=(--expected-draft-sha256 pinned); fi
  run_cmd "${BENCH_CMD[@]}" --model "$model" --draft-model "$draft" "${expect[@]}" "$@"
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
  # Only the immediately preceding successful invocation may supply this
  # evidence; never discover/reuse existing files by name across campaigns.
  local shared="${8:-}"
  if [[ -n "$shared" ]]; then base_json="$shared"; fi
  local compare_cmd=(python3 "${BENCH_SCRIPT}" --compare-ab "${base_json}" "${cand_json}")

  echo "=== [A/B: ${tag}] Baseline ==="
  if [[ -n "$shared" ]]; then
    echo "[screening only: shared middle arm] $shared"
  else
  run_bench_pinned_recipe "${base_model}" "${base_df2}" --gpu2 "${base_gpu2}" --output "${base_json}"
  fi
  echo "=== [A/B: ${tag}] Candidate ==="
  run_bench_pinned_recipe "${cand_model}" "${cand_df2}" --gpu2 "${cand_gpu2}" --output "${cand_json}"
  echo "=== [A/B: ${tag}] Paired Markdown Diff ==="
  print_cmd "${compare_cmd[@]}"
  printf ' | tee %q\n' "${diff_md}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "${compare_cmd[@]}" | tee "${diff_md}"
  fi
}

run_serve_bench() {
  local serve_json="${OUT_DIR}/serve_prefix_reuse.json"
  echo "=== [Serve Bench] Multi-Turn OpenAI SSE Prefix KV Reuse ==="
  run_bench_pinned_recipe "${Q4KM_GGUF}" "${DF2_Q4K_GGUF}" \
    --serve-bench \
    --gpu2 auto \
    --output "${serve_json}"
}

echo "[RUN-KFD-AB] repo=${REPO_ROOT} mode=${MODE} ctx=${CTX} isolated=${ISOLATED} include_wrap=${INCLUDE_WRAP} dry_run=${DRY_RUN}"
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
    shared_middle=""
    if [[ "$SHARE_MIDDLE" == 1 ]]; then shared_middle="${OUT_DIR}/q4km_2gpu_vs_iq3s_1gpu_cand.json"; fi
    run_pair_ab "df2_q8_vs_q4k_q4km_2gpu" \
      "${Q4KM_GGUF}" "${DF2_Q4K_GGUF}" "cuda" \
      "${Q4KM_GGUF}" "${DF2_Q8_GGUF}" "cuda" "$shared_middle"
    run_serve_bench
    ;;
esac

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[RUN-KFD-AB] Dry run complete. Report destination: ${OUT_DIR}"
else
  echo "[RUN-KFD-AB] Complete. Reports in: ${OUT_DIR}"
fi
