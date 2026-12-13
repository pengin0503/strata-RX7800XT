#!/usr/bin/env bash
# ==============================================================================
# BENCH-LONGCTX-RX7800XT-LINUX.sh
#
# Long-Context (32K / 64K / 128K / 256K / 512K) + Dual-Use (Coding/NIAH + Japanese)
# Fixed-Baseline KLD & Throughput Benchmark Suite for:
#   - Hardware: AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, 64 MiB MALL)
#               + AMD Ryzen 7 9700X (Zen 5, 8C/16T) + 32 GB DDR5-5600 RAM
#   - OS/Stack: Bare-Metal Linux (Ubuntu 24.04.5 LTS HWE + ROCm 10.2 / KFD)
#   - Model:    ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (IQ3_XXS) + Q5_1 PLE
#   - Gate:     Fixed-Baseline KLD vs base_w9 (Gold <= 0.001, Silver <= 0.005;
#               never auto-rebase an existing baseline)
#   - Matrix:   FP8 KV, K8V4 / TurboQuant Q4_0 KV, QSA Host-DMA (--kv-resident),
#               GDN Chunked Prefill (STRATA_GDN_CHUNKED + STRATA_GDN_MMA),
#               Combined Long-Context Hero Stack (k8v4_dma_gdn), and Wave S & T
#               Validation Arms (256k_k8v4_rot, 256k_k8_tq4, 256k_gdn_mma,
#               256k_subwarp_dh2, 256k_idx_i8_photon, 512k_host_kv_offload)
#   - Wave X:   Opt-in RDNA3/Wave X speed toggle (--tuned / --fast / --wave-x)
#               wiring STRATA_ROUTE_WIN, STRATA_QSA_ROWS, STRATA_MTP_HIP_PRIO,
#               STRATA_ATTN_PRE75, STRATA_VERIFY_QDEDUP, STRATA_Q4_HC_WAVE32_FUSE,
#               STRATA_Q4_MIXERS_WAVE32, STRATA_Q4_MTP_WAVE32 on candidate arms
#               while preserving clean --baseline (all flags OFF, Delta-KLD = 0.0)
#   - Wave AA:  WaveAAMatrix arm group (waa_qsa_nq16, waa_wmma_swizzle, waa_gdn_vgpr,
#               waa_q4_vram_pack, waa_hybrid_overlap) tested cleanly against base_w9
#               (all Wave AA opt-in vars forced 0 in base_w9 / --baseline)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# --- Paths & Defaults ---
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
ENGINE_SRC="${REPO_ROOT}/engine"
BUILD_DIR="${REPO_ROOT}/build-gfx1101-linux"
STRATA_BIN=""
Q4LITE_BIN=""

MODEL_SHARD1="${STRATA_MODEL_SHARD1:-/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
PLE_PATH="${STRATA_PLE_Q51:-/models/Qwen4-35B-A3B-GSQ-RCO/ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file}"
PLE_ROW_CACHE=4194304
MTP_PACKED_PATH=""
EXPERT_PROFILE=""
NATIVE_HEAD_GGUF=""
SCRIPT_BAN_FILE=""

FIXED_BASE_DIR="${REPO_ROOT}/bench-results/opt_sweep_phase2/base_w9"
OUT_DIR="${REPO_ROOT}/bench-results/longctx_rx7800xt_linux"
TOKENS_DIR="${OUT_DIR}/tokens"

# --- Benchmark Matrix Controls ---
CONTEXTS=("32k" "64k" "128k" "256k")
WORKLOADS=("code_niah" "ja_long")
ARMS=("LongCtxMatrix")

GEN_TOKENS=128
SPEC_WINDOW=3
PREFILL_CHUNK=8192
KV_RESIDENT_CELLS=20480
HIP_SAFE_CAP_MIB=15616
VRAM_RESERVE_MIB=512
BUILD_JOBS=8
SAMPLE_INTERVAL_S="0.1"
ARM_TIMEOUT_S=900

DO_BUILD=0
DO_REBUILD=0
BUILD_ONLY=0
WITH_TESTS=0
USE_FULL_RAM_PLE=0
RECORD_BASELINE=0
FAIL_ON_REJECT=0
DRY_RUN=0
ENABLE_WAVE_X=0
BASELINE_MODE=0
ARMS_EXPLICIT=0

if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_GRAY='\033[0;90m';  C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_GRAY=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/BENCH-LONGCTX-RX7800XT-LINUX.sh [OPTIONS]

Build Options:
  --build                      Configure & build Release gfx1101 HIP binary before benchmarking
  --rebuild                    Clean build directory and rebuild from scratch
  --build-only                 Only run preflight + CMake build, then exit
  --build-dir DIR              CMake build directory (default: <repo>/build-gfx1101-linux)
  --rocm-path DIR              ROCm installation root (default: $ROCM_PATH or /opt/rocm)
  --jobs N                     Parallel build jobs (default: 8 for Ryzen 7 9700X)
  --with-tests                 Enable -DSTRATA_BUILD_TESTS=ON during CMake configure

Model & Stack Options:
  --strata-bin PATH            Explicit path to strata binary (default: <build-dir>/strata)
  --q4lite-bin PATH            Optional q4lite binary for --kv fp8 if strata lacks --kv fp8
  --model-shard1 PATH          Path to GSQ-RCO IQ3_XXS shard 1 GGUF
  --ple-path PATH              Path to PLE/engram table (default: Q5_1 15.36 GB)
  --ple-row-cache N            PLE row cache rows (default: 4194304 for Q5_1)
  --mtp PATH                   Optional packed MTP drafter path
  --expert-profile PATH        Optional expert frequency profile (.bin)
  --native-head-gguf PATH      Optional JA native output head GGUF (adds --stream-token on ja_long)
  --script-ban-file PATH       Optional static -inf script ban list for ja_long
  --use-full-ram-ple           Enable STRATA_PLE_RAM_NOPIN=1 + STRATA_STRICT_ZERO_SSD=1
  --tuned, --fast, --wave-x    Opt-in RDNA3/Wave X speed flags on non-baseline arms
                               (STRATA_ROUTE_WIN=1, STRATA_QSA_ROWS=1,
                               STRATA_MTP_HIP_PRIO=1, STRATA_ATTN_PRE75=1,
                               STRATA_VERIFY_QDEDUP=1, STRATA_Q4_HC_WAVE32_FUSE=1,
                               STRATA_Q4_MIXERS_WAVE32=1, STRATA_Q4_MTP_WAVE32=1)
  --baseline                   Clean A/B baseline mode (all opt-in flags OFF, Delta-KLD=0.0;
                               defaults --arms to base_w9 unless --arms is explicitly set)

Matrix & Long-Context Options:
  --contexts LIST              Comma-separated: 32k,64k,128k,256k,512k (default: 32k,64k,128k,256k)
  --workloads LIST             Comma-separated: code_niah,ja_long (default: both)
  --arms LIST                  Comma-separated: base_w9,fp8_kv,k8v4_kv,turboquant_q4,
                               qsa_host_dma,gdn_chunked,k8v4_dma_gdn,
                               256k_k8v4_rot,256k_k8_tq4,256k_gdn_mma,256k_subwarp_dh2,
                               256k_idx_i8_photon,512k_host_kv_offload,
                               waa_qsa_nq16,waa_wmma_swizzle,waa_gdn_vgpr,
                               waa_q4_vram_pack,waa_hybrid_overlap,
                               LongCtxMatrix,WaveSTMatrix,WaveAAMatrix,AllMatrix
                               (default: LongCtxMatrix)
  --gen-tokens N               Tokens to generate per arm (default: 128)
  --spec-window N              MTP speculative window size (default: 3)
  --prefill-chunk N            Bounded prefill chunk size for GDN chunked arms (default: 8192)
  --kv-resident N              VRAM-resident QSA cells for Host-DMA offload (default: 20480, min 20480)
  --hip-safe-cap-mib N         STRATA_HIP_SAFE_CAP_MIB cap (default: 15616)
  --vram-reserve-mib N         --vram-reserve-mib value (default: 512)
  --timeout N                  Per-arm timeout in seconds (default: 900)

Fixed-Baseline KLD & Output Options:
  --fixed-base-dir DIR         Fixed-Baseline KLD reference directory (default: .../base_w9)
  --record-baseline            Populate missing <ctx>_<workload>.logits into --fixed-base-dir
                               when running base_w9 (never overwrites existing reference files)
  --tokens-dir DIR             Directory for pretokenized/cached prompt files
  --out-dir DIR                Output directory for logs, logits, telemetry, JSON & MD report
  --fail-on-reject             Exit non-zero if any arm fails KLD Silver gate (> 0.005)
  --dry-run                    Print resolved commands and environment without executing
  -h, --help                   Show this help message
EOF
}

require_arg() {
  if [[ "$2" -lt 2 ]]; then
    echo -e "${C_RED}Option $1 requires a value.${C_RESET}" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build)              DO_BUILD=1; shift ;;
    --rebuild)            DO_BUILD=1; DO_REBUILD=1; shift ;;
    --build-only)         DO_BUILD=1; BUILD_ONLY=1; shift ;;
    --build-dir)          require_arg "$1" "$#"; BUILD_DIR="$2"; shift 2 ;;
    --rocm-path)          require_arg "$1" "$#"; ROCM_PATH="$2"; shift 2 ;;
    --jobs)               require_arg "$1" "$#"; BUILD_JOBS="$2"; shift 2 ;;
    --with-tests)         WITH_TESTS=1; shift ;;
    --strata-bin)         require_arg "$1" "$#"; STRATA_BIN="$2"; shift 2 ;;
    --q4lite-bin)         require_arg "$1" "$#"; Q4LITE_BIN="$2"; shift 2 ;;
    --model-shard1)       require_arg "$1" "$#"; MODEL_SHARD1="$2"; shift 2 ;;
    --ple-path)           require_arg "$1" "$#"; PLE_PATH="$2"; shift 2 ;;
    --ple-row-cache)      require_arg "$1" "$#"; PLE_ROW_CACHE="$2"; shift 2 ;;
    --mtp)                require_arg "$1" "$#"; MTP_PACKED_PATH="$2"; shift 2 ;;
    --expert-profile)     require_arg "$1" "$#"; EXPERT_PROFILE="$2"; shift 2 ;;
    --native-head-gguf)   require_arg "$1" "$#"; NATIVE_HEAD_GGUF="$2"; shift 2 ;;
    --script-ban-file)    require_arg "$1" "$#"; SCRIPT_BAN_FILE="$2"; shift 2 ;;
    --use-full-ram-ple)   USE_FULL_RAM_PLE=1; shift ;;
    --tuned|--fast|--wave-x) ENABLE_WAVE_X=1; shift ;;
    --baseline)           BASELINE_MODE=1; shift ;;
    --contexts)           require_arg "$1" "$#"; IFS=',' read -r -a CONTEXTS <<< "$2"; shift 2 ;;
    --workloads)          require_arg "$1" "$#"; IFS=',' read -r -a WORKLOADS <<< "$2"; shift 2 ;;
    --arms)               require_arg "$1" "$#"; IFS=',' read -r -a ARMS <<< "$2"; ARMS_EXPLICIT=1; shift 2 ;;
    --gen-tokens)         require_arg "$1" "$#"; GEN_TOKENS="$2"; shift 2 ;;
    --spec-window)        require_arg "$1" "$#"; SPEC_WINDOW="$2"; shift 2 ;;
    --prefill-chunk)      require_arg "$1" "$#"; PREFILL_CHUNK="$2"; shift 2 ;;
    --kv-resident)        require_arg "$1" "$#"; KV_RESIDENT_CELLS="$2"; shift 2 ;;
    --hip-safe-cap-mib)   require_arg "$1" "$#"; HIP_SAFE_CAP_MIB="$2"; shift 2 ;;
    --vram-reserve-mib)   require_arg "$1" "$#"; VRAM_RESERVE_MIB="$2"; shift 2 ;;
    --timeout)            require_arg "$1" "$#"; ARM_TIMEOUT_S="$2"; shift 2 ;;
    --fixed-base-dir)     require_arg "$1" "$#"; FIXED_BASE_DIR="$2"; shift 2 ;;
    --record-baseline)    RECORD_BASELINE=1; shift ;;
    --tokens-dir)         require_arg "$1" "$#"; TOKENS_DIR="$2"; shift 2 ;;
    --out-dir)            require_arg "$1" "$#"; OUT_DIR="$2"; shift 2 ;;
    --fail-on-reject)     FAIL_ON_REJECT=1; shift ;;
    --dry-run)            DRY_RUN=1; shift ;;
    -h|--help)            usage; exit 0 ;;
    *) echo -e "${C_RED}Unknown option: $1${C_RESET}" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${BASELINE_MODE} -eq 1 ]]; then
  if [[ ${ENABLE_WAVE_X} -eq 1 ]]; then
    echo -e "${C_YELLOW}Warning: --tuned/--fast/--wave-x ignored in --baseline mode to preserve strict default-OFF (Delta-KLD = 0.0).${C_RESET}" >&2
  fi
  ENABLE_WAVE_X=0
  if [[ ${ARMS_EXPLICIT} -eq 0 ]]; then
    ARMS=("base_w9")
  fi
fi

# --- Validate Matrix Inputs ---
for c in "${CONTEXTS[@]}"; do
  case "${c}" in
    32k|64k|128k|256k|512k) ;;
    *) echo -e "${C_RED}Invalid context tier '${c}' (expected 32k|64k|128k|256k|512k)${C_RESET}" >&2; exit 2 ;;
  esac
done

for w in "${WORKLOADS[@]}"; do
  case "${w}" in
    code_niah|ja_long) ;;
    *) echo -e "${C_RED}Invalid workload '${w}' (expected code_niah|ja_long)${C_RESET}" >&2; exit 2 ;;
  esac
done

ACTIVE_ARMS=()
MATRIX_MODE=""
for a in "${ARMS[@]}"; do
  case "${a}" in
    base_w9|fp8_kv|k8v4_kv|turboquant_q4|qsa_host_dma|gdn_chunked|k8v4_dma_gdn|\
    256k_k8v4_rot|256k_k8_tq4|256k_gdn_mma|256k_subwarp_dh2|256k_idx_i8_photon|512k_host_kv_offload|\
    waa_qsa_nq16|waa_wmma_swizzle|waa_gdn_vgpr|waa_q4_vram_pack|waa_hybrid_overlap|\
    LongCtxMatrix|WaveSTMatrix|WaveAAMatrix|AllMatrix) ;;
    *) echo -e "${C_RED}Invalid arm '${a}'${C_RESET}" >&2; exit 2 ;;
  esac
  case "${a}" in
    AllMatrix)     MATRIX_MODE="AllMatrix" ;;
    WaveAAMatrix)  [[ "${MATRIX_MODE}" != "AllMatrix" ]] && MATRIX_MODE="WaveAAMatrix" ;;
    WaveSTMatrix)  [[ "${MATRIX_MODE}" != "AllMatrix" && "${MATRIX_MODE}" != "WaveAAMatrix" ]] && MATRIX_MODE="WaveSTMatrix" ;;
    LongCtxMatrix) [[ -z "${MATRIX_MODE}" ]] && MATRIX_MODE="LongCtxMatrix" ;;
  esac
done
case "${MATRIX_MODE}" in
  AllMatrix)
    ACTIVE_ARMS=(
      base_w9 fp8_kv k8v4_kv turboquant_q4 qsa_host_dma gdn_chunked k8v4_dma_gdn
      256k_k8v4_rot 256k_k8_tq4 256k_gdn_mma 256k_subwarp_dh2 256k_idx_i8_photon 512k_host_kv_offload
      waa_qsa_nq16 waa_wmma_swizzle waa_gdn_vgpr waa_q4_vram_pack waa_hybrid_overlap
    )
    ;;
  WaveAAMatrix)
    ACTIVE_ARMS=(
      base_w9 waa_qsa_nq16 waa_wmma_swizzle waa_gdn_vgpr waa_q4_vram_pack waa_hybrid_overlap
    )
    ;;
  WaveSTMatrix)
    ACTIVE_ARMS=(
      base_w9 256k_k8v4_rot 256k_k8_tq4 256k_gdn_mma 256k_subwarp_dh2 256k_idx_i8_photon 512k_host_kv_offload
    )
    ;;
  LongCtxMatrix)
    ACTIVE_ARMS=(base_w9 fp8_kv k8v4_kv turboquant_q4 qsa_host_dma gdn_chunked k8v4_dma_gdn)
    ;;
  *)
    ACTIVE_ARMS=("${ARMS[@]}")
    ;;
esac

if [[ "${KV_RESIDENT_CELLS}" -lt 20480 ]]; then
  echo -e "${C_YELLOW}Warning: --kv-resident ${KV_RESIDENT_CELLS} < 20480 (engine minimum); clamping to 20480.${C_RESET}" >&2
  KV_RESIDENT_CELLS=20480
fi

if [[ -z "${STRATA_BIN}" ]]; then
  if [[ -x "${BUILD_DIR}/strata" ]]; then STRATA_BIN="${BUILD_DIR}/strata"
  elif [[ -x "${BUILD_DIR}/strata_generate" ]]; then STRATA_BIN="${BUILD_DIR}/strata_generate"
  else STRATA_BIN="${BUILD_DIR}/strata"
  fi
fi

# --- Preflight & Build ---
preflight_check() {
  echo -e "${C_CYAN}=== [Preflight] Long-Context Suite | RX 7800 XT (gfx1101) Linux ROCm ===${C_RESET}"
  if [[ ${BASELINE_MODE} -eq 1 ]]; then
    echo -e "  Mode: ${C_GRAY}BASELINE (--baseline: all opt-in flags OFF, Delta-KLD = 0.0)${C_RESET}"
  elif [[ ${ENABLE_WAVE_X} -eq 1 ]]; then
    echo -e "  Mode: ${C_GREEN}TUNED/FAST (--tuned/--fast: 8 RDNA3/Wave X flags ON for non-baseline arms)${C_RESET}"
  else
    echo -e "  Mode: ${C_GRAY}STANDARD (RDNA3/Wave X flags OFF; opt-in via --tuned / --fast)${C_RESET}"
  fi
  [[ "$(uname -s)" == "Linux" ]] || { echo -e "${C_RED}Linux ROCm only.${C_RESET}" >&2; exit 1; }
  command -v python3 >/dev/null 2>&1 || { echo -e "${C_RED}python3 is required for prompt generation & KLD gating.${C_RESET}" >&2; exit 1; }
  [[ -r /dev/kfd ]] || echo -e "${C_YELLOW}Warning: /dev/kfd not readable (add user to render & video groups).${C_RESET}"
  [[ -z "${HSA_OVERRIDE_GFX_VERSION:-}" ]] || echo -e "${C_YELLOW}Warning: unset HSA_OVERRIDE_GFX_VERSION for native gfx1101.${C_RESET}"
}

build_strata_linux() {
  echo -e "\n${C_CYAN}=== [Build] Configuring & Building Strata (HIP / gfx1101 / Release) ===${C_RESET}"
  local hip_compiler=""
  if [[ -x "${ROCM_PATH}/lib/llvm/bin/clang++" ]]; then hip_compiler="${ROCM_PATH}/lib/llvm/bin/clang++"
  elif [[ -x "${ROCM_PATH}/llvm/bin/clang++" ]]; then hip_compiler="${ROCM_PATH}/llvm/bin/clang++"
  elif command -v hipcc >/dev/null 2>&1; then hip_compiler="$(command -v hipcc)"
  else echo -e "${C_RED}Error: ROCm clang++/hipcc not found under ${ROCM_PATH}.${C_RESET}" >&2; exit 1
  fi

  local generator_args=()
  command -v ninja >/dev/null 2>&1 && generator_args=(-G Ninja)
  local tests_flag="OFF"; [[ ${WITH_TESTS} -eq 1 ]] && tests_flag="ON"

  local cmake_args=(
    -S "${ENGINE_SRC}" -B "${BUILD_DIR}" "${generator_args[@]}"
    -DCMAKE_BUILD_TYPE=Release
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF
    -DCMAKE_HIP_ARCHITECTURES=gfx1101
    -DCMAKE_PREFIX_PATH="${ROCM_PATH}"
    -DCMAKE_HIP_COMPILER="${hip_compiler}"
    -DSTRATA_GDN_MMA=ON
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON
    -DSTRATA_BUILD_TESTS="${tests_flag}"
  )

  if [[ ${DRY_RUN} -eq 1 ]]; then
    [[ ${DO_REBUILD} -eq 1 ]] && echo -e "  ${C_YELLOW}DRYRUN: rm -rf \"${BUILD_DIR}\"${C_RESET}"
    echo -e "  ${C_YELLOW}DRYRUN: cmake ${cmake_args[*]}${C_RESET}"
    echo -e "  ${C_YELLOW}DRYRUN: cmake --build \"${BUILD_DIR}\" --target strata -j \"${BUILD_JOBS}\"${C_RESET}"
    return 0
  fi

  resolve_rocm_path
  [[ ${DO_REBUILD} -eq 1 && -d "${BUILD_DIR}" ]] && rm -rf "${BUILD_DIR}"
  export ROCM_PATH
  export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/lib/llvm/bin:${PATH}"
  export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  cmake "${cmake_args[@]}"
  cmake --build "${BUILD_DIR}" --target strata -j "${BUILD_JOBS}"
  [[ -x "${BUILD_DIR}/strata" ]] && STRATA_BIN="${BUILD_DIR}/strata"
  echo -e "${C_GREEN}[Build] Ready: ${STRATA_BIN}${C_RESET}"
}

# --- Environment Hygiene (RX 7800 XT Bare-Metal Linux Invariants) ---
ALL_OPT_IN_VARS=(
  STRATA_HIP_GRAPH STRATA_SH_STREAM STRATA_RDNA_Q6K_V2 STRATA_EXP8_DYN_LDS_NT
  STRATA_I8_IQ_DOWN STRATA_NATIVE_ROUTER_256 STRATA_GDN_MMA STRATA_GDN_CHUNKED
  STRATA_GDN_CHUNK STRATA_GDN_NAN_GUARD STRATA_PLE_Q5_1_SIMD
  STRATA_HOST_EXPERT_SPILLOVER_ONLY STRATA_PLE_PREFETCH_OVERLAP STRATA_QWEN4_DRAFT_HEAD2
  STRATA_KV_ROT STRATA_KV_V_TQ4 STRATA_KV_HOST_REGISTER STRATA_KV_HOST_DMA
  STRATA_KV_RESIDENT_MIN STRATA_KV_1M_PLANNER STRATA_PF_VRAM_CAP_MIB
  STRATA_QWEN4_SUBWARP STRATA_QSA_INDEXER_INT8 STRATA_QSA_INDEXER_INT8_FP32_SCALE
  STRATA_QSA_INDEXER_INT8_MARGIN STRATA_QSA_PHOTON_HIP
  STRATA_PLE_RAM_NOPIN STRATA_STRICT_ZERO_SSD STRATA_PLE_CP2_PATH
  STRATA_COLD_DYNAMIC_TOPK STRATA_PF_HC_FUSE STRATA_RDNA3_BF16_FA
  STRATA_WIN32_PVM_BLOB STRATA_WDDM_ANTI_SAWTOOTH
  STRATA_ROUTE_WIN STRATA_QSA_ROWS STRATA_MTP_HIP_PRIO STRATA_ATTN_PRE75
  STRATA_VERIFY_QDEDUP STRATA_Q4_HC_WAVE32_FUSE STRATA_Q4_MIXERS_WAVE32
  STRATA_Q4_MTP_WAVE32
  STRATA_SCORES_DX_NQ16 STRATA_QSA_PATTN_W32 STRATA_QSA_DECODE_PERMLANE
  STRATA_RDNA3_WMMA_SWIZZLE STRATA_GDN_VGPR_VERIFY STRATA_GDN_REPLAY_SSM
  STRATA_Q4_BF16_ROUTER STRATA_Q4_ELASTIC_MTP STRATA_SYSFS_VRAM_ACCOUNTING
  STRATA_MOE_SHEXP_EARLY STRATA_PLE_PREFETCH_LOOKAHEAD
  STRATA_DUMP_FIRST_LOGITS
)

ACTIVE_CHILD_PID=""
cleanup_longctx() {
  local rc=$?
  if [[ -n "${ACTIVE_CHILD_PID}" ]] && kill -0 "${ACTIVE_CHILD_PID}" 2>/dev/null; then
    local -a cpids=()
    mapfile -t cpids < <(pgrep -P "${ACTIVE_CHILD_PID}" 2>/dev/null || true)
    kill -TERM "${ACTIVE_CHILD_PID}" "${cpids[@]}" 2>/dev/null || true
    sleep 0.2
    kill -KILL "${ACTIVE_CHILD_PID}" "${cpids[@]}" 2>/dev/null || true
  fi
  return "${rc}"
}
trap cleanup_longctx EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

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

apply_base_env() {
  resolve_rocm_path
  unset GPU_MAX_HW_QUEUES || true
  for v in "${ALL_OPT_IN_VARS[@]}"; do unset "${v}" || true; done

  local hip_dev
  hip_dev="$(detect_gfx1101_hip_device)"
  export HIP_VISIBLE_DEVICES="${hip_dev}"
  export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-${hip_dev}}"
  export STRATA_HIP_SAFE_CAP_MIB="${HIP_SAFE_CAP_MIB}"
  export STRATA_PREFILL_CPU_SHARE="0"
  if [[ -d "${ROCM_PATH}" ]]; then
    export ROCM_PATH
    export PATH="${ROCM_PATH}/bin:${PATH}"
    export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  fi

  # Adopted Step 17 + Wave L Zero-KLD Invariants
  export STRATA_WMMA_SPLITK_HINTS="1"
  export STRATA_IQ3S_MT1="1"
  export STRATA_PF_KQ_OCC="1"
  export STRATA_DP4A_K_USE_DSY="1"
  export STRATA_Q8_WAVE="1"
  export STRATA_ATTN_RDNA3_DPP="0"
  export STRATA_AVG_BLOB_SIZING="1"
  export STRATA_KV_GROW_COLD_VICTIM="1"
  export STRATA_SHADOW_SAM="1"
  export STRATA_ZEN5_PHYS_CAP="1"
  export STRATA_ZEN5_6WORKERS="0"

  # Strict 32 GB RAM + 0-SSD Weight Invariants
  export STRATA_PLE_AUTO_RAM="0"
  export STRATA_ARENA_RAM_FALLBACK="0"
  export STRATA_SSD_KEEPALIVE="0"

  # Explicit OFF defaults for opt-in waves (including RDNA3/Wave X) in base_w9 / --baseline
  export STRATA_HIP_GRAPH="0"
  export STRATA_SH_STREAM="0"
  export STRATA_GDN_MMA="0"
  export STRATA_GDN_CHUNKED="0"
  export STRATA_ROUTE_WIN="0"
  export STRATA_QSA_ROWS="0"
  export STRATA_MTP_HIP_PRIO="0"
  export STRATA_ATTN_PRE75="0"
  export STRATA_VERIFY_QDEDUP="0"
  export STRATA_Q4_HC_WAVE32_FUSE="0"
  export STRATA_Q4_MIXERS_WAVE32="0"
  export STRATA_Q4_MTP_WAVE32="0"

  # Explicit OFF defaults for Wave AA opt-in vars in base_w9 / --baseline
  export STRATA_SCORES_DX_NQ16="0"
  export STRATA_QSA_PATTN_W32="0"
  export STRATA_QSA_DECODE_PERMLANE="0"
  export STRATA_RDNA3_WMMA_SWIZZLE="0"
  export STRATA_GDN_VGPR_VERIFY="0"
  export STRATA_GDN_REPLAY_SSM="0"
  export STRATA_Q4_BF16_ROUTER="0"
  export STRATA_Q4_ELASTIC_MTP="0"
  export STRATA_SYSFS_VRAM_ACCOUNTING="0"
  export STRATA_MOE_SHEXP_EARLY="0"
  export STRATA_PLE_PREFETCH_OVERLAP="0"
  export STRATA_PLE_PREFETCH_LOOKAHEAD="0"

  if [[ ${USE_FULL_RAM_PLE} -eq 1 ]]; then
    export STRATA_PLE_RAM_NOPIN="1"
    export STRATA_STRICT_ZERO_SSD="1"
  fi
}

WAVE_X_ENV_PAIRS=(
  "STRATA_ROUTE_WIN=1"
  "STRATA_QSA_ROWS=1"
  "STRATA_MTP_HIP_PRIO=1"
  "STRATA_ATTN_PRE75=1"
  "STRATA_VERIFY_QDEDUP=1"
  "STRATA_Q4_HC_WAVE32_FUSE=1"
  "STRATA_Q4_MIXERS_WAVE32=1"
  "STRATA_Q4_MTP_WAVE32=1"
)

WAVE_X_OFF_PAIRS=(
  "STRATA_ROUTE_WIN=0"
  "STRATA_QSA_ROWS=0"
  "STRATA_MTP_HIP_PRIO=0"
  "STRATA_ATTN_PRE75=0"
  "STRATA_VERIFY_QDEDUP=0"
  "STRATA_Q4_HC_WAVE32_FUSE=0"
  "STRATA_Q4_MIXERS_WAVE32=0"
  "STRATA_Q4_MTP_WAVE32=0"
)

apply_wave_x_env() {
  # Verified RDNA3 / Wave X Opt-In Speed Flags (--tuned / --fast / --wave-x)
  export STRATA_ROUTE_WIN="1"
  export STRATA_QSA_ROWS="1"
  export STRATA_MTP_HIP_PRIO="1"
  export STRATA_ATTN_PRE75="1"
  export STRATA_VERIFY_QDEDUP="1"
  export STRATA_Q4_HC_WAVE32_FUSE="1"
  export STRATA_Q4_MIXERS_WAVE32="1"
  export STRATA_Q4_MTP_WAVE32="1"
}

# --- Context Geometry Mapping ---
ctx_to_max_tokens() {
  case "$1" in
    32k)  echo 32768 ;;
    64k)  echo 65536 ;;
    128k) echo 131072 ;;
    256k) echo 262144 ;;
    512k) echo 524288 ;;
  esac
}

ctx_to_prompt_tokens() {
  # Leave clean decode + MTP headroom inside each context tier
  # (128k -> 96K needle, 256k -> 192K needle matching wave18/wave23 conventions)
  case "$1" in
    32k)  echo 24576 ;;
    64k)  echo 49152 ;;
    128k) echo 98304 ;;
    256k) echo 196608 ;;
    512k) echo 393216 ;;
  esac
}

# --- Deterministic Dual-Use Long-Context Prompt / Token Generator ---
ensure_prompt_tokens() {
  local ctx_tag="$1" workload="$2"
  local target_tokens
  target_tokens="$(ctx_to_prompt_tokens "${ctx_tag}")"
  local tok_file="${TOKENS_DIR}/${ctx_tag}_${workload}.tokens.txt"

  if [[ -f "${tok_file}" && -s "${tok_file}" ]]; then
    echo "${tok_file}"
    return 0
  fi

  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo "${tok_file}"
    return 0
  fi

  mkdir -p "${TOKENS_DIR}"
  python3 - "${REPO_ROOT}" "${MODEL_SHARD1}" "${workload}" "${target_tokens}" "${tok_file}" <<'PYEOF'
import sys
from pathlib import Path

repo_root, model_gguf, workload, target_tokens_s, out_path_s = sys.argv[1:6]
target_tokens = int(target_tokens_s)
out_path = Path(out_path_s)

sys.path.insert(0, str(Path(repo_root) / "terminal" / "tools"))
try:
    import strata_tokenizer as st
except Exception as exc:
    sys.stderr.write(f"ERROR: cannot import terminal/tools/strata_tokenizer.py: {exc}\n")
    sys.exit(1)

tok = st.Tokenizer.from_gguf(Path(model_gguf))

if workload == "code_niah":
    header = (
        "<|im_start|>system\n"
        "You are a precise systems engineer. Read the full codebase archive and answer strictly from it.<|im_end|>\n"
        "<|im_start|>user\n"
        "Review the following multi-module C++17 / Python telemetry archive:\n\n"
    )
    needle_1 = "\n// [AUDIT-RECORD-ALPHA] Primary calibration token: AMBER-7419 (verified on gfx1101).\n"
    needle_2 = "\n// [AUDIT-RECORD-BETA] Lead kernel maintainer for QSA Host-DMA: Morimoto.\n"
    needle_3 = "\n// [AUDIT-RECORD-GAMMA] Measured baseline thermal power ceiling: 418.75 W.\n"
    filler_block = (
        "namespace strata::bench::ring {\n"
        "struct alignas(64) TelemetrySlot { uint64_t seq; float ttft_ms; float decode_tps; uint32_t hits; };\n"
        "inline uint64_t mix_hash(uint64_t x) noexcept { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; return x ^ (x >> 27); }\n"
        "} // namespace strata::bench::ring\n"
    )
    tail = (
        "\nBased strictly on the archive above:\n"
        "1. State the exact calibration token from AUDIT-RECORD-ALPHA.\n"
        "2. State the lead kernel maintainer name from AUDIT-RECORD-BETA.\n"
        "3. State the exact thermal power ceiling from AUDIT-RECORD-GAMMA.\n"
        "4. Write a concise 10-line C++17 constexpr helper returning those three fields.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
else:
    header = (
        "<|im_start|>system\n"
        "あなたは正確な日本語技術仕様アナリストです。提示された長文仕様書のみに基づいて日本語で簡潔かつ正確に回答してください。<|im_end|>\n"
        "<|im_start|>user\n"
        "以下の長文アーキテクチャ設計記録を読み、末尾の設問に日本語で回答してください。\n\n"
    )
    needle_1 = "\n【監査記録アルファ】gfx1101 実機検証の基準キャリブレーション識別子は「AMBER-7419（琥珀-7419）」である。\n"
    needle_2 = "\n【監査記録ベータ】QSA Host-DMA オフロード機構の主担当エンジニアは「Morimoto（森本）」である。\n"
    needle_3 = "\n【監査記録ガンマ】長時間負荷試験における定格熱設計上限は「418.75」ワットとして記録された。\n"
    filler_block = (
        "設計メモ: AMD RDNA3 (gfx1101) の Wave32 実行モデルおよび 64 MiB Infinity Cache (MALL) は、"
        "長文コンテキスト推論時の KV キャッシュ帯域と MoE エキスパートキャッシュのヒット率のトレードオフに直結する。"
        "ベアメタル Linux ROCm (KFD) 環境では WDDM オーバーヘッドを排除し、ピン留め RAM からの非同期 DMA 転送と"
        "チャンク化 GDN プリフィルを組み合わせることで、VRAM 容量制約下でも安定したスループットを維持できる。\n"
    )
    tail = (
        "\n以上の長文設計記録から、次の3点を必ずそのままの表記を含めて日本語で箇条書き抽出し、"
        "最後に RX 7800 XT での長文コンテキスト最適化の要点を2文でまとめてください。\n"
        "1. 監査記録アルファのキャリブレーション識別子\n"
        "2. 監査記録ベータの主担当エンジニア名\n"
        "3. 監査記録ガンマの定格熱設計上限値<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

t_head = tok.encode(header)
t_n1 = tok.encode(needle_1)
t_n2 = tok.encode(needle_2)
t_n3 = tok.encode(needle_3)
t_fill = tok.encode(filler_block)
t_tail = tok.encode(tail)

fixed_len = len(t_head) + len(t_n1) + len(t_n2) + len(t_n3) + len(t_tail)
budget = max(0, target_tokens - fixed_len)

# Distribute filler at 15% / 35% / 35% / 15% around the 3 needles (depths ~15%, ~50%, ~85%)
seg_lens = [
    int(budget * 0.15),
    int(budget * 0.35),
    int(budget * 0.35),
    budget - int(budget * 0.15) - int(budget * 0.35) - int(budget * 0.35),
]

def repeat_to(tokens, n):
    if n <= 0 or not tokens:
        return []
    q, r = divmod(n, len(tokens))
    return tokens * q + tokens[:r]

full_ids = (
    t_head
    + repeat_to(t_fill, seg_lens[0])
    + t_n1
    + repeat_to(t_fill, seg_lens[1])
    + t_n2
    + repeat_to(t_fill, seg_lens[2])
    + t_n3
    + repeat_to(t_fill, seg_lens[3])
    + t_tail
)

out_path.write_text(",".join(map(str, full_ids)), encoding="utf-8")
PYEOF
  echo "${tok_file}"
}

# --- Detect RX 7800 XT Sysfs VRAM Counter (excludes Ryzen iGPU) ---
find_dgpu_vram_sysfs() {
  local f total_bytes vendor_f vendor
  for f in /sys/class/drm/card*/device/mem_info_vram_total; do
    [[ -r "${f}" ]] || continue
    vendor_f="${f%mem_info_vram_total}vendor"
    vendor="$(cat "${vendor_f}" 2>/dev/null | tr "[:upper:]" "[:lower:]" || true)"
    [[ "${vendor}" == "0x1002" ]] || continue
    total_bytes="$(cat "${f}" 2>/dev/null || echo 0)"
    # RX 7800 XT has 16 GiB (>= 8 GiB distinguishes dGPU from Zen 5 iGPU)
    if [[ "${total_bytes}" =~ ^[0-9]+$ ]] && (( total_bytes >= 8589934592 )); then
      local used_f="${f%mem_info_vram_total}mem_info_vram_used"
      if [[ -r "${used_f}" ]]; then
        echo "${used_f}"
        return 0
      fi
    fi
  done
  echo ""
}

DGPU_VRAM_SYSFS="$(find_dgpu_vram_sysfs)"

# --- Check whether target binary supports --kv fp8 ---
bin_supports_fp8_kv() {
  local bin_path="$1"
  [[ -x "${bin_path}" ]] || return 1
  "${bin_path}" --help 2>&1 | grep -qE '(--kv[^a-zA-Z0-9]*.*fp8|\bfp8\b)'
}

# --- Execute One Benchmark Arm with Peak VRAM & Peak RAM Telemetry ---
run_arm() {
  local ctx_tag="$1" workload="$2" arm_name="$3"
  local max_ctx tok_file
  max_ctx="$(ctx_to_max_tokens "${ctx_tag}")"
  tok_file="$(ensure_prompt_tokens "${ctx_tag}" "${workload}")"

  local run_id="${ctx_tag}_${workload}_${arm_name}"
  local log_file="${OUT_DIR}/${run_id}.log"
  local logits_file="${OUT_DIR}/${run_id}.logits"
  local telem_file="${OUT_DIR}/${run_id}.telemetry.json"

  apply_base_env

  local target_bin="${STRATA_BIN}"
  local kv_mode="int8"
  local use_kv_grow=1
  local kv_resident=0
  local prefill_arg=""
  local extra_env_desc=()

  case "${arm_name}" in
    base_w9)
      kv_mode="int8"
      use_kv_grow=1
      ;;
    fp8_kv)
      kv_mode="fp8"
      use_kv_grow=1
      if [[ -n "${Q4LITE_BIN}" && -x "${Q4LITE_BIN}" ]]; then
        target_bin="${Q4LITE_BIN}"
      fi
      extra_env_desc+=("KV=fp8(E4M3)")
      ;;
    k8v4_kv)
      kv_mode="k8v4"
      use_kv_grow=1
      extra_env_desc+=("KV=k8v4(INT8_K+Hadamard_Q4_V)")
      ;;
    turboquant_q4)
      kv_mode="q4_0"
      use_kv_grow=1
      extra_env_desc+=("KV=q4_0(Hadamard_TurboQuant)")
      ;;
    qsa_host_dma)
      kv_mode="int8"
      use_kv_grow=0
      kv_resident="${KV_RESIDENT_CELLS}"
      export STRATA_KV_HOST_REGISTER="1"
      extra_env_desc+=("KV_RESIDENT=${KV_RESIDENT_CELLS}" "STRATA_KV_HOST_REGISTER=1")
      ;;
    gdn_chunked)
      kv_mode="int8"
      use_kv_grow=1
      prefill_arg="${PREFILL_CHUNK}"
      export STRATA_GDN_CHUNKED="1"
      export STRATA_GDN_CHUNK="2"
      export STRATA_GDN_NAN_GUARD="1"
      export STRATA_GDN_MMA="1"
      extra_env_desc+=("STRATA_GDN_CHUNKED=1" "STRATA_GDN_CHUNK=2" "STRATA_GDN_MMA=1" "PREFILL=${PREFILL_CHUNK}")
      ;;
    k8v4_dma_gdn)
      kv_mode="k8v4"
      use_kv_grow=0
      kv_resident="${KV_RESIDENT_CELLS}"
      prefill_arg="${PREFILL_CHUNK}"
      export STRATA_KV_HOST_REGISTER="1"
      export STRATA_GDN_CHUNKED="1"
      export STRATA_GDN_CHUNK="2"
      export STRATA_GDN_NAN_GUARD="1"
      export STRATA_GDN_MMA="1"
      export STRATA_HIP_GRAPH="1"
      export STRATA_SH_STREAM="1"
      export STRATA_PLE_Q5_1_SIMD="1"
      export STRATA_HOST_EXPERT_SPILLOVER_ONLY="1"
      export STRATA_PLE_PREFETCH_OVERLAP="1"
      extra_env_desc+=("KV=k8v4" "KV_RESIDENT=${KV_RESIDENT_CELLS}" "GDN_CHUNKED+MMA=1" "HIP_GRAPH=1")
      ;;
    # --- Wave S & Wave T Validation Arms (KLD-gated vs fixed base_w9: Gold <= 0.001, Silver <= 0.005) ---
    256k_k8v4_rot)
      kv_mode="k8v4"
      use_kv_grow=1
      export STRATA_KV_ROT="1"
      export STRATA_PF_VRAM_CAP_MIB="2048"
      extra_env_desc+=("KV=k8v4" "STRATA_KV_ROT=1" "STRATA_PF_VRAM_CAP_MIB=2048")
      ;;
    256k_k8_tq4)
      kv_mode="k8v4"
      use_kv_grow=1
      export STRATA_KV_ROT="1"
      export STRATA_KV_V_TQ4="1"
      export STRATA_PF_VRAM_CAP_MIB="2048"
      extra_env_desc+=("KV=k8v4" "STRATA_KV_ROT=1" "STRATA_KV_V_TQ4=1" "STRATA_PF_VRAM_CAP_MIB=2048")
      ;;
    256k_gdn_mma)
      kv_mode="int8"
      use_kv_grow=1
      prefill_arg="${PREFILL_CHUNK}"
      export STRATA_GDN_CHUNKED="1"
      export STRATA_GDN_CHUNK="2"
      export STRATA_GDN_NAN_GUARD="1"
      export STRATA_GDN_MMA="1"
      export STRATA_PF_VRAM_CAP_MIB="2048"
      extra_env_desc+=("STRATA_GDN_MMA=1" "STRATA_GDN_CHUNKED=1" "STRATA_GDN_CHUNK=2" "STRATA_GDN_NAN_GUARD=1" "PREFILL=${PREFILL_CHUNK}" "STRATA_PF_VRAM_CAP_MIB=2048")
      ;;
    256k_subwarp_dh2)
      kv_mode="int8"
      use_kv_grow=1
      export STRATA_QWEN4_SUBWARP="1"
      export STRATA_QWEN4_DRAFT_HEAD2="1"
      extra_env_desc+=("STRATA_QWEN4_SUBWARP=1" "STRATA_QWEN4_DRAFT_HEAD2=1")
      ;;
    256k_idx_i8_photon)
      kv_mode="int8"
      use_kv_grow=1
      export STRATA_QSA_INDEXER_INT8="1"
      export STRATA_QSA_INDEXER_INT8_FP32_SCALE="1"
      export STRATA_QSA_PHOTON_HIP="1"
      extra_env_desc+=("STRATA_QSA_INDEXER_INT8=1" "STRATA_QSA_INDEXER_INT8_FP32_SCALE=1" "STRATA_QSA_PHOTON_HIP=1")
      ;;
    512k_host_kv_offload)
      kv_mode="k8v4"
      use_kv_grow=0
      kv_resident=$(( KV_RESIDENT_CELLS > 32768 ? KV_RESIDENT_CELLS : 32768 ))
      (( max_ctx < 524288 )) && max_ctx=524288
      export STRATA_KV_ROT="1"
      export STRATA_KV_HOST_REGISTER="1"
      export STRATA_KV_HOST_DMA="1"
      export STRATA_KV_1M_PLANNER="1"
      export STRATA_PF_VRAM_CAP_MIB="2048"
      extra_env_desc+=("MAX_CTX=${max_ctx}" "KV=k8v4" "STRATA_KV_ROT=1" "KV_RESIDENT=${kv_resident}" "STRATA_KV_HOST_REGISTER=1" "STRATA_KV_HOST_DMA=1" "STRATA_KV_1M_PLANNER=1" "STRATA_PF_VRAM_CAP_MIB=2048")
      ;;
    # --- Wave AA Validation Arms (KLD-gated vs fixed base_w9: Gold <= 0.001, Silver <= 0.005) ---
    waa_qsa_nq16)
      kv_mode="int8"
      use_kv_grow=1
      export STRATA_SCORES_DX_NQ16="1"
      export STRATA_QSA_PATTN_W32="1"
      export STRATA_QSA_DECODE_PERMLANE="1"
      extra_env_desc+=("STRATA_SCORES_DX_NQ16=1" "STRATA_QSA_PATTN_W32=1" "STRATA_QSA_DECODE_PERMLANE=1")
      ;;
    waa_wmma_swizzle)
      kv_mode="int8"
      use_kv_grow=1
      export STRATA_RDNA3_WMMA_SWIZZLE="1"
      extra_env_desc+=("STRATA_RDNA3_WMMA_SWIZZLE=1")
      ;;
    waa_gdn_vgpr)
      kv_mode="int8"
      use_kv_grow=1
      export STRATA_GDN_VGPR_VERIFY="1"
      export STRATA_GDN_REPLAY_SSM="1"
      extra_env_desc+=("STRATA_GDN_VGPR_VERIFY=1" "STRATA_GDN_REPLAY_SSM=1")
      ;;
    waa_q4_vram_pack)
      kv_mode="int8"
      use_kv_grow=1
      export STRATA_Q4_BF16_ROUTER="1"
      export STRATA_Q4_ELASTIC_MTP="1"
      export STRATA_SYSFS_VRAM_ACCOUNTING="1"
      extra_env_desc+=("STRATA_Q4_BF16_ROUTER=1" "STRATA_Q4_ELASTIC_MTP=1" "STRATA_SYSFS_VRAM_ACCOUNTING=1")
      ;;
    waa_hybrid_overlap)
      kv_mode="int8"
      use_kv_grow=1
      export STRATA_MOE_SHEXP_EARLY="1"
      export STRATA_PLE_PREFETCH_OVERLAP="1"
      export STRATA_PLE_PREFETCH_LOOKAHEAD="8"
      extra_env_desc+=("STRATA_MOE_SHEXP_EARLY=1" "STRATA_PLE_PREFETCH_OVERLAP=1" "STRATA_PLE_PREFETCH_LOOKAHEAD=8")
      ;;
  esac

  local wave_x_active=0
  if [[ ${ENABLE_WAVE_X} -eq 1 && ${BASELINE_MODE} -eq 0 && "${arm_name}" != "base_w9" ]]; then
    apply_wave_x_env
    wave_x_active=1
    extra_env_desc+=("WAVE_X=ON" "${WAVE_X_ENV_PAIRS[@]}")
  elif [[ "${arm_name}" == "base_w9" ]]; then
    extra_env_desc+=("BASELINE=ALL_OPT_IN_OFF(Delta-KLD=0.0)")
  elif [[ ${BASELINE_MODE} -eq 1 ]]; then
    extra_env_desc+=("WAVE_X=OFF")
  fi

  export STRATA_DUMP_FIRST_LOGITS="${logits_file}"

  local ple_io_mode="direct"
  [[ ${USE_FULL_RAM_PLE} -eq 1 ]] && ple_io_mode="ram"

  local args=(
    --native "${MODEL_SHARD1}"
    --ple-gguf "${PLE_PATH}"
    --ple-io "${ple_io_mode}"
    --ple-row-cache "${PLE_ROW_CACHE}"
    --ple-inflight 256
    --kv "${kv_mode}"
    --expert-cache auto
    --expert-cache-per-layer
    --vram-reserve-mib "${VRAM_RESERVE_MIB}"
    --max-context "${max_ctx}"
    --max-new "${GEN_TOKENS}"
    --greedy
    --stats
    --stage-timing
    --tokens-file "${tok_file}"
  )

  [[ ${use_kv_grow} -eq 1 ]] && args+=(--kv-grow)
  [[ ${kv_resident} -gt 0 ]] && args+=(--kv-resident "${kv_resident}")
  [[ -n "${prefill_arg}" ]] && args+=(--prefill "${prefill_arg}")
  [[ -n "${EXPERT_PROFILE}" ]] && args+=(--expert-profile "${EXPERT_PROFILE}")
  [[ -n "${MTP_PACKED_PATH}" ]] && args+=(--mtp "${MTP_PACKED_PATH}" --spec "${SPEC_WINDOW}")
  if [[ "${workload}" == "ja_long" ]]; then
    [[ -n "${NATIVE_HEAD_GGUF}" ]] && args+=(--stream-token --native-head-gguf "${NATIVE_HEAD_GGUF}")
    [[ -n "${SCRIPT_BAN_FILE}" ]] && args+=(--script-ban-file "${SCRIPT_BAN_FILE}")
  fi

  echo -e "\n${C_CYAN}=== [LongCtx ${ctx_tag} | ${workload} | ${arm_name}] ===${C_RESET}"
  [[ ${#extra_env_desc[@]} -gt 0 ]] && echo -e "  ${C_GRAY}Config: ${extra_env_desc[*]}${C_RESET}"

  if [[ ${DRY_RUN} -eq 1 ]]; then
    if [[ ${wave_x_active} -eq 1 ]]; then
      echo -e "  ${C_YELLOW}DRYRUN: ${WAVE_X_ENV_PAIRS[*]} STRATA_DUMP_FIRST_LOGITS=\"${logits_file}\" \"${target_bin}\" ${args[*]}${C_RESET}"
    else
      echo -e "  ${C_YELLOW}DRYRUN: ${WAVE_X_OFF_PAIRS[*]} STRATA_DUMP_FIRST_LOGITS=\"${logits_file}\" \"${target_bin}\" ${args[*]}${C_RESET}"
    fi
    return 0
  fi

  [[ -x "${target_bin}" ]]   || { echo -e "${C_RED}Missing executable: ${target_bin}${C_RESET}" >&2; exit 1; }
  [[ -f "${MODEL_SHARD1}" ]] || { echo -e "${C_RED}Missing model shard 1: ${MODEL_SHARD1}${C_RESET}" >&2; exit 1; }
  [[ -f "${PLE_PATH}" ]]     || { echo -e "${C_RED}Missing PLE table: ${PLE_PATH}${C_RESET}" >&2; exit 1; }

  # Graceful check for --kv fp8 if current binary only supports fp16|int8|q4_0|k8v4
  if [[ "${arm_name}" == "fp8_kv" ]] && ! bin_supports_fp8_kv "${target_bin}"; then
    echo -e "  ${C_YELLOW}SKIP: ${target_bin} does not advertise --kv fp8 (pass --q4lite-bin or build with STRATA_KV_FP8).${C_RESET}"
    python3 - "${telem_file}" "${run_id}" "${ctx_tag}" "${max_ctx}" "${workload}" "${arm_name}" <<'PYJSON'
import json, sys
p, run_id, ctx_tag, max_ctx, workload, arm_name = sys.argv[1:7]
obj = {
    "run_id": run_id, "ctx": ctx_tag, "max_ctx": int(max_ctx),
    "workload": workload, "arm": arm_name, "status": "UNSUPPORTED_IN_BIN",
    "rc": 0, "wall_s": 0.0, "peak_vram_mib": None, "peak_ram_mib": None, "logits_file": ""
}
with open(p, "w", encoding="utf-8") as fh:
    json.dump(obj, fh, ensure_ascii=False, allow_nan=False)
    fh.write("\n")
PYJSON
    return 0
  fi

  rm -f "${logits_file}" "${logits_file}.0"

  # Launch strata under timeout with background 100ms Peak VRAM + Peak RAM (VmHWM) sampler
  local t_start t_end wall_s rc=0
  local peak_vram_bytes=0 peak_ram_kib=0
  t_start="$(date +%s.%N)"

  timeout --signal=TERM --kill-after=15s "${ARM_TIMEOUT_S}s" \
    "${target_bin}" "${args[@]}" >"${log_file}" 2>&1 &
  local child_pid=$!
  ACTIVE_CHILD_PID="${child_pid}"

  while kill -0 "${child_pid}" 2>/dev/null; do
    if [[ -n "${DGPU_VRAM_SYSFS}" && -r "${DGPU_VRAM_SYSFS}" ]]; then
      local cur_vram
      cur_vram="$(cat "${DGPU_VRAM_SYSFS}" 2>/dev/null || echo 0)"
      if [[ "${cur_vram}" =~ ^[0-9]+$ ]] && (( cur_vram > peak_vram_bytes )); then
        peak_vram_bytes="${cur_vram}"
      fi
    fi
    # Read VmHWM from the strata process (or its direct child under timeout)
    local -a sampled_pids=("${child_pid}")
    local -a sub_pids=()
    mapfile -t sub_pids < <(pgrep -P "${child_pid}" 2>/dev/null || true)
    if (( ${#sub_pids[@]} > 0 )); then
      sampled_pids+=("${sub_pids[@]}")
    fi
    local p
    for p in "${sampled_pids[@]}"; do
      if [[ -r "/proc/${p}/status" ]]; then
        local hwm
        hwm="$(awk '/^VmHWM:/ {print $2}' "/proc/${p}/status" 2>/dev/null || echo 0)"
        if [[ "${hwm}" =~ ^[0-9]+$ ]] && (( hwm > peak_ram_kib )); then
          peak_ram_kib="${hwm}"
        fi
      fi
    done
    sleep "${SAMPLE_INTERVAL_S}"
  done

  wait "${child_pid}" || rc=$?
  ACTIVE_CHILD_PID=""
  t_end="$(date +%s.%N)"
  wall_s="$(awk -v s="${t_start}" -v e="${t_end}" 'BEGIN { printf "%.2f", (e - s) }')"

  # Handle STRATA_DUMP_FIRST_LOGITS suffix (.0 in serve mode vs direct path in generate mode)
  local actual_logits="${logits_file}"
  if [[ ! -s "${actual_logits}" && -s "${logits_file}.0" ]]; then
    mv -f "${logits_file}.0" "${actual_logits}"
  fi

  # Optional one-time fixed-baseline recording (never overwrites existing reference)
  if [[ "${arm_name}" == "base_w9" && ${RECORD_BASELINE} -eq 1 && ${rc} -eq 0 && -s "${actual_logits}" ]]; then
    mkdir -p "${FIXED_BASE_DIR}"
    local ref_target="${FIXED_BASE_DIR}/${ctx_tag}_${workload}.logits"
    if [[ ! -f "${ref_target}" ]]; then
      cp "${actual_logits}" "${ref_target}"
      echo -e "  ${C_GREEN}[Baseline Locked] Recorded fixed reference: ${ref_target}${C_RESET}"
    else
      echo -e "  ${C_GRAY}[Baseline Protected] Existing reference untouched: ${ref_target}${C_RESET}"
    fi
  fi

  local peak_vram_mib="null"
  if (( peak_vram_bytes > 0 )); then
    peak_vram_mib="$(awk -v b="${peak_vram_bytes}" 'BEGIN { printf "%.1f", b / 1048576.0 }')"
  fi
  local peak_ram_mib="null"
  if (( peak_ram_kib > 0 )); then
    peak_ram_mib="$(awk -v k="${peak_ram_kib}" 'BEGIN { printf "%.1f", k / 1024.0 }')"
  fi

  local status_str="OK"
  [[ ${rc} -ne 0 ]] && status_str="FAIL"
  [[ ${rc} -eq 124 ]] && status_str="TIMEOUT"

  python3 - "${telem_file}" "${run_id}" "${ctx_tag}" "${max_ctx}" "${workload}" "${arm_name}" "${status_str}" "${rc}" "${wall_s}" "${peak_vram_mib}" "${peak_ram_mib}" "${actual_logits}" "${log_file}" <<'PYJSON'
import json, math, sys
p, run_id, ctx_tag, max_ctx, workload, arm_name, status_str, rc, wall_s, pv, pr, lf, logf = sys.argv[1:14]
def _opt_float(s):
    if s == "null" or not s:
        return None
    v = float(s)
    return v if math.isfinite(v) else None
obj = {
    "run_id": run_id, "ctx": ctx_tag, "max_ctx": int(max_ctx),
    "workload": workload, "arm": arm_name, "status": status_str,
    "rc": int(rc), "wall_s": _opt_float(wall_s) or 0.0,
    "peak_vram_mib": _opt_float(pv), "peak_ram_mib": _opt_float(pr),
    "logits_file": lf, "log_file": logf
}
with open(p, "w", encoding="utf-8") as fh:
    json.dump(obj, fh, ensure_ascii=False, allow_nan=False)
    fh.write("\n")
PYJSON

  echo -e "  Status: ${status_str} (rc=${rc}, wall=${wall_s}s, peak_vram=${peak_vram_mib} MiB, peak_ram=${peak_ram_mib} MiB)"
}

# --- Aggregate Logs, Compute Fixed-Baseline KLD, Score Needles, Write JSON + MD ---
summarize_suite() {
  python3 - "${REPO_ROOT}" "${MODEL_SHARD1}" "${FIXED_BASE_DIR}" "${OUT_DIR}" "${FAIL_ON_REJECT}" <<'PYEOF'
import json
import math
import re
import struct
import sys
from pathlib import Path

repo_root, model_gguf, fixed_base_dir_s, out_dir_s, fail_on_reject_s = sys.argv[1:6]
fixed_base_dir = Path(fixed_base_dir_s)
out_dir = Path(out_dir_s)
fail_on_reject = (fail_on_reject_s == "1")

GOLD_MAX_KLD = 0.001
SILVER_MAX_KLD = 0.005

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    HAS_NUMPY = False

tok = None
sys.path.insert(0, str(Path(repo_root) / "terminal" / "tools"))
try:
    import strata_tokenizer as st
    if Path(model_gguf).exists():
        tok = st.Tokenizer.from_gguf(Path(model_gguf))
except Exception:
    tok = None

def compute_kld(ref_path: Path, cand_path: Path):
    if not ref_path.exists() or not cand_path.exists():
        return None, None, None
    # Both baseline and candidate exist: empty, truncated, or vocab/format mismatch MUST REJECT
    if ref_path.stat().st_size == 0 or cand_path.stat().st_size == 0:
        return float("inf"), False, False
    a_raw = ref_path.read_bytes()
    b_raw = cand_path.read_bytes()
    if len(a_raw) != len(b_raw) or len(a_raw) % 4 != 0:
        return float("inf"), False, False
    exact = (a_raw == b_raw)
    if HAS_NUMPY:
        a = np.frombuffer(a_raw, dtype="<f4").astype(np.float64)
        b = np.frombuffer(b_raw, dtype="<f4").astype(np.float64)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return float("inf"), False, False
        la = a - a.max(); la -= np.log(np.exp(la).sum())
        lb = b - b.max(); lb -= np.log(np.exp(lb).sum())
        kl = float((np.exp(la) * (la - lb)).sum())
        top1 = bool(int(a.argmax()) == int(b.argmax()))
    else:
        n = len(a_raw) // 4
        a = struct.unpack(f"<{n}f", a_raw)
        b = struct.unpack(f"<{n}f", b_raw)
        if not (all(math.isfinite(x) for x in a) and all(math.isfinite(x) for x in b)):
            return float("inf"), False, False
        ma, mb = max(a), max(b)
        ea = [math.exp(x - ma) for x in a]
        eb = [math.exp(x - mb) for x in b]
        sa, sb = sum(ea), sum(eb)
        lsa, lsb = math.log(sa), math.log(sb)
        kl = math.fsum((ea[i] / sa) * ((a[i] - ma - lsa) - (b[i] - mb - lsb)) for i in range(n))
        top1 = (a.index(ma) == b.index(mb))
    if not math.isfinite(kl):
        return float("inf"), False, False
    return round(max(0.0, kl), 6), top1, exact

def classify_tier(delta_kld):
    if delta_kld is None:
        return "NO_REF"
    if not math.isfinite(delta_kld):
        return "REJECT"
    if delta_kld <= GOLD_MAX_KLD:
        return "GOLD"
    if delta_kld <= SILVER_MAX_KLD:
        return "SILVER"
    return "REJECT"

def parse_strata_log(txt: str):
    m_pf = re.search(
        r"^prefill\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s(?:\s+\(time to first token\s+([\d.]+)\s+ms\))?",
        txt, re.M
    )
    m_dec = re.search(
        r"^decode\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s",
        txt, re.M
    )
    m_hit = re.search(r"R4 expert-cache hits\s+\d+\s+of\s+\d+\s+=\s+([\d.]+)", txt)
    if not m_hit:
        m_hit = re.search(r"decode expert cache hit rate:\s+([\d.]+)%", txt)
        hit_pct = float(m_hit.group(1)) if m_hit else None
    else:
        hit_pct = round(float(m_hit.group(1)) * 100.0, 2)

    m_kv_hit = re.search(r"KV streaming:\s+([\d.]+)%\s+of\s+\d+\s+block reads hit VRAM", txt)
    m_out = re.search(r"^output\s*:\s*(.+)$", txt, re.M)
    out_ids = [int(x) for x in re.findall(r"\d+", m_out.group(1))] if m_out else []

    prefill_ms = float(m_pf.group(2)) if m_pf else None
    ttft_ms = float(m_pf.group(4)) if (m_pf and m_pf.group(4)) else prefill_ms
    return {
        "prompt_tokens": int(m_pf.group(1)) if m_pf else None,
        "prefill_ms": prefill_ms,
        "prefill_tps": float(m_pf.group(3)) if m_pf else None,
        "ttft_ms": ttft_ms,
        "decode_tokens": int(m_dec.group(1)) if m_dec else None,
        "decode_tps": float(m_dec.group(3)) if m_dec else None,
        "expert_hit_rate_pct": hit_pct,
        "kv_vram_hit_pct": float(m_kv_hit.group(1)) if m_kv_hit else None,
        "output_ids": out_ids,
    }

def score_needles(workload: str, decoded_text: str):
    if not decoded_text:
        return None
    if workload == "code_niah":
        hits = {
            "alpha": "AMBER-7419" in decoded_text,
            "beta": "Morimoto" in decoded_text,
            "gamma": "418.75" in decoded_text,
        }
    else:
        hits = {
            "alpha": ("AMBER-7419" in decoded_text or "琥珀-7419" in decoded_text),
            "beta": ("Morimoto" in decoded_text or "森本" in decoded_text),
            "gamma": "418.75" in decoded_text,
        }
    return f"{sum(hits.values())}/3"

telem_files = sorted(out_dir.glob("*.telemetry.json"))
records = []
any_reject = False

for tf in telem_files:
    rec = json.loads(tf.read_text(encoding="utf-8"))
    log_path = Path(rec.get("log_file", ""))
    parsed = {}
    if log_path.exists():
        parsed = parse_strata_log(log_path.read_text(encoding="utf-8", errors="replace"))

    dec_text = ""
    if tok is not None and parsed.get("output_ids"):
        try:
            dec_text = tok.decode(parsed["output_ids"])
        except Exception:
            dec_text = ""

    # Fixed-Baseline KLD reference: prefer fixed_base_dir/<ctx>_<workload>.logits,
    # fallback to current run's base_w9 if fixed_base_dir has no file for this tier yet.
    ref_logits = fixed_base_dir / f"{rec['ctx']}_{rec['workload']}.logits"
    ref_source = "fixed_base_w9"
    if not ref_logits.exists():
        local_base = out_dir / f"{rec['ctx']}_{rec['workload']}_base_w9.logits"
        if local_base.exists():
            ref_logits = local_base
            ref_source = "run_base_w9"

    cand_logits = Path(rec.get("logits_file", "")) if rec.get("logits_file") else Path("")
    if rec["status"] == "OK" and cand_logits.exists():
        kl, top1, exact = compute_kld(ref_logits, cand_logits)
    else:
        kl, top1, exact = None, None, None

    tier = classify_tier(kl)
    if tier == "REJECT":
        any_reject = True

    entry = {
        "run_id": rec["run_id"],
        "ctx": rec["ctx"],
        "max_ctx": rec["max_ctx"],
        "workload": rec["workload"],
        "arm": rec["arm"],
        "status": rec["status"],
        "rc": rec["rc"],
        "wall_s": rec["wall_s"],
        "ttft_ms": parsed.get("ttft_ms"),
        "prefill_tps": parsed.get("prefill_tps"),
        "decode_tps": parsed.get("decode_tps"),
        "expert_hit_rate_pct": parsed.get("expert_hit_rate_pct"),
        "kv_vram_hit_pct": parsed.get("kv_vram_hit_pct"),
        "peak_vram_mib": rec.get("peak_vram_mib"),
        "peak_ram_mib": rec.get("peak_ram_mib"),
        "needle_score": score_needles(rec["workload"], dec_text),
        "kld_vs_base_w9": (kl if (kl is not None and math.isfinite(kl)) else None),
        "kld_ref_source": ref_source,
        "top1_match": top1,
        "bit_exact": exact,
        "kld_tier": tier,
    }
    records.append(entry)

summary = {
    "schema_version": "strata.longctx_rx7800xt_linux.v1",
    "fixed_base_dir": str(fixed_base_dir),
    "thresholds": {"gold_max_kld": GOLD_MAX_KLD, "silver_max_kld": SILVER_MAX_KLD},
    "records": records,
}
(out_dir / "longctx_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

def fmt(v, suffix=""):
    return "-" if v is None else f"{v}{suffix}"

lines = [
    "# RX 7800 XT Long-Context & Dual-Use Fixed-Baseline Benchmark Report",
    "",
    f"- Fixed Baseline: `{fixed_base_dir}` (Gold <= `{GOLD_MAX_KLD}`, Silver <= `{SILVER_MAX_KLD}`)",
    "",
    "| Ctx | Workload | Arm | Status | KLD vs base_w9 | Gate | Needle | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Expert Hit % | Peak VRAM (MiB) | Peak RAM (MiB) |",
    "|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
]
for r in records:
    lines.append(
        f"| {r['ctx']} | {r['workload']} | `{r['arm']}` | {r['status']} | "
        f"{fmt(r['kld_vs_base_w9'])} | **{r['kld_tier']}** | {fmt(r['needle_score'])} | "
        f"{fmt(r['ttft_ms'])} | {fmt(r['prefill_tps'])} | {fmt(r['decode_tps'])} | "
        f"{fmt(r['expert_hit_rate_pct'], '%')} | {fmt(r['peak_vram_mib'])} | {fmt(r['peak_ram_mib'])} |"
    )

report_md = "\n".join(lines) + "\n"
(out_dir / "longctx_report.md").write_text(report_md, encoding="utf-8")
print("\n" + report_md)

if fail_on_reject and any_reject:
    sys.stderr.write("ERROR: One or more arms failed the Fixed-Baseline KLD Silver gate (> 0.005).\n")
    sys.exit(3)
PYEOF
}

# --- Main Execution ---
preflight_check
[[ ${DO_BUILD} -eq 1 ]] && build_strata_linux
[[ ${BUILD_ONLY} -eq 1 ]] && exit 0
[[ ${DRY_RUN} -eq 0 ]] && mkdir -p "${OUT_DIR}" "${TOKENS_DIR}"

for ctx_tag in "${CONTEXTS[@]}"; do
  for workload in "${WORKLOADS[@]}"; do
    for arm_name in "${ACTIVE_ARMS[@]}"; do
      run_arm "${ctx_tag}" "${workload}" "${arm_name}"
    done
  done
done

if [[ ${DRY_RUN} -eq 0 ]]; then
  summarize_suite
else
  echo -e "\n${C_YELLOW}[DRY-RUN] Matrix complete (${#CONTEXTS[@]} contexts x ${#WORKLOADS[@]} workloads x ${#ACTIVE_ARMS[@]} arms).${C_RESET}"
  echo -e "${C_YELLOW}[KLD Gate] Fixed Baseline: ${FIXED_BASE_DIR} (Gold <= 0.001, Silver <= 0.005; never auto-rebase).${C_RESET}"
fi
