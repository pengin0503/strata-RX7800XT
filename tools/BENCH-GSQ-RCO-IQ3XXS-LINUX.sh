#!/usr/bin/env bash
# ==============================================================================
# BENCH-GSQ-RCO-IQ3XXS-LINUX.sh
#
# Turnkey Linux ROCm Build & A/B Benchmark Script for:
#   - Model:    ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (IQ3_XXS)
#   - Hardware: RX 7800 XT (gfx1101, 16 GiB VRAM) + Ryzen 7 9700X (Zen 5, 8C/16T)
#               + 32 GB DDR5 RAM on bare-metal Linux ROCm (KFD/AMDGPU)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
ENGINE_SRC="${REPO_ROOT}/engine"
BUILD_DIR="${REPO_ROOT}/build-gfx1101-linux"
STRATA_BIN=""
MODEL_SHARD1="${STRATA_MODEL_SHARD1:-/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
PLE_Q51_PATH="${STRATA_PLE_Q51:-/models/Qwen4-35B-A3B-GSQ-RCO/ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file}"
PLE_Q80_PATH="${STRATA_PLE_Q80:-/models/Qwen4-35B-A3B-GSQ-RCO/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf}"
MTP_PACKED_PATH=""
NATIVE_HEAD_GGUF=""
FIXED_BASE_DIR="${REPO_ROOT}/bench-results/opt_sweep_phase2/base_w9"
OUT_DIR="${REPO_ROOT}/bench-results/gsq_rco_iq3xxs_linux_q7"
TOKENS_FILE_JA=""
TOKENS_FILE_CODE=""

PLE_MODE="Both"
PRESETS=("Baseline")
MAX_CTX=32768
MAX_CTX_EXPLICIT=0
GEN_TOKENS=256
SPEC_WINDOW=3
HIP_SAFE_CAP_MIB=15616
VRAM_RESERVE_MIB=512
BUILD_JOBS=8

DO_BUILD=0
DO_REBUILD=0
BUILD_ONLY=0
WITH_TESTS=0
GDN_MMA_CMAKE="ON"
USE_FULL_RAM_PLE=0
SKIP_KLD_DUMP=0
DRY_RUN=0

if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_GRAY='\033[0;90m';  C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_GRAY=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh [OPTIONS]

Build Options:
  --build                      Configure & build Release gfx1101 HIP binary before benchmarking
  --rebuild                    Clean build directory and rebuild from scratch
  --build-only                 Only run preflight + CMake build, then exit
  --build-dir DIR              CMake build directory (default: <repo>/build-gfx1101-linux)
  --rocm-path DIR              ROCm installation root (default: $ROCM_PATH or /opt/rocm)
  --jobs N                     Parallel build jobs (default: 8 for Ryzen 7 9700X)
  --with-tests                 Enable -DSTRATA_BUILD_TESTS=ON during CMake configure
  --no-gdn-mma-default         Configure CMake with -DSTRATA_GDN_MMA=OFF (runtime env still works)

Model & Benchmark Options:
  --strata-bin PATH            Explicit path to strata binary (default: <build-dir>/strata)
  --model-shard1 PATH          Path to GSQ-RCO IQ3_XXS shard 1 GGUF
  --ple-q51 PATH               Path to Q5_1 PLE/engram table (15.36 GB)
  --ple-q80 PATH               Path to Q8_0 PLE/ngram table (21.76 GB)
  --mtp PATH                   Optional packed MTP drafter path
  --native-head-gguf PATH      Optional native output head GGUF (adds --stream-token)
  --fixed-base-dir DIR         Fixed-Baseline KLD reference directory (default: .../base_w9)
  --out-dir DIR                Output directory for logs, logits, and summary JSON
  --ple-mode MODE              Q5_1 | Q8_0 | Both (default: Both)
  --preset LIST                Comma-separated: Baseline,WaveN2,WaveO,WaveP,WaveQ,LinuxFull,256k_vram_fast,512k_zero_ssd,ABMatrix
  --max-ctx N                  Max context length (default: 32768)
  --gen-tokens N               Tokens to generate per benchmark arm (default: 256)
  --spec-window N              MTP speculative window size (default: 3)
  --hip-safe-cap-mib N         STRATA_HIP_SAFE_CAP_MIB cap (default: 15616)
  --vram-reserve-mib N         --vram-reserve-mib value (default: 512)
  --use-full-ram-ple           Enable STRATA_PLE_RAM_NOPIN=1 + STRATA_STRICT_ZERO_SSD=1 for Q5_1
  --tokens-file-ja PATH        Optional pre-tokenized JA prompt file (overrides built-in --tokens IDs)
  --tokens-file-code PATH      Optional pre-tokenized Code prompt file (overrides built-in --tokens IDs)
  --skip-kld-dump              Skip deterministic 1-token STRATA_DUMP_FIRST_LOGITS KLD arms
  --dry-run                    Print resolved commands and environment without executing
  -h, --help                   Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build)                DO_BUILD=1; shift ;;
    --rebuild)              DO_BUILD=1; DO_REBUILD=1; shift ;;
    --build-only)           DO_BUILD=1; BUILD_ONLY=1; shift ;;
    --build-dir)            BUILD_DIR="$2"; shift 2 ;;
    --rocm-path)            ROCM_PATH="$2"; shift 2 ;;
    --jobs)                 BUILD_JOBS="$2"; shift 2 ;;
    --with-tests)           WITH_TESTS=1; shift ;;
    --no-gdn-mma-default)   GDN_MMA_CMAKE="OFF"; shift ;;
    --strata-bin)           STRATA_BIN="$2"; shift 2 ;;
    --model-shard1)         MODEL_SHARD1="$2"; shift 2 ;;
    --ple-q51)              PLE_Q51_PATH="$2"; shift 2 ;;
    --ple-q80)              PLE_Q80_PATH="$2"; shift 2 ;;
    --mtp)                  MTP_PACKED_PATH="$2"; shift 2 ;;
    --native-head-gguf)     NATIVE_HEAD_GGUF="$2"; shift 2 ;;
    --fixed-base-dir)       FIXED_BASE_DIR="$2"; shift 2 ;;
    --out-dir)              OUT_DIR="$2"; shift 2 ;;
    --ple-mode)             PLE_MODE="$2"; shift 2 ;;
    --preset)               IFS=',' read -r -a PRESETS <<< "$2"; shift 2 ;;
    --max-ctx)              MAX_CTX="$2"; MAX_CTX_EXPLICIT=1; shift 2 ;;
    --gen-tokens)           GEN_TOKENS="$2"; shift 2 ;;
    --spec-window)          SPEC_WINDOW="$2"; shift 2 ;;
    --hip-safe-cap-mib)     HIP_SAFE_CAP_MIB="$2"; shift 2 ;;
    --vram-reserve-mib)     VRAM_RESERVE_MIB="$2"; shift 2 ;;
    --use-full-ram-ple)     USE_FULL_RAM_PLE=1; shift ;;
    --tokens-file-ja)       TOKENS_FILE_JA="$2"; shift 2 ;;
    --tokens-file-code)     TOKENS_FILE_CODE="$2"; shift 2 ;;
    --skip-kld-dump)        SKIP_KLD_DUMP=1; shift ;;
    --dry-run)              DRY_RUN=1; shift ;;
    -h|--help)              usage; exit 0 ;;
    *) echo -e "${C_RED}Unknown option: $1${C_RESET}" >&2; usage >&2; exit 2 ;;
  esac
done

case "${PLE_MODE}" in
  Q5_1|Q8_0|Both) ;;
  *) echo -e "${C_RED}Invalid --ple-mode '${PLE_MODE}'${C_RESET}" >&2; exit 2 ;;
esac

VALID_PRESETS="Baseline WaveN2 WaveO WaveP WaveQ LinuxFull 256k_vram_fast 512k_zero_ssd ABMatrix"
ACTIVE_PRESETS=()
HAS_ABMATRIX=0
for p in "${PRESETS[@]}"; do
  if [[ ! " ${VALID_PRESETS} " =~ " ${p} " ]]; then
    echo -e "${C_RED}Invalid preset '${p}'${C_RESET}" >&2; exit 2
  fi
  [[ "${p}" == "ABMatrix" ]] && HAS_ABMATRIX=1
done
if [[ ${HAS_ABMATRIX} -eq 1 ]]; then
  ACTIVE_PRESETS=(Baseline WaveN2 WaveO WaveP WaveQ LinuxFull)
else
  ACTIVE_PRESETS=("${PRESETS[@]}")
fi

if [[ -z "${STRATA_BIN}" ]]; then
  if [[ -x "${BUILD_DIR}/strata" ]]; then STRATA_BIN="${BUILD_DIR}/strata"
  elif [[ -x "${BUILD_DIR}/strata_generate" ]]; then STRATA_BIN="${BUILD_DIR}/strata_generate"
  else STRATA_BIN="${BUILD_DIR}/strata"
  fi
fi

preflight_check() {
  echo -e "${C_CYAN}=== [Preflight] RX 7800 XT (gfx1101) + Ryzen 7 9700X Linux ROCm ===${C_RESET}"
  [[ "$(uname -s)" == "Linux" ]] || { echo -e "${C_RED}Linux ROCm only.${C_RESET}" >&2; exit 1; }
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
    -DSTRATA_GDN_MMA="${GDN_MMA_CMAKE}"
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON
    -DSTRATA_BUILD_TESTS="${tests_flag}"
  )

  if [[ ${DRY_RUN} -eq 1 ]]; then
    [[ ${DO_REBUILD} -eq 1 ]] && echo -e "  ${C_YELLOW}DRYRUN: rm -rf \"${BUILD_DIR}\"${C_RESET}"
    echo -e "  ${C_YELLOW}DRYRUN: cmake ${cmake_args[*]}${C_RESET}"
    echo -e "  ${C_YELLOW}DRYRUN: cmake --build \"${BUILD_DIR}\" --target strata -j \"${BUILD_JOBS}\"${C_RESET}"
    return 0
  fi

  [[ ${DO_REBUILD} -eq 1 && -d "${BUILD_DIR}" ]] && rm -rf "${BUILD_DIR}"
  export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/lib/llvm/bin:${PATH}"
  export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  cmake "${cmake_args[@]}"
  cmake --build "${BUILD_DIR}" --target strata -j "${BUILD_JOBS}"
  [[ -x "${BUILD_DIR}/strata" ]] && STRATA_BIN="${BUILD_DIR}/strata"
  echo -e "${C_GREEN}[Build] Ready: ${STRATA_BIN}${C_RESET}"
}

apply_base_env() {
  unset GPU_MAX_HW_QUEUES || true
  export HIP_VISIBLE_DEVICES="0"
  export STRATA_HIP_SAFE_CAP_MIB="${HIP_SAFE_CAP_MIB}"
  export STRATA_PREFILL_CPU_SHARE="0"
  export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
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
  export STRATA_PLE_AUTO_RAM="0"
  export STRATA_ARENA_RAM_FALLBACK="0"
  export STRATA_SSD_KEEPALIVE="0"
  unset STRATA_PLE_RAM_NOPIN STRATA_STRICT_ZERO_SSD STRATA_PLE_CP2_PATH \
        STRATA_COLD_DYNAMIC_TOPK STRATA_PF_HC_FUSE STRATA_RDNA3_BF16_FA \
        STRATA_WIN32_PVM_BLOB STRATA_WDDM_ANTI_SAWTOOTH || true
}

OPT_IN_WAVE_VARS=(
  STRATA_HIP_GRAPH STRATA_SH_STREAM STRATA_RDNA_Q6K_V2 STRATA_EXP8_DYN_LDS_NT
  STRATA_I8_IQ_DOWN STRATA_NATIVE_ROUTER_256 STRATA_GDN_MMA STRATA_PLE_Q5_1_SIMD
  STRATA_HOST_EXPERT_SPILLOVER_ONLY STRATA_PLE_PREFETCH_OVERLAP STRATA_QWEN4_DRAFT_HEAD2
  STRATA_KV_ROT STRATA_PF_VRAM_CAP_MIB STRATA_QWEN4_SUBWARP
  STRATA_GDN_STATE_VEC2 STRATA_TOPK_MULTI STRATA_SCORES_DX
  STRATA_KV_GROW_HOLD STRATA_LINUX_PLE_MLOCK
)

reset_wave_env() {
  for v in "${OPT_IN_WAVE_VARS[@]}"; do unset "${v}" || true; done
  export STRATA_HIP_GRAPH="0"
  export STRATA_SH_STREAM="0"
  export STRATA_GDN_MMA="0"
}

apply_preset_env() {
  local preset="$1"
  reset_wave_env
  USE_NATIVE_HEAD=0
  PRESET_KV_MODE="int8"
  PRESET_PLE_IO="direct"
  PRESET_MAX_CTX="${MAX_CTX}"
  PRESET_KV_RESIDENT=""
  PRESET_RAM_NOPIN=0
  PRESET_USE_GREEDY=1
  PRESET_EXTRA_ARGS=()
  case "${preset}" in
    Baseline) ;;
    WaveN2)
      export STRATA_PLE_Q5_1_SIMD="1"
      export STRATA_HOST_EXPERT_SPILLOVER_ONLY="1"
      ;;
    WaveO)
      export STRATA_EXP8_DYN_LDS_NT="1"
      export STRATA_RDNA_Q6K_V2="1"
      export STRATA_I8_IQ_DOWN="1"
      export STRATA_NATIVE_ROUTER_256="1"
      ;;
    WaveP)
      export STRATA_SH_STREAM="1"
      USE_NATIVE_HEAD=1
      ;;
    WaveQ)
      export STRATA_HIP_GRAPH="1"
      export STRATA_SH_STREAM="1"
      export STRATA_GDN_MMA="1"
      export STRATA_PLE_PREFETCH_OVERLAP="1"
      export STRATA_QWEN4_DRAFT_HEAD2="1"
      ;;
    LinuxFull)
      export STRATA_HIP_GRAPH="1"
      export STRATA_SH_STREAM="1"
      export STRATA_RDNA_Q6K_V2="1"
      export STRATA_EXP8_DYN_LDS_NT="1"
      export STRATA_I8_IQ_DOWN="1"
      export STRATA_NATIVE_ROUTER_256="1"
      export STRATA_GDN_MMA="1"
      export STRATA_PLE_Q5_1_SIMD="1"
      export STRATA_HOST_EXPERT_SPILLOVER_ONLY="1"
      export STRATA_PLE_PREFETCH_OVERLAP="1"
      export STRATA_QWEN4_DRAFT_HEAD2="1"
      USE_NATIVE_HEAD=1
      ;;
    256k_vram_fast)
      # Linux 15.5 GiB VRAM-fast 256K context preset (K8V4 + Hadamard rot, 2048 MiB prefill cap, RAM PLE 0-SSD)
      export STRATA_HIP_SAFE_CAP_MIB="15872"
      export STRATA_HIP_GRAPH="1"
      export STRATA_SH_STREAM="1"
      export STRATA_RDNA_Q6K_V2="1"
      export STRATA_EXP8_DYN_LDS_NT="1"
      export STRATA_I8_IQ_DOWN="1"
      export STRATA_NATIVE_ROUTER_256="1"
      export STRATA_PLE_Q5_1_SIMD="1"
      export STRATA_HOST_EXPERT_SPILLOVER_ONLY="1"
      export STRATA_PLE_PREFETCH_OVERLAP="1"
      export STRATA_KV_ROT="1"
      export STRATA_PF_VRAM_CAP_MIB="2048"
      export STRATA_GDN_MMA="1"
      export STRATA_QWEN4_SUBWARP="1"
      export STRATA_QWEN4_DRAFT_HEAD2="1"
      export STRATA_GDN_STATE_VEC2="1"
      export STRATA_TOPK_MULTI="1"
      export STRATA_SCORES_DX="1"
      export STRATA_KV_GROW_HOLD="1"
      export STRATA_LINUX_PLE_MLOCK="1"
      USE_NATIVE_HEAD=1
      PRESET_KV_MODE="k8v4"
      PRESET_PLE_IO="ram"
      PRESET_RAM_NOPIN=1
      PRESET_USE_GREEDY=0
      PRESET_EXTRA_ARGS=(--think-temp 0.9 --answer-temp 0.6)
      [[ ${MAX_CTX_EXPLICIT} -eq 0 ]] && PRESET_MAX_CTX=262144
      ;;
    512k_zero_ssd)
      # Linux 15.5 GiB VRAM + Host-RAM KV offload 512K context preset (~20.3 GiB / 32 GB RAM, strict 0-SSD)
      export STRATA_HIP_SAFE_CAP_MIB="15872"
      export STRATA_HIP_GRAPH="1"
      export STRATA_SH_STREAM="1"
      export STRATA_RDNA_Q6K_V2="1"
      export STRATA_EXP8_DYN_LDS_NT="1"
      export STRATA_I8_IQ_DOWN="1"
      export STRATA_NATIVE_ROUTER_256="1"
      export STRATA_PLE_Q5_1_SIMD="1"
      export STRATA_HOST_EXPERT_SPILLOVER_ONLY="1"
      export STRATA_PLE_PREFETCH_OVERLAP="1"
      export STRATA_KV_ROT="1"
      export STRATA_PF_VRAM_CAP_MIB="2048"
      export STRATA_GDN_MMA="1"
      export STRATA_QWEN4_SUBWARP="1"
      export STRATA_QWEN4_DRAFT_HEAD2="1"
      export STRATA_GDN_STATE_VEC2="1"
      export STRATA_TOPK_MULTI="1"
      export STRATA_SCORES_DX="1"
      export STRATA_KV_GROW_HOLD="1"
      export STRATA_LINUX_PLE_MLOCK="1"
      USE_NATIVE_HEAD=1
      PRESET_KV_MODE="k8v4"
      PRESET_PLE_IO="ram"
      PRESET_KV_RESIDENT="32768"
      PRESET_RAM_NOPIN=1
      PRESET_USE_GREEDY=0
      PRESET_EXTRA_ARGS=(--think-temp 0.9 --answer-temp 0.6)
      [[ ${MAX_CTX_EXPLICIT} -eq 0 ]] && PRESET_MAX_CTX=524288
      ;;
  esac
}

invoke_gsq_arm() {
  local arm_name="$1" preset_name="$2" ple_tag="$3" ple_path="$4"
  local row_cache_rows="$5" ram_nopin="$6" token_spec="$7" dump_logits_path="${8:-}"

  apply_base_env
  apply_preset_env "${preset_name}"
  unset STRATA_DUMP_FIRST_LOGITS || true
  if [[ "${ram_nopin}" == "1" || "${PRESET_RAM_NOPIN}" == "1" ]]; then
    export STRATA_PLE_RAM_NOPIN="1"
    export STRATA_STRICT_ZERO_SSD="1"
    PRESET_PLE_IO="ram"
  fi

  local args=(
    --native "${MODEL_SHARD1}" --ple-gguf "${ple_path}"
    --ple-io "${PRESET_PLE_IO}" --ple-row-cache "${row_cache_rows}" --ple-inflight 256
    --kv "${PRESET_KV_MODE}" --kv-grow --expert-cache auto --expert-cache-per-layer
    --vram-reserve-mib "${VRAM_RESERVE_MIB}" --max-context "${PRESET_MAX_CTX}" --stage-timing
  )
  [[ -n "${PRESET_KV_RESIDENT}" ]] && args+=(--kv-resident "${PRESET_KV_RESIDENT}")
  [[ -n "${MTP_PACKED_PATH}" ]] && args+=(--mtp "${MTP_PACKED_PATH}" --spec "${SPEC_WINDOW}")
  [[ ${USE_NATIVE_HEAD} -eq 1 && -n "${NATIVE_HEAD_GGUF}" ]] && args+=(--stream-token --native-head-gguf "${NATIVE_HEAD_GGUF}")

  local token_args=()
  if [[ "${token_spec}" == file:* ]]; then
    token_args=(--tokens-file "${token_spec#file:}")
  else
    token_args=(--tokens "${token_spec}")
  fi

  if [[ -n "${dump_logits_path}" ]]; then
    # Native packs never enter the per-token --dump-logits loop; use STRATA_DUMP_FIRST_LOGITS.
    export STRATA_DUMP_FIRST_LOGITS="${dump_logits_path}"
    args+=(--max-new 1 --greedy "${token_args[@]}")
  else
    if [[ ${PRESET_USE_GREEDY} -eq 1 ]]; then
      args+=(--max-new "${GEN_TOKENS}" --greedy "${token_args[@]}")
    else
      args+=(--max-new "${GEN_TOKENS}" "${PRESET_EXTRA_ARGS[@]}" "${token_args[@]}")
    fi
  fi

  local log_file="${OUT_DIR}/${arm_name}.log"
  echo -e "\n${C_CYAN}=== [GSQ-RCO IQ3_XXS | Linux ROCm] Arm: ${arm_name} (Preset: ${preset_name}) ===${C_RESET}"
  if [[ ${DRY_RUN} -eq 1 ]]; then
    local dry_env=()
    for v in "${OPT_IN_WAVE_VARS[@]}"; do
      [[ -n "${!v:-}" ]] && dry_env+=("${v}=${!v}")
    done
    [[ -n "${STRATA_DUMP_FIRST_LOGITS:-}" ]] && dry_env+=("STRATA_DUMP_FIRST_LOGITS=${STRATA_DUMP_FIRST_LOGITS}")
    echo -e "  ${C_GRAY}DRYRUN_ENV: STRATA_HIP_SAFE_CAP_MIB=${STRATA_HIP_SAFE_CAP_MIB} ${dry_env[*]}${C_RESET}"
    echo -e "  ${C_YELLOW}DRYRUN: ${STRATA_BIN} ${args[*]}${C_RESET}"
    return 0
  fi

  [[ -x "${STRATA_BIN}" ]]   || { echo -e "${C_RED}Missing executable: ${STRATA_BIN}${C_RESET}" >&2; exit 1; }
  [[ -f "${MODEL_SHARD1}" ]] || { echo -e "${C_RED}Missing model shard 1: ${MODEL_SHARD1}${C_RESET}" >&2; exit 1; }
  [[ -f "${ple_path}" ]]     || { echo -e "${C_RED}Missing PLE table: ${ple_path}${C_RESET}" >&2; exit 1; }

  "${STRATA_BIN}" "${args[@]}" 2>&1 | tee "${log_file}"
}

preflight_check
[[ ${DO_BUILD} -eq 1 ]] && build_strata_linux
[[ ${BUILD_ONLY} -eq 1 ]] && exit 0
[[ ${DRY_RUN} -eq 0 ]] && mkdir -p "${OUT_DIR}"

# Valid Qwen4 token ID sequences (strata generate accepts --tokens / --tokens-file, not --prompt)
TOKENS_JA_SPEC="151644,8948,198,2610,525,264,10950,17847,13,151645,198,151644,872,198,100644,16530,25951,431,32603,220,18,12553,1721,323,220,21,19,21575,33,28135,10397,151645,198,151644,77091,198"
TOKENS_CODE_SPEC="151644,8948,198,2610,525,264,10950,17847,13,151645,198,151644,872,198,7985,264,1550,12,7292,272,1022,16,22,4225,12,9604,3175,12,67060,3175,12,24938,4489,8064,448,220,21,19,12,2014,6193,12,1350,16239,323,4176,7535,13,151645,198,151644,77091,198"
[[ -n "${TOKENS_FILE_JA}" ]] && TOKENS_JA_SPEC="file:${TOKENS_FILE_JA}"
[[ -n "${TOKENS_FILE_CODE}" ]] && TOKENS_CODE_SPEC="file:${TOKENS_FILE_CODE}"

TARGETS=()
[[ "${PLE_MODE}" == "Q5_1" || "${PLE_MODE}" == "Both" ]] && TARGETS+=("ple_q5_1|${PLE_Q51_PATH}|4194304|${USE_FULL_RAM_PLE}")
[[ "${PLE_MODE}" == "Q8_0" || "${PLE_MODE}" == "Both" ]] && TARGETS+=("ple_q8_0|${PLE_Q80_PATH}|2097152|0")

for p_name in "${ACTIVE_PRESETS[@]}"; do
  p_lower="$(printf '%s' "${p_name}" | tr '[:upper:]' '[:lower:]')"
  for t_spec in "${TARGETS[@]}"; do
    IFS='|' read -r t_tag t_path t_cache t_nopin <<< "${t_spec}"
    prefix="${t_tag}"; [[ "${p_name}" != "Baseline" ]] && prefix="${t_tag}_${p_lower}"
    invoke_gsq_arm "${prefix}_ja"   "${p_name}" "${t_tag}" "${t_path}" "${t_cache}" "${t_nopin}" "${TOKENS_JA_SPEC}"
    invoke_gsq_arm "${prefix}_code" "${p_name}" "${t_tag}" "${t_path}" "${t_cache}" "${t_nopin}" "${TOKENS_CODE_SPEC}"
    if [[ ${SKIP_KLD_DUMP} -eq 0 ]]; then
      invoke_gsq_arm "${prefix}_kld_dump" "${p_name}" "${t_tag}" "${t_path}" "${t_cache}" "${t_nopin}" "${TOKENS_JA_SPEC}" "${OUT_DIR}/${prefix}_logits.bin"
    fi
  done
done

echo -e "${C_YELLOW}[KLD Gate] Compare dumped logits against Fixed Baseline: ${FIXED_BASE_DIR} (Gold <= 0.001, Silver <= 0.005).${C_RESET}"
