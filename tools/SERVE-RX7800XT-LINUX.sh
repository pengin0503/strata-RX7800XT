#!/usr/bin/env bash
# ==============================================================================
# SERVE-RX7800XT-LINUX.sh
#
# Turnkey Daily-Driver OpenAI-Compatible Server Launcher (`strata serve`) for:
#   - Hardware : AMD Radeon RX 7800 XT (gfx1101, 60 CUs, Wave32, 16 GiB VRAM,
#                64 MiB MALL) + AMD Ryzen 7 9700X (Zen 5, 8C/16T) + 32 GB DDR5
#   - OS/Stack : Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 (KFD/AMDGPU)
#   - Model    : ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (IQ3_XXS) + Q5_1 PLE
#
# Profiles (`--profile <name>` or positional `<name>`):
#   - 256k-coding   [default] : 256K VRAM-Fast (K8V4, --spec 3,
#                               --think-temp 0.9 --answer-temp 0.6, Wave S/T/U)
#   - 512k-zero-ssd           : 512K Host-RAM KV Offload (20.30 GiB / 32 GB RAM,
#                               strict 0-SSD) + all safe Wave S/T/U flags
#   - japanese-chat           : 256k-coding base + --spec 2 (avoids --spec 3
#                               acceptance cliff on JA prose per @karminski3 /
#                               Unsloth) + --top-k 20 (recommended: top_k=20,
#                               presence_penalty=0.0, DRY 0.8/1.75/2) +
#                               --stream-token --native-head-gguf / --script-ban-file
#   - baseline                : Strict default OFF (Delta-KLD = 0.0)
#
# Opt-in RDNA3 / Wave X + Wave AA Speed Toggle:
#   - --tuned / --fast        : Enable verified RDNA3/Wave X + Wave AA (Delta-KLD=0.0)
#                               opt-in flags (Wave X + Wave AA:
#                               STRATA_SCORES_DX_NQ16, STRATA_QSA_PATTN_W32,
#                               STRATA_QSA_DECODE_PERMLANE, STRATA_RDNA3_WMMA_SWIZZLE,
#                               STRATA_Q4_BF16_ROUTER, STRATA_Q4_ELASTIC_MTP,
#                               STRATA_SYSFS_VRAM_ACCOUNTING, STRATA_EXPERT_CACHE_PER_LAYER)
#   - --baseline              : Shorthand for baseline profile (all flags OFF,
#                               Delta-KLD = 0.0) for clean A/B testing
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck source=tools/lib/rx7800xt_gpu.sh
source "${SCRIPT_DIR}/lib/rx7800xt_gpu.sh"

# --- Paths & Defaults ---
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
BUILD_DIR="${REPO_ROOT}/build-gfx1101-linux"
STRATA_BIN=""
PYTHON_BIN="${PYTHON_BIN:-python3}"

PROFILE="256k-coding"
MODEL_PATH="${STRATA_MODEL_SHARD1:-/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
NGRAM_PATH="${STRATA_PLE_Q51:-/models/Qwen4-35B-A3B-GSQ-RCO/ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file}"
NATIVE_HEAD_PATH=""
LORA_PATH=""
SCRIPT_BAN_PATH=""
HOST="127.0.0.1"
PORT="8080"
CONFIG_OUT=""
DRY_RUN=0
ENABLE_WAVE_X=0
BASELINE_FLAG=0
PIN_ZEN5_CORES=0
PLE_Q8_TIERED=0

PLE_IO_MODE="ram"
PLE_ROW_CACHE=4194304
VRAM_RESERVE_MIB=512
HIP_SAFE_CAP_MIB=15616
PF_VRAM_CAP_MIB=2048
KV_RESIDENT_512K=32768

if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_GRAY='\033[0;90m';  C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_GRAY=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/SERVE-RX7800XT-LINUX.sh [PROFILE] [OPTIONS]

Turnkey OpenAI-compatible server launcher (`strata serve`) for bare-metal
Ubuntu 24.04.5 LTS + ROCm 10.2.0 + RX 7800 XT 16 GB + Ryzen 7 9700X + 32 GB RAM.

Profiles:
  --profile NAME        Serving profile (default: 256k-coding):
                          128k-balanced 128K Linux TTM-zero-stall (RedStrata#1:
                                        --conversation-cache-mib 0, --vram-reserve-mib 1152)
                          256k-coding   256K VRAM-Fast (K8V4, --spec 3,
                                        --think-temp 0.9 --answer-temp 0.6, Wave S/T/U)
                          512k-zero-ssd 512K Host-RAM KV Offload (20.30 GiB / 32 GB RAM,
                                        strict 0-SSD) + all safe Wave S/T/U flags
                          japanese-chat 256k-coding base + --spec 2 (JA prose
                                        optimal) + --top-k 20 (recommended:
                                        top_k=20, presence_penalty=0.0, DRY 0.8/1.75/2)
                                        + --stream-token --native-head-gguf / --script-ban-file
                          baseline      Strict default OFF (Delta-KLD = 0.0)

Speed / A/B Testing Toggles:
  --tuned, --fast       Opt-in RDNA3/Wave X + Wave AA (Delta-KLD=0.0) speed flags
                        (Wave X: STRATA_ROUTE_WIN, STRATA_QSA_ROWS, STRATA_MTP_HIP_PRIO,
                        STRATA_ATTN_PRE75, STRATA_VERIFY_QDEDUP, STRATA_Q4_HC_WAVE32_FUSE,
                        STRATA_Q4_MIXERS_WAVE32, STRATA_Q4_MTP_WAVE32;
                        Wave AA: STRATA_SCORES_DX_NQ16,
                        STRATA_QSA_PATTN_W32, STRATA_QSA_DECODE_PERMLANE,
                        STRATA_RDNA3_WMMA_SWIZZLE, STRATA_Q4_BF16_ROUTER,
                        STRATA_Q4_ELASTIC_MTP, STRATA_SYSFS_VRAM_ACCOUNTING,
                        STRATA_EXPERT_CACHE_PER_LAYER; STRATA_GDN_VGPR_VERIFY stays 0)
  --wave-x              Alias for --tuned / --fast
  --baseline            Force clean baseline mode (all opt-in flags OFF, Delta-KLD = 0.0)
  --pin-zen5-cores      Pin server/AVX-512 workers to Ryzen 7 9700X physical cores 0-6
                        via `taskset -c 0-6` (eliminates SMT contention)
  --ple-q8-tiered       Opt-in Wave 21 PLE Q8_0 Hot-RAM (16M rows, ~2.19 GiB) +
                        Read-Only Cold-NVMe (--ple-io direct, PLE_ROW_CACHE=16777216,
                        STRATA_PLE_RAM_NOPIN=0, STRATA_STRICT_ZERO_SSD=0,
                        STRATA_LINUX_PLE_MLOCK=0, STRATA_MIX_PF_ASYNC_PLE=1)

Model & Artifact Paths:
  --model PATH          Model GGUF shard 1 path (default: $STRATA_MODEL_SHARD1 or
                        /models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf)
  --ngram PATH          PLE / n-gram GGUF table path (default: $STRATA_PLE_Q51 or
                        /models/Qwen4-35B-A3B-GSQ-RCO/ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file)
  --native-head PATH    Optional native output head GGUF (adds --stream-token --native-head-gguf)
  --lora PATH           Optional LM-head LoRA (.lhl) path (sets STRATA_LM_HEAD_LORA_PATH)
  --script-ban PATH     Optional token-ID script ban list (adds --script-ban-file)

Server & Runtime Options:
  --host ADDR           Bind host address (default: 127.0.0.1)
  --port PORT           Bind TCP port 1..65535 (default: 8080)
  --strata-bin PATH     Explicit strata engine binary (default: <build-dir>/strata)
  --build-dir DIR       CMake build directory (default: <repo>/build-gfx1101-linux)
  --rocm-path DIR       ROCm installation root (default: $ROCM_PATH or /opt/rocm)
  --python BIN          Python interpreter for terminal/strata.py (default: python3)
  --config-out PATH     Optional path to write generated run-config JSON (default: mktemp)
  --dry-run             Print resolved environment, JSON config, and launch command without starting
  -h, --help            Show this help message

These RX 7800 XT launchers select the HIP backend. If multiple gfx1101
boards are present, set STRATA_RX7800XT_GPU_UUID to the GPU UUID from rocminfo.

Examples:
  ./tools/SERVE-RX7800XT-LINUX.sh --profile 256k-coding --dry-run
  ./tools/SERVE-RX7800XT-LINUX.sh --profile 256k-coding --tuned --dry-run
  ./tools/SERVE-RX7800XT-LINUX.sh --profile 512k-zero-ssd --fast --host 127.0.0.1 --port 8080
  ./tools/SERVE-RX7800XT-LINUX.sh --profile japanese-chat \
      --native-head /models/Qwen4-35B-A3B-ja-kit/strata/output-head-ja-cond-a20-q6_k.gguf \
      --script-ban /models/Qwen4-35B-A3B-ja-kit/script_ban.txt
  ./tools/SERVE-RX7800XT-LINUX.sh --baseline --dry-run
EOF
}

require_arg() {
  local flag="$1" val="${2:-}"
  if [[ -z "${val}" || "${val}" == --* ]]; then
    echo -e "${C_RED}Error: ${flag} requires a value.${C_RESET}" >&2
    exit 2
  fi
}

# --- Parse Arguments ---
POSITIONAL_PROFILE_SET=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      require_arg "$1" "${2:-}"
      PROFILE="$2"; shift 2 ;;
    --model)
      require_arg "$1" "${2:-}"
      MODEL_PATH="$2"; shift 2 ;;
    --ngram)
      require_arg "$1" "${2:-}"
      NGRAM_PATH="$2"; shift 2 ;;
    --native-head)
      require_arg "$1" "${2:-}"
      NATIVE_HEAD_PATH="$2"; shift 2 ;;
    --lora)
      require_arg "$1" "${2:-}"
      LORA_PATH="$2"; shift 2 ;;
    --script-ban)
      require_arg "$1" "${2:-}"
      SCRIPT_BAN_PATH="$2"; shift 2 ;;
    --host)
      require_arg "$1" "${2:-}"
      HOST="$2"; shift 2 ;;
    --port)
      require_arg "$1" "${2:-}"
      PORT="$2"; shift 2 ;;
    --strata-bin)
      require_arg "$1" "${2:-}"
      STRATA_BIN="$2"; shift 2 ;;
    --build-dir)
      require_arg "$1" "${2:-}"
      BUILD_DIR="$2"; shift 2 ;;
    --rocm-path)
      require_arg "$1" "${2:-}"
      ROCM_PATH="$2"; shift 2 ;;
    --python)
      require_arg "$1" "${2:-}"
      PYTHON_BIN="$2"; shift 2 ;;
    --config-out)
      require_arg "$1" "${2:-}"
      CONFIG_OUT="$2"; shift 2 ;;
    --tuned|--fast|--wave-x)
      ENABLE_WAVE_X=1; shift ;;
    --baseline)
      BASELINE_FLAG=1; PROFILE="baseline"; shift ;;
    --pin-zen5-cores)
      PIN_ZEN5_CORES=1; shift ;;
    --ple-q8-tiered)
      PLE_Q8_TIERED=1; shift ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    128k-balanced|256k-coding|512k-zero-ssd|japanese-chat|baseline)
      if [[ ${POSITIONAL_PROFILE_SET} -eq 1 ]]; then
        echo -e "${C_RED}Error: duplicate positional profile '$1'.${C_RESET}" >&2
        exit 2
      fi
      PROFILE="$1"; POSITIONAL_PROFILE_SET=1; shift ;;
    *)
      echo -e "${C_RED}Error: unknown option '$1'.${C_RESET}" >&2
      usage >&2
      exit 2 ;;
  esac
done

# --- Validate Inputs ---
case "${PROFILE}" in
  128k-balanced|256k-coding|512k-zero-ssd|japanese-chat|baseline) ;;
  *)
    echo -e "${C_RED}Error: invalid --profile '${PROFILE}' (expected: 128k-balanced | 256k-coding | 512k-zero-ssd | japanese-chat | baseline).${C_RESET}" >&2
    exit 2 ;;
esac

if [[ ${BASELINE_FLAG} -eq 1 || "${PROFILE}" == "baseline" ]]; then
  if [[ ${ENABLE_WAVE_X} -eq 1 ]]; then
    echo -e "${C_YELLOW}Warning: --tuned/--fast/--wave-x ignored in baseline mode to preserve strict default-OFF (Delta-KLD = 0.0).${C_RESET}" >&2
  fi
  if [[ ${PLE_Q8_TIERED} -eq 1 ]]; then
    echo -e "${C_YELLOW}Warning: --ple-q8-tiered ignored in baseline mode to preserve strict default-OFF (Delta-KLD = 0.0).${C_RESET}" >&2
  fi
  PROFILE="baseline"
  ENABLE_WAVE_X=0
  PLE_Q8_TIERED=0
fi

if ! [[ "${PORT}" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo -e "${C_RED}Error: invalid --port '${PORT}' (must be integer 1..65535).${C_RESET}" >&2
  exit 2
fi

if [[ -z "${STRATA_BIN}" ]]; then
  if [[ -x "${BUILD_DIR}/strata" ]]; then
    STRATA_BIN="${BUILD_DIR}/strata"
  elif [[ -x "${BUILD_DIR}/strata_generate" ]]; then
    STRATA_BIN="${BUILD_DIR}/strata_generate"
  else
    STRATA_BIN="${BUILD_DIR}/strata"
  fi
fi

STRATA_PY="${REPO_ROOT}/terminal/strata.py"

# --- Environment Hygiene (RX 7800 XT gfx1101 Bare-Metal Linux Invariants) ---
# Always unset GPU_MAX_HW_QUEUES (=1 degrades 16K prefill -38%; =6 hangs per TheRock #9306)
# and HSA_OVERRIDE_GFX_VERSION (native gfx1101 on ROCm 10.2.0).
unset GPU_MAX_HW_QUEUES || true
unset HSA_OVERRIDE_GFX_VERSION || true

ALL_OPT_IN_VARS=(
  STRATA_WMMA_SPLITK_HINTS STRATA_IQ3S_MT1 STRATA_PF_KQ_OCC
  STRATA_DP4A_K_USE_DSY STRATA_Q8_WAVE STRATA_ATTN_RDNA3_DPP
  STRATA_AVG_BLOB_SIZING STRATA_KV_GROW_COLD_VICTIM STRATA_SHADOW_SAM
  STRATA_ZEN5_PHYS_CAP STRATA_ZEN5_6WORKERS
  STRATA_HIP_GRAPH STRATA_SH_STREAM STRATA_RDNA_Q6K_V2 STRATA_EXP8_DYN_LDS_NT
  STRATA_I8_IQ_DOWN STRATA_NATIVE_ROUTER_256 STRATA_GDN_MMA STRATA_GDN_CHUNKED
  STRATA_GDN_CHUNK STRATA_GDN_NAN_GUARD STRATA_PLE_Q5_1_SIMD
  STRATA_HOST_EXPERT_SPILLOVER_ONLY STRATA_PLE_PREFETCH_OVERLAP
  STRATA_QWEN4_SUBWARP STRATA_QWEN4_DRAFT_HEAD2 STRATA_GDN_STATE_VEC2
  STRATA_TOPK_MULTI STRATA_SCORES_DX STRATA_KV_GROW_HOLD STRATA_LINUX_PLE_MLOCK
  STRATA_KV_ROT STRATA_KV_V_TQ4 STRATA_KV_HOST_REGISTER STRATA_KV_HOST_DMA
  STRATA_KV_RESIDENT_MIN STRATA_KV_1M_PLANNER STRATA_PF_VRAM_CAP_MIB
  STRATA_QSA_INDEXER_INT8 STRATA_QSA_INDEXER_INT8_FP32_SCALE
  STRATA_QSA_INDEXER_INT8_MARGIN STRATA_QSA_PHOTON_HIP
  STRATA_PLE_RAM_NOPIN STRATA_STRICT_ZERO_SSD STRATA_PLE_CP2_PATH
  STRATA_LM_HEAD_LORA_PATH
  STRATA_COLD_DYNAMIC_TOPK STRATA_PF_HC_FUSE STRATA_RDNA3_BF16_FA
  STRATA_WIN32_PVM_BLOB STRATA_WDDM_ANTI_SAWTOOTH
  STRATA_ROUTE_WIN STRATA_QSA_ROWS STRATA_MTP_HIP_PRIO STRATA_ATTN_PRE75
  STRATA_VERIFY_QDEDUP STRATA_Q4_HC_WAVE32_FUSE STRATA_Q4_MIXERS_WAVE32
  STRATA_Q4_MTP_WAVE32
  STRATA_SCORES_DX_NQ16 STRATA_QSA_PATTN_W32
  STRATA_QSA_DECODE_PERMLANE STRATA_RDNA3_WMMA_SWIZZLE STRATA_GDN_VGPR_VERIFY
  STRATA_Q4_BF16_ROUTER STRATA_Q4_ELASTIC_MTP STRATA_SYSFS_VRAM_ACCOUNTING
  STRATA_EXPERT_CACHE_PER_LAYER
  STRATA_ZEN5_FAST_POOL STRATA_ZERO_SYNC_DECODE STRATA_ZERO_COPY_MOE_MAILBOX
  STRATA_DECODE_MEGA_FUSE
  STRATA_Q4_CONV_TILE STRATA_Q4_ROUTER_N STRATA_Q4_EAGER_VERIFY_OPT
  STRATA_MIX_MOE_DEDUP_VGPR128 STRATA_MIX_BM64_TEMPLATE_SPLIT STRATA_MIX_PF_GPU_ROUTE_PLAN
  STRATA_Q4_GDN_CONV_FOLD STRATA_SPEC_PROB STRATA_MIX_L2_PF STRATA_MIX_PF_ASYNC_PLE
)
for v in "${ALL_OPT_IN_VARS[@]}"; do
  unset "${v}" || true
done

# Build ordered key=value environment entries for the engine config JSON
ENV_ENTRIES=()
add_env() {
  local key="$1" val="$2"
  ENV_ENTRIES+=("${key}=${val}")
  export "${key}=${val}"
}

ENGINE_ARGS=()
PROFILE_DESC=""

# --- Profile Configuration ---
# Propagate ROCm PATH early so rocminfo is discoverable for dGPU ordinal detection
export PATH="${ROCM_PATH}/bin:${PATH}"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

if strata_rx7800xt_discover; then
  strata_rx7800xt_apply
  add_env "ROCR_VISIBLE_DEVICES" "${STRATA_RX7800XT_PIN}"
elif [[ "$DRY_RUN" == 1 && -z "${STRATA_RX7800XT_GPU_UUID:-}" ]]; then
  # Config preview on a CPU-only host is useful, but never invent "GPU 0".
  printf '[Preflight] GPU pin unresolved (dry run): %s\n' "$STRATA_RX7800XT_PIN_ERROR" >&2
else
  printf '[Preflight] Error: %s\n' "$STRATA_RX7800XT_PIN_ERROR" >&2
  exit 1
fi

# Common Linux ROCm base invariants (hardware-safe across all profiles)
add_env "HIP_FORCE_DEV_KERNARG" "${HIP_FORCE_DEV_KERNARG:-1}"
add_env "HSA_NO_SCRATCH_RECLAIM" "${HSA_NO_SCRATCH_RECLAIM:-1}"
add_env "STRATA_HIP_SAFE_CAP_MIB" "${HIP_SAFE_CAP_MIB}"
add_env "STRATA_PREFILL_CPU_SHARE" "0"
add_env "STRATA_PLE_AUTO_RAM" "0"
add_env "STRATA_ARENA_RAM_FALLBACK" "0"
add_env "STRATA_SSD_KEEPALIVE" "0"
add_env "STRATA_HC_Q8" "0"
add_env "STRATA_KV_FP8" "0"

apply_wave_stu_flags() {
  # Adopted Step 17 + Wave L Zero-KLD Invariants
  add_env "STRATA_WMMA_SPLITK_HINTS" "1"
  add_env "STRATA_IQ3S_MT1" "1"
  add_env "STRATA_PF_KQ_OCC" "1"
  add_env "STRATA_DP4A_K_USE_DSY" "1"
  add_env "STRATA_Q8_WAVE" "1"
  add_env "STRATA_ATTN_RDNA3_DPP" "0"  # Confirmed real-HW dead end (-6.1%)
  add_env "STRATA_AVG_BLOB_SIZING" "1"
  add_env "STRATA_KV_GROW_COLD_VICTIM" "1"
  add_env "STRATA_SHADOW_SAM" "1"
  add_env "STRATA_ZEN5_PHYS_CAP" "1"
  add_env "STRATA_ZEN5_6WORKERS" "0"

  # Safe Linux ROCm KFD / Wave N-Q accelerations
  add_env "STRATA_HIP_GRAPH" "1"
  add_env "STRATA_SH_STREAM" "1"
  add_env "STRATA_RDNA_Q6K_V2" "1"
  add_env "STRATA_EXP8_DYN_LDS_NT" "1"
  add_env "STRATA_I8_IQ_DOWN" "1"
  add_env "STRATA_NATIVE_ROUTER_256" "1"
  add_env "STRATA_GDN_MMA" "1"
  add_env "STRATA_PLE_Q5_1_SIMD" "1"
  add_env "STRATA_HOST_EXPERT_SPILLOVER_ONLY" "1"
  add_env "STRATA_PLE_PREFETCH_OVERLAP" "1"
  add_env "STRATA_KV_ROT" "1"

  # Wave S/T/U Opt-In Flags (RX 7800 XT 16 GB + 32 GB RAM)
  add_env "STRATA_QWEN4_SUBWARP" "1"
  add_env "STRATA_QWEN4_DRAFT_HEAD2" "1"
  add_env "STRATA_GDN_STATE_VEC2" "1"
  add_env "STRATA_TOPK_MULTI" "1"
  add_env "STRATA_SCORES_DX" "1"
  add_env "STRATA_KV_GROW_HOLD" "1"
  add_env "STRATA_LINUX_PLE_MLOCK" "1"
  add_env "STRATA_PF_VRAM_CAP_MIB" "${PF_VRAM_CAP_MIB}"

  if [[ ${PLE_Q8_TIERED} -eq 1 ]]; then
    # Wave 21: Hot-RAM (16M rows, ~2.19 GiB) + Read-Only Cold-NVMe Direct-IO PLE
    PLE_IO_MODE="direct"
    PLE_ROW_CACHE=16777216
    add_env "STRATA_LINUX_PLE_MLOCK" "0"
    add_env "STRATA_PLE_RAM_NOPIN" "0"
    add_env "STRATA_STRICT_ZERO_SSD" "0"
    add_env "STRATA_MIX_PF_ASYNC_PLE" "1"
  else
    # Strict 0-SSD RAM-resident Q5_1 PLE
    add_env "STRATA_PLE_RAM_NOPIN" "1"
    add_env "STRATA_STRICT_ZERO_SSD" "1"
  fi
}

apply_wave_x_flags() {
  # Verified RDNA3 / Wave X Opt-In Speed Flags (--tuned / --fast / --wave-x)
  add_env "STRATA_ROUTE_WIN" "1"
  add_env "STRATA_QSA_ROWS" "1"
  add_env "STRATA_MTP_HIP_PRIO" "1"
  add_env "STRATA_ATTN_PRE75" "1"
  add_env "STRATA_VERIFY_QDEDUP" "1"
  add_env "STRATA_Q4_HC_WAVE32_FUSE" "1"
  add_env "STRATA_Q4_MIXERS_WAVE32" "1"
  add_env "STRATA_Q4_MTP_WAVE32" "1"

  # Wave AA Opt-In Speed/Runtime Flags (verified Delta-KLD=0.0; diagnostic VGPR_VERIFY stays 0)
  add_env "STRATA_SCORES_DX_NQ16" "1"
  add_env "STRATA_QSA_PATTN_W32" "1"
  add_env "STRATA_QSA_DECODE_PERMLANE" "1"
  add_env "STRATA_RDNA3_WMMA_SWIZZLE" "1"
  add_env "STRATA_GDN_VGPR_VERIFY" "0"
  add_env "STRATA_Q4_BF16_ROUTER" "1"
  add_env "STRATA_Q4_ELASTIC_MTP" "1"
  add_env "STRATA_SYSFS_VRAM_ACCOUNTING" "1"
  add_env "STRATA_EXPERT_CACHE_PER_LAYER" "1"
  # Wave 17 Windows->Linux parity (bit-exact, Delta-KLD=0.0): Linux SYS_futex fast pool + zero-sync/mailbox/mega-fuse
  add_env "STRATA_ZEN5_FAST_POOL" "1"
  add_env "STRATA_ZERO_SYNC_DECODE" "1"
  add_env "STRATA_ZERO_COPY_MOE_MAILBOX" "1"
  add_env "STRATA_DECODE_MEGA_FUSE" "1"
  # Waves 11-16 bit-exact opt-in RDNA3/gfx1101 compute & launch-reduction flags
  add_env "STRATA_Q4_CONV_TILE" "1"
  add_env "STRATA_Q4_ROUTER_N" "1"
  add_env "STRATA_Q4_EAGER_VERIFY_OPT" "1"
  add_env "STRATA_MIX_MOE_DEDUP_VGPR128" "0"  # Confirmed real-HW dead end (-11.4%)
  add_env "STRATA_MIX_BM64_TEMPLATE_SPLIT" "1"
  add_env "STRATA_MIX_PF_GPU_ROUTE_PLAN" "1"
  # Wave 18 Muse Windows->Linux parity: GDN conv-fold (H16, ~+1.7% prefill) + lossless SPEC_PROB sampling
  add_env "STRATA_Q4_GDN_CONV_FOLD" "1"
  add_env "STRATA_SPEC_PROB" "1"
}

case "${PROFILE}" in
  256k-coding)
    PROFILE_DESC="256K VRAM-Fast (K8V4, --spec 3, --think-temp 0.9 --answer-temp 0.6, Wave S/T/U, 0-SSD)"
    apply_wave_stu_flags
    if [[ ${ENABLE_WAVE_X} -eq 1 ]]; then
      apply_wave_x_flags
      PROFILE_DESC="${PROFILE_DESC} + RDNA3/Wave X Fast"
    fi
    ENGINE_ARGS=(
      --native "${MODEL_PATH}"
      --ple-gguf "${NGRAM_PATH}"
      --ple-io "${PLE_IO_MODE}"
      --ple-row-cache "${PLE_ROW_CACHE}"
      --ple-inflight 256
      --kv k8v4
      --kv-grow
      --expert-cache auto
      --expert-cache-per-layer
      --conversation-cache-mib 0
      --vram-reserve-mib "${VRAM_RESERVE_MIB}"
      --max-context 262144
      --prefill 8192
      --spec 3
      --think-temp 0.9
      --answer-temp 0.6
    )
    [[ -n "${NATIVE_HEAD_PATH}" ]] && ENGINE_ARGS+=(--stream-token --native-head-gguf "${NATIVE_HEAD_PATH}")
    [[ -n "${SCRIPT_BAN_PATH}" ]]  && ENGINE_ARGS+=(--script-ban-file "${SCRIPT_BAN_PATH}")
    [[ -n "${LORA_PATH}" ]]        && add_env "STRATA_LM_HEAD_LORA_PATH" "${LORA_PATH}"
    ;;

  128k-balanced)
    PROFILE_DESC="128K Linux RX 7800 XT balanced (RedStrata#1: int8 KV, 0-stall, 1152 MiB reserve)"
    apply_wave_stu_flags
    if [[ ${ENABLE_WAVE_X} -eq 1 ]]; then
      apply_wave_x_flags
      PROFILE_DESC="${PROFILE_DESC} + RDNA3/Wave X Fast"
    fi
    ENGINE_ARGS=(
      --native "${MODEL_PATH}"
      --ple-gguf "${NGRAM_PATH}"
      --ple-io "${PLE_IO_MODE}"
      --ple-row-cache "${PLE_ROW_CACHE}"
      --ple-inflight 256
      --kv int8
      --kv-resident 20480
      --max-context 131072
      --short-read 64
      --pool-workers 5
      --host-core last
      --vram-reserve-mib 1152
      --conversation-cache-mib 0
      --expert-cache auto
      --expert-cache-per-layer
    )
    [[ -n "${NATIVE_HEAD_PATH}" ]] && ENGINE_ARGS+=(--stream-token --native-head-gguf "${NATIVE_HEAD_PATH}")
    [[ -n "${SCRIPT_BAN_PATH}" ]]  && ENGINE_ARGS+=(--script-ban-file "${SCRIPT_BAN_PATH}")
    [[ -n "${LORA_PATH}" ]]        && add_env "STRATA_LM_HEAD_LORA_PATH" "${LORA_PATH}"
    ;;

  512k-zero-ssd)
    PROFILE_DESC="512K Host-RAM KV Offload (20.30 GiB / 32 GB RAM, strict 0-SSD) + all safe Wave S/T/U flags"
    apply_wave_stu_flags
    if [[ ${ENABLE_WAVE_X} -eq 1 ]]; then
      apply_wave_x_flags
      PROFILE_DESC="${PROFILE_DESC} + RDNA3/Wave X Fast"
    fi
    add_env "STRATA_KV_HOST_REGISTER" "1"
    add_env "STRATA_KV_HOST_DMA" "1"
    add_env "STRATA_KV_1M_PLANNER" "1"
    ENGINE_ARGS=(
      --native "${MODEL_PATH}"
      --ple-gguf "${NGRAM_PATH}"
      --ple-io "${PLE_IO_MODE}"
      --ple-row-cache "${PLE_ROW_CACHE}"
      --ple-inflight 256
      --kv k8v4
      --kv-resident "${KV_RESIDENT_512K}"
      --expert-cache auto
      --expert-cache-per-layer
      --conversation-cache-mib 0
      --vram-reserve-mib "${VRAM_RESERVE_MIB}"
      --max-context 524288
      --prefill 8192
      --spec 3
      --think-temp 0.9
      --answer-temp 0.6
    )
    [[ -n "${NATIVE_HEAD_PATH}" ]] && ENGINE_ARGS+=(--stream-token --native-head-gguf "${NATIVE_HEAD_PATH}")
    [[ -n "${SCRIPT_BAN_PATH}" ]]  && ENGINE_ARGS+=(--script-ban-file "${SCRIPT_BAN_PATH}")
    [[ -n "${LORA_PATH}" ]]        && add_env "STRATA_LM_HEAD_LORA_PATH" "${LORA_PATH}"
    ;;

  japanese-chat)
    PROFILE_DESC="256K Japanese chat optimal (--spec 2 avoiding JA prose cliff, --top-k 20, presence_penalty=0.0, DRY 0.8/1.75/2)"
    apply_wave_stu_flags
    if [[ ${ENABLE_WAVE_X} -eq 1 ]]; then
      apply_wave_x_flags
      PROFILE_DESC="${PROFILE_DESC} + RDNA3/Wave X+AA Fast"
    fi
    ENGINE_ARGS=(
      --native "${MODEL_PATH}"
      --ple-gguf "${NGRAM_PATH}"
      --ple-io "${PLE_IO_MODE}"
      --ple-row-cache "${PLE_ROW_CACHE}"
      --ple-inflight 256
      --kv k8v4
      --kv-grow
      --expert-cache auto
      --expert-cache-per-layer
      --conversation-cache-mib 0
      --vram-reserve-mib "${VRAM_RESERVE_MIB}"
      --max-context 262144
      --prefill 8192
      --spec 2
      --top-k 20
      --think-temp 0.9
      --answer-temp 0.6
    )
    [[ -n "${NATIVE_HEAD_PATH}" ]] && ENGINE_ARGS+=(--stream-token --native-head-gguf "${NATIVE_HEAD_PATH}")
    [[ -n "${SCRIPT_BAN_PATH}" ]]  && ENGINE_ARGS+=(--script-ban-file "${SCRIPT_BAN_PATH}")
    [[ -n "${LORA_PATH}" ]]        && add_env "STRATA_LM_HEAD_LORA_PATH" "${LORA_PATH}"
    ;;

  baseline)
    PROFILE_DESC="Strict Default OFF (Delta-KLD = 0.0 reference baseline)"
    # Explicitly force all opt-in waves OFF for deterministic Delta-KLD = 0.0
    add_env "STRATA_WMMA_SPLITK_HINTS" "0"
    add_env "STRATA_IQ3S_MT1" "0"
    add_env "STRATA_PF_KQ_OCC" "0"
    add_env "STRATA_DP4A_K_USE_DSY" "0"
    add_env "STRATA_Q8_WAVE" "0"
    add_env "STRATA_ATTN_RDNA3_DPP" "0"
    add_env "STRATA_AVG_BLOB_SIZING" "0"
    add_env "STRATA_KV_GROW_COLD_VICTIM" "0"
    add_env "STRATA_SHADOW_SAM" "0"
    add_env "STRATA_ZEN5_PHYS_CAP" "0"
    add_env "STRATA_ZEN5_6WORKERS" "0"
    add_env "STRATA_HIP_GRAPH" "0"
    add_env "STRATA_SH_STREAM" "0"
    add_env "STRATA_GDN_MMA" "0"
    add_env "STRATA_GDN_CHUNKED" "0"
    add_env "STRATA_KV_ROT" "0"
    add_env "STRATA_QWEN4_SUBWARP" "0"
    add_env "STRATA_QWEN4_DRAFT_HEAD2" "0"
    add_env "STRATA_GDN_STATE_VEC2" "0"
    add_env "STRATA_TOPK_MULTI" "0"
    add_env "STRATA_SCORES_DX" "0"
    add_env "STRATA_KV_GROW_HOLD" "0"
    add_env "STRATA_LINUX_PLE_MLOCK" "0"
    add_env "STRATA_ROUTE_WIN" "0"
    add_env "STRATA_QSA_ROWS" "0"
    add_env "STRATA_MTP_HIP_PRIO" "0"
    add_env "STRATA_ATTN_PRE75" "0"
    add_env "STRATA_VERIFY_QDEDUP" "0"
    add_env "STRATA_Q4_HC_WAVE32_FUSE" "0"
    add_env "STRATA_Q4_MIXERS_WAVE32" "0"
    add_env "STRATA_Q4_MTP_WAVE32" "0"
    add_env "STRATA_SCORES_DX_NQ16" "0"
    add_env "STRATA_QSA_PATTN_W32" "0"
    add_env "STRATA_QSA_DECODE_PERMLANE" "0"
    add_env "STRATA_RDNA3_WMMA_SWIZZLE" "0"
    add_env "STRATA_GDN_VGPR_VERIFY" "0"
    add_env "STRATA_Q4_BF16_ROUTER" "0"
    add_env "STRATA_Q4_ELASTIC_MTP" "0"
    add_env "STRATA_SYSFS_VRAM_ACCOUNTING" "0"
    add_env "STRATA_EXPERT_CACHE_PER_LAYER" "0"
    add_env "STRATA_ZEN5_FAST_POOL" "0"
    add_env "STRATA_ZERO_SYNC_DECODE" "0"
    add_env "STRATA_ZERO_COPY_MOE_MAILBOX" "0"
    add_env "STRATA_DECODE_MEGA_FUSE" "0"
    add_env "STRATA_Q4_CONV_TILE" "0"
    add_env "STRATA_Q4_ROUTER_N" "0"
    add_env "STRATA_Q4_EAGER_VERIFY_OPT" "0"
    add_env "STRATA_MIX_MOE_DEDUP_VGPR128" "0"
    add_env "STRATA_MIX_BM64_TEMPLATE_SPLIT" "0"
    add_env "STRATA_MIX_PF_GPU_ROUTE_PLAN" "0"
    add_env "STRATA_Q4_GDN_CONV_FOLD" "0"
    add_env "STRATA_SPEC_PROB" "0"
    add_env "STRATA_MIX_L2_PF" "0"
    ENGINE_ARGS=(
      --native "${MODEL_PATH}"
      --ple-gguf "${NGRAM_PATH}"
      --ple-io direct
      --ple-row-cache "${PLE_ROW_CACHE}"
      --ple-inflight 256
      --kv int8
      --kv-grow
      --expert-cache auto
      --expert-cache-per-layer
      --vram-reserve-mib "${VRAM_RESERVE_MIB}"
      --max-context 32768
      --prefill 8192
    )
    if [[ -n "${NATIVE_HEAD_PATH}" || -n "${SCRIPT_BAN_PATH}" || -n "${LORA_PATH}" ]]; then
      echo -e "${C_YELLOW}Warning: --native-head / --script-ban / --lora are ignored in 'baseline' profile to preserve strict default-OFF (Delta-KLD = 0.0).${C_RESET}" >&2
    fi
    ;;
esac


# --- Preflight Checks ---
preflight_check() {
  [[ "$(uname -s)" == "Linux" ]] || { echo -e "${C_RED}Error: Linux ROCm only.${C_RESET}" >&2; exit 1; }
  command -v "${PYTHON_BIN}" >/dev/null 2>&1 || { echo -e "${C_RED}Error: ${PYTHON_BIN} not found.${C_RESET}" >&2; exit 1; }
  [[ -r /dev/kfd ]] || echo -e "${C_YELLOW}[Preflight] Warning: /dev/kfd not readable (add user to render & video groups).${C_RESET}" >&2
  local memlock_kib
  memlock_kib="$(ulimit -l 2>/dev/null || echo unknown)"
  if [[ "${memlock_kib}" != "unlimited" ]] && [[ "${PROFILE}" != "baseline" ]] && [[ ${PLE_Q8_TIERED} -eq 0 ]]; then
    echo -e "${C_YELLOW}[Preflight] Warning: ulimit -l is '${memlock_kib}' (recommend 'unlimited' for STRATA_LINUX_PLE_MLOCK=1).${C_RESET}" >&2
  fi
}

# --- Generate Run-Config JSON via Python stdlib ---
render_config_json() {
  "${PYTHON_BIN}" - \
    "${PROFILE}" "${PROFILE_DESC}" "${STRATA_BIN}" "${HOST}" "${PORT}" \
    "${#ENV_ENTRIES[@]}" "${ENV_ENTRIES[@]}" "${ENGINE_ARGS[@]}" <<'PYEOF'
import json
import sys

profile = sys.argv[1]
desc = sys.argv[2]
exe = sys.argv[3]
host = sys.argv[4]
port = int(sys.argv[5])
env_count = int(sys.argv[6])
env_pairs = sys.argv[7 : 7 + env_count]
engine_args = sys.argv[7 + env_count :]

env_dict = {}
for item in env_pairs:
    k, _, v = item.partition("=")
    env_dict[k] = v

cfg = {
    "name": f"Qwen4-35B-A3B-RX7800XT-Linux-{profile}",
    "family": "qwen4",
    "arch": "qwen4exp",
    "backend": "hip",
    "exe": exe,
    "host": host,
    "port": port,
    "env": env_dict,
    "args": engine_args,
    "notes": f"SERVE-RX7800XT-LINUX.sh profile={profile}: {desc}. GPU_MAX_HW_QUEUES and HSA_OVERRIDE_GFX_VERSION intentionally unset.",
}
print(json.dumps(cfg, indent=2, ensure_ascii=False))
PYEOF
}

preflight_check

CONFIG_JSON="$(render_config_json)"

echo -e "${C_CYAN}=== Strata OpenAI-Compatible Server | RX 7800 XT (gfx1101) Linux ROCm 10.2.0 ===${C_RESET}"
echo -e "  Profile     : ${C_GREEN}${PROFILE}${C_RESET} (${PROFILE_DESC})"
if [[ "${PROFILE}" == "baseline" ]]; then
  echo -e "  Wave X Mode : ${C_GRAY}BASELINE (all opt-in flags OFF, Delta-KLD = 0.0)${C_RESET}"
elif [[ ${ENABLE_WAVE_X} -eq 1 ]]; then
  echo -e "  Wave X+AA   : ${C_GREEN}ON (--tuned/--fast: 8 Wave X + 9 Wave AA Delta-KLD=0.0 flags active)${C_RESET}"
else
  echo -e "  Wave X+AA   : ${C_GRAY}OFF (opt-in via --tuned or --fast)${C_RESET}"
fi
if [[ ${PIN_ZEN5_CORES} -eq 1 ]]; then
  echo -e "  CPU Pinning : ${C_GREEN}ON (--pin-zen5-cores: taskset -c 0-6 physical Zen 5 cores)${C_RESET}"
else
  echo -e "  CPU Pinning : ${C_GRAY}OFF (opt-in via --pin-zen5-cores for taskset -c 0-6)${C_RESET}"
fi
if [[ ${PLE_Q8_TIERED} -eq 1 ]]; then
  echo -e "  PLE Tiering : ${C_GREEN}ON (--ple-q8-tiered: Hot-RAM 16M rows ~2.19 GiB + RO Cold-NVMe direct)${C_RESET}"
fi
echo -e "  Endpoint    : http://${HOST}:${PORT}/v1"
echo -e "  Engine Bin  : ${STRATA_BIN}"
echo -e "  Model GGUF  : ${MODEL_PATH}"
echo -e "  PLE / Ngram : ${NGRAM_PATH}"
[[ -n "${NATIVE_HEAD_PATH}" && "${PROFILE}" != "baseline" ]] && echo -e "  Native Head : ${NATIVE_HEAD_PATH}"
[[ -n "${LORA_PATH}" && "${PROFILE}" != "baseline" ]]        && echo -e "  LMHead LoRA : ${LORA_PATH}"
[[ -n "${SCRIPT_BAN_PATH}" && "${PROFILE}" != "baseline" ]]  && echo -e "  Script Ban  : ${SCRIPT_BAN_PATH}"
echo -e "  Env Hygiene : GPU_MAX_HW_QUEUES=<UNSET>, HSA_OVERRIDE_GFX_VERSION=<UNSET>"

if [[ "${PROFILE}" == "japanese-chat" ]]; then
  echo -e "  ${C_GRAY}Sampling preset (JA optimal): --spec 2, top_k=20, presence_penalty=0.0, DRY (dry_multiplier=0.8, dry_base=1.75, dry_allowed_length=2).${C_RESET}"
fi

if [[ ${DRY_RUN} -eq 1 ]]; then
  CFG_PREVIEW_PATH="${CONFIG_OUT:-/tmp/strata-rx7800xt-${PROFILE}.json}"
  echo -e "\n${C_YELLOW}[DRY-RUN] Generated strata serve run-config (${CFG_PREVIEW_PATH}):${C_RESET}"
  printf '%s\n' "${CONFIG_JSON}"
  echo -e "\n${C_YELLOW}[DRY-RUN] Server command:${C_RESET}"
  if [[ ${PIN_ZEN5_CORES} -eq 1 ]]; then
    printf '  taskset -c 0-6 %q %q serve --config %q --host %q --port %q\n' \
      "${PYTHON_BIN}" "${STRATA_PY}" "${CFG_PREVIEW_PATH}" "${HOST}" "${PORT}"
  else
    printf '  %q %q serve --config %q --host %q --port %q\n' \
      "${PYTHON_BIN}" "${STRATA_PY}" "${CFG_PREVIEW_PATH}" "${HOST}" "${PORT}"
  fi
  echo -e "\n${C_YELLOW}[DRY-RUN] Engine argv preview:${C_RESET}"
  printf '  %q --serve' "${STRATA_BIN}"
  for a in "${ENGINE_ARGS[@]}"; do
    printf ' %q' "${a}"
  done
  printf '\n'
  exit 0
fi

# --- Validate Required Runtime Files Before Launching ---
[[ -f "${STRATA_PY}" ]]   || { echo -e "${C_RED}Error: missing strata CLI entrypoint: ${STRATA_PY}${C_RESET}" >&2; exit 1; }
[[ -x "${STRATA_BIN}" ]]  || { echo -e "${C_RED}Error: missing executable strata binary: ${STRATA_BIN}${C_RESET}" >&2; exit 1; }
[[ -f "${MODEL_PATH}" ]]  || { echo -e "${C_RED}Error: missing model GGUF: ${MODEL_PATH}${C_RESET}" >&2; exit 1; }
[[ -f "${NGRAM_PATH}" ]]  || { echo -e "${C_RED}Error: missing PLE/n-gram table: ${NGRAM_PATH}${C_RESET}" >&2; exit 1; }
if [[ "${PROFILE}" != "baseline" ]]; then
  [[ -z "${NATIVE_HEAD_PATH}" || -f "${NATIVE_HEAD_PATH}" ]] || { echo -e "${C_RED}Error: missing --native-head: ${NATIVE_HEAD_PATH}${C_RESET}" >&2; exit 1; }
  [[ -z "${LORA_PATH}" || -f "${LORA_PATH}" ]]               || { echo -e "${C_RED}Error: missing --lora: ${LORA_PATH}${C_RESET}" >&2; exit 1; }
  [[ -z "${SCRIPT_BAN_PATH}" || -f "${SCRIPT_BAN_PATH}" ]]   || { echo -e "${C_RED}Error: missing --script-ban: ${SCRIPT_BAN_PATH}${C_RESET}" >&2; exit 1; }
fi

# --- Materialize Run-Config JSON & Exec `strata serve` ---
CLEANUP_CFG=0
if [[ -n "${CONFIG_OUT}" ]]; then
  mkdir -p "$(dirname "${CONFIG_OUT}")"
  CFG_FILE="${CONFIG_OUT}"
else
  CFG_FILE="$(mktemp "/tmp/strata-rx7800xt-${PROFILE}.XXXXXX.json")"
  CLEANUP_CFG=1
fi

printf '%s\n' "${CONFIG_JSON}" > "${CFG_FILE}"

cleanup() {
  if [[ ${CLEANUP_CFG} -eq 1 && -f "${CFG_FILE}" ]]; then
    rm -f "${CFG_FILE}"
  fi
}
trap cleanup EXIT INT TERM

echo -e "${C_GREEN}[Launch] Starting OpenAI-compatible server via terminal/strata.py serve ...${C_RESET}"
trap - EXIT INT TERM
if [[ ${PIN_ZEN5_CORES} -eq 1 ]]; then
  if command -v taskset >/dev/null 2>&1; then
    exec taskset -c 0-6 "${PYTHON_BIN}" "${STRATA_PY}" serve \
      --config "${CFG_FILE}" \
      --host "${HOST}" \
      --port "${PORT}"
  else
    echo -e "${C_YELLOW}Warning: --pin-zen5-cores requested but 'taskset' not found in PATH; launching unpinned.${C_RESET}" >&2
  fi
fi
exec "${PYTHON_BIN}" "${STRATA_PY}" serve \
  --config "${CFG_FILE}" \
  --host "${HOST}" \
  --port "${PORT}"
