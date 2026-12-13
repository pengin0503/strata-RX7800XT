#!/usr/bin/env bash
# ==============================================================================
# BENCH-WAVE-XY-AB-LINUX.sh
#
# Interleaved A/B/A/B Benchmark & Fixed-Baseline KLD Gate Harness for Wave X/Y
# Opt-In Flags on Bare-Metal Linux ROCm:
#   - OS/Stack : Ubuntu 24.04.5 LTS + ROCm 10.2.0 (KFD/AMDGPU)
#   - Hardware : AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, 64 MiB MALL)
#                + AMD Ryzen 7 9700X (Zen 5) + 32 GB DDR5 RAM
#   - Baseline : base_w9 (all opt-in Wave X/Y flags explicitly OFF)
#   - Wave X   : STRATA_ROUTE_WIN=1, STRATA_QSA_ROWS=1,
#                STRATA_MTP_HIP_PRIO=1, STRATA_ATTN_PRE75=1
#   - Wave Y   : STRATA_Q4_HC_WAVE32_FUSE=1, STRATA_Q4_MIXERS_WAVE32=1,
#                STRATA_Q4_MTP_WAVE32=1, STRATA_RDNA3_Q6K_HEAD_W32=1
#   - Wave AA  : waa_qsa_nq16, waa_wmma_swizzle, waa_gdn_vgpr,
#                waa_q4_vram_pack, waa_hybrid_overlap
#   - Combined : wave_x_all, wave_y_all, wave_xy_all, wave_aa_all
#   - Protocol : Interleaved A/B/A/B (configurable --pairs N, default 2)
#   - Metrics  : decode tok/s, prefill tok/s, peak VRAM MiB,
#                SwapUsed == 0 (/proc/meminfo), NVMe read == 0 (/proc/diskstats)
#   - Quality  : tools/verify_kld_gate.py
#                GOLD <= 0.001 | SILVER <= 0.005 | REJECT > 0.005
#
# Zero external dependencies beyond bash, coreutils, awk, and python3 stdlib.
# ==============================================================================

set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
KLD_GATE_SCRIPT="${REPO_ROOT}/tools/verify_kld_gate.py"

# --- Paths & Defaults ---
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
BUILD_DIR="${REPO_ROOT}/build-gfx1101-linux"
STRATA_BIN=""

MODEL_SHARD1="${STRATA_MODEL_SHARD1:-/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
PLE_PATH="${STRATA_PLE_Q51:-/models/Qwen4-35B-A3B-GSQ-RCO/ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file}"
PLE_ROW_CACHE=4194304
MTP_PACKED_PATH=""
TOKENS_FILE=""
# Valid Qwen4 token IDs (strata generate accepts --tokens / --tokens-file, never --prompt)
PROMPT_TOKENS="151644,8948,198,2610,525,264,10950,17847,13,151645,198,151644,872,198,74435,279,1376,34886,10845,1948,431,32603,220,18,12553,1721,323,12553,2131,11528,389,25951,14862,220,22,23,15,15,21311,13,151645,198,151644,77091,198"

FIXED_BASE_DIR="${REPO_ROOT}/bench-results/opt_sweep_phase2/base_w9"
OUT_DIR="${REPO_ROOT}/bench-results/wave_xy_ab_linux"

# --- Benchmark Controls ---
ARMS_ARG="All"
PAIRS=2
MAX_CTX=32768
GEN_TOKENS=128
SPEC_WINDOW=3
KV_MODE="int8"
HIP_SAFE_CAP_MIB=15616
VRAM_RESERVE_MIB=512
SAMPLE_INTERVAL_S="0.1"
ARM_TIMEOUT_S=900
COOLDOWN_S=2
CASE_NAME="wave_xy"

KLD_GOLD_THRESHOLD="0.001"
KLD_SILVER_THRESHOLD="0.005"

USE_FULL_RAM_PLE=0
RECORD_BASELINE=0
FAIL_ON_REJECT=1
FAIL_ON_ZERO_SSD=1
STRICT_NVME_ZERO=0
DRY_RUN=0
SELF_TEST=0

# --- Internal Test Hooks (used by --self-test; empty on bare-metal) ---
VRAM_SYSFS_OVERRIDE="${WAVE_XY_VRAM_SYSFS_OVERRIDE:-}"
MEMINFO_PATH="${WAVE_XY_MEMINFO_OVERRIDE:-/proc/meminfo}"
DISKSTATS_PATH="${WAVE_XY_DISKSTATS_OVERRIDE:-/proc/diskstats}"
NVME_DEV_REGEX="${WAVE_XY_NVME_DEV_REGEX:-^nvme[0-9]+n[0-9]+$}"

if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_GRAY='\033[0;90m';  C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_GRAY=''; C_RESET=''
fi

# --- Canonical Wave X / Wave Y Opt-In Flags ---
WAVE_X_FLAGS=(
  STRATA_ROUTE_WIN
  STRATA_QSA_ROWS
  STRATA_MTP_HIP_PRIO
  STRATA_ATTN_PRE75
)

WAVE_Y_FLAGS=(
  STRATA_Q4_HC_WAVE32_FUSE
  STRATA_Q4_MIXERS_WAVE32
  STRATA_Q4_MTP_WAVE32
  STRATA_RDNA3_Q6K_HEAD_W32
)

WAVE_AA_FLAGS=(
  STRATA_SCORES_DX_NQ16
  STRATA_QSA_PATTN_W32
  STRATA_QSA_DECODE_PERMLANE
  STRATA_RDNA3_WMMA_SWIZZLE
  STRATA_GDN_VGPR_VERIFY
  STRATA_GDN_REPLAY_SSM
  STRATA_Q4_BF16_ROUTER
  STRATA_Q4_ELASTIC_MTP
  STRATA_SYSFS_VRAM_ACCOUNTING
  STRATA_MOE_SHEXP_EARLY
  STRATA_PLE_PREFETCH_OVERLAP
  STRATA_PLE_PREFETCH_LOOKAHEAD
)

ALL_WAVE_XY_FLAGS=(
  "${WAVE_X_FLAGS[@]}"
  "${WAVE_Y_FLAGS[@]}"
)

# Other opt-in flags explicitly turned OFF in base_w9 for strict isolation
OTHER_OPT_IN_FLAGS=(
  STRATA_HIP_GRAPH
  STRATA_SH_STREAM
  STRATA_GDN_MMA
  STRATA_GDN_CHUNKED
  STRATA_RDNA_Q6K_V2
  STRATA_EXP8_DYN_LDS_NT
  STRATA_I8_IQ_DOWN
  STRATA_NATIVE_ROUTER_256
  STRATA_PLE_Q5_1_SIMD
  STRATA_HOST_EXPERT_SPILLOVER_ONLY
  STRATA_PLE_PREFETCH_OVERLAP
  STRATA_QWEN4_DRAFT_HEAD2
  STRATA_KV_ROT
  STRATA_KV_V_TQ4
  STRATA_QWEN4_SUBWARP
  STRATA_GDN_STATE_VEC2
  STRATA_TOPK_MULTI
  STRATA_SCORES_DX
  STRATA_KV_GROW_HOLD
  STRATA_LINUX_PLE_MLOCK
  STRATA_QSA_INDEXER_INT8
  STRATA_QSA_PHOTON_HIP
)

INDIVIDUAL_WAVE_X_ARMS=(
  wx_route_win
  wx_qsa_rows
  wx_mtp_hip_prio
  wx_attn_pre75
)

INDIVIDUAL_WAVE_Y_ARMS=(
  wy_q4_hc_w32_fuse
  wy_q4_mixers_w32
  wy_q4_mtp_w32
  wy_rdna3_q6k_head_w32
)

INDIVIDUAL_WAVE_AA_ARMS=(
  waa_qsa_nq16
  waa_wmma_swizzle
  waa_gdn_vgpr
  waa_q4_vram_pack
  waa_hybrid_overlap
)

COMBINED_ARMS=(
  wave_x_all
  wave_y_all
  wave_xy_all
  wave_aa_all
)

ALL_CANDIDATE_ARMS=(
  "${INDIVIDUAL_WAVE_X_ARMS[@]}"
  "${INDIVIDUAL_WAVE_Y_ARMS[@]}"
  "${INDIVIDUAL_WAVE_AA_ARMS[@]}"
  "${COMBINED_ARMS[@]}"
)

usage() {
  cat <<'EOF'
Usage: tools/BENCH-WAVE-XY-AB-LINUX.sh [OPTIONS]

Interleaved A/B/A/B benchmark & KLD gate suite for Wave X/Y opt-in flags on
bare-metal Ubuntu 24.04.5 + ROCm 10.2.0 + AMD Radeon RX 7800 XT (gfx1101).

Compares base_w9 (all opt-in flags OFF) against individual and combined arms:
  Wave X individual : wx_route_win, wx_qsa_rows, wx_mtp_hip_prio, wx_attn_pre75
  Wave Y individual : wy_q4_hc_w32_fuse, wy_q4_mixers_w32, wy_q4_mtp_w32, wy_rdna3_q6k_head_w32
  Wave AA arms      : waa_qsa_nq16, waa_wmma_swizzle, waa_gdn_vgpr, waa_q4_vram_pack, waa_hybrid_overlap
  Combined          : wave_x_all, wave_y_all, wave_xy_all, wave_aa_all

Model & Stack Options:
  --strata-bin PATH            Explicit path to strata binary (default: <build-dir>/strata)
  --build-dir DIR              CMake build directory (default: <repo>/build-gfx1101-linux)
  --rocm-path DIR              ROCm installation root (default: $ROCM_PATH or /opt/rocm)
  --model-shard1 PATH          Path to model shard 1 GGUF
  --ple-path PATH              Path to PLE/engram table (default: Q5_1)
  --ple-row-cache N            PLE row cache rows (default: 4194304)
  --mtp PATH                   Optional packed MTP drafter path
  --tokens-file PATH           Optional pre-tokenized prompt file (preferred; overrides --tokens)
  --tokens IDS                 Comma/space-separated token IDs when --tokens-file is not set
  --use-full-ram-ple           Enable STRATA_PLE_RAM_NOPIN=1 + STRATA_STRICT_ZERO_SSD=1

Benchmark & Matrix Options:
  --arms LIST                  Group (All, Individual, Combined, WaveX, WaveY, WaveAA) or
                               comma-separated arm names (default: All)
  --pairs N                    Interleaved A/B pairs per arm (default: 2 => A/B/A/B)
  --max-ctx N                  Max context length (default: 32768)
  --gen-tokens N               Tokens to generate per trial (default: 128)
  --spec-window N              MTP speculative window size (default: 3)
  --kv-mode MODE               KV cache mode: int8 | k8v4 | q4_0 | fp16 (default: int8)
  --hip-safe-cap-mib N         STRATA_HIP_SAFE_CAP_MIB cap (default: 15616)
  --vram-reserve-mib N         --vram-reserve-mib value (default: 512)
  --sample-interval SEC        Telemetry polling interval in seconds (default: 0.1)
  --cooldown SEC               Cooldown seconds between interleaved runs (default: 2)
  --timeout SEC                Per-run timeout in seconds (default: 900)
  --case-name NAME             Logit dump case stem name (default: wave_xy)

KLD Gate & Output Options:
  --fixed-base-dir DIR         Fixed-Baseline KLD reference directory (default: .../base_w9)
  --record-baseline            Copy base_w9 logits to --fixed-base-dir if missing
                               (never overwrites existing reference files)
  --out-dir DIR                Output directory for logs, telemetry, logits, JSON & MD
  --fail-on-reject             Exit non-zero if any arm grades REJECT > 0.005 (default: on)
  --no-fail-on-reject          Do not exit non-zero on KLD REJECT (report only)
  --strict-nvme-zero           Fail zero-SSD gate if full-process NVMe read delta > 0
                               (default OFF: full-process /proc/diskstats includes cold startup
                               model/PLE loading on 32 GB RAM hosts; always logged in reports)
  --no-fail-on-zero-ssd        Do not exit non-zero if SwapUsed delta > 0 (or strict NVMe read > 0)

Verification Modes:
  --dry-run                    Print resolved environment, A/B/A/B schedule, strata commands,
                               and verify_kld_gate.py invocation without executing
  --self-test                  Run built-in end-to-end self-test with synthetic strata mock,
                               interleaving audit, telemetry invariant checks, and KLD gate tests
  -h, --help                   Show this help message and exit
EOF
}

die() {
  echo -e "${C_RED}ERROR: $*${C_RESET}" >&2
  exit 1
}

require_arg() {
  local flag="$1" val="${2:-}"
  if [[ -z "${val}" || "${val}" == -* ]]; then
    die "Option ${flag} requires a value."
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --strata-bin)         require_arg "$1" "${2:-}"; STRATA_BIN="$2"; shift 2 ;;
    --build-dir)          require_arg "$1" "${2:-}"; BUILD_DIR="$2"; shift 2 ;;
    --rocm-path)          require_arg "$1" "${2:-}"; ROCM_PATH="$2"; shift 2 ;;
    --model-shard1)       require_arg "$1" "${2:-}"; MODEL_SHARD1="$2"; shift 2 ;;
    --ple-path)           require_arg "$1" "${2:-}"; PLE_PATH="$2"; shift 2 ;;
    --ple-row-cache)      require_arg "$1" "${2:-}"; PLE_ROW_CACHE="$2"; shift 2 ;;
    --mtp)                require_arg "$1" "${2:-}"; MTP_PACKED_PATH="$2"; shift 2 ;;
    --tokens-file)        require_arg "$1" "${2:-}"; TOKENS_FILE="$2"; shift 2 ;;
    --tokens)             require_arg "$1" "${2:-}"; PROMPT_TOKENS="$2"; shift 2 ;;
    --use-full-ram-ple)   USE_FULL_RAM_PLE=1; shift ;;
    --arms)               require_arg "$1" "${2:-}"; ARMS_ARG="$2"; shift 2 ;;
    --pairs)              require_arg "$1" "${2:-}"; PAIRS="$2"; shift 2 ;;
    --max-ctx)            require_arg "$1" "${2:-}"; MAX_CTX="$2"; shift 2 ;;
    --gen-tokens)         require_arg "$1" "${2:-}"; GEN_TOKENS="$2"; shift 2 ;;
    --spec-window)        require_arg "$1" "${2:-}"; SPEC_WINDOW="$2"; shift 2 ;;
    --kv-mode)            require_arg "$1" "${2:-}"; KV_MODE="$2"; shift 2 ;;
    --hip-safe-cap-mib)   require_arg "$1" "${2:-}"; HIP_SAFE_CAP_MIB="$2"; shift 2 ;;
    --vram-reserve-mib)   require_arg "$1" "${2:-}"; VRAM_RESERVE_MIB="$2"; shift 2 ;;
    --sample-interval)    require_arg "$1" "${2:-}"; SAMPLE_INTERVAL_S="$2"; shift 2 ;;
    --cooldown)           require_arg "$1" "${2:-}"; COOLDOWN_S="$2"; shift 2 ;;
    --timeout)            require_arg "$1" "${2:-}"; ARM_TIMEOUT_S="$2"; shift 2 ;;
    --case-name)          require_arg "$1" "${2:-}"; CASE_NAME="$2"; shift 2 ;;
    --fixed-base-dir)     require_arg "$1" "${2:-}"; FIXED_BASE_DIR="$2"; shift 2 ;;
    --record-baseline)    RECORD_BASELINE=1; shift ;;
    --out-dir)            require_arg "$1" "${2:-}"; OUT_DIR="$2"; shift 2 ;;
    --fail-on-reject)     FAIL_ON_REJECT=1; shift ;;
    --no-fail-on-reject)  FAIL_ON_REJECT=0; shift ;;
    --strict-nvme-zero)   STRICT_NVME_ZERO=1; shift ;;
    --no-fail-on-zero-ssd) FAIL_ON_ZERO_SSD=0; shift ;;
    --dry-run)            DRY_RUN=1; shift ;;
    --self-test)          SELF_TEST=1; shift ;;
    -h|--help)            usage; exit 0 ;;
    *)                    die "Unknown option: $1 (use --help for usage)" ;;
  esac
done

# --- Resolve Candidate Arms ---
ACTIVE_ARMS=()
add_arm_unique() {
  local candidate="$1" existing
  for existing in "${ACTIVE_ARMS[@]:-}"; do
    [[ "${existing}" == "${candidate}" ]] && return 0
  done
  ACTIVE_ARMS+=("${candidate}")
}

resolve_arms() {
  local raw_list=() item a
  IFS=',' read -r -a raw_list <<< "${ARMS_ARG}"
  for item in "${raw_list[@]}"; do
    case "${item}" in
      All)
        for a in "${ALL_CANDIDATE_ARMS[@]}"; do add_arm_unique "${a}"; done
        ;;
      Individual)
        for a in "${INDIVIDUAL_WAVE_X_ARMS[@]}" "${INDIVIDUAL_WAVE_Y_ARMS[@]}" "${INDIVIDUAL_WAVE_AA_ARMS[@]}"; do add_arm_unique "${a}"; done
        ;;
      Combined)
        for a in "${COMBINED_ARMS[@]}"; do add_arm_unique "${a}"; done
        ;;
      WaveX)
        for a in "${INDIVIDUAL_WAVE_X_ARMS[@]}" wave_x_all; do add_arm_unique "${a}"; done
        ;;
      WaveY)
        for a in "${INDIVIDUAL_WAVE_Y_ARMS[@]}" wave_y_all; do add_arm_unique "${a}"; done
        ;;
      WaveAA)
        for a in "${INDIVIDUAL_WAVE_AA_ARMS[@]}" wave_aa_all; do add_arm_unique "${a}"; done
        ;;
      wx_route_win|wx_qsa_rows|wx_mtp_hip_prio|wx_attn_pre75|\
      wy_q4_hc_w32_fuse|wy_q4_mixers_w32|wy_q4_mtp_w32|wy_rdna3_q6k_head_w32|\
      waa_qsa_nq16|waa_wmma_swizzle|waa_gdn_vgpr|waa_q4_vram_pack|waa_hybrid_overlap|\
      wave_x_all|wave_y_all|wave_xy_all|wave_aa_all)
        add_arm_unique "${item}"
        ;;
      *)
        die "Invalid arm '${item}'. Valid groups: All, Individual, Combined, WaveX, WaveY, WaveAA; valid arms: ${ALL_CANDIDATE_ARMS[*]}"
        ;;
    esac
  done
  [[ ${#ACTIVE_ARMS[@]} -gt 0 ]] || die "No candidate arms selected."
}

arm_enabled_flags() {
  local arm="$1"
  case "${arm}" in
    base_w9)               echo "" ;;
    wx_route_win)          echo "STRATA_ROUTE_WIN=1" ;;
    wx_qsa_rows)           echo "STRATA_QSA_ROWS=1" ;;
    wx_mtp_hip_prio)       echo "STRATA_MTP_HIP_PRIO=1" ;;
    wx_attn_pre75)         echo "STRATA_ATTN_PRE75=1" ;;
    wy_q4_hc_w32_fuse)     echo "STRATA_Q4_HC_WAVE32_FUSE=1" ;;
    wy_q4_mixers_w32)      echo "STRATA_Q4_MIXERS_WAVE32=1" ;;
    wy_q4_mtp_w32)         echo "STRATA_Q4_MTP_WAVE32=1" ;;
    wy_rdna3_q6k_head_w32) echo "STRATA_RDNA3_Q6K_HEAD_W32=1" ;;
    wave_x_all)
      echo "STRATA_ROUTE_WIN=1 STRATA_QSA_ROWS=1 STRATA_MTP_HIP_PRIO=1 STRATA_ATTN_PRE75=1"
      ;;
    wave_y_all)
      echo "STRATA_Q4_HC_WAVE32_FUSE=1 STRATA_Q4_MIXERS_WAVE32=1 STRATA_Q4_MTP_WAVE32=1 STRATA_RDNA3_Q6K_HEAD_W32=1"
      ;;
    wave_xy_all)
      echo "STRATA_ROUTE_WIN=1 STRATA_QSA_ROWS=1 STRATA_MTP_HIP_PRIO=1 STRATA_ATTN_PRE75=1 STRATA_Q4_HC_WAVE32_FUSE=1 STRATA_Q4_MIXERS_WAVE32=1 STRATA_Q4_MTP_WAVE32=1 STRATA_RDNA3_Q6K_HEAD_W32=1"
      ;;
    waa_qsa_nq16)
      echo "STRATA_SCORES_DX_NQ16=1 STRATA_QSA_PATTN_W32=1 STRATA_QSA_DECODE_PERMLANE=1"
      ;;
    waa_wmma_swizzle)
      echo "STRATA_RDNA3_WMMA_SWIZZLE=1"
      ;;
    waa_gdn_vgpr)
      echo "STRATA_GDN_VGPR_VERIFY=1 STRATA_GDN_REPLAY_SSM=1"
      ;;
    waa_q4_vram_pack)
      echo "STRATA_Q4_BF16_ROUTER=1 STRATA_Q4_ELASTIC_MTP=1 STRATA_SYSFS_VRAM_ACCOUNTING=1"
      ;;
    waa_hybrid_overlap)
      echo "STRATA_MOE_SHEXP_EARLY=1 STRATA_PLE_PREFETCH_OVERLAP=1 STRATA_PLE_PREFETCH_LOOKAHEAD=8"
      ;;
    wave_aa_all)
      echo "STRATA_SCORES_DX_NQ16=1 STRATA_QSA_PATTN_W32=1 STRATA_QSA_DECODE_PERMLANE=1 STRATA_RDNA3_WMMA_SWIZZLE=1 STRATA_GDN_VGPR_VERIFY=1 STRATA_GDN_REPLAY_SSM=1 STRATA_Q4_BF16_ROUTER=1 STRATA_Q4_ELASTIC_MTP=1 STRATA_SYSFS_VRAM_ACCOUNTING=1 STRATA_MOE_SHEXP_EARLY=1 STRATA_PLE_PREFETCH_OVERLAP=1 STRATA_PLE_PREFETCH_LOOKAHEAD=8"
      ;;
    *)
      die "Unknown arm '${arm}'"
      ;;
  esac
}

# --- Telemetry Probes (dGPU VRAM, SwapUsed, NVMe Read Sectors) ---
discover_dgpu_vram_sysfs() {
  if [[ -n "${VRAM_SYSFS_OVERRIDE}" ]]; then
    echo "${VRAM_SYSFS_OVERRIDE}"
    return 0
  fi
  local best_path="" best_is_amd=0 best_vram=0
  local card dev total vendor is_amd used
  for card in /sys/class/drm/card[0-9]*; do
    [[ -d "${card}/device" ]] || continue
    [[ "$(basename "${card}")" =~ ^card[0-9]+$ ]] || continue
    dev="${card}/device"
    [[ -r "${dev}/mem_info_vram_total" && -r "${dev}/mem_info_vram_used" ]] || continue
    total="$(cat "${dev}/mem_info_vram_total" 2>/dev/null || echo 0)"
    [[ "${total}" =~ ^[0-9]+$ ]] || continue
    # Skip Ryzen iGPU (< 8 GiB dedicated VRAM)
    (( total >= 8589934592 )) || continue
    vendor="$(tr '[:upper:]' '[:lower:]' < "${dev}/vendor" 2>/dev/null || echo "")"
    is_amd=0
    [[ "${vendor}" == "0x1002" ]] && is_amd=1
    used="${dev}/mem_info_vram_used"
    if [[ -z "${best_path}" ]] || (( is_amd > best_is_amd )) || (( is_amd == best_is_amd && total > best_vram )); then
      best_path="${used}"
      best_is_amd="${is_amd}"
      best_vram="${total}"
    fi
  done
  echo "${best_path}"
}

read_vram_used_bytes() {
  local sysfs_path="$1"
  if [[ -n "${sysfs_path}" && -r "${sysfs_path}" ]]; then
    local val
    val="$(cat "${sysfs_path}" 2>/dev/null || echo 0)"
    if [[ "${val}" =~ ^[0-9]+$ ]]; then
      echo "${val}"
      return 0
    fi
  fi
  if command -v rocm-smi >/dev/null 2>&1; then
    local smi_val
    smi_val="$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Used Memory \(B\):/ {print $NF; exit}')"
    if [[ "${smi_val}" =~ ^[0-9]+$ ]]; then
      echo "${smi_val}"
      return 0
    fi
  fi
  echo "0"
}

read_swap_used_kib() {
  if [[ ! -r "${MEMINFO_PATH}" ]]; then
    echo "-1"
    return 0
  fi
  awk '
    /^SwapTotal:/ { total = $2 }
    /^SwapFree:/  { free  = $2 }
    END {
      if (total == "" || free == "") { print -1 }
      else {
        used = total - free
        if (used < 0) used = 0
        print used
      }
    }
  ' "${MEMINFO_PATH}"
}

read_nvme_read_sectors() {
  if [[ ! -r "${DISKSTATS_PATH}" ]]; then
    echo "-1"
    return 0
  fi
  awk -v pat="${NVME_DEV_REGEX}" '
    $3 ~ pat { sum += $6; found = 1 }
    END {
      if (found) print sum
      else print 0
    }
  ' "${DISKSTATS_PATH}"
}

list_nvme_devices() {
  if [[ ! -r "${DISKSTATS_PATH}" ]]; then
    echo "none"
    return 0
  fi
  local devs
  devs="$(awk -v pat="${NVME_DEV_REGEX}" '$3 ~ pat { printf "%s ", $3 }' "${DISKSTATS_PATH}")"
  echo "${devs:-none}"
}

# --- Child Process Cleanup Trap ---
ACTIVE_CHILD_PID=""
SELF_TEST_TMP_ROOT=""
cleanup_wave_xy() {
  local rc=$?
  if [[ -n "${ACTIVE_CHILD_PID}" ]] && kill -0 "${ACTIVE_CHILD_PID}" 2>/dev/null; then
    local cpids
    mapfile -t cpids < <(pgrep -P "${ACTIVE_CHILD_PID}" 2>/dev/null || true)
    kill -TERM "${ACTIVE_CHILD_PID}" "${cpids[@]}" 2>/dev/null || true
    sleep 0.2
    kill -KILL "${ACTIVE_CHILD_PID}" "${cpids[@]}" 2>/dev/null || true
  fi
  if [[ -n "${SELF_TEST_TMP_ROOT}" && -d "${SELF_TEST_TMP_ROOT}" ]]; then
    rm -rf "${SELF_TEST_TMP_ROOT}"
  fi
  return "${rc}"
}
trap cleanup_wave_xy EXIT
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

# --- Environment Setup ---
apply_base_w9_env() {
  resolve_rocm_path
  unset GPU_MAX_HW_QUEUES || true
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

  # Base W9 stable defaults (RX 7800 XT gfx1101)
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

  if [[ ${USE_FULL_RAM_PLE} -eq 1 ]]; then
    export STRATA_PLE_RAM_NOPIN="1"
    export STRATA_STRICT_ZERO_SSD="1"
  else
    unset STRATA_PLE_RAM_NOPIN STRATA_STRICT_ZERO_SSD || true
  fi

  # Explicitly disable ALL opt-in flags (including all 8 Wave X/Y flags)
  local v
  for v in "${OTHER_OPT_IN_FLAGS[@]}"; do
    unset "${v}" || true
  done
  export STRATA_HIP_GRAPH="0"
  export STRATA_SH_STREAM="0"
  export STRATA_GDN_MMA="0"

  for v in "${ALL_WAVE_XY_FLAGS[@]}"; do
    export "${v}=0"
  done
  for v in "${WAVE_AA_FLAGS[@]}"; do
    export "${v}=0"
  done
}

apply_arm_env() {
  local arm="$1"
  apply_base_w9_env
  local flags_str kv key val
  flags_str="$(arm_enabled_flags "${arm}")"
  if [[ -n "${flags_str}" ]]; then
    local -a kv_arr=()
    read -r -a kv_arr <<< "${flags_str}"
    for kv in "${kv_arr[@]}"; do
      [[ -n "${kv}" ]] || continue
      key="${kv%%=*}"
      val="${kv#*=}"
      export "${key}=${val}"
    done
  fi
}

build_strata_args() {
  local ple_io_mode="direct"
  [[ ${USE_FULL_RAM_PLE} -eq 1 ]] && ple_io_mode="ram"

  STRATA_ARGS=(
    --native "${MODEL_SHARD1}"
    --ple-gguf "${PLE_PATH}"
    --ple-io "${ple_io_mode}"
    --ple-row-cache "${PLE_ROW_CACHE}"
    --ple-inflight 256
    --kv "${KV_MODE}"
    --kv-grow
    --expert-cache auto
    --expert-cache-per-layer
    --vram-reserve-mib "${VRAM_RESERVE_MIB}"
    --max-context "${MAX_CTX}"
    --max-new "${GEN_TOKENS}"
    --greedy
    --stats
    --stage-timing
  )
  if [[ -n "${MTP_PACKED_PATH}" ]]; then
    STRATA_ARGS+=(--mtp "${MTP_PACKED_PATH}" --spec "${SPEC_WINDOW}")
  fi
  if [[ -n "${TOKENS_FILE}" ]]; then
    STRATA_ARGS+=(--tokens-file "${TOKENS_FILE}")
  else
    STRATA_ARGS+=(--tokens "${PROMPT_TOKENS}")
  fi
}

# --- Single Trial Runner ---
run_single_trial() {
  local candidate_arm="$1"
  local slot="$2"       # "A" (base_w9) or "B" (candidate_arm)
  local pair_idx="$3"   # 1..PAIRS

  local effective_arm="${candidate_arm}"
  [[ "${slot}" == "A" ]] && effective_arm="base_w9"

  local trial_id="${candidate_arm}__${slot}_p${pair_idx}"
  local log_file="${OUT_DIR}/logs/${trial_id}.log"
  local telem_file="${OUT_DIR}/telemetry/${trial_id}.json"
  local logits_file="${OUT_DIR}/logits_raw/${trial_id}.logits"
  local flags_str
  flags_str="$(arm_enabled_flags "${effective_arm}")"

  apply_arm_env "${effective_arm}"
  export STRATA_DUMP_FIRST_LOGITS="${logits_file}"
  build_strata_args

  if [[ ${DRY_RUN} -eq 1 ]]; then
    local env_label="${flags_str:-ALL_WAVE_XY_OFF(base_w9)}"
    echo -e "  ${C_YELLOW}[DRY-RUN]${C_RESET} pair=${pair_idx} slot=${slot} arm=${effective_arm} env=[${env_label}]"
    echo -e "    ${C_GRAY}STRATA_DUMP_FIRST_LOGITS=\"${logits_file}\" \"${STRATA_BIN}\" ${STRATA_ARGS[*]}${C_RESET}"
    return 0
  fi

  mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/telemetry" "${OUT_DIR}/logits_raw"
  rm -f "${logits_file}" "${logits_file}.0"

  echo "${candidate_arm} ${slot} ${pair_idx} ${effective_arm} ${flags_str:-base_w9}" >> "${OUT_DIR}/execution_order.log"

  local swap_before swap_after peak_swap_kib cur_swap
  local nvme_before nvme_after nvme_delta_sectors nvme_delta_bytes
  local peak_vram_bytes=0 cur_vram
  local t_start t_end wall_s rc=0

  swap_before="$(read_swap_used_kib)"
  peak_swap_kib="${swap_before}"
  nvme_before="$(read_nvme_read_sectors)"
  cur_vram="$(read_vram_used_bytes "${DGPU_VRAM_SYSFS}")"
  if [[ "${cur_vram}" =~ ^[0-9]+$ ]] && (( cur_vram > peak_vram_bytes )); then
    peak_vram_bytes="${cur_vram}"
  fi

  t_start="$(date +%s.%N)"

  timeout --signal=TERM --kill-after=15s "${ARM_TIMEOUT_S}s" \
    "${STRATA_BIN}" "${STRATA_ARGS[@]}" >"${log_file}" 2>&1 &
  local child_pid=$!
  ACTIVE_CHILD_PID="${child_pid}"

  while kill -0 "${child_pid}" 2>/dev/null; do
    cur_vram="$(read_vram_used_bytes "${DGPU_VRAM_SYSFS}")"
    if [[ "${cur_vram}" =~ ^[0-9]+$ ]] && (( cur_vram > peak_vram_bytes )); then
      peak_vram_bytes="${cur_vram}"
    fi
    cur_swap="$(read_swap_used_kib)"
    if [[ "${cur_swap}" =~ ^[0-9]+$ ]] && (( cur_swap > peak_swap_kib )); then
      peak_swap_kib="${cur_swap}"
    fi
    sleep "${SAMPLE_INTERVAL_S}"
  done

  wait "${child_pid}" || rc=$?
  ACTIVE_CHILD_PID=""
  t_end="$(date +%s.%N)"
  wall_s="$(awk -v s="${t_start}" -v e="${t_end}" 'BEGIN { printf "%.3f", (e - s) }')"

  # Final post-exit samples
  cur_vram="$(read_vram_used_bytes "${DGPU_VRAM_SYSFS}")"
  if [[ "${cur_vram}" =~ ^[0-9]+$ ]] && (( cur_vram > peak_vram_bytes )); then
    peak_vram_bytes="${cur_vram}"
  fi
  swap_after="$(read_swap_used_kib)"
  if [[ "${swap_after}" =~ ^[0-9]+$ ]] && (( swap_after > peak_swap_kib )); then
    peak_swap_kib="${swap_after}"
  fi
  nvme_after="$(read_nvme_read_sectors)"

  # Normalize STRATA_DUMP_FIRST_LOGITS suffix (.0 in serve mode)
  local actual_logits="${logits_file}"
  if [[ ! -s "${actual_logits}" && -s "${logits_file}.0" ]]; then
    mv -f "${logits_file}.0" "${actual_logits}"
  fi

  # Stage canonical logit dump for verify_kld_gate.py (first passing trial per arm)
  if [[ ${rc} -eq 0 && -s "${actual_logits}" ]]; then
    local stage_dir="${OUT_DIR}/logits/${effective_arm}"
    local stage_file="${stage_dir}/${CASE_NAME}.logits"
    mkdir -p "${stage_dir}"
    if [[ ! -s "${stage_file}" ]]; then
      cp "${actual_logits}" "${stage_file}"
    fi
    if [[ "${effective_arm}" == "base_w9" && ${RECORD_BASELINE} -eq 1 ]]; then
      mkdir -p "${FIXED_BASE_DIR}"
      local ref_file="${FIXED_BASE_DIR}/${CASE_NAME}.logits"
      if [[ ! -f "${ref_file}" ]]; then
        cp "${actual_logits}" "${ref_file}"
        echo -e "  ${C_GREEN}[Baseline Locked] Recorded fixed reference: ${ref_file}${C_RESET}"
      fi
    fi
  fi

  local peak_vram_mib="null"
  if (( peak_vram_bytes > 0 )); then
    peak_vram_mib="$(awk -v b="${peak_vram_bytes}" 'BEGIN { printf "%.1f", b / 1048576.0 }')"
  fi

  local peak_swap_mib="null" swap_delta_kib=-1 swap_zero_ok="false"
  if [[ "${peak_swap_kib}" =~ ^[0-9]+$ && "${swap_before}" =~ ^[0-9]+$ ]]; then
    peak_swap_mib="$(awk -v k="${peak_swap_kib}" 'BEGIN { printf "%.2f", k / 1024.0 }')"
    swap_delta_kib=$(( peak_swap_kib - swap_before ))
    (( swap_delta_kib < 0 )) && swap_delta_kib=0
    if (( swap_delta_kib == 0 )); then
      swap_zero_ok="true"
    fi
  fi

  local nvme_zero_ok="false"
  if [[ "${nvme_before}" =~ ^[0-9]+$ && "${nvme_after}" =~ ^[0-9]+$ ]]; then
    nvme_delta_sectors=$(( nvme_after - nvme_before ))
    (( nvme_delta_sectors < 0 )) && nvme_delta_sectors=0
    nvme_delta_bytes=$(( nvme_delta_sectors * 512 ))
    if (( nvme_delta_bytes == 0 )); then
      nvme_zero_ok="true"
    fi
  else
    nvme_delta_sectors=-1
    nvme_delta_bytes=-1
  fi

  local status_str="OK"
  [[ ${rc} -ne 0 ]] && status_str="FAIL"
  [[ ${rc} -eq 124 ]] && status_str="TIMEOUT"

  python3 - "${telem_file}" "${trial_id}" "${candidate_arm}" "${slot}" "${pair_idx}" \
    "${effective_arm}" "${flags_str}" "${status_str}" "${rc}" "${wall_s}" \
    "${peak_vram_mib}" "${peak_swap_kib}" "${peak_swap_mib}" "${swap_delta_kib}" "${swap_zero_ok}" \
    "${nvme_delta_sectors}" "${nvme_delta_bytes}" "${nvme_zero_ok}" \
    "${log_file}" "${actual_logits}" <<'PYEOF'
import json, sys
(
    telem_file, trial_id, candidate_arm, slot, pair_idx,
    effective_arm, flags_str, status_str, rc, wall_s,
    peak_vram_mib, peak_swap_kib, peak_swap_mib, swap_delta_kib, swap_zero_ok,
    nvme_delta_sectors, nvme_delta_bytes, nvme_zero_ok,
    log_file, actual_logits,
) = sys.argv[1:21]

rec = {
    "trial_id": trial_id,
    "candidate_arm": candidate_arm,
    "slot": slot,
    "pair_idx": int(pair_idx),
    "effective_arm": effective_arm,
    "flags": flags_str.split() if flags_str else [],
    "status": status_str,
    "rc": int(rc),
    "wall_s": float(wall_s),
    "peak_vram_mib": None if peak_vram_mib == "null" else float(peak_vram_mib),
    "peak_swap_used_kib": int(peak_swap_kib),
    "peak_swap_used_mib": None if peak_swap_mib == "null" else float(peak_swap_mib),
    "swap_delta_kib": int(swap_delta_kib),
    "swap_zero_ok": (swap_zero_ok == "true"),
    "nvme_read_sectors": int(nvme_delta_sectors),
    "nvme_read_bytes": int(nvme_delta_bytes),
    "nvme_zero_ok": (nvme_zero_ok == "true"),
    "log_file": log_file,
    "logits_file": actual_logits,
}
with open(telem_file, "w", encoding="utf-8") as fh:
    json.dump(rec, fh, indent=2)
    fh.write("\n")
PYEOF

  echo -e "  [${slot}${pair_idx}] arm=${effective_arm} status=${status_str} rc=${rc} wall=${wall_s}s peak_vram=${peak_vram_mib}MiB swap_zero=${swap_zero_ok} nvme_read_zero=${nvme_zero_ok}"
}

# --- Invoke tools/verify_kld_gate.py ---
run_kld_gate() {
  local baseline_dir="${OUT_DIR}/logits/base_w9"
  local baseline_source="run_base_w9"
  if [[ -d "${FIXED_BASE_DIR}" && -s "${FIXED_BASE_DIR}/${CASE_NAME}.logits" ]]; then
    baseline_dir="${FIXED_BASE_DIR}"
    baseline_source="fixed_base_w9"
  fi

  local kld_json="${OUT_DIR}/kld_gate_report.json"
  local kld_md="${OUT_DIR}/kld_gate_report.md"

  local kld_cmd=(
    python3 "${KLD_GATE_SCRIPT}"
    --baseline "${baseline_dir}"
    --gold-threshold "${KLD_GOLD_THRESHOLD}"
    --silver-threshold "${KLD_SILVER_THRESHOLD}"
    --out-json "${kld_json}"
    --out-md "${kld_md}"
  )

  local arm cand_dir cand_count=0
  for arm in "${ACTIVE_ARMS[@]}"; do
    cand_dir="${OUT_DIR}/logits/${arm}"
    if [[ ${DRY_RUN} -eq 1 || -s "${cand_dir}/${CASE_NAME}.logits" ]]; then
      kld_cmd+=(--candidate "${arm}=${cand_dir}")
      cand_count=$(( cand_count + 1 ))
    fi
  done
  if [[ ${FAIL_ON_REJECT} -eq 1 ]]; then
    kld_cmd+=(--fail-on-reject)
  fi

  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo -e "\n${C_CYAN}=== [KLD Gate Command (Dry-Run)] ===${C_RESET}"
    echo -e "  ${C_GRAY}Baseline source: ${baseline_source} (${baseline_dir})${C_RESET}"
    echo -e "  ${C_YELLOW}DRYRUN: ${kld_cmd[*]}${C_RESET}"
    return 0
  fi

  if [[ ! -s "${baseline_dir}/${CASE_NAME}.logits" || ${cand_count} -eq 0 ]]; then
    echo -e "${C_YELLOW}[KLD Gate] Missing baseline or candidate logits; skipping verify_kld_gate.py.${C_RESET}" >&2
    return 2
  fi

  echo -e "\n${C_CYAN}=== [KLD Gate] Running tools/verify_kld_gate.py (${baseline_source}) ===${C_RESET}"
  local kld_rc=0
  "${kld_cmd[@]}" || kld_rc=$?
  return "${kld_rc}"
}

# --- Aggregate Interleaved A/B/A/B Results + KLD Gate into JSON & Markdown ---
summarize_ab_results() {
  local kld_rc="$1"
  python3 - "${OUT_DIR}" "${KLD_GOLD_THRESHOLD}" "${KLD_SILVER_THRESHOLD}" "${kld_rc}" "${STRICT_NVME_ZERO}" "${ACTIVE_ARMS[*]}" <<'PYEOF'
import datetime as dt
import json
import re
import math
import statistics
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
gold_max = float(sys.argv[2])
silver_max = float(sys.argv[3])
kld_rc = int(sys.argv[4])
strict_nvme_zero = (sys.argv[5] == "1")
active_arms = sys.argv[6].split()

def parse_strata_log(txt: str):
    m_pf = re.search(
        r"^prefill\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s",
        txt, re.M
    )
    m_dec = re.search(
        r"^decode\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s",
        txt, re.M
    )
    return {
        "prefill_tokens": int(m_pf.group(1)) if m_pf else None,
        "prefill_ms": float(m_pf.group(2)) if m_pf else None,
        "prefill_tps": float(m_pf.group(3)) if m_pf else None,
        "decode_tokens": int(m_dec.group(1)) if m_dec else None,
        "decode_ms": float(m_dec.group(2)) if m_dec else None,
        "decode_tps": float(m_dec.group(3)) if m_dec else None,
    }

telem_dir = out_dir / "telemetry"
trials = []
for tf in sorted(telem_dir.glob("*.json")):
    rec = json.loads(tf.read_text(encoding="utf-8"))
    lp = Path(rec.get("log_file", ""))
    parsed = parse_strata_log(lp.read_text(encoding="utf-8", errors="replace")) if lp.exists() else {}
    rec.update(parsed)
    trials.append(rec)

kld_by_arm = {}
kld_json_path = out_dir / "kld_gate_report.json"
if kld_json_path.is_file():
    kld_report = json.loads(kld_json_path.read_text(encoding="utf-8"))
    for arm_obj in kld_report.get("arms", []):
        kld_by_arm[arm_obj["arm"]] = arm_obj

arm_summaries = []
any_kld_reject = False
any_zero_ssd_fail = False
any_exec_fail = False

for arm in active_arms:
    a_trials = [t for t in trials if t["candidate_arm"] == arm and t["slot"] == "A"]
    b_trials = [t for t in trials if t["candidate_arm"] == arm and t["slot"] == "B"]
    all_arm_trials = a_trials + b_trials

    a_dec = [t["decode_tps"] for t in a_trials if t.get("decode_tps") is not None]
    b_dec = [t["decode_tps"] for t in b_trials if t.get("decode_tps") is not None]
    a_pf = [t["prefill_tps"] for t in a_trials if t.get("prefill_tps") is not None]
    b_pf = [t["prefill_tps"] for t in b_trials if t.get("prefill_tps") is not None]

    a_dec = [float(x) for x in a_dec if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]
    b_dec = [float(x) for x in b_dec if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]
    a_pf = [float(x) for x in a_pf if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]
    b_pf = [float(x) for x in b_pf if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]
    base_dec_med = round(statistics.median(a_dec), 3) if a_dec else None
    cand_dec_med = round(statistics.median(b_dec), 3) if b_dec else None
    dec_delta_pct = (
        round(((cand_dec_med - base_dec_med) / base_dec_med) * 100.0, 2)
        if (base_dec_med is not None and base_dec_med > 0 and cand_dec_med is not None) else None
    )

    base_pf_med = round(statistics.median(a_pf), 3) if a_pf else None
    cand_pf_med = round(statistics.median(b_pf), 3) if b_pf else None
    pf_delta_pct = (
        round(((cand_pf_med - base_pf_med) / base_pf_med) * 100.0, 2)
        if (base_pf_med is not None and base_pf_med > 0 and cand_pf_med is not None) else None
    )

    vram_vals = [t["peak_vram_mib"] for t in b_trials if t.get("peak_vram_mib") is not None]
    peak_vram_mib = round(max(vram_vals), 1) if vram_vals else None

    swap_vals = [t["peak_swap_used_kib"] for t in all_arm_trials if t.get("peak_swap_used_kib") is not None]
    peak_swap_kib = max(swap_vals) if swap_vals else -1
    swap_zero_ok = bool(all_arm_trials) and all(t.get("swap_zero_ok") is True for t in all_arm_trials)

    nvme_vals = [t["nvme_read_bytes"] for t in all_arm_trials if t.get("nvme_read_bytes") is not None]
    max_nvme_bytes = max(nvme_vals) if nvme_vals else -1
    nvme_zero_ok = bool(all_arm_trials) and all(t.get("nvme_zero_ok") is True for t in all_arm_trials)

    exec_ok = bool(all_arm_trials) and all(t.get("rc") == 0 for t in all_arm_trials)

    kinfo = kld_by_arm.get(arm)
    kld_mean = round(float(kinfo["kl_mean"]), 6) if kinfo is not None else None
    kld_max = round(float(kinfo["kl_max"]), 6) if kinfo is not None else None
    top1_agree = round(float(kinfo["top1_agreement"]), 4) if kinfo is not None else None
    kld_grade = kinfo["grade"] if kinfo is not None else "MISSING"

    nvme_gate_fail = (strict_nvme_zero and not nvme_zero_ok)
    if kld_grade == "REJECT":
        any_kld_reject = True
    if not swap_zero_ok or nvme_gate_fail:
        any_zero_ssd_fail = True
    if not exec_ok:
        any_exec_fail = True

    if not exec_ok:
        verdict = "FAIL_EXEC"
    elif kld_grade == "REJECT":
        verdict = "REJECT_KLD"
    elif not swap_zero_ok or nvme_gate_fail:
        verdict = "FAIL_ZERO_SSD"
    elif kld_grade in ("GOLD", "SILVER"):
        verdict = f"PASS_{kld_grade}"
    else:
        verdict = "INCOMPLETE"

    flags = b_trials[0].get("flags", []) if b_trials else []
    arm_summaries.append({
        "arm": arm,
        "flags": flags,
        "pairs_completed": min(len(a_trials), len(b_trials)),
        "base_decode_tps": base_dec_med,
        "cand_decode_tps": cand_dec_med,
        "decode_delta_pct": dec_delta_pct,
        "base_prefill_tps": base_pf_med,
        "cand_prefill_tps": cand_pf_med,
        "prefill_delta_pct": pf_delta_pct,
        "peak_vram_mib": peak_vram_mib,
        "peak_swap_used_kib": peak_swap_kib,
        "swap_zero_ok": swap_zero_ok,
        "nvme_read_bytes_max": max_nvme_bytes,
        "nvme_zero_ok": nvme_zero_ok,
        "kld_mean": kld_mean,
        "kld_max": kld_max,
        "top1_agreement": top1_agree,
        "kld_grade": kld_grade,
        "verdict": verdict,
    })

summary = {
    "schema_version": "1.0.0",
    "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    "target_stack": "Ubuntu 24.04.5 + ROCm 10.2.0 + RX 7800 XT (gfx1101)",
    "protocol": "interleaved_ABAB",
    "thresholds": {
        "kld_gold_max": gold_max,
        "kld_silver_max": silver_max,
        "swap_delta_kib_max": 0,
        "strict_nvme_zero": strict_nvme_zero,
        "nvme_read_bytes_max": 0 if strict_nvme_zero else None,
    },
    "gate": {
        "kld_gate_rc": kld_rc,
        "any_kld_reject": any_kld_reject,
        "any_zero_ssd_fail": any_zero_ssd_fail,
        "any_exec_fail": any_exec_fail,
        "all_passed": (not any_kld_reject and not any_zero_ssd_fail and not any_exec_fail and kld_rc == 0),
    },
    "arms": arm_summaries,
    "trials": trials,
}

summary_json_path = out_dir / "wave_xy_ab_summary.json"
summary_json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

def fmt(val, suffix=""):
    if val is None:
        return "N/A"
    return f"{val}{suffix}"

def fmt_delta(val):
    if val is None:
        return "N/A"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.2f}%"

lines = [
    "# Wave X/Y Interleaved A/B/A/B Benchmark Summary (RX 7800 XT / ROCm 10.2.0)",
    "",
    f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
    f"- **KLD Gate**: `GOLD <= {gold_max}` | `SILVER <= {silver_max}` | `REJECT > {silver_max}` (via `tools/verify_kld_gate.py`)",
    f"- **Zero-SSD Invariants**: `SwapUsed delta == 0` (strict NVMe read == 0 gate: `{'ON' if strict_nvme_zero else 'OFF (logged only; full-process /proc/diskstats includes startup model/PLE load)'}`)",
    "",
    "| Arm | Base Dec (tok/s) | Cand Dec (tok/s) | Dec Δ | Base PF (tok/s) | Cand PF (tok/s) | PF Δ | Peak VRAM (MiB) | SwapUsed==0 | NVMeRead==0 | KLD Mean | KLD Grade | Verdict |",
    "|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|:---:|:---:|",
]

for row in arm_summaries:
    kld_str = f"{row['kld_mean']:.6f}" if row["kld_mean"] is not None else "N/A"
    lines.append(
        f"| `{row['arm']}` | {fmt(row['base_decode_tps'])} | {fmt(row['cand_decode_tps'])} | "
        f"{fmt_delta(row['decode_delta_pct'])} | {fmt(row['base_prefill_tps'])} | {fmt(row['cand_prefill_tps'])} | "
        f"{fmt_delta(row['prefill_delta_pct'])} | {fmt(row['peak_vram_mib'])} | "
        f"{'PASS' if row['swap_zero_ok'] else 'FAIL'} | {'PASS' if row['nvme_zero_ok'] else 'FAIL'} | "
        f"{kld_str} | **{row['kld_grade']}** | `{row['verdict']}` |"
    )

md_text = "\n".join(lines) + "\n"
summary_md_path = out_dir / "wave_xy_ab_summary.md"
summary_md_path.write_text(md_text, encoding="utf-8")
print("\n" + md_text)
PYEOF
}

# --- Pick an executable temporary directory (handles noexec /tmp containers) ---
mk_exec_tempdir() {
  local base cand probe
  for base in "/dev/shm" "${TMPDIR:-/tmp}" "/var/tmp" "${HOME:-/tmp}/.cache" "${REPO_ROOT}"; do
    [[ -n "${base}" ]] || continue
    mkdir -p "${base}" 2>/dev/null || continue
    cand="$(mktemp -d "${base}/bench_wave_xy_selftest.XXXXXX" 2>/dev/null || true)"
    [[ -n "${cand}" && -d "${cand}" ]] || continue
    probe="${cand}/.exec_probe"
    printf '#!/bin/sh\nexit 0\n' > "${probe}"
    chmod +x "${probe}" 2>/dev/null || true
    if [[ -x "${probe}" ]] && "${probe}" 2>/dev/null; then
      rm -f "${probe}"
      echo "${cand}"
      return 0
    fi
    rm -rf "${cand}"
  done
  die "Could not find a writable, executable temp directory for --self-test."
}

# --- Built-In Self-Test (--self-test) ---
run_self_test() {
  echo -e "${C_CYAN}=== [Self-Test] BENCH-WAVE-XY-AB-LINUX.sh ===${C_RESET}"
  local tmp_root
  tmp_root="$(mk_exec_tempdir)"
  SELF_TEST_TMP_ROOT="${tmp_root}"

  local checks_passed=0 checks_total=0
  record_check() {
    local name="$1" ok="$2" detail="$3"
    checks_total=$(( checks_total + 1 ))
    if [[ "${ok}" -eq 1 ]]; then
      checks_passed=$(( checks_passed + 1 ))
      echo -e "  ${C_GREEN}[PASS]${C_RESET} ${name}: ${detail}"
    else
      echo -e "  ${C_RED}[FAIL]${C_RESET} ${name}: ${detail}" >&2
    fi
  }

  # 1. Verify tools/verify_kld_gate.py --self-test passes
  local kld_st_rc=0 ok=0
  python3 "${KLD_GATE_SCRIPT}" --self-test >/dev/null 2>&1 || kld_st_rc=$?
  [[ ${kld_st_rc} -eq 0 ]] && ok=1
  record_check "verify_kld_gate_self_test" "${ok}" "rc=${kld_st_rc}"

  # 2. Prepare synthetic mock strata binary + mock hardware telemetry files
  local mock_bin="${tmp_root}/mock_strata"
  local mock_model="${tmp_root}/model.gguf"
  local mock_ple="${tmp_root}/ple.gguf"
  local mock_vram="${tmp_root}/mem_info_vram_used"
  local mock_meminfo="${tmp_root}/meminfo_ok"
  local mock_meminfo_swap="${tmp_root}/meminfo_swap_fail"
  local mock_diskstats="${tmp_root}/diskstats_ok"
  local mock_diskstats_nvme="${tmp_root}/diskstats_nvme_fail"
  local env_trace="${tmp_root}/env_trace.jsonl"

  printf "mock-gguf\n" > "${mock_model}"
  printf "mock-ple\n" > "${mock_ple}"
  # 14800 MiB = 15518924800 bytes
  printf "15518924800\n" > "${mock_vram}"

  cat > "${mock_meminfo}" <<'EOF'
MemTotal:       32874496 kB
MemFree:        12000000 kB
MemAvailable:   24000000 kB
SwapTotal:       8388608 kB
SwapFree:        8388608 kB
EOF

  cat > "${mock_meminfo_swap}" <<'EOF'
MemTotal:       32874496 kB
MemFree:        12000000 kB
MemAvailable:   24000000 kB
SwapTotal:       8388608 kB
SwapFree:        8380416 kB
EOF

  cat > "${mock_diskstats}" <<'EOF'
 259       0 nvme0n1 100 0 1000 50 20 0 400 10 0 20 60
 259       1 nvme0n1p1 100 0 1000 50 20 0 400 10 0 20 60
EOF

  cp "${mock_diskstats}" "${mock_diskstats_nvme}"

  cat > "${mock_bin}" <<'PYEOF'
#!/usr/bin/env python3
import json
import os
import struct

FLAGS = [
    "STRATA_ROUTE_WIN",
    "STRATA_QSA_ROWS",
    "STRATA_MTP_HIP_PRIO",
    "STRATA_ATTN_PRE75",
    "STRATA_Q4_HC_WAVE32_FUSE",
    "STRATA_Q4_MIXERS_WAVE32",
    "STRATA_Q4_MTP_WAVE32",
    "STRATA_RDNA3_Q6K_HEAD_W32",
]

AA_FLAGS = [
    "STRATA_SCORES_DX_NQ16",
    "STRATA_QSA_PATTN_W32",
    "STRATA_QSA_DECODE_PERMLANE",
    "STRATA_RDNA3_WMMA_SWIZZLE",
    "STRATA_GDN_VGPR_VERIFY",
    "STRATA_GDN_REPLAY_SSM",
    "STRATA_Q4_BF16_ROUTER",
    "STRATA_Q4_ELASTIC_MTP",
    "STRATA_SYSFS_VRAM_ACCOUNTING",
    "STRATA_MOE_SHEXP_EARLY",
    "STRATA_PLE_PREFETCH_OVERLAP",
    "STRATA_PLE_PREFETCH_LOOKAHEAD",
]

env_state = {k: os.environ.get(k, "<UNSET>") for k in FLAGS}
aa_env_state = {k: os.environ.get(k, "<UNSET>") for k in AA_FLAGS}
trace_path = os.environ.get("MOCK_ENV_TRACE")
if trace_path:
    with open(trace_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(env_state) + "\n")
aa_trace_path = os.environ.get("MOCK_AA_ENV_TRACE")
if aa_trace_path:
    with open(aa_trace_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(aa_env_state) + "\n")

nvme_bump_file = os.environ.get("MOCK_BUMP_DISKSTATS")
if nvme_bump_file and os.environ.get("STRATA_ROUTE_WIN") == "1":
    with open(nvme_bump_file, "w", encoding="utf-8") as fh:
        fh.write(" 259       0 nvme0n1 108 0 1064 55 20 0 400 10 0 22 65\n")
        fh.write(" 259       1 nvme0n1p1 108 0 1064 55 20 0 400 10 0 22 65\n")

swap_bump_file = os.environ.get("MOCK_BUMP_MEMINFO")
if swap_bump_file and os.environ.get("STRATA_ROUTE_WIN") == "1":
    with open(swap_bump_file, "w", encoding="utf-8") as fh:
        fh.write("MemTotal:       32874496 kB\nMemFree:        12000000 kB\nMemAvailable:   24000000 kB\nSwapTotal:       8388608 kB\nSwapFree:        8380416 kB\n")

xy_active = sum(1 for k in FLAGS if env_state[k] == "1")
aa_active = sum(1 for k in AA_FLAGS if aa_env_state[k] not in ("0", "<UNSET>", ""))
active_count = xy_active + aa_active
decode_tps = 40.0 + active_count * 1.5
prefill_tps = 650.0 + active_count * 12.0
print(f"prefill 512 tokens in {512000.0/prefill_tps:.2f} ms -> {prefill_tps:.2f} tok/s (time to first token {512000.0/prefill_tps:.2f} ms)")
print(f"decode 128 tokens in {128000.0/decode_tps:.2f} ms -> {decode_tps:.2f} tok/s")

logits_path = os.environ.get("STRATA_DUMP_FIRST_LOGITS")
if logits_path:
    n_vocab, n_rows = 32, 2
    base_row = [5.0 if i == 0 else (2.5 if i == 1 else -1.0 + 0.05 * i) for i in range(n_vocab)]
    row = list(base_row)
    mode = os.environ.get("MOCK_KLD_MODE", "normal")
    if mode == "reject" and active_count > 0:
        row[0], row[1] = base_row[1], base_row[0]
    elif active_count == 8:
        row[0] = base_row[0] - 0.10
        row[1] = base_row[1] + 0.08
    elif active_count > 0:
        row[0] = base_row[0] - 0.005

    os.makedirs(os.path.dirname(logits_path), exist_ok=True)
    with open(logits_path, "wb") as fh:
        fh.write(struct.pack("<ii", n_vocab, n_rows))
        for _ in range(n_rows):
            fh.write(struct.pack(f"<{n_vocab}f", *row))
PYEOF
  chmod +x "${mock_bin}"

  # 3. Positive End-to-End Interleaved A/B/A/B Run (GOLD + SILVER, SwapUsed==0, NVMeRead==0)
  local out_pos="${tmp_root}/out_pos"
  local pos_rc=0
  MOCK_ENV_TRACE="${env_trace}" \
  WAVE_XY_VRAM_SYSFS_OVERRIDE="${mock_vram}" \
  WAVE_XY_MEMINFO_OVERRIDE="${mock_meminfo}" \
  WAVE_XY_DISKSTATS_OVERRIDE="${mock_diskstats}" \
    bash "${SCRIPT_PATH}" \
      --strata-bin "${mock_bin}" \
      --model-shard1 "${mock_model}" \
      --ple-path "${mock_ple}" \
      --arms "wx_route_win,wy_q4_hc_w32_fuse,wave_xy_all" \
      --pairs 2 \
      --cooldown 0 \
      --sample-interval 0.02 \
      --fixed-base-dir "${tmp_root}/empty_base" \
      --out-dir "${out_pos}" >/dev/null 2>&1 || pos_rc=$?
  ok=0; [[ ${pos_rc} -eq 0 ]] && ok=1
  record_check "e2e_positive_run_rc" "${ok}" "rc=${pos_rc}"

  # 4. Validate exact A/B/A/B interleaving order, flag isolation, telemetry, and KLD grades
  local audit_out="" audit_rc=0
  audit_out="$(python3 - "${out_pos}" "${env_trace}" <<'PYEOF'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
env_trace = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()]
order_lines = [line.split()[:4] for line in (out_dir / "execution_order.log").read_text().splitlines() if line.strip()]
summary = json.loads((out_dir / "wave_xy_ab_summary.json").read_text())

expected_order = [
    ["wx_route_win", "A", "1", "base_w9"],
    ["wx_route_win", "B", "1", "wx_route_win"],
    ["wx_route_win", "A", "2", "base_w9"],
    ["wx_route_win", "B", "2", "wx_route_win"],
    ["wy_q4_hc_w32_fuse", "A", "1", "base_w9"],
    ["wy_q4_hc_w32_fuse", "B", "1", "wy_q4_hc_w32_fuse"],
    ["wy_q4_hc_w32_fuse", "A", "2", "base_w9"],
    ["wy_q4_hc_w32_fuse", "B", "2", "wy_q4_hc_w32_fuse"],
    ["wave_xy_all", "A", "1", "base_w9"],
    ["wave_xy_all", "B", "1", "wave_xy_all"],
    ["wave_xy_all", "A", "2", "base_w9"],
    ["wave_xy_all", "B", "2", "wave_xy_all"],
]
assert order_lines == expected_order, f"order mismatch: {order_lines}"
assert len(env_trace) == 12, f"env trace len={len(env_trace)}"

for idx in (0, 2, 4, 6, 8, 10):
    assert all(v == "0" for v in env_trace[idx].values()), f"base_w9 dirty at {idx}: {env_trace[idx]}"

for idx in (1, 3):
    assert env_trace[idx]["STRATA_ROUTE_WIN"] == "1"
    assert sum(1 for v in env_trace[idx].values() if v == "1") == 1

for idx in (5, 7):
    assert env_trace[idx]["STRATA_Q4_HC_WAVE32_FUSE"] == "1"
    assert sum(1 for v in env_trace[idx].values() if v == "1") == 1

for idx in (9, 11):
    assert all(v == "1" for v in env_trace[idx].values()), f"wave_xy_all incomplete: {env_trace[idx]}"

by_arm = {a["arm"]: a for a in summary["arms"]}
assert summary["gate"]["all_passed"] is True
assert by_arm["wx_route_win"]["kld_grade"] == "GOLD"
assert by_arm["wy_q4_hc_w32_fuse"]["kld_grade"] == "GOLD"
assert by_arm["wave_xy_all"]["kld_grade"] == "SILVER"
for name, a in by_arm.items():
    assert a["base_decode_tps"] == 40.0, f"{name} base_dec={a['base_decode_tps']}"
    assert a["cand_decode_tps"] > 40.0, f"{name} cand_dec={a['cand_decode_tps']}"
    assert a["base_prefill_tps"] == 650.0, f"{name} base_pf={a['base_prefill_tps']}"
    assert a["cand_prefill_tps"] > 650.0, f"{name} cand_pf={a['cand_prefill_tps']}"
    assert a["peak_vram_mib"] == 14800.0, f"{name} vram={a['peak_vram_mib']}"
    assert a["swap_zero_ok"] is True, f"{name} swap_zero_ok"
    assert a["nvme_zero_ok"] is True, f"{name} nvme_zero_ok"

assert (out_dir / "wave_xy_ab_summary.md").is_file()
assert (out_dir / "kld_gate_report.json").is_file()
print("12 interleaved trials, flag isolation, VRAM=14800MiB, Swap==0, NVMe==0, KLD=[GOLD,GOLD,SILVER]")
PYEOF
  )" || audit_rc=$?
  ok=0; [[ ${audit_rc} -eq 0 ]] && ok=1
  record_check "interleaving_telemetry_and_kld_grades" "${ok}" "${audit_out:-audit failed}"

  # 5. Negative Test 1: KLD REJECT (> 0.005) must fail gate with non-zero rc
  local out_rej="${tmp_root}/out_reject"
  local rej_rc=0
  MOCK_KLD_MODE="reject" \
  WAVE_XY_VRAM_SYSFS_OVERRIDE="${mock_vram}" \
  WAVE_XY_MEMINFO_OVERRIDE="${mock_meminfo}" \
  WAVE_XY_DISKSTATS_OVERRIDE="${mock_diskstats}" \
    bash "${SCRIPT_PATH}" \
      --strata-bin "${mock_bin}" \
      --model-shard1 "${mock_model}" \
      --ple-path "${mock_ple}" \
      --arms "wx_route_win" \
      --pairs 1 \
      --cooldown 0 \
      --sample-interval 0.02 \
      --fixed-base-dir "${tmp_root}/empty_base" \
      --out-dir "${out_rej}" >/dev/null 2>&1 || rej_rc=$?
  local rej_grade=""
  rej_grade="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1], encoding="utf-8")); print(d["arms"][0]["kld_grade"])' "${out_rej}/wave_xy_ab_summary.json" 2>/dev/null || echo "ERR")"
  ok=0; [[ ${rej_rc} -ne 0 && "${rej_grade}" == "REJECT" ]] && ok=1
  record_check "kld_reject_gate_enforced" "${ok}" "rc=${rej_rc}, grade=${rej_grade}"

  # 6. Negative Test 2: SwapUsed delta > 0 during trial must fail Zero-SSD gate
  cp "${mock_meminfo}" "${mock_meminfo_swap}"
  local out_swap="${tmp_root}/out_swap"
  local swap_rc=0
  MOCK_BUMP_MEMINFO="${mock_meminfo_swap}" \
  WAVE_XY_VRAM_SYSFS_OVERRIDE="${mock_vram}" \
  WAVE_XY_MEMINFO_OVERRIDE="${mock_meminfo_swap}" \
  WAVE_XY_DISKSTATS_OVERRIDE="${mock_diskstats}" \
    bash "${SCRIPT_PATH}" \
      --strata-bin "${mock_bin}" \
      --model-shard1 "${mock_model}" \
      --ple-path "${mock_ple}" \
      --arms "wx_route_win" \
      --pairs 1 \
      --cooldown 0 \
      --sample-interval 0.02 \
      --fixed-base-dir "${tmp_root}/empty_base" \
      --out-dir "${out_swap}" >/dev/null 2>&1 || swap_rc=$?
  local swap_ok=""
  swap_ok="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1], encoding="utf-8")); print(d["arms"][0]["swap_zero_ok"])' "${out_swap}/wave_xy_ab_summary.json" 2>/dev/null || echo "ERR")"
  ok=0; [[ ${swap_rc} -ne 0 && "${swap_ok}" == "False" ]] && ok=1
  record_check "swap_nonzero_detected" "${ok}" "rc=${swap_rc}, swap_zero_ok=${swap_ok}"

  # 7. Negative Test 3: NVMe read > 0 must fail Zero-SSD gate under --strict-nvme-zero
  local out_nvme="${tmp_root}/out_nvme"
  local nvme_rc=0
  MOCK_BUMP_DISKSTATS="${mock_diskstats_nvme}" \
  WAVE_XY_VRAM_SYSFS_OVERRIDE="${mock_vram}" \
  WAVE_XY_MEMINFO_OVERRIDE="${mock_meminfo}" \
  WAVE_XY_DISKSTATS_OVERRIDE="${mock_diskstats_nvme}" \
    bash "${SCRIPT_PATH}" \
      --strata-bin "${mock_bin}" \
      --model-shard1 "${mock_model}" \
      --ple-path "${mock_ple}" \
      --arms "wx_route_win" \
      --pairs 1 \
      --cooldown 0 \
      --sample-interval 0.02 \
      --strict-nvme-zero \
      --fixed-base-dir "${tmp_root}/empty_base" \
      --out-dir "${out_nvme}" >/dev/null 2>&1 || nvme_rc=$?
  local nvme_ok="" nvme_bytes=""
  nvme_ok="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1], encoding="utf-8")); print(d["arms"][0]["nvme_zero_ok"])' "${out_nvme}/wave_xy_ab_summary.json" 2>/dev/null || echo "ERR")"
  nvme_bytes="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1], encoding="utf-8")); print(d["arms"][0]["nvme_read_bytes_max"])' "${out_nvme}/wave_xy_ab_summary.json" 2>/dev/null || echo "-1")"
  ok=0; [[ ${nvme_rc} -ne 0 && "${nvme_ok}" == "False" && "${nvme_bytes}" == "32768" ]] && ok=1
  record_check "nvme_read_nonzero_detected" "${ok}" "rc=${nvme_rc}, nvme_zero_ok=${nvme_ok}, nvme_read_bytes=${nvme_bytes}"

  # 8. Wave AA Arms: verify all 5 Wave AA arms + strict base_w9 Wave AA=0 isolation
  local out_waa="${tmp_root}/out_waa"
  local aa_trace="${tmp_root}/aa_env_trace.jsonl"
  local waa_rc=0
  MOCK_AA_ENV_TRACE="${aa_trace}" \
  WAVE_XY_VRAM_SYSFS_OVERRIDE="${mock_vram}" \
  WAVE_XY_MEMINFO_OVERRIDE="${mock_meminfo}" \
  WAVE_XY_DISKSTATS_OVERRIDE="${mock_diskstats}" \
    bash "${SCRIPT_PATH}" \
      --strata-bin "${mock_bin}" \
      --model-shard1 "${mock_model}" \
      --ple-path "${mock_ple}" \
      --arms "waa_qsa_nq16,waa_wmma_swizzle,waa_gdn_vgpr,waa_q4_vram_pack,waa_hybrid_overlap" \
      --pairs 1 \
      --cooldown 0 \
      --sample-interval 0.02 \
      --fixed-base-dir "${tmp_root}/empty_base" \
      --out-dir "${out_waa}" >/dev/null 2>&1 || waa_rc=$?
  local waa_audit="" waa_audit_rc=0
  waa_audit="$(python3 - "${out_waa}" "${aa_trace}" <<'PYEOF'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
aa_trace = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()]
summary = json.loads((out_dir / "wave_xy_ab_summary.json").read_text())
assert len(aa_trace) == 10, f"expected 10 trials, got {len(aa_trace)}"
for idx in (0, 2, 4, 6, 8):
    assert all(v == "0" for v in aa_trace[idx].values()), f"base_w9 Wave AA dirty at {idx}: {aa_trace[idx]}"
expected_b = [
    {"STRATA_SCORES_DX_NQ16": "1", "STRATA_QSA_PATTN_W32": "1", "STRATA_QSA_DECODE_PERMLANE": "1"},
    {"STRATA_RDNA3_WMMA_SWIZZLE": "1"},
    {"STRATA_GDN_VGPR_VERIFY": "1", "STRATA_GDN_REPLAY_SSM": "1"},
    {"STRATA_Q4_BF16_ROUTER": "1", "STRATA_Q4_ELASTIC_MTP": "1", "STRATA_SYSFS_VRAM_ACCOUNTING": "1"},
    {"STRATA_MOE_SHEXP_EARLY": "1", "STRATA_PLE_PREFETCH_OVERLAP": "1", "STRATA_PLE_PREFETCH_LOOKAHEAD": "8"},
]
for i, exp in enumerate(expected_b):
    st = aa_trace[2 * i + 1]
    for k, v in st.items():
        want = exp.get(k, "0")
        assert v == want, f"arm {i} key {k}: got {v}, want {want}"
assert summary["gate"]["all_passed"] is True
print("5 Wave AA arms, base_w9 all-0 isolation, KLD=GOLD")
PYEOF
  )" || waa_audit_rc=$?
  ok=0; [[ ${waa_rc} -eq 0 && ${waa_audit_rc} -eq 0 ]] && ok=1
  record_check "wave_aa_arms_isolation_and_kld" "${ok}" "rc=${waa_rc}, ${waa_audit:-audit failed}"

  echo -e "\n[self-test] Summary: ${checks_passed}/${checks_total} checks passed."
  if [[ ${checks_passed} -eq ${checks_total} ]]; then
    return 0
  fi
  return 1
}

# ==============================================================================
# Main Entrypoint
# ==============================================================================

if [[ ${SELF_TEST} -eq 1 ]]; then
  run_self_test
  exit $?
fi

[[ "${PAIRS}" =~ ^[1-9][0-9]*$ ]] || die "--pairs must be a positive integer (got '${PAIRS}')"
[[ -f "${KLD_GATE_SCRIPT}" ]] || die "Missing KLD gate script: ${KLD_GATE_SCRIPT}"

resolve_arms

if [[ -z "${STRATA_BIN}" ]]; then
  if [[ -x "${BUILD_DIR}/strata" ]]; then
    STRATA_BIN="${BUILD_DIR}/strata"
  elif [[ -x "${BUILD_DIR}/strata_generate" ]]; then
    STRATA_BIN="${BUILD_DIR}/strata_generate"
  else
    STRATA_BIN="${BUILD_DIR}/strata"
  fi
fi

DGPU_VRAM_SYSFS="$(discover_dgpu_vram_sysfs)"
INIT_SWAP_KIB="$(read_swap_used_kib)"
NVME_DEVS="$(list_nvme_devices)"

echo -e "${C_CYAN}=== [BENCH-WAVE-XY-AB-LINUX] Ubuntu 24.04.5 + ROCm 10.2.0 + RX 7800 XT ===${C_RESET}"
echo -e "  ${C_GRAY}Binary      : ${STRATA_BIN}${C_RESET}"
echo -e "  ${C_GRAY}Model       : ${MODEL_SHARD1}${C_RESET}"
echo -e "  ${C_GRAY}PLE         : ${PLE_PATH}${C_RESET}"
echo -e "  ${C_GRAY}Out Dir     : ${OUT_DIR}${C_RESET}"
echo -e "  ${C_GRAY}Fixed Base  : ${FIXED_BASE_DIR}${C_RESET}"
echo -e "  ${C_GRAY}Protocol    : Interleaved A/B x ${PAIRS} pairs (A/B/A/B when pairs=2)${C_RESET}"
echo -e "  ${C_GRAY}Arms (${#ACTIVE_ARMS[@]})    : ${ACTIVE_ARMS[*]}${C_RESET}"
echo -e "  ${C_GRAY}VRAM sysfs  : ${DGPU_VRAM_SYSFS:-not-detected (rocm-smi fallback)}${C_RESET}"
echo -e "  ${C_GRAY}SwapUsed    : ${INIT_SWAP_KIB} KiB (gate: == 0)${C_RESET}"
echo -e "  ${C_GRAY}NVMe devs   : ${NVME_DEVS} (gate: read delta == 0)${C_RESET}"
echo -e "  ${C_GRAY}KLD Gate    : tools/verify_kld_gate.py (GOLD <= ${KLD_GOLD_THRESHOLD}, SILVER <= ${KLD_SILVER_THRESHOLD}, REJECT > ${KLD_SILVER_THRESHOLD})${C_RESET}"

if [[ ${DRY_RUN} -eq 0 ]]; then
  [[ "$(uname -s)" == "Linux" ]] || die "Bare-metal Linux ROCm required."
  [[ -x "${STRATA_BIN}" ]]       || die "Missing executable strata binary: ${STRATA_BIN}"
  [[ -f "${MODEL_SHARD1}" ]]     || die "Missing model shard 1: ${MODEL_SHARD1}"
  [[ -f "${PLE_PATH}" ]]         || die "Missing PLE table: ${PLE_PATH}"
  mkdir -p "${OUT_DIR}"
  : > "${OUT_DIR}/execution_order.log"
fi

# --- Execute Interleaved A/B/A/B Matrix ---
for arm in "${ACTIVE_ARMS[@]}"; do
  echo -e "\n${C_CYAN}--- Arm: ${arm} vs base_w9 (interleaved A/B x ${PAIRS}) ---${C_RESET}"
  for (( p = 1; p <= PAIRS; p++ )); do
    run_single_trial "${arm}" "A" "${p}"
    if [[ ${DRY_RUN} -eq 0 && ${COOLDOWN_S} -gt 0 ]]; then sleep "${COOLDOWN_S}"; fi
    run_single_trial "${arm}" "B" "${p}"
    if [[ ${DRY_RUN} -eq 0 && ${COOLDOWN_S} -gt 0 ]]; then sleep "${COOLDOWN_S}"; fi
  done
done

# --- Run Fixed-Baseline KLD Gate ---
KLD_RC=0
run_kld_gate || KLD_RC=$?

if [[ ${DRY_RUN} -eq 1 ]]; then
  echo -e "\n${C_GREEN}[DRY-RUN] Complete: $(( ${#ACTIVE_ARMS[@]} * PAIRS * 2 )) interleaved trials planned across ${#ACTIVE_ARMS[@]} arms.${C_RESET}"
  exit 0
fi

# --- Summarize Results & Enforce Gates ---
summarize_ab_results "${KLD_RC}"

FINAL_RC=0
if [[ ${FAIL_ON_REJECT} -eq 1 && ${KLD_RC} -ne 0 ]]; then
  echo -e "${C_RED}[GATE FAIL] KLD gate failed (verify_kld_gate.py rc=${KLD_RC}; REJECT > ${KLD_SILVER_THRESHOLD}).${C_RESET}" >&2
  FINAL_RC=1
fi

if [[ ${FAIL_ON_ZERO_SSD} -eq 1 ]]; then
  ZERO_SSD_OK="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1], encoding="utf-8")); print("0" if d["gate"]["any_zero_ssd_fail"] else "1")' "${OUT_DIR}/wave_xy_ab_summary.json")"
  if [[ "${ZERO_SSD_OK}" != "1" ]]; then
    echo -e "${C_RED}[GATE FAIL] Zero-SSD invariant violated (SwapUsed != 0 or NVMe read != 0).${C_RESET}" >&2
    FINAL_RC=1
  fi
fi

EXEC_OK="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1], encoding="utf-8")); print("0" if d["gate"]["any_exec_fail"] else "1")' "${OUT_DIR}/wave_xy_ab_summary.json")"
if [[ "${EXEC_OK}" != "1" ]]; then
  echo -e "${C_RED}[GATE FAIL] One or more benchmark trials exited non-zero.${C_RESET}" >&2
  FINAL_RC=1
fi

exit "${FINAL_RC}"
