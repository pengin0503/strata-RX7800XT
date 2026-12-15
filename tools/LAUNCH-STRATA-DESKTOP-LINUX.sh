#!/usr/bin/env bash
# ==============================================================================
# Strata Linux Launcher (Desktop UI: Electron/Node Host + Drawer & CLI Server)
# Target OS : Ubuntu 24.04.5 LTS + ROCm 10.2
#             (Installed directly via apt: amdrocm10.2-gfx1101,
#              amdrocm-core-sdk10.2-gfx1101; amdgpu-install is NOT supported)
# Target GPU: AMD Radeon RX 7800 XT (gfx1101, PCI 1002:747e)
#             + Ryzen 7 9700X iGPU (strictly excluded via GPU pinning)
# Profiles  : Strictly separated OS numeric profiles (never merged with Windows)
#             - linux_rocm_display  : 15360 MiB (15.00 GiB, dGPU display output)
#             - linux_rocm_headless : 15872 MiB (15.50 GiB, dGPU headless / iGPU output)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Defaults (safe by default: --dry-run enabled)
DRY_RUN=1
CHECK_ONLY=0
MODE="desktop"
HIP_GRAPH=1
MODELS_DIR="/mnt/win_k/Models"
STRATA_HOST="${STRATA_HOST:-127.0.0.1}"
STRATA_PORT="${STRATA_PORT:-8080}"

# Test/mock hooks for hardware-free verification
MOCK_ROCMINFO=""
MOCK_DRM_ROOT=""
MOCK_KFD_ROOT=""
MOCK_SWAPPINESS_FILE=""
MOCK_PROC_MOUNTS=""
MOCK_MEMLOCK=""

# Runtime state populated during detection/preflight
DETECTED_GPU_INDEX=""
DETECTED_GPU_SOURCE=""
DETECTED_GPU_AGENT=""
DETECTED_DRM_CARD=""
DETECTED_CONNECTED_OUTPUTS=""
PREFLIGHT_FAILS=0
PREFLIGHT_WARNS=0
ELECTRON_FLAGS=()
LAUNCH_CMD=()

usage() {
  cat <<'EOF'
Usage: LAUNCH-STRATA-DESKTOP-LINUX.sh [OPTIONS]

Safe Linux launcher for pengin0503/Strata Desktop UI (Electron / Node Host + Drawer)
and CLI server on Ubuntu 24.04.5 LTS + ROCm 10.2 (RX 7800 XT / gfx1101).

Options:
  --dry-run                    Print resolved environment and command only (default)
  --execute, --run             Actually launch the target process (disables --dry-run)
  --check-only                 Run preflight audit only and exit (0=OK/WARN, 1=FAIL)
  --mode <desktop|cli>         Launch mode: desktop (default) or cli
  --hip-graph                  Enable Linux HIP Graph (STRATA_HIP_GRAPH=1; default: 1)
  --no-hip-graph               Explicitly disable HIP Graph (STRATA_HIP_GRAPH=0)
  --models-dir <path>          Path to read-only models directory (default: /mnt/win_k/Models)
  --host <addr>                CLI server bind host (default: 127.0.0.1)
  --port <port>                CLI server bind port (default: 8080)
  --repo-root <path>           Override Strata repository root directory

Hardware-free testing options:
  --mock-rocminfo <file>       Use a mock rocminfo output file
  --mock-drm-root <dir>        Use a mock /sys/class/drm directory
  --mock-kfd-root <dir>        Use a mock /sys/class/kfd/kfd/topology/nodes directory
  --mock-swappiness-file <f>   Use a mock /proc/sys/vm/swappiness file
  --mock-proc-mounts <file>    Use a mock /proc/mounts file
  --mock-memlock <val>         Use a mock ulimit -l value (e.g., unlimited or 16777216)

  -h, --help                   Show this help message
EOF
}

die() {
  printf '[ERROR] %s\n' "$*" >&2
  exit 2
}

log_pass() {
  printf '[PASS] %s\n' "$*"
}

log_warn() {
  PREFLIGHT_WARNS=$((PREFLIGHT_WARNS + 1))
  printf '[WARN] %s\n' "$*"
}

log_fail() {
  PREFLIGHT_FAILS=$((PREFLIGHT_FAILS + 1))
  printf '[FAIL] %s\n' "$*" >&2
}

require_arg() {
  local opt="$1"
  local remaining="$2"
  if (( remaining < 2 )); then
    die "Option '${opt}' requires an argument."
  fi
}

parse_args() {
  while (( $# > 0 )); do
    case "$1" in
      --dry-run)
        DRY_RUN=1
        shift
        ;;
      --execute|--run)
        DRY_RUN=0
        shift
        ;;
      --check-only)
        CHECK_ONLY=1
        shift
        ;;
      --mode)
        require_arg "$1" "$#"
        MODE="$2"
        shift 2
        ;;
      --mode=*)
        MODE="${1#*=}"
        shift
        ;;
      --hip-graph)
        HIP_GRAPH=1
        shift
        ;;
      --no-hip-graph)
        HIP_GRAPH=0
        shift
        ;;
      --models-dir)
        require_arg "$1" "$#"
        MODELS_DIR="$2"
        shift 2
        ;;
      --models-dir=*)
        MODELS_DIR="${1#*=}"
        shift
        ;;
      --host)
        require_arg "$1" "$#"
        STRATA_HOST="$2"
        shift 2
        ;;
      --host=*)
        STRATA_HOST="${1#*=}"
        shift
        ;;
      --port)
        require_arg "$1" "$#"
        STRATA_PORT="$2"
        shift 2
        ;;
      --port=*)
        STRATA_PORT="${1#*=}"
        shift
        ;;
      --repo-root)
        require_arg "$1" "$#"
        REPO_ROOT="$2"
        shift 2
        ;;
      --repo-root=*)
        REPO_ROOT="${1#*=}"
        shift
        ;;
      --mock-rocminfo)
        require_arg "$1" "$#"
        MOCK_ROCMINFO="$2"
        shift 2
        ;;
      --mock-rocminfo=*)
        MOCK_ROCMINFO="${1#*=}"
        shift
        ;;
      --mock-drm-root)
        require_arg "$1" "$#"
        MOCK_DRM_ROOT="$2"
        shift 2
        ;;
      --mock-drm-root=*)
        MOCK_DRM_ROOT="${1#*=}"
        shift
        ;;
      --mock-kfd-root)
        require_arg "$1" "$#"
        MOCK_KFD_ROOT="$2"
        shift 2
        ;;
      --mock-kfd-root=*)
        MOCK_KFD_ROOT="${1#*=}"
        shift
        ;;
      --mock-swappiness-file)
        require_arg "$1" "$#"
        MOCK_SWAPPINESS_FILE="$2"
        shift 2
        ;;
      --mock-swappiness-file=*)
        MOCK_SWAPPINESS_FILE="${1#*=}"
        shift
        ;;
      --mock-proc-mounts)
        require_arg "$1" "$#"
        MOCK_PROC_MOUNTS="$2"
        shift 2
        ;;
      --mock-proc-mounts=*)
        MOCK_PROC_MOUNTS="${1#*=}"
        shift
        ;;
      --mock-memlock)
        require_arg "$1" "$#"
        MOCK_MEMLOCK="$2"
        shift 2
        ;;
      --mock-memlock=*)
        MOCK_MEMLOCK="${1#*=}"
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "Unknown option: $1 (use --help for usage)"
        ;;
    esac
  done

  case "${MODE}" in
    desktop|cli) ;;
    *)
      die "Invalid --mode '${MODE}'. Expected 'desktop' or 'cli'."
      ;;
  esac

  if [[ ! "${STRATA_PORT}" =~ ^[0-9]+$ ]] || (( STRATA_PORT < 1 || STRATA_PORT > 65535 )); then
    die "Invalid --port '${STRATA_PORT}'. Expected an integer between 1 and 65535."
  fi
}

# 1. Enforce forbidden environment variable unsets, hard invariants, and verified gfx1101 ROCm 10.2 optimizations
sanitize_environment() {
  unset GPU_MAX_HW_QUEUES || true
  unset HSA_OVERRIDE_GFX_VERSION || true
  unset STRATA_DRIVE_TEMP || true
  unset PAL_DISABLE_SDMA || true

  # Core ROCm 10.2 / RX 7800 XT invariants & memory/runtime defaults
  export STRATA_KV_FP8="0"
  export STRATA_HC_Q8="0"
  export STRATA_HIP_VMM="0"
  export STRATA_HIP_GRAPH="${HIP_GRAPH}"
  export STRATA_HIPBLASLT_TABLE="${STRATA_HIPBLASLT_TABLE:-on}"
  export STRATA_HIPBLASLT_WORKSPACE_GROWTH="${STRATA_HIPBLASLT_WORKSPACE_GROWTH:-1}"
  export HIP_FORCE_DEV_KERNARG="${HIP_FORCE_DEV_KERNARG:-1}"
  export HSA_NO_SCRATCH_RECLAIM="${HSA_NO_SCRATCH_RECLAIM:-1}"
  export STRATA_PREFILL_CPU_SHARE="${STRATA_PREFILL_CPU_SHARE:-0}"
  export STRATA_ARENA_RAM_FALLBACK="${STRATA_ARENA_RAM_FALLBACK:-0}"
  export STRATA_SSD_KEEPALIVE="${STRATA_SSD_KEEPALIVE:-0}"

  # Verified dKLD=0.0 Wave S/T/U/X/AA gfx1101 prefill & decode speed flags
  export STRATA_WMMA_SPLITK_HINTS="${STRATA_WMMA_SPLITK_HINTS:-1}"
  export STRATA_IQ3S_MT1="${STRATA_IQ3S_MT1:-1}"
  export STRATA_PF_KQ_OCC="${STRATA_PF_KQ_OCC:-1}"
  export STRATA_DP4A_K_USE_DSY="${STRATA_DP4A_K_USE_DSY:-1}"
  export STRATA_Q8_WAVE="${STRATA_Q8_WAVE:-1}"
  export STRATA_ATTN_RDNA3_DPP="${STRATA_ATTN_RDNA3_DPP:-0}"
  export STRATA_SCORES_DX_NQ16="${STRATA_SCORES_DX_NQ16:-1}"
  export STRATA_QSA_PATTN_W32="${STRATA_QSA_PATTN_W32:-1}"
  export STRATA_QSA_DECODE_PERMLANE="${STRATA_QSA_DECODE_PERMLANE:-1}"
  export STRATA_RDNA3_WMMA_SWIZZLE="${STRATA_RDNA3_WMMA_SWIZZLE:-1}"
  export STRATA_Q4_BF16_ROUTER="${STRATA_Q4_BF16_ROUTER:-1}"
  export STRATA_Q4_ELASTIC_MTP="${STRATA_Q4_ELASTIC_MTP:-1}"
  export STRATA_Q4_HC_WAVE32_FUSE="${STRATA_Q4_HC_WAVE32_FUSE:-1}"
  export STRATA_Q4_MIXERS_WAVE32="${STRATA_Q4_MIXERS_WAVE32:-1}"
  export STRATA_Q4_MTP_WAVE32="${STRATA_Q4_MTP_WAVE32:-1}"
  export STRATA_Q4_PF_I8="${STRATA_Q4_PF_I8:-1}"
  export STRATA_MIX_PF_ASYNC_PLE="${STRATA_MIX_PF_ASYNC_PLE:-1}"
  export STRATA_SYSFS_VRAM_ACCOUNTING="${STRATA_SYSFS_VRAM_ACCOUNTING:-1}"
  export STRATA_EXPERT_CACHE_PER_LAYER="${STRATA_EXPERT_CACHE_PER_LAYER:-1}"
  export STRATA_GDN_VGPR_VERIFY="${STRATA_GDN_VGPR_VERIFY:-0}"

  # Auto-resolve hipBLASLt tuning table if present and unset
  if [[ -z "${STRATA_HIPBLASLT_TUNING:-}" && -f "${REPO_ROOT}/terminal/tools/hip/gfx1101-hipblaslt-100500.txt" ]]; then
    export STRATA_HIPBLASLT_TUNING="${REPO_ROOT}/terminal/tools/hip/gfx1101-hipblaslt-100500.txt"
  fi

  export STRATA_MODELS_DIR="${MODELS_DIR}"
  export STRATA_LAUNCH_MODE="${MODE}"
}

# Parse rocminfo output (file or live command) to locate the 0-based GPU index for gfx1101.
# rocminfo lists CPU agents too (e.g., Agent 1 = CPU, Agent 2 = gfx1101 GPU),
# while ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES index GPU agents only (0-based).
parse_rocminfo_stream() {
  awk '
    function flush_agent() {
      if (in_agent && dev_type == "GPU") {
        if (tolower(name) == "gfx1101") {
          printf "%d:%s\n", gpu_idx, agent_label
          found = 1
          exit 0
        }
        gpu_idx++
      }
    }
    BEGIN {
      in_agent = 0
      gpu_idx = 0
      found = 0
      agent_label = ""
      name = ""
      dev_type = ""
    }
    /^[[:space:]]*Agent[[:space:]]+[0-9]+/ {
      flush_agent()
      in_agent = 1
      agent_label = $1 " " $2
      sub(/:$/, "", agent_label)
      name = ""
      dev_type = ""
      next
    }
    in_agent && /^[[:space:]]*Name:[[:space:]]*/ {
      val = $0
      sub(/^[[:space:]]*Name:[[:space:]]*/, "", val)
      sub(/[[:space:]]+$/, "", val)
      if (name == "") {
        name = val
      }
      next
    }
    in_agent && /^[[:space:]]*Device Type:[[:space:]]*/ {
      val = $0
      sub(/^[[:space:]]*Device Type:[[:space:]]*/, "", val)
      sub(/[[:space:]]+$/, "", val)
      dev_type = val
      next
    }
    END {
      if (!found) {
        flush_agent()
      }
    }
  '
}

# Fallback: detect gfx1101 0-based GPU index from KFD sysfs topology nodes.
detect_gfx1101_from_kfd_sysfs() {
  local kfd_root="${1}"
  local gpu_idx=0
  local node_dir props simd_count gfx_ver node_name

  if [[ ! -d "${kfd_root}" ]]; then
    return 1
  fi

  local -a node_dirs=()
  while IFS= read -r node_dir; do
    [[ -n "${node_dir}" ]] && node_dirs+=("${node_dir}")
  done < <(find "${kfd_root}" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort -V)

  for node_dir in "${node_dirs[@]}"; do
    props="${node_dir}/properties"
    [[ -r "${props}" ]] || continue
    simd_count="$(awk '$1 == "simd_count" { print $2; exit }' "${props}")"
    gfx_ver="$(awk '$1 == "gfx_target_version" { print $2; exit }' "${props}")"
    if [[ -n "${simd_count}" && "${simd_count}" =~ ^[0-9]+$ && "${simd_count}" -gt 0 ]]; then
      if [[ "${gfx_ver}" == "110100" || "${gfx_ver}" == "1101" ]]; then
        node_name="$(basename "${node_dir}")"
        DETECTED_GPU_INDEX="${gpu_idx}"
        DETECTED_GPU_SOURCE="sysfs-kfd (${props})"
        DETECTED_GPU_AGENT="kfd-node-${node_name}"
        return 0
      fi
      gpu_idx=$((gpu_idx + 1))
    fi
  done
  return 1
}

detect_gfx1101_gpu_index() {
  local parsed=""

  if [[ -n "${MOCK_ROCMINFO}" ]]; then
    if [[ ! -r "${MOCK_ROCMINFO}" ]]; then
      log_fail "Mock rocminfo file not readable: ${MOCK_ROCMINFO}"
      return 1
    fi
    parsed="$(parse_rocminfo_stream < "${MOCK_ROCMINFO}")"
    if [[ -n "${parsed}" ]]; then
      DETECTED_GPU_INDEX="${parsed%%:*}"
      DETECTED_GPU_AGENT="${parsed#*:}"
      DETECTED_GPU_SOURCE="mock-rocminfo (${MOCK_ROCMINFO})"
      return 0
    fi
    log_fail "gfx1101 (RX 7800 XT) not found in mock rocminfo (${MOCK_ROCMINFO}); refusing to fall back to iGPU."
    return 1
  fi

  if [[ -n "${MOCK_KFD_ROOT}" ]]; then
    if detect_gfx1101_from_kfd_sysfs "${MOCK_KFD_ROOT}"; then
      return 0
    fi
    log_fail "gfx1101 (RX 7800 XT) not found in mock KFD sysfs (${MOCK_KFD_ROOT}); refusing to fall back to iGPU."
    return 1
  fi

  if command -v rocminfo >/dev/null 2>&1; then
    if parsed="$(rocminfo 2>/dev/null | parse_rocminfo_stream)"; then
      if [[ -n "${parsed}" ]]; then
        DETECTED_GPU_INDEX="${parsed%%:*}"
        DETECTED_GPU_AGENT="${parsed#*:}"
        DETECTED_GPU_SOURCE="rocminfo"
        return 0
      fi
    fi
  fi

  if detect_gfx1101_from_kfd_sysfs "/sys/class/kfd/kfd/topology/nodes"; then
    return 0
  fi

  log_fail "gfx1101 (RX 7800 XT) not detected via rocminfo or KFD sysfs. Verify apt packages amdrocm10.2-gfx1101 and amdrocm-core-sdk10.2-gfx1101 (do NOT use amdgpu-install)."
  return 1
}

# Identify the DRM cardX belonging to RX 7800 XT (dGPU) so an attached iGPU monitor
# does not trigger a false linux_rocm_display detection after migrating display to iGPU.
find_dgpu_drm_card() {
  local drm_root="$1"
  local card_path card_name vendor device vram uevent_file
  local fallback_vram_card=""
  local fallback_uevent_card=""

  for card_path in "${drm_root}"/card[0-9]*; do
    [[ -d "${card_path}" ]] || continue
    card_name="$(basename "${card_path}")"
    # Skip connector directories such as card0-DP-1
    [[ "${card_name}" == *-* ]] && continue

    vendor=""
    device=""
    vram=""
    [[ -r "${card_path}/device/vendor" ]] && vendor="$(tr -d '[:space:]' < "${card_path}/device/vendor" | tr '[:upper:]' '[:lower:]')"
    [[ -r "${card_path}/device/device" ]] && device="$(tr -d '[:space:]' < "${card_path}/device/device" | tr '[:upper:]' '[:lower:]')"
    [[ -r "${card_path}/device/mem_info_vram_total" ]] && vram="$(tr -d '[:space:]' < "${card_path}/device/mem_info_vram_total")"
    uevent_file="${card_path}/device/uevent"

    # Priority 1: Exact AMD RX 7800 XT (Navi 32 XT) PCI ID 1002:747e
    if [[ "${vendor}" == "0x1002" && "${device}" == "0x747e" ]]; then
      printf '%s\n' "${card_name}"
      return 0
    fi

    # Priority 2: uevent explicitly mentions 1002:747E or gfx1101
    if [[ -z "${fallback_uevent_card}" && -r "${uevent_file}" ]]; then
      if grep -qiE 'PCI_ID=1002:747E|gfx1101' "${uevent_file}" 2>/dev/null; then
        fallback_uevent_card="${card_name}"
      fi
    fi

    # Priority 3: AMD GPU with >= 8 GiB dedicated VRAM (distinguishes 16 GiB dGPU from iGPU)
    if [[ -z "${fallback_vram_card}" && "${vendor}" == "0x1002" && "${vram}" =~ ^[0-9]+$ ]]; then
      if (( vram >= 8589934592 )); then
        fallback_vram_card="${card_name}"
      fi
    fi
  done

  if [[ -n "${fallback_uevent_card}" ]]; then
    printf '%s\n' "${fallback_uevent_card}"
    return 0
  fi
  if [[ -n "${fallback_vram_card}" ]]; then
    printf '%s\n' "${fallback_vram_card}"
    return 0
  fi
  return 1
}

detect_dgpu_display_profile() {
  local drm_root="${MOCK_DRM_ROOT:-/sys/class/drm}"
  local target_card=""
  local status_file conn_name conn_status
  local -a status_files=()
  local -a connected_list=()

  if [[ ! -d "${drm_root}" ]]; then
    log_warn "DRM root directory not found (${drm_root}); defaulting to headless profile (linux_rocm_headless / 15872 MiB)."
    DETECTED_DRM_CARD="none"
    export STRATA_OS_PROFILE="linux_rocm_headless"
    export STRATA_VRAM_CAP_MIB="15872"
    export STRATA_HIP_SAFE_CAP_MIB="15872"
    return 0
  fi

  if target_card="$(find_dgpu_drm_card "${drm_root}")"; then
    DETECTED_DRM_CARD="${target_card}"
    while IFS= read -r status_file; do
      [[ -n "${status_file}" ]] && status_files+=("${status_file}")
    done < <(find "${drm_root}" -maxdepth 2 -path "${drm_root}/${target_card}-*/status" 2>/dev/null | sort)
  else
    # Simple mock or minimal DRM tree without device PCI metadata: scan all card*-*/status
    DETECTED_DRM_CARD="all-cards-fallback"
    while IFS= read -r status_file; do
      [[ -n "${status_file}" ]] && status_files+=("${status_file}")
    done < <(find "${drm_root}" -maxdepth 2 -path "${drm_root}/card*-*/status" 2>/dev/null | sort)
  fi

  for status_file in "${status_files[@]}"; do
    [[ -r "${status_file}" ]] || continue
    conn_status="$(tr -d '[:space:]' < "${status_file}" | tr '[:upper:]' '[:lower:]')"
    if [[ "${conn_status}" == "connected" ]]; then
      conn_name="$(basename "$(dirname "${status_file}")")"
      connected_list+=("${conn_name}")
    fi
  done

  if (( ${#connected_list[@]} > 0 )); then
    DETECTED_CONNECTED_OUTPUTS="${connected_list[*]}"
    export STRATA_OS_PROFILE="linux_rocm_display"
    export STRATA_VRAM_CAP_MIB="15360"
    export STRATA_HIP_SAFE_CAP_MIB="15360"
  else
    DETECTED_CONNECTED_OUTPUTS="none"
    export STRATA_OS_PROFILE="linux_rocm_headless"
    export STRATA_VRAM_CAP_MIB="15872"
    export STRATA_HIP_SAFE_CAP_MIB="15872"
  fi
}

configure_electron_flags() {
  local session_type
  session_type="$(printf '%s' "${XDG_SESSION_TYPE:-}" | tr '[:upper:]' '[:lower:]')"

  case "${session_type}" in
    wayland)
      export ELECTRON_OZONE_PLATFORM_HINT="wayland"
      ELECTRON_FLAGS=(
        --ozone-platform-hint=wayland
        --enable-features=UseOzonePlatform,WaylandWindowDecorations
        --enable-wayland-ime
      )
      ;;
    x11)
      export ELECTRON_OZONE_PLATFORM_HINT="x11"
      ELECTRON_FLAGS=(
        --ozone-platform=x11
      )
      ;;
    *)
      export ELECTRON_OZONE_PLATFORM_HINT="auto"
      ELECTRON_FLAGS=(
        --ozone-platform-hint=auto
      )
      ;;
  esac

  export STRATA_ELECTRON_FLAGS="${ELECTRON_FLAGS[*]}"
}

check_models_mount() {
  local mounts_file="${MOCK_PROC_MOUNTS:-/proc/mounts}"
  local target_dir="${MODELS_DIR%/}"
  [[ -z "${target_dir}" ]] && target_dir="/"

  if [[ ! -d "${target_dir}" ]]; then
    log_fail "Models directory not found: ${target_dir} (expected read-only NTFS mount at /mnt/win_k/Models)"
    return 0
  fi

  if [[ ! -r "${mounts_file}" ]]; then
    log_warn "Cannot read mount table (${mounts_file}); unable to verify read-only mount for ${target_dir}."
    return 0
  fi

  local match_line=""
  match_line="$(awk -v target="${target_dir}" '
    BEGIN { best_len = -1; best_opts = ""; best_mp = "" }
    {
      mp = $2
      gsub(/\\040/, " ", mp)
      opts = $4
      if (target == mp || (mp == "/" && substr(target, 1, 1) == "/") || index(target, mp "/") == 1) {
        if (length(mp) > best_len) {
          best_len = length(mp)
          best_opts = opts
          best_mp = mp
        }
      }
    }
    END {
      if (best_len >= 0) {
        printf "%s|%s\n", best_mp, best_opts
      }
    }
  ' "${mounts_file}")"

  if [[ -z "${match_line}" ]]; then
    log_warn "Models directory exists (${target_dir}), but no matching entry found in ${mounts_file}; ensure it is mounted read-only (ro)."
    return 0
  fi

  local mp="${match_line%%|*}"
  local opts="${match_line#*|}"

  if [[ ",${opts}," == *",ro,"* ]]; then
    log_pass "Models directory '${target_dir}' verified on read-only mount '${mp}' (${opts})."
  else
    log_warn "Models directory '${target_dir}' is mounted '${opts}' at '${mp}' (not read-only). Mount Windows NTFS K:\\Models with 'ro' to prevent corruption."
  fi
}

check_memlock_limit() {
  local memlock_val=""
  if [[ -n "${MOCK_MEMLOCK}" ]]; then
    memlock_val="${MOCK_MEMLOCK}"
  else
    memlock_val="$(ulimit -l 2>/dev/null || printf 'unknown')"
  fi

  if [[ "${memlock_val}" == "unlimited" ]]; then
    log_pass "ulimit -l (memlock): unlimited"
  elif [[ "${memlock_val}" =~ ^[0-9]+$ ]]; then
    # Recommend >= 16 GiB (16777216 KiB) for 0-SSD / mlock workloads on 32 GB RAM
    if (( memlock_val >= 16777216 )); then
      log_pass "ulimit -l (memlock): ${memlock_val} KiB (>= 16 GiB)"
    else
      log_warn "ulimit -l (memlock): ${memlock_val} KiB is below 16 GiB (16777216 KiB). Configure /etc/security/limits.d/99-strata-memlock.conf with 'memlock unlimited'."
    fi
  else
    log_warn "ulimit -l (memlock): unable to parse value '${memlock_val}'."
  fi
}

check_swappiness() {
  local swap_file="${MOCK_SWAPPINESS_FILE:-/proc/sys/vm/swappiness}"
  if [[ ! -r "${swap_file}" ]]; then
    log_warn "Swappiness file not readable (${swap_file}); cannot verify 0-SSD vm.swappiness=0."
    return 0
  fi

  local val
  val="$(tr -d '[:space:]' < "${swap_file}")"
  if [[ "${val}" == "0" ]]; then
    log_pass "vm.swappiness=${val} (0-SSD recommended)"
  else
    log_warn "vm.swappiness=${val} (expected 0 for strict 0-SSD policy; run 'sudo sysctl -w vm.swappiness=0')."
  fi
}

check_display_session() {
  local session_type="${XDG_SESSION_TYPE:-unset}"
  if [[ "${MODE}" == "desktop" ]]; then
    log_pass "Desktop Electron session: XDG_SESSION_TYPE=${session_type}, ELECTRON_OZONE_PLATFORM_HINT=${ELECTRON_OZONE_PLATFORM_HINT}, flags='${STRATA_ELECTRON_FLAGS}'"
    if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
      log_warn "Neither DISPLAY nor WAYLAND_DISPLAY is set in desktop mode; use --mode cli if running headless over SSH/TTY."
    fi
  else
    log_pass "CLI server mode selected (Electron display flags not required)."
  fi
}

run_preflight_audit() {
  printf '=== Strata Linux Preflight Audit (Ubuntu 24.04.5 LTS / ROCm 10.2) ===\n'

  if detect_gfx1101_gpu_index; then
    export ROCR_VISIBLE_DEVICES="${DETECTED_GPU_INDEX}"
    export HIP_VISIBLE_DEVICES="${DETECTED_GPU_INDEX}"
    log_pass "Pinned gfx1101 (RX 7800 XT): ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES}, HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES} (${DETECTED_GPU_AGENT} via ${DETECTED_GPU_SOURCE})"
  fi

  detect_dgpu_display_profile
  log_pass "OS Profile: ${STRATA_OS_PROFILE} | VRAM Cap: ${STRATA_VRAM_CAP_MIB} MiB (drm_card=${DETECTED_DRM_CARD}, connected=${DETECTED_CONNECTED_OUTPUTS})"

  log_pass "Forbidden env unset: GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION, STRATA_DRIVE_TEMP, PAL_DISABLE_SDMA"
  log_pass "Hard invariants: STRATA_KV_FP8=${STRATA_KV_FP8}, STRATA_HC_Q8=${STRATA_HC_Q8}, STRATA_HIP_GRAPH=${STRATA_HIP_GRAPH}"

  check_models_mount
  check_memlock_limit
  check_swappiness
  check_display_session

  printf 'Preflight summary: %d fail(s), %d warning(s)\n' "${PREFLIGHT_FAILS}" "${PREFLIGHT_WARNS}"
}

build_launch_command() {
  if [[ "${MODE}" == "desktop" ]]; then
    export WEBKIT_DISABLE_DMABUF_RENDERER="${WEBKIT_DISABLE_DMABUF_RENDERER:-1}"
    if [[ -n "${STRATA_DESKTOP_CMD:-}" ]]; then
      if [[ -x "${STRATA_DESKTOP_CMD}" ]]; then
        LAUNCH_CMD=("${STRATA_DESKTOP_CMD}" "${ELECTRON_FLAGS[@]}")
      else
        local -a _desktop_parts=()
        read -r -a _desktop_parts <<< "${STRATA_DESKTOP_CMD}"
        LAUNCH_CMD=("${_desktop_parts[@]}" "${ELECTRON_FLAGS[@]}")
      fi
    elif [[ -x "${REPO_ROOT}/app/desktop/src-tauri/target/release/strata-desktop" ]]; then
      LAUNCH_CMD=("${REPO_ROOT}/app/desktop/src-tauri/target/release/strata-desktop")
    elif [[ -x "${REPO_ROOT}/desktop/node_modules/.bin/electron" ]]; then
      LAUNCH_CMD=("${REPO_ROOT}/desktop/node_modules/.bin/electron" "${REPO_ROOT}/desktop" "${ELECTRON_FLAGS[@]}")
    elif [[ -f "${REPO_ROOT}/desktop/package.json" ]]; then
      LAUNCH_CMD=(npm --prefix "${REPO_ROOT}/desktop" run start -- "${ELECTRON_FLAGS[@]}")
    elif [[ -f "${REPO_ROOT}/tools/LAUNCH-TAURI-DESKTOP-LINUX.sh" && -d "${REPO_ROOT}/app/desktop/src-tauri" ]]; then
      LAUNCH_CMD=(bash "${REPO_ROOT}/tools/LAUNCH-TAURI-DESKTOP-LINUX.sh")
    else
      LAUNCH_CMD=(electron "${REPO_ROOT}/desktop" "${ELECTRON_FLAGS[@]}")
    fi
  else
    if [[ -n "${STRATA_CLI_CMD:-}" ]]; then
      if [[ -x "${STRATA_CLI_CMD}" ]]; then
        LAUNCH_CMD=("${STRATA_CLI_CMD}" --host "${STRATA_HOST}" --port "${STRATA_PORT}" --models-dir "${MODELS_DIR}")
      else
        local -a _cli_parts=()
        read -r -a _cli_parts <<< "${STRATA_CLI_CMD}"
        LAUNCH_CMD=("${_cli_parts[@]}" --host "${STRATA_HOST}" --port "${STRATA_PORT}" --models-dir "${MODELS_DIR}")
      fi
    elif [[ -x "${REPO_ROOT}/build-rocm102-gfx1101/strata" ]]; then
      LAUNCH_CMD=("${REPO_ROOT}/build-rocm102-gfx1101/strata" serve --host "${STRATA_HOST}" --port "${STRATA_PORT}" --models-dir "${MODELS_DIR}")
    elif [[ -x "${REPO_ROOT}/build/bin/strata" ]]; then
      LAUNCH_CMD=("${REPO_ROOT}/build/bin/strata" serve --host "${STRATA_HOST}" --port "${STRATA_PORT}" --models-dir "${MODELS_DIR}")
    elif [[ -x "${REPO_ROOT}/engine/build/bin/strata" ]]; then
      LAUNCH_CMD=("${REPO_ROOT}/engine/build/bin/strata" serve --host "${STRATA_HOST}" --port "${STRATA_PORT}" --models-dir "${MODELS_DIR}")
    else
      LAUNCH_CMD=("${REPO_ROOT}/build-rocm102-gfx1101/strata" serve --host "${STRATA_HOST}" --port "${STRATA_PORT}" --models-dir "${MODELS_DIR}")
    fi
  fi
}

print_dry_run_plan() {
  printf '\n=== Strata Linux Launch Plan (DRY-RUN) ===\n'
  printf 'MODE=%s\n' "${MODE}"
  printf 'UNSET_VARS=GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION STRATA_DRIVE_TEMP PAL_DISABLE_SDMA\n'
  printf 'ENV ROCR_VISIBLE_DEVICES=%s\n' "${ROCR_VISIBLE_DEVICES}"
  printf 'ENV HIP_VISIBLE_DEVICES=%s\n' "${HIP_VISIBLE_DEVICES}"
  printf 'ENV STRATA_OS_PROFILE=%s\n' "${STRATA_OS_PROFILE}"
  printf 'ENV STRATA_VRAM_CAP_MIB=%s\n' "${STRATA_VRAM_CAP_MIB}"
  printf 'ENV STRATA_HIP_SAFE_CAP_MIB=%s\n' "${STRATA_HIP_SAFE_CAP_MIB}"
  printf 'ENV STRATA_KV_FP8=%s\n' "${STRATA_KV_FP8}"
  printf 'ENV STRATA_HC_Q8=%s\n' "${STRATA_HC_Q8}"
  printf 'ENV STRATA_HIP_VMM=%s\n' "${STRATA_HIP_VMM}"
  printf 'ENV STRATA_HIP_GRAPH=%s\n' "${STRATA_HIP_GRAPH}"
  printf 'ENV STRATA_HIPBLASLT_TABLE=%s\n' "${STRATA_HIPBLASLT_TABLE}"
  printf 'ENV STRATA_HIPBLASLT_WORKSPACE_GROWTH=%s\n' "${STRATA_HIPBLASLT_WORKSPACE_GROWTH}"
  printf 'ENV STRATA_HIPBLASLT_TUNING=%s\n' "${STRATA_HIPBLASLT_TUNING:-<unset>}"
  printf 'ENV HIP_FORCE_DEV_KERNARG=%s\n' "${HIP_FORCE_DEV_KERNARG}"
  printf 'ENV HSA_NO_SCRATCH_RECLAIM=%s\n' "${HSA_NO_SCRATCH_RECLAIM}"
  printf 'ENV STRATA_MODELS_DIR=%s\n' "${STRATA_MODELS_DIR}"
  printf 'ENV STRATA_LAUNCH_MODE=%s\n' "${STRATA_LAUNCH_MODE}"
  if [[ "${MODE}" == "desktop" ]]; then
    printf 'ENV ELECTRON_OZONE_PLATFORM_HINT=%s\n' "${ELECTRON_OZONE_PLATFORM_HINT}"
    printf 'ENV STRATA_ELECTRON_FLAGS=%s\n' "${STRATA_ELECTRON_FLAGS}"
  fi
  printf 'COMMAND:'
  local arg
  for arg in "${LAUNCH_CMD[@]}"; do
    printf ' %q' "${arg}"
  done
  printf '\n'
  printf 'Note: Dry-run mode is active by default. Pass --execute to launch.\n'
}

main() {
  parse_args "$@"
  sanitize_environment
  configure_electron_flags
  run_preflight_audit

  if (( CHECK_ONLY == 1 )); then
    if (( PREFLIGHT_FAILS > 0 )); then
      exit 1
    fi
    exit 0
  fi

  if (( PREFLIGHT_FAILS > 0 )); then
    printf '[ABORT] Preflight failed with %d error(s). Refusing to launch.\n' "${PREFLIGHT_FAILS}" >&2
    exit 1
  fi

  build_launch_command

  if (( DRY_RUN == 1 )); then
    print_dry_run_plan
    exit 0
  fi

  exec "${LAUNCH_CMD[@]}"
}

main "$@"
