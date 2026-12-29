#!/usr/bin/env bash
# Safe Linux launcher for Strata Tauri Native Desktop App on Ubuntu 24.04.5 LTS + ROCm 10.2 + Wayland/X11.
# Automatically enables verified RX 7800 XT (gfx1101, ROCm 10.2) prefill & decode optimizations
# and applies WebKitGTK DMABUF fallback only when unset so explicit user env overrides always win.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export STRATA_DESKTOP_REPO="${REPO_ROOT}"
RX7800XT_GPU_LIB="${REPO_ROOT}/tools/lib/rx7800xt_gpu.sh"
if [[ -f "${RX7800XT_GPU_LIB}" ]]; then
  # shellcheck source=tools/lib/rx7800xt_gpu.sh
  source "${RX7800XT_GPU_LIB}"
fi
RELEASE_DIR="${REPO_ROOT}/app/desktop/src-tauri/target/release"
APP_BIN="${STRATA_DESKTOP_BIN:-}"
DRY_RUN=0
PRINT_ENV=0
BROWSER_MODE=0
HIP_GRAPH="${STRATA_HIP_GRAPH:-1}"
PASS_ARGS=()

for arg in "$@"; do
  case "${arg}" in
    --dry-run)
      DRY_RUN=1
      ;;
    --print-env)
      PRINT_ENV=1
      ;;
    --hip-graph)
      HIP_GRAPH=1
      ;;
    --no-hip-graph)
      HIP_GRAPH=0
      ;;
    --browser)
      BROWSER_MODE=1
      PASS_ARGS+=("${arg}")
      ;;
    *)
      PASS_ARGS+=("${arg}")
      ;;
  esac
done

# Sanitize forbidden ROCm / RX 7800 XT environment variables so desktop sessions never leak them.
unset GPU_MAX_HW_QUEUES || true
unset HSA_OVERRIDE_GFX_VERSION || true
unset STRATA_DRIVE_TEMP || true
unset PAL_DISABLE_SDMA || true

# Prepend /opt/rocm/bin to PATH when present and not already listed (GUI .desktop entries often omit it).
ROCM_BIN_DIR="/opt/rocm/bin"
if [[ -d "${ROCM_BIN_DIR}" ]]; then
  case ":${PATH:-}:" in
    *":${ROCM_BIN_DIR}:"*) ;;
    *) export PATH="${ROCM_BIN_DIR}${PATH:+:${PATH}}" ;;
  esac
fi

# Prefer the RX 7800 XT on a mixed AMD/NVIDIA desktop. An explicit
# alternative backend is still supported; only an explicit AMD UUID
# makes an unresolved selection fatal for this general desktop launcher.
backend="${STRATA_ENGINE_BACKEND:-}"
case "${backend,,}" in
  ""|hip|amd|rocm|hip-*) WANT_RX7800XT=1 ;;
  *) WANT_RX7800XT=0 ;;
esac
if [[ "$WANT_RX7800XT" == 1 || -n "${STRATA_RX7800XT_GPU_UUID:-}" ]]; then
  if declare -F strata_rx7800xt_discover >/dev/null 2>&1; then
    if strata_rx7800xt_discover; then
      strata_rx7800xt_apply
    elif [[ -n "${STRATA_RX7800XT_GPU_UUID:-}" ]]; then
      printf '[strata-desktop-launch] Error: %s\n' "$STRATA_RX7800XT_PIN_ERROR" >&2
      exit 1
    fi
  elif [[ -n "${STRATA_RX7800XT_GPU_UUID:-}" ]]; then
    printf '[strata-desktop-launch] Error: missing %s required for STRATA_RX7800XT_GPU_UUID pinning.\n' "${RX7800XT_GPU_LIB}" >&2
    exit 1
  fi
fi

# Detect headless (15872 MiB) vs display (15360 MiB) on RX 7800 XT dGPU (1002:747e) before applying manual limits.
detect_dgpu_safe_cap_mib() {
  local drm_root="/sys/class/drm"
  local card_path card_name vendor device target_card="" status_file conn_status

  if [[ ! -d "${drm_root}" ]]; then
    printf '15872\n'
    return 0
  fi

  for card_path in "${drm_root}"/card[0-9]*; do
    [[ -d "${card_path}" ]] || continue
    card_name="$(basename "${card_path}")"
    [[ "${card_name}" == *-* ]] && continue
    vendor=""
    device=""
    [[ -r "${card_path}/device/vendor" ]] && vendor="$(tr -d '[:space:]' < "${card_path}/device/vendor" | tr '[:upper:]' '[:lower:]')"
    [[ -r "${card_path}/device/device" ]] && device="$(tr -d '[:space:]' < "${card_path}/device/device" | tr '[:upper:]' '[:lower:]')"
    if [[ "${vendor}" == "0x1002" && "${device}" == "0x747e" ]]; then
      target_card="${card_name}"
      break
    fi
  done

  if [[ -n "${target_card}" ]]; then
    for status_file in "${drm_root}/${target_card}"-*/status; do
      [[ -r "${status_file}" ]] || continue
      conn_status="$(tr -d '[:space:]' < "${status_file}" | tr '[:upper:]' '[:lower:]')"
      if [[ "${conn_status}" == "connected" ]]; then
        printf '15360\n'
        return 0
      fi
    done
  fi

  printf '15872\n'
}

display_cap="$(detect_dgpu_safe_cap_mib)"
if [[ "$display_cap" == "15360" || "${STRATA_OS_PROFILE:-}" == "linux_rocm_display" ]]; then
  export STRATA_OS_PROFILE="linux_rocm_display"
  display_cap=15360
elif [[ -z "${STRATA_OS_PROFILE:-}" ]]; then
  export STRATA_OS_PROFILE="linux_rocm_headless"
fi
if declare -F strata_rx7800xt_apply_budget >/dev/null; then
  strata_rx7800xt_apply_budget "$display_cap"
else
  # A standalone launcher may be installed without the optional ROCr helper.
  export STRATA_HIP_SAFE_CAP_MIB="${STRATA_HIP_SAFE_CAP_MIB:-$display_cap}"
  export STRATA_VRAM_CAP_MIB="${STRATA_VRAM_CAP_MIB:-$STRATA_HIP_SAFE_CAP_MIB}"
fi

# Core ROCm 10.2 / RX 7800 XT invariants & memory/runtime defaults
export STRATA_HIP_GRAPH="${HIP_GRAPH}"
export STRATA_HIPBLASLT_TABLE="${STRATA_HIPBLASLT_TABLE:-on}"
export STRATA_HIPBLASLT_WORKSPACE_GROWTH="${STRATA_HIPBLASLT_WORKSPACE_GROWTH:-1}"
export HIP_FORCE_DEV_KERNARG="${HIP_FORCE_DEV_KERNARG:-1}"
export HSA_NO_SCRATCH_RECLAIM="${HSA_NO_SCRATCH_RECLAIM:-1}"
export STRATA_KV_FP8=0
export STRATA_NO_ARENA_THP="${STRATA_NO_ARENA_THP:-1}"
export STRATA_RX7800XT_AUTO_OPT="${STRATA_RX7800XT_AUTO_OPT:-1}"
export STRATA_HC_Q8="${STRATA_HC_Q8:-0}"
export STRATA_HIP_VMM="${STRATA_HIP_VMM:-0}"
export STRATA_PREFILL_CPU_SHARE="${STRATA_PREFILL_CPU_SHARE:-0}"
export STRATA_ARENA_RAM_FALLBACK="${STRATA_ARENA_RAM_FALLBACK:-0}"
export STRATA_SSD_KEEPALIVE="${STRATA_SSD_KEEPALIVE:-0}"

# Auto-export STRATA_MODELS_DIR when unset and standard model mount exists.
if [[ -z "${STRATA_MODELS_DIR:-}" ]]; then
  if [[ -d "/mnt/k-drive/Models" ]]; then
    export STRATA_MODELS_DIR="/mnt/k-drive/Models"
  elif [[ -d "/mnt/k-drive" ]]; then
    export STRATA_MODELS_DIR="/mnt/k-drive"
  fi
fi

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

# Preserve any user ROCm overlay at the front of LD_LIBRARY_PATH while ensuring /opt/rocm/lib is reachable
# when launched from a GUI .desktop entry (which does not source ~/.bashrc).
ROCM_LIB_DIR="${ROCM_PATH:-/opt/rocm}/lib"
if [[ -d "${ROCM_LIB_DIR}" ]]; then
  case ":${LD_LIBRARY_PATH:-}:" in
    *":${ROCM_LIB_DIR}:"*) ;;
    *) export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${ROCM_LIB_DIR}" ;;
  esac
fi

if [[ -z "${APP_BIN}" ]]; then
  for candidate in "${RELEASE_DIR}/strata-desktop" "${RELEASE_DIR}/strata" "${RELEASE_DIR}/Strata"; do
    if [[ -x "${candidate}" ]]; then
      APP_BIN="${candidate}"
      break
    fi
  done
fi

if [[ -z "${APP_BIN}" && -d "${RELEASE_DIR}/bundle/appimage" ]]; then
  for candidate in "${RELEASE_DIR}/bundle/appimage/"*.AppImage; do
    if [[ -x "${candidate}" ]]; then
      APP_BIN="${candidate}"
      break
    fi
  done
fi

if [[ -z "${APP_BIN}" ]]; then
  if command -v strata-desktop >/dev/null 2>&1; then
    APP_BIN="$(command -v strata-desktop)"
  elif [[ -x "/usr/bin/strata-desktop" ]]; then
    APP_BIN="/usr/bin/strata-desktop"
  fi
fi

# Local target/release builds without staged resources/node/node can reuse system node when STRATA_NODE_BIN is unset.
if [[ -z "${STRATA_NODE_BIN:-}" && ! -x "${REPO_ROOT}/app/desktop/src-tauri/resources/node/node" ]]; then
  if command -v node >/dev/null 2>&1; then
    export STRATA_NODE_BIN="$(command -v node)"
  fi
fi

export WEBKIT_DISABLE_DMABUF_RENDERER="${WEBKIT_DISABLE_DMABUF_RENDERER:-1}"
if [[ "${STRATA_FORCE_CPU_WEBKIT:-0}" == "1" ]]; then
  export WEBKIT_SKIA_ENABLE_CPU_RENDERING="${WEBKIT_SKIA_ENABLE_CPU_RENDERING:-1}"
  export WEBKIT_DISABLE_COMPOSITING_MODE="${WEBKIT_DISABLE_COMPOSITING_MODE:-1}"
  export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
fi

print_resolved_env() {
  echo "APP_BIN=${APP_BIN:-<not-built-yet>}"
  echo "STRATA_ENGINE_BACKEND=${STRATA_ENGINE_BACKEND:-<auto>}"
  echo "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-<unset>}"
  echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-<unset>}"
  echo "STRATA_OS_PROFILE=${STRATA_OS_PROFILE}"
  echo "STRATA_HIP_SAFE_CAP_MIB=${STRATA_HIP_SAFE_CAP_MIB}"
  echo "STRATA_VRAM_CAP_MIB=${STRATA_VRAM_CAP_MIB}"
  echo "STRATA_HIP_GRAPH=${STRATA_HIP_GRAPH}"
  echo "STRATA_HIPBLASLT_TABLE=${STRATA_HIPBLASLT_TABLE}"
  echo "STRATA_HIPBLASLT_WORKSPACE_GROWTH=${STRATA_HIPBLASLT_WORKSPACE_GROWTH}"
  echo "STRATA_HIPBLASLT_TUNING=${STRATA_HIPBLASLT_TUNING:-<unset>}"
  echo "HIP_FORCE_DEV_KERNARG=${HIP_FORCE_DEV_KERNARG}"
  echo "HSA_NO_SCRATCH_RECLAIM=${HSA_NO_SCRATCH_RECLAIM}"
  echo "STRATA_KV_FP8=${STRATA_KV_FP8}"
  echo "STRATA_NO_ARENA_THP=${STRATA_NO_ARENA_THP}"
  echo "STRATA_RX7800XT_AUTO_OPT=${STRATA_RX7800XT_AUTO_OPT}"
  echo "STRATA_HC_Q8=${STRATA_HC_Q8}"
  echo "STRATA_HIP_VMM=${STRATA_HIP_VMM}"
  echo "STRATA_PREFILL_CPU_SHARE=${STRATA_PREFILL_CPU_SHARE}"
  echo "STRATA_ARENA_RAM_FALLBACK=${STRATA_ARENA_RAM_FALLBACK}"
  echo "STRATA_SSD_KEEPALIVE=${STRATA_SSD_KEEPALIVE}"
  echo "STRATA_MODELS_DIR=${STRATA_MODELS_DIR:-<unset>}"
  echo "WEBKIT_DISABLE_DMABUF_RENDERER=${WEBKIT_DISABLE_DMABUF_RENDERER}"
  echo "STRATA_FORCE_CPU_WEBKIT=${STRATA_FORCE_CPU_WEBKIT:-0}"
  echo "STRATA_NODE_BIN=${STRATA_NODE_BIN:-<bundled>}"
  echo "PATH=${PATH:-<unset>}"
  echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-<unset>}"
}

if [[ "${PRINT_ENV}" == "1" ]]; then
  echo "[strata-desktop-launch] PRINT_ENV=1"
  print_resolved_env | sed 's/^/  /'
  exit 0
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[strata-desktop-launch] DRY_RUN=1"
  print_resolved_env | sed 's/^/  /'
  exit 0
fi

if [[ -z "${APP_BIN}" || ! -x "${APP_BIN}" ]]; then
  echo "[strata-desktop-launch] Native binary not found under ${RELEASE_DIR} or PATH." >&2
  echo "  Build first with: bash tools/BUILD-TAURI-DESKTOP-LINUX.sh" >&2
  exit 1
fi

if [[ "${BROWSER_MODE}" == "0" && "${STRATA_UI:-}" != "browser" && -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
  echo "[strata-desktop-launch] WARN: Neither DISPLAY nor WAYLAND_DISPLAY is set; pass --browser for headless use." >&2
fi

cd "${REPO_ROOT}"
exec "${APP_BIN}" ${PASS_ARGS[@]+"${PASS_ARGS[@]}"}
