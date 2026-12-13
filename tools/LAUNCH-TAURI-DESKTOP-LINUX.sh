#!/usr/bin/env bash
# Safe Linux launcher for Strata Tauri Native Desktop App on Ubuntu 24.04.5 LTS + ROCm 10.2 + Wayland/X11.
# Applies WebKitGTK DMABUF fallback only when unset so explicit user env overrides always win.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RELEASE_DIR="${REPO_ROOT}/app/desktop/src-tauri/target/release"
APP_BIN="${STRATA_DESKTOP_BIN:-}"
DRY_RUN=0
BROWSER_MODE=0
PASS_ARGS=()

for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    [[ "${arg}" == "--browser" ]] && BROWSER_MODE=1
    PASS_ARGS+=("${arg}")
  fi
done

# Sanitize forbidden ROCm / RX 7800 XT environment variables so desktop sessions never leak them.
unset GPU_MAX_HW_QUEUES || true
unset HSA_OVERRIDE_GFX_VERSION || true
unset STRATA_DRIVE_TEMP || true
unset PAL_DISABLE_SDMA || true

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

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[strata-desktop-launch] DRY_RUN=1"
  echo "  APP_BIN=${APP_BIN:-<not-built-yet>}"
  echo "  WEBKIT_DISABLE_DMABUF_RENDERER=${WEBKIT_DISABLE_DMABUF_RENDERER}"
  echo "  STRATA_FORCE_CPU_WEBKIT=${STRATA_FORCE_CPU_WEBKIT:-0}"
  echo "  STRATA_NODE_BIN=${STRATA_NODE_BIN:-<bundled>}"
  echo "  LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-<unset>}"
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
