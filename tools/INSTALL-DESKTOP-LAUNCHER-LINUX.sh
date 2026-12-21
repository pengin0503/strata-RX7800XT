#!/usr/bin/env bash
# Install a Linux XDG .desktop launcher entry for Strata RX 7800 XT Desktop App.
# Validates LAUNCH-TAURI-DESKTOP-LINUX.sh before writing ~/.local/share/applications/strata-rx7800xt.desktop.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${STRATA_REPO_ROOT:-${DEFAULT_REPO_ROOT}}"
DEST_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/applications"
DESKTOP_FILE_NAME="strata-rx7800xt.desktop"
DRY_RUN=0
UNINSTALL=0

usage() {
  cat <<'EOF'
Usage: INSTALL-DESKTOP-LAUNCHER-LINUX.sh [OPTIONS]

Installs ~/.local/share/applications/strata-rx7800xt.desktop pointing to
tools/LAUNCH-TAURI-DESKTOP-LINUX.sh inside the Strata RX 7800 XT repository.

Options:
  --repo-root <dir>   Path to strata-RX7800XT repository root
  --dest <dir>        Destination applications directory (default: ~/.local/share/applications)
  --dry-run           Validate launcher and print .desktop content without writing files
  --uninstall         Remove the installed strata-rx7800xt.desktop file
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-root)
      [[ $# -ge 2 ]] || { echo "[strata-desktop-install] ERROR: --repo-root requires a value." >&2; exit 2; }
      REPO_ROOT="$2"
      shift 2
      ;;
    --repo-root=*)
      REPO_ROOT="${1#*=}"
      shift
      ;;
    --dest)
      [[ $# -ge 2 ]] || { echo "[strata-desktop-install] ERROR: --dest requires a value." >&2; exit 2; }
      DEST_DIR="$2"
      shift 2
      ;;
    --dest=*)
      DEST_DIR="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --uninstall)
      UNINSTALL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[strata-desktop-install] ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

TARGET_FILE="${DEST_DIR}/${DESKTOP_FILE_NAME}"

if [[ "${UNINSTALL}" == "1" ]]; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[strata-desktop-install] DRY_RUN=1 would remove: ${TARGET_FILE}"
    exit 0
  fi
  if [[ -f "${TARGET_FILE}" ]]; then
    rm -f "${TARGET_FILE}"
    echo "[strata-desktop-install] Removed ${TARGET_FILE}"
  else
    echo "[strata-desktop-install] Not installed: ${TARGET_FILE}"
  fi
  exit 0
fi

REPO_ROOT="$(cd "${REPO_ROOT}" && pwd)"
LAUNCHER="${REPO_ROOT}/tools/LAUNCH-TAURI-DESKTOP-LINUX.sh"

if [[ ! -f "${LAUNCHER}" ]]; then
  echo "[strata-desktop-install] ERROR: Launcher not found: ${LAUNCHER}" >&2
  echo "  Pass --repo-root /path/to/strata-RX7800XT if running from outside the repo." >&2
  exit 1
fi

if [[ ! -r "${LAUNCHER}" ]]; then
  echo "[strata-desktop-install] ERROR: Launcher is not readable: ${LAUNCHER}" >&2
  exit 1
fi

# Validate launcher shell syntax.
if ! bash -n "${LAUNCHER}"; then
  echo "[strata-desktop-install] ERROR: Syntax check failed for ${LAUNCHER}" >&2
  exit 1
fi

# Pick the best available icon from the repository.
ICON_VALUE="utilities-terminal"
for candidate in \
  "${REPO_ROOT}/app/desktop/src-tauri/icons/128x128.png" \
  "${REPO_ROOT}/app/desktop/src-tauri/icons/icon.png" \
  "${REPO_ROOT}/app/host/src-tauri/icons/128x128.png" \
  "${REPO_ROOT}/app/host/src-tauri/icons/icon.png"; do
  if [[ -f "${candidate}" ]]; then
    ICON_VALUE="${candidate}"
    break
  fi
done

# Quote Exec safely for XDG Desktop Entry Spec if paths contain spaces.
escape_desktop_exec() {
  local raw="$1"
  if [[ "${raw}" =~ [[:space:]] ]]; then
    printf '"%s"' "${raw//\"/\\\"}"
  else
    printf '%s' "${raw}"
  fi
}

EXEC_CMD="bash $(escape_desktop_exec "${LAUNCHER}")"
DESKTOP_CONTENT="$(cat <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=Strata RX 7800 XT
GenericName=Local LLM Desktop App
Comment=Run Qwen4-35B-A3B and Muse Glimmer 1.5 optimized for AMD Radeon RX 7800 XT (ROCm 10.2)
Exec=${EXEC_CMD}
Path=${REPO_ROOT}
Icon=${ICON_VALUE}
Terminal=false
Categories=Development;Science;ArtificialIntelligence;
Keywords=LLM;AI;Strata;RX7800XT;ROCm;Qwen4;
StartupNotify=true
EOF
)"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[strata-desktop-install] DRY_RUN=1"
  echo "  REPO_ROOT=${REPO_ROOT}"
  echo "  LAUNCHER=${LAUNCHER}"
  echo "  ICON=${ICON_VALUE}"
  echo "  TARGET_FILE=${TARGET_FILE}"
  echo "  EXECUTABLE_FLAG=$( [[ -x "${LAUNCHER}" ]] && echo yes || echo no )"
  echo "--- ${DESKTOP_FILE_NAME} ---"
  printf '%s\n' "${DESKTOP_CONTENT}"
  echo "--- end ---"
  exit 0
fi

if [[ ! -x "${LAUNCHER}" ]]; then
  echo "[strata-desktop-install] WARN: ${LAUNCHER} is not marked executable; invoking via bash." >&2
fi

mkdir -p "${DEST_DIR}"
printf '%s\n' "${DESKTOP_CONTENT}" > "${TARGET_FILE}"
chmod 0644 "${TARGET_FILE}"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${DEST_DIR}" >/dev/null 2>&1 || true
fi

if command -v desktop-file-validate >/dev/null 2>&1; then
  desktop-file-validate "${TARGET_FILE}" || true
fi

echo "[strata-desktop-install] Installed: ${TARGET_FILE}"
echo "  You can now launch 'Strata RX 7800 XT' from your application menu."
