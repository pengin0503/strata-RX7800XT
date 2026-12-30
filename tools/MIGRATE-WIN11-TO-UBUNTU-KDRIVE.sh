#!/usr/bin/env bash
# ==============================================================================
# MIGRATE-WIN11-TO-UBUNTU-KDRIVE.sh
#
# Non-Destructive Windows 11 -> Bare-Metal Ubuntu 24.04.5 LTS Migration &
# D:/K: NTFS Read-Only Model Bridge Script for Strata on AMD RX 7800 XT (gfx1101).
#
# Modes (mutually exclusive; default is --dry-run):
#   --dry-run     (default) Audit environment, NTFS mounts, ext4 repo guidance,
#                           and preview exact zero-duplication model symlinks
#                           without creating or modifying anything on disk.
#   --check-only            Read-only audit only (no symlink plan applied).
#   --apply                 Create zero-duplication symlinks from K-drive GGUF /
#                           PLE model files into native ext4 ~/Strata/models
#                           (never copies model files, never overwrites regular
#                           files, never modifies NTFS partitions or /etc/fstab).
# ==============================================================================

set -euo pipefail

# --- Defaults ---
MODE="dry-run"                    # dry-run | check | apply
KDRIVE_MOUNT="/mnt/win_k"
DDRIVE_MOUNT="/mnt/win_d"
KDRIVE_MODELS_DIR=""              # auto-resolved under KDRIVE_MOUNT if empty
REPO_DIR="${HOME}/Strata"
TARGET_MODELS_DIR=""              # default: ${REPO_DIR}/models
PROC_VERSION="/proc/version"
PROC_MOUNTS="/proc/mounts"
PROC_VERSION_EXPLICIT=0
STRICT=0

# --- Counters ---
PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0
LINKED_COUNT=0
SKIPPED_COUNT=0
DRYRUN_COUNT=0

# --- Colors ---
if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_BLUE='\033[0;34m';  C_GRAY='\033[0;90m'
  C_BOLD='\033[1m';    C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_BLUE=''; C_GRAY=''
  C_BOLD=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/MIGRATE-WIN11-TO-UBUNTU-KDRIVE.sh [MODE] [OPTIONS]

Non-destructive Windows 11 -> Ubuntu 24.04.5 LTS migration audit and
zero-duplication K-drive/D-drive NTFS model symlink bridge for RX 7800 XT.

Modes (default is --dry-run):
  --dry-run                    Audit and preview zero-duplication symlinks without
                               modifying any files or directories (default)
  --check-only                 Read-only audit of bare-metal/WSL2, NTFS mounts,
                               ext4 repo layout, and existing model links
  --apply                      Create zero-duplication symlinks for K-drive GGUF /
                               PLE models into native ext4 target directory

Options:
  --kdrive-mount DIR           Mount point for Windows K: drive (default: /mnt/win_k)
  --ddrive-mount DIR           Mount point for Windows D: drive (default: /mnt/win_d)
  --kdrive-models-dir DIR      Explicit K-drive models directory
                               (default: <kdrive-mount>/Strata/models or <kdrive-mount>/models)
  --repo-dir DIR               Native ext4 Strata repository path (default: ~/Strata)
  --target-models-dir DIR      Destination directory for zero-duplication symlinks
                               (default: <repo-dir>/models)
  --proc-version PATH          Override /proc/version path (testing/diagnostics)
  --proc-mounts PATH           Override /proc/mounts path (testing/diagnostics)
  --strict                     Exit non-zero if any check reports FAIL
  -h, --help                   Show this help message and exit

Examples:
  # 1. Safe default preview (no filesystem changes)
  ./tools/MIGRATE-WIN11-TO-UBUNTU-KDRIVE.sh

  # 2. Read-only audit of bare-metal/WSL2 and K:/D: NTFS mounts
  ./tools/MIGRATE-WIN11-TO-UBUNTU-KDRIVE.sh --check-only

  # 3. Create zero-duplication symlinks from /mnt/win_k/Strata/models -> ~/Strata/models
  ./tools/MIGRATE-WIN11-TO-UBUNTU-KDRIVE.sh --apply --kdrive-mount /mnt/win_k
EOF
}

section() {
  printf "\n%b==> %s%b\n" "${C_BOLD}${C_CYAN}" "$1" "${C_RESET}"
}

log_pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  printf "  %b[PASS]%b    %s\n" "${C_GREEN}" "${C_RESET}" "$1"
}

log_warn() {
  WARN_COUNT=$((WARN_COUNT + 1))
  printf "  %b[WARN]%b    %s\n" "${C_YELLOW}" "${C_RESET}" "$1"
}

log_fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1))
  printf "  %b[FAIL]%b    %s\n" "${C_RED}" "${C_RESET}" "$1"
}

log_info() {
  printf "  %b[INFO]%b    %s\n" "${C_GRAY}" "${C_RESET}" "$1"
}

log_applied() {
  LINKED_COUNT=$((LINKED_COUNT + 1))
  printf "  %b[APPLIED]%b %s\n" "${C_BLUE}" "${C_RESET}" "$1"
}

log_dryrun() {
  DRYRUN_COUNT=$((DRYRUN_COUNT + 1))
  printf "  %b[DRY-RUN]%b %s\n" "${C_CYAN}" "${C_RESET}" "$1"
}

require_arg() {
  local flag="$1" val="${2:-}"
  if [[ -z "${val}" || "${val}" == --* ]]; then
    echo "Error: ${flag} requires a value." >&2
    exit 2
  fi
}

# --- Argument parsing ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      MODE="dry-run"; shift ;;
    --check-only)
      MODE="check"; shift ;;
    --apply)
      MODE="apply"; shift ;;
    --kdrive-mount)
      require_arg "$1" "${2:-}"
      KDRIVE_MOUNT="${2%/}"; shift 2 ;;
    --ddrive-mount)
      require_arg "$1" "${2:-}"
      DDRIVE_MOUNT="${2%/}"; shift 2 ;;
    --kdrive-models-dir)
      require_arg "$1" "${2:-}"
      KDRIVE_MODELS_DIR="${2%/}"; shift 2 ;;
    --repo-dir)
      require_arg "$1" "${2:-}"
      REPO_DIR="${2%/}"; shift 2 ;;
    --target-models-dir)
      require_arg "$1" "${2:-}"
      TARGET_MODELS_DIR="${2%/}"; shift 2 ;;
    --proc-version)
      require_arg "$1" "${2:-}"
      PROC_VERSION="$2"; PROC_VERSION_EXPLICIT=1; shift 2 ;;
    --proc-mounts)
      require_arg "$1" "${2:-}"
      PROC_MOUNTS="$2"; shift 2 ;;
    --strict)
      STRICT=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Error: unknown argument '$1' (use --help for usage)" >&2
      exit 2 ;;
  esac
done

if [[ -z "${TARGET_MODELS_DIR}" ]]; then
  TARGET_MODELS_DIR="${REPO_DIR}/models"
fi

if [[ -z "${KDRIVE_MODELS_DIR}" ]]; then
  if [[ -d "${KDRIVE_MOUNT}/Strata/models" ]]; then
    KDRIVE_MODELS_DIR="${KDRIVE_MOUNT}/Strata/models"
  elif [[ -d "${KDRIVE_MOUNT}/models" ]]; then
    KDRIVE_MODELS_DIR="${KDRIVE_MOUNT}/models"
  else
    KDRIVE_MODELS_DIR="${KDRIVE_MOUNT}/Strata/models"
  fi
fi

# ------------------------------------------------------------------------------
# 1. Bare-Metal Linux vs WSL2 Audit
# ------------------------------------------------------------------------------
check_bare_metal_vs_wsl2() {
  section "1. Bare-Metal Linux vs WSL2 Environment Check"
  local kernel_ver=""
  if [[ -r "${PROC_VERSION}" ]]; then
    kernel_ver="$(cat "${PROC_VERSION}")"
  fi

  local is_wsl=0
  if [[ "${kernel_ver,,}" == *"microsoft"* || "${kernel_ver,,}" == *"wsl"* ]]; then
    is_wsl=1
  elif [[ ${PROC_VERSION_EXPLICIT} -eq 0 && ( -n "${WSL_DISTRO_NAME:-}" || -n "${WSL_INTEROP:-}" ) ]]; then
    is_wsl=1
  fi

  if [[ ${is_wsl} -eq 1 ]]; then
    log_warn "WSL2 environment detected (${kernel_ver:-WSL env})."
    log_info "ROCm 10.2.0 KFD/AMDGPU on RX 7800 XT (gfx1101) and kernel ntfs3 mounts require bare-metal Ubuntu 24.04.5 LTS."
    log_info "Proceeding in audit/bridge mode, but native dual-boot Ubuntu is strongly recommended for Strata inference."
  else
    log_pass "Bare-metal Linux environment detected (not WSL2)."
    if [[ -n "${kernel_ver}" ]]; then
      log_info "Kernel: ${kernel_ver}"
    fi
  fi
}

# ------------------------------------------------------------------------------
# 2. Windows K: / D: NTFS Read-Only Mount Audit
# ------------------------------------------------------------------------------
_has_mount_option() {
  local opts="$1" target="$2"
  local IFS=','
  local opt
  for opt in ${opts}; do
    if [[ "${opt}" == "${target}" ]]; then
      return 0
    fi
  done
  return 1
}

audit_ntfs_mount() {
  local label="$1" mount_path="$2"
  local found_line=""
  if [[ -r "${PROC_MOUNTS}" ]]; then
    local dev mnt fstype opts _rest
    while read -r dev mnt fstype opts _rest; do
      if [[ "${mnt}" == "${mount_path}" ]]; then
        found_line="${dev}|${mnt}|${fstype}|${opts}"
      fi
    done < "${PROC_MOUNTS}"
  fi

  if [[ -z "${found_line}" ]]; then
    log_warn "${label} (${mount_path}) is not currently mounted."
    log_info "Safe read-only /etc/fstab entry (replace <UUID> from 'sudo blkid -t TYPE=ntfs'):"
    log_info "  UUID=<UUID>  ${mount_path}  ntfs3  ro,nofail,uid=$(id -u),gid=$(id -g),iocharset=utf8  0  0"
    log_info "One-shot read-only mount test: sudo mkdir -p ${mount_path} && sudo mount -t ntfs3 -o ro,nofail /dev/<part> ${mount_path}"
    return
  fi

  local dev mnt fstype opts
  IFS='|' read -r dev mnt fstype opts <<< "${found_line}"

  if _has_mount_option "${opts}" "ro"; then
    if [[ "${fstype}" == "ntfs3" ]]; then
      log_pass "${label} (${mount_path}) mounted read-only via kernel ntfs3 (ro) — safe & zero-FUSE overhead."
    else
      log_pass "${label} (${mount_path}) mounted read-only (${fstype}, ro)."
      log_info "Tip: Kernel 'ntfs3' with 'ro,nofail' avoids FUSE overhead for 13+ GiB GGUF/PLE reads."
    fi
  elif _has_mount_option "${opts}" "rw"; then
    log_warn "${label} (${mount_path}) is mounted READ-WRITE (${fstype}, rw)!"
    log_info "Risk: Writing to shared Windows NTFS partitions from Linux can corrupt NTFS metadata if Win11 Fast Startup is enabled."
    log_info "Recommended safe /etc/fstab entry: UUID=<UUID> ${mount_path} ntfs3 ro,nofail,uid=$(id -u),gid=$(id -g),iocharset=utf8 0 0"
  else
    log_warn "${label} (${mount_path}) mounted with indeterminate ro/rw flags (${fstype}, ${opts})."
  fi
}

check_ntfs_mounts() {
  section "2. Windows K: / D: NTFS Read-Only Mount Audit"
  audit_ntfs_mount "Windows K: drive (Strata models)" "${KDRIVE_MOUNT}"
  audit_ntfs_mount "Windows D: drive (Shared data)" "${DDRIVE_MOUNT}"
}

# ------------------------------------------------------------------------------
# 3. Native ext4 ~/Strata Git Clone & Build Guidance
# ------------------------------------------------------------------------------
check_ext4_repo_guidance() {
  section "3. Native ext4 Repository & Build Guidance (${REPO_DIR})"

  # Guard against placing repo on NTFS mount points
  if [[ "${REPO_DIR}" == "${KDRIVE_MOUNT}"* || "${REPO_DIR}" == "${DDRIVE_MOUNT}"* ]]; then
    log_fail "Target repo path ${REPO_DIR} is inside a Windows NTFS mount! Move ~/Strata to native ext4."
    return
  fi

  local probe_dir="${REPO_DIR}"
  while [[ ! -e "${probe_dir}" && "${probe_dir}" != "/" ]]; do
    probe_dir="$(dirname "${probe_dir}")"
  done

  local fstype="unknown"
  if command -v df >/dev/null 2>&1; then
    fstype="$(df -T "${probe_dir}" 2>/dev/null | awk 'NR==2 {print $2}' || echo unknown)"
  fi

  if [[ "${fstype}" == "ext4" || "${fstype}" == "btrfs" || "${fstype}" == "xfs" ]]; then
    log_pass "Target repo parent (${probe_dir}) is on native Linux filesystem (${fstype})."
  elif [[ "${fstype}" == "ntfs"* || "${fstype}" == "fuseblk" || "${fstype}" == "9p" ]]; then
    log_warn "Target repo parent (${probe_dir}) appears to be on ${fstype}; native ext4 is required for fast git/CMake/ROCm builds."
  else
    log_info "Target repo parent (${probe_dir}) filesystem reported as '${fstype}' (ensure ~/Strata lives on native ext4)."
  fi

  if [[ -d "${REPO_DIR}/.git" ]]; then
    log_pass "Native git clone found at ${REPO_DIR}."
  else
    log_info "Clone Strata natively on ext4 (never build on NTFS):"
    log_info "  git clone https://github.com/pengin0503/strata-RX7800XT.git \"${REPO_DIR}\""
    log_info "  cd \"${REPO_DIR}\" && git checkout rx7800xt-opt"
  fi
  log_info "After cloning, run: ./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --check-only"
}

# ------------------------------------------------------------------------------
# 4. Zero-Duplication Symlink Bridge for K-drive GGUF / PLE Models
# ------------------------------------------------------------------------------
bridge_kdrive_models() {
  section "4. Zero-Duplication K-Drive GGUF/PLE Symlink Bridge"
  log_info "Source (K-drive models) : ${KDRIVE_MODELS_DIR}"
  log_info "Target (ext4 symlinks)  : ${TARGET_MODELS_DIR}"
  log_info "Mode                    : ${MODE} (strictly symlinks only — 0 bytes copied)"

  if [[ ! -d "${KDRIVE_MODELS_DIR}" ]]; then
    log_warn "K-drive models directory not found: ${KDRIVE_MODELS_DIR}"
    log_info "Mount K: read-only via ntfs3 (ro,nofail) or pass --kdrive-models-dir <path>, then re-run."
    return
  fi

  local -a model_files=()
  while IFS= read -r -d '' f; do
    model_files+=("$f")
  done < <(
    find "${KDRIVE_MODELS_DIR}" -type f \( \
      -name '*.gguf' -o -name '*.gguf_file' -o -name '*.lhl' -o -name '*.bin' \
    \) -print0 2>/dev/null | sort -z
  )

  if [[ ${#model_files[@]} -eq 0 ]]; then
    log_warn "No GGUF/PLE model files (*.gguf, *.gguf_file, *.lhl, *.bin) found under ${KDRIVE_MODELS_DIR}."
    return
  fi

  log_pass "Discovered ${#model_files[@]} model/PLE asset(s) under ${KDRIVE_MODELS_DIR}."

  local src rel dst dst_parent current_target
  for src in "${model_files[@]}"; do
    rel="${src#"${KDRIVE_MODELS_DIR}/"}"
    dst="${TARGET_MODELS_DIR}/${rel}"
    dst_parent="$(dirname "${dst}")"

    if [[ -L "${dst}" ]]; then
      current_target="$(readlink "${dst}")"
      if [[ "${current_target}" == "${src}" ]]; then
        SKIPPED_COUNT=$((SKIPPED_COUNT + 1))
        log_pass "Already linked (0 duplication): ${dst} -> ${src}"
        continue
      else
        log_warn "Symlink exists with different target: ${dst} -> ${current_target} (expected ${src})"
        continue
      fi
    elif [[ -e "${dst}" ]]; then
      log_warn "Refusing to overwrite existing non-symlink file: ${dst}"
      continue
    fi

    case "${MODE}" in
      check)
        log_info "Missing symlink (would bridge): ${dst} -> ${src}"
        ;;
      dry-run)
        log_dryrun "mkdir -p \"${dst_parent}\" && ln -s \"${src}\" \"${dst}\""
        ;;
      apply)
        mkdir -p "${dst_parent}"
        ln -s "${src}" "${dst}"
        log_applied "Linked (0 duplication): ${dst} -> ${src}"
        ;;
    esac
  done

  log_info "Optional global /models bridge for tools/SERVE-RX7800XT-LINUX.sh:"
  log_info "  sudo ln -sfn \"${TARGET_MODELS_DIR}\" /models"
}

# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
printf "%b=== Strata Win11 -> Ubuntu 24.04 K:/D: NTFS Model Bridge (%s) ===%b\n" \
  "${C_BOLD}${C_CYAN}" "${MODE}" "${C_RESET}"

check_bare_metal_vs_wsl2
check_ntfs_mounts
check_ext4_repo_guidance
bridge_kdrive_models

section "Summary"
printf "  PASS=%d  WARN=%d  FAIL=%d  LINKED=%d  ALREADY_LINKED=%d  DRY_RUN=%d\n" \
  "${PASS_COUNT}" "${WARN_COUNT}" "${FAIL_COUNT}" "${LINKED_COUNT}" "${SKIPPED_COUNT}" "${DRYRUN_COUNT}"

if [[ "${MODE}" == "dry-run" && ${DRYRUN_COUNT} -gt 0 ]]; then
  log_info "Dry-run complete (no files modified). Re-run with --apply to create the symlinks above."
fi

if [[ ${STRICT} -eq 1 && ${FAIL_COUNT} -gt 0 ]]; then
  exit 1
fi
exit 0
