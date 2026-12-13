#!/usr/bin/env bash
# ==============================================================================
# MOUNT-WIN-K-MODELS-RO-LINUX.sh
#
# Safe read-only NTFS model bridge for pengin0503/Strata on Ubuntu 24.04.5 LTS.
# Keeps quantized GGUF models on Windows K:\Models (nvme1n1, NTFS) with ZERO
# duplication to ext4, while ensuring the Strata repo, build artifacts, and
# caches remain strictly on Linux ext4 (~/Strata).
#
# Safety guarantees:
#   - Default mode is --dry-run (never modifies disks, /etc/fstab, mounts, or files).
#   - Never runs ntfsfix, mount, umount, or edits /etc/fstab automatically.
#   - Never copies GGUF files to ext4 (--apply-symlinks creates symlinks only).
# ==============================================================================

set -euo pipefail

# ------------------------------------------------------------------------------
# Defaults (all overridable via CLI flags for real use or full mock testing)
# ------------------------------------------------------------------------------
MODE="dry-run"
EXPLICIT_DRY_RUN=0
PROC_VERSION="/proc/version"
PROC_MOUNTS="/proc/mounts"
DMESG_FILE=""
KDRIVE_MOUNT="/mnt/win_k"
STRATA_REPO_DIR="${HOME}/Strata"
TARGET_MODELS_DIR=""
FSTAB_UUID=""
FSTAB_UID="$(id -u)"
FSTAB_GID="$(id -g)"

# Diagnostic state
OS_ENV="unknown"
MOUNT_PRESENT=0
MOUNT_FSTYPE=""
MOUNT_OPTS=""
MOUNT_IS_RO=0
MOUNT_IS_RW=0
MOUNT_FS_VALID=0
DIRTY_BIT_DETECTED=0
SOURCE_MODELS_DIR=""
SOURCE_MODELS_REASON=""
STRATA_FS_OK=0
TARGET_FS_OK=0
SAFETY_ERRORS=0
SAFETY_WARNINGS=0

# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
usage() {
  cat <<'EOF'
Usage: MOUNT-WIN-K-MODELS-RO-LINUX.sh [OPTIONS]

Modes (default: --dry-run):
  --dry-run                    Run all safety checks and preview symlink actions
                               without changing disks, /etc/fstab, mounts, or files.
  --check-only                 Read-only safety diagnostics only (exit 2 on issues).
  --print-fstab                Print a safe read-only /etc/fstab entry and guidance.
  --apply-symlinks             Create symlinks only under --target-models-dir
                               (never copies GGUF files; refuses if safety checks fail).

Path & Mock Options:
  --proc-version <PATH>        Path to /proc/version (default: /proc/version)
  --proc-mounts <PATH>         Path to /proc/mounts  (default: /proc/mounts)
  --dmesg-file <PATH>          Optional kernel log file to scan for NTFS dirty-bit errors
  --kdrive-mount <PATH>        Mount point for Windows K: drive (default: /mnt/win_k)
  --strata-repo-dir <PATH>     Strata repo/build/cache root on ext4 (default: ~/Strata)
  --target-models-dir <PATH>   Symlink destination dir (default: <strata-repo-dir>/models)
  --uuid <UUID>                NTFS partition UUID for --print-fstab
  --uid <UID>                  UID for --print-fstab (default: current user)
  --gid <GID>                  GID for --print-fstab (default: current group)
  -h, --help                   Show this help message
EOF
}

log_info() {
  printf '[INFO] %s\n' "$1"
}

log_ok() {
  printf '[OK]   %s\n' "$1"
}

log_warn() {
  SAFETY_WARNINGS=$((SAFETY_WARNINGS + 1))
  printf '[WARN] %s\n' "$1"
}

log_err() {
  SAFETY_ERRORS=$((SAFETY_ERRORS + 1))
  printf '[ERR]  %s\n' "$1"
}

normalize_path() {
  local p="$1"
  if [[ "$p" == "/" ]]; then
    printf '/'
    return
  fi
  while [[ "$p" == */ && "$p" != "/" ]]; do
    p="${p%/}"
  done
  printf '%s' "$p"
}

unescape_mount_path() {
  local raw="$1"
  raw="${raw//\\040/ }"
  raw="${raw//\\011/$'\t'}"
  raw="${raw//\\012/$'\n'}"
  raw="${raw//\\134/\\}"
  printf '%s' "$raw"
}

# Resolve filesystem type for a given path using longest-prefix match in PROC_MOUNTS
detect_path_fstype() {
  local target_path
  target_path="$(normalize_path "$1")"
  local best_len=0
  local best_fs="unknown"
  local best_mp=""

  if [[ ! -r "$PROC_MOUNTS" ]]; then
    printf 'unknown|'
    return
  fi

  local dev mp fstype opts dump pass
  while IFS=' ' read -r dev mp fstype opts dump pass || [[ -n "${dev:-}" ]]; do
    [[ -z "${dev:-}" || "${dev:0:1}" == "#" ]] && continue
    mp="$(unescape_mount_path "$mp")"
    mp="$(normalize_path "$mp")"

    local matched=0
    if [[ "$mp" == "/" ]]; then
      matched=1
    elif [[ "$target_path" == "$mp" || "$target_path" == "$mp/"* ]]; then
      matched=1
    fi

    if [[ "$matched" -eq 1 ]]; then
      local mp_len="${#mp}"
      if (( mp_len >= best_len )); then
        best_len="$mp_len"
        best_fs="$fstype"
        best_mp="$mp"
      fi
    fi
  done < "$PROC_MOUNTS"

  printf '%s|%s' "$best_fs" "$best_mp"
}

is_ntfs_or_windows_fs() {
  case "$1" in
    ntfs|ntfs3|ntfs-3g|fuseblk|vfat|exfat|drvfs|9p)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

print_dirty_bit_guidance() {
  cat <<EOF

--- NTFS Dirty Bit / Windows Fast Startup Safe Recovery Guidance ---
If mounting fails with 'ntfs3: volume is dirty' (or Windows Fast Startup locked NTFS):
  1. Do NOT run 'ntfsfix' automatically from Linux (it does not perform full NTFS repair
     and can risk metadata inconsistency on a hibernated volume).
  2. Boot into Windows 11, open an Administrator Command Prompt / PowerShell, and run:
       powercfg /h off
     (Disables Windows Fast Startup & Hibernation so NTFS unmounts cleanly.)
  3. If the volume is still marked dirty, run native Windows repair:
       chkdsk K: /f
  4. Perform a full Windows shutdown (not sleep/hibernate), then boot Ubuntu 24.04.5 LTS.
  5. Verify the partition UUID with:
       lsblk -f
     and mount strictly read-only ('ro') at ${KDRIVE_MOUNT}.
--------------------------------------------------------------------
EOF
}

print_fstab_snippet() {
  local uuid_val="${FSTAB_UUID:-<REPLACE_WITH_NVME1N1_NTFS_UUID>}"
  cat <<EOF
# Safe read-only NTFS /etc/fstab entry for Windows K:\Models (nvme1n1)
# 1) Find the exact NTFS partition UUID on nvme1n1:
#      lsblk -o NAME,PATH,FSTYPE,LABEL,UUID,SIZE /dev/nvme1n1
# 2) Create mount point once:
#      sudo mkdir -p ${KDRIVE_MOUNT}
# 3) Append the following line to /etc/fstab (read-only, nofail, noexec, nodev, nosuid):
UUID=${uuid_val}  ${KDRIVE_MOUNT}  ntfs3  ro,nofail,noexec,nodev,nosuid,uid=${FSTAB_UID},gid=${FSTAB_GID},dmask=022,fmask=133,iocharset=utf8  0  0

# 4) Test without rebooting:
#      sudo mount -a
#      grep " ${KDRIVE_MOUNT} " /proc/mounts
EOF
  print_dirty_bit_guidance
}

# ------------------------------------------------------------------------------
# Safety Checks
# ------------------------------------------------------------------------------
check_os_environment() {
  log_info "Check 1/5: Inspecting OS environment via ${PROC_VERSION}"
  if [[ ! -r "$PROC_VERSION" ]]; then
    OS_ENV="unknown"
    log_warn "Cannot read ${PROC_VERSION}; unable to distinguish bare-metal Linux vs WSL2."
    return
  fi

  local ver_content
  ver_content="$(<"$PROC_VERSION")"
  if [[ "${ver_content,,}" == *"microsoft"* || "${ver_content,,}" == *"wsl"* ]]; then
    OS_ENV="wsl2"
    log_warn "Detected WSL2 kernel (${PROC_VERSION}). Bare-metal Ubuntu 24.04.5 LTS with direct nvme1n1 ntfs3 read-only mount is expected; WSL2 uses drvfs (/mnt/k) with different I/O and locking semantics."
  else
    OS_ENV="bare-metal"
    log_ok "Detected bare-metal Linux kernel."
  fi
}

check_kdrive_mount() {
  log_info "Check 2/5: Inspecting ${KDRIVE_MOUNT} mount state via ${PROC_MOUNTS}"
  if [[ ! -r "$PROC_MOUNTS" ]]; then
    log_err "Cannot read ${PROC_MOUNTS}; cannot verify read-only NTFS mount."
    return
  fi

  local target_mp
  target_mp="$(normalize_path "$KDRIVE_MOUNT")"
  local dev mp fstype opts dump pass
  while IFS=' ' read -r dev mp fstype opts dump pass || [[ -n "${dev:-}" ]]; do
    [[ -z "${dev:-}" || "${dev:0:1}" == "#" ]] && continue
    mp="$(unescape_mount_path "$mp")"
    mp="$(normalize_path "$mp")"
    if [[ "$mp" == "$target_mp" ]]; then
      MOUNT_PRESENT=1
      MOUNT_FSTYPE="$fstype"
      MOUNT_OPTS="$opts"
    fi
  done < "$PROC_MOUNTS"

  if [[ "$MOUNT_PRESENT" -eq 0 ]]; then
    log_err "${KDRIVE_MOUNT} is NOT mounted in ${PROC_MOUNTS}. Run with --print-fstab for a safe read-only /etc/fstab entry."
    return
  fi

  case "$MOUNT_FSTYPE" in
    ntfs3|fuseblk|ntfs-3g)
      MOUNT_FS_VALID=1
      log_ok "Mounted filesystem type at ${KDRIVE_MOUNT}: ${MOUNT_FSTYPE}"
      ;;
    *)
      MOUNT_FS_VALID=0
      log_warn "Unexpected filesystem type at ${KDRIVE_MOUNT}: '${MOUNT_FSTYPE}' (expected ntfs3, fuseblk, or ntfs-3g)."
      ;;
  esac

  local IFS=','
  local opt
  for opt in $MOUNT_OPTS; do
    if [[ "$opt" == "ro" ]]; then
      MOUNT_IS_RO=1
    elif [[ "$opt" == "rw" ]]; then
      MOUNT_IS_RW=1
    fi
  done

  if [[ "$MOUNT_IS_RW" -eq 1 ]]; then
    log_warn "DANGER: ${KDRIVE_MOUNT} is mounted READ-WRITE (rw)! To prevent NTFS data corruption across Windows/Ubuntu dual-boot, remount read-only (ro) immediately."
    log_err "Refusing unsafe rw NTFS mount at ${KDRIVE_MOUNT} (read-only 'ro' is required)."
  elif [[ "$MOUNT_IS_RO" -eq 1 ]]; then
    log_ok "${KDRIVE_MOUNT} is mounted strictly READ-ONLY (ro)."
  else
    log_err "Mount options for ${KDRIVE_MOUNT} do not explicitly contain 'ro': ${MOUNT_OPTS}"
  fi
}

check_dirty_bit_logs() {
  log_info "Check 3/5: Checking for Windows Fast Startup / NTFS dirty-bit indicators"
  if [[ -n "$DMESG_FILE" ]]; then
    if [[ ! -r "$DMESG_FILE" ]]; then
      log_warn "Specified --dmesg-file is not readable: ${DMESG_FILE}"
    elif grep -Eiq 'ntfs3.*volume is dirty|volume is dirty|ntfs.*dirty|hibernated' "$DMESG_FILE"; then
      DIRTY_BIT_DETECTED=1
      log_err "Detected NTFS dirty-bit / hibernation message in ${DMESG_FILE}. Automatic ntfsfix is disabled by design."
      print_dirty_bit_guidance
      return
    else
      log_ok "No NTFS dirty-bit errors found in ${DMESG_FILE}."
    fi
  fi

  if [[ "$MOUNT_PRESENT" -eq 0 ]]; then
    print_dirty_bit_guidance
  else
    log_ok "NTFS mount is active; automatic ntfsfix is never invoked."
  fi
}

discover_models_dir() {
  log_info "Check 4/5: Discovering model directory under ${KDRIVE_MOUNT} (priority: Models -> Strata/models -> models)"
  local primary="${KDRIVE_MOUNT}/Models"
  local fb1="${KDRIVE_MOUNT}/Strata/models"
  local fb2="${KDRIVE_MOUNT}/models"

  if [[ -d "$primary" ]]; then
    SOURCE_MODELS_DIR="$primary"
    SOURCE_MODELS_REASON="primary (K:\\Models)"
    log_ok "Selected primary models directory: ${SOURCE_MODELS_DIR}"
  elif [[ -d "$fb1" ]]; then
    SOURCE_MODELS_DIR="$fb1"
    SOURCE_MODELS_REASON="fallback (Strata/models)"
    log_warn "Primary ${primary} not found; using fallback directory: ${SOURCE_MODELS_DIR}"
  elif [[ -d "$fb2" ]]; then
    SOURCE_MODELS_DIR="$fb2"
    SOURCE_MODELS_REASON="fallback (models)"
    log_warn "Primary ${primary} not found; using fallback directory: ${SOURCE_MODELS_DIR}"
  else
    SOURCE_MODELS_DIR=""
    log_err "No models directory found under ${KDRIVE_MOUNT} (checked: Models, Strata/models, models)."
  fi
}

check_ext4_placement() {
  log_info "Check 5/5: Verifying Strata repo/build/cache and symlink target reside on ext4 (not NTFS)"
  local norm_kdrive norm_strata norm_target
  norm_kdrive="$(normalize_path "$KDRIVE_MOUNT")"
  norm_strata="$(normalize_path "$STRATA_REPO_DIR")"
  norm_target="$(normalize_path "$TARGET_MODELS_DIR")"

  # Check Strata repo directory
  if [[ "$norm_strata" == "$norm_kdrive" || "$norm_strata" == "$norm_kdrive/"* ]]; then
    STRATA_FS_OK=0
    log_err "Strata directory (${norm_strata}) is inside NTFS mount (${norm_kdrive}). Strata repo, build artifacts, and caches MUST reside on ext4 (e.g., ~/Strata)."
  else
    local res strata_fs strata_mp
    res="$(detect_path_fstype "$norm_strata")"
    strata_fs="${res%%|*}"
    strata_mp="${res#*|}"
    if [[ "$strata_fs" == "ext4" ]]; then
      STRATA_FS_OK=1
      log_ok "Strata directory (${norm_strata}) resolves to ext4 (mount: ${strata_mp})."
    elif is_ntfs_or_windows_fs "$strata_fs"; then
      STRATA_FS_OK=0
      log_err "Strata directory (${norm_strata}) resolves to non-Linux/NTFS filesystem '${strata_fs}' (mount: ${strata_mp}). Move Strata repo/build/cache to ext4 (~/Strata)."
    else
      STRATA_FS_OK=1
      log_warn "Strata directory (${norm_strata}) resolves to '${strata_fs}' (mount: ${strata_mp}); ext4 is recommended for Strata repo/build/cache."
    fi
  fi

  # Check target symlink directory
  if [[ "$norm_target" == "$norm_kdrive" || "$norm_target" == "$norm_kdrive/"* ]]; then
    TARGET_FS_OK=0
    log_err "Target symlink directory (${norm_target}) is inside read-only NTFS mount (${norm_kdrive}). Symlinks must be placed on ext4 (e.g., ~/Strata/models)."
  else
    local res2 target_fs target_mp
    res2="$(detect_path_fstype "$norm_target")"
    target_fs="${res2%%|*}"
    target_mp="${res2#*|}"
    if [[ "$target_fs" == "ext4" ]]; then
      TARGET_FS_OK=1
      log_ok "Target symlink directory (${norm_target}) resolves to ext4 (mount: ${target_mp})."
    elif is_ntfs_or_windows_fs "$target_fs"; then
      TARGET_FS_OK=0
      log_err "Target symlink directory (${norm_target}) resolves to non-Linux/NTFS filesystem '${target_fs}' (mount: ${target_mp}). Place symlinks on ext4 (~/Strata/models)."
    else
      TARGET_FS_OK=1
      log_warn "Target symlink directory (${norm_target}) resolves to '${target_fs}' (mount: ${target_mp}); ext4 is recommended."
    fi
  fi
}

# ------------------------------------------------------------------------------
# Symlink Bridge (Zero-Copy)
# ------------------------------------------------------------------------------
process_symlinks() {
  local apply="$1" # 0 = dry-run preview, 1 = apply symlinks only

  if [[ -z "$SOURCE_MODELS_DIR" || ! -d "$SOURCE_MODELS_DIR" ]]; then
    log_warn "Skipping symlink planning: no valid source models directory found."
    return
  fi

  local -a gguf_files=()
  while IFS= read -r -d '' f; do
    gguf_files+=("$f")
  done < <(find "$SOURCE_MODELS_DIR" -type f -iname '*.gguf' -print0 | sort -z)

  log_info "Discovered ${#gguf_files[@]} GGUF model file(s) in ${SOURCE_MODELS_DIR} (${SOURCE_MODELS_REASON})."
  if [[ "${#gguf_files[@]}" -eq 0 ]]; then
    log_warn "No *.gguf files found under ${SOURCE_MODELS_DIR}."
    return
  fi

  if [[ "$apply" -eq 1 ]]; then
    mkdir -p "$TARGET_MODELS_DIR"
  else
    if [[ ! -d "$TARGET_MODELS_DIR" ]]; then
      log_info "[DRY-RUN] Would create symlink directory: ${TARGET_MODELS_DIR}"
    fi
  fi

  local created=0 updated=0 unchanged=0 skipped_real=0
  local src_file rel_path dst_link dst_parent existing_target
  for src_file in "${gguf_files[@]}"; do
    rel_path="${src_file#${SOURCE_MODELS_DIR}/}"
    dst_link="${TARGET_MODELS_DIR}/${rel_path}"
    dst_parent="$(dirname "$dst_link")"

    if [[ -L "$dst_link" ]]; then
      existing_target="$(readlink "$dst_link")"
      if [[ "$existing_target" == "$src_file" ]]; then
        unchanged=$((unchanged + 1))
        log_ok "Symlink already up-to-date: ${dst_link} -> ${src_file}"
      else
        updated=$((updated + 1))
        if [[ "$apply" -eq 1 ]]; then
          mkdir -p "$dst_parent"
          ln -sfn "$src_file" "$dst_link"
          log_ok "Updated symlink: ${dst_link} -> ${src_file}"
        else
          log_info "[DRY-RUN] Would update symlink: ${dst_link} -> ${src_file}"
        fi
      fi
    elif [[ -e "$dst_link" ]]; then
      skipped_real=$((skipped_real + 1))
      log_warn "Skipping existing non-symlink file (will not overwrite or delete): ${dst_link}"
    else
      created=$((created + 1))
      if [[ "$apply" -eq 1 ]]; then
        mkdir -p "$dst_parent"
        ln -s "$src_file" "$dst_link"
        log_ok "Created symlink (zero-copy): ${dst_link} -> ${src_file}"
      else
        log_info "[DRY-RUN] Would create symlink (zero-copy): ${dst_link} -> ${src_file}"
      fi
    fi
  done

  log_info "Symlink summary (apply=${apply}): create=${created}, update=${updated}, unchanged=${unchanged}, skipped_real_files=${skipped_real}"
}

# ------------------------------------------------------------------------------
# Argument Parsing
# ------------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      MODE="dry-run"
      EXPLICIT_DRY_RUN=1
      shift
      ;;
    --check-only)
      MODE="check-only"
      shift
      ;;
    --print-fstab)
      MODE="print-fstab"
      shift
      ;;
    --apply-symlinks)
      if [[ "$EXPLICIT_DRY_RUN" -eq 0 ]]; then
        MODE="apply-symlinks"
      fi
      shift
      ;;
    --proc-version)
      [[ $# -lt 2 ]] && { echo "Missing argument for $1" >&2; exit 1; }
      PROC_VERSION="$2"
      shift 2
      ;;
    --proc-mounts)
      [[ $# -lt 2 ]] && { echo "Missing argument for $1" >&2; exit 1; }
      PROC_MOUNTS="$2"
      shift 2
      ;;
    --dmesg-file)
      [[ $# -lt 2 ]] && { echo "Missing argument for $1" >&2; exit 1; }
      DMESG_FILE="$2"
      shift 2
      ;;
    --kdrive-mount)
      [[ $# -lt 2 ]] && { echo "Missing argument for $1" >&2; exit 1; }
      KDRIVE_MOUNT="$(normalize_path "$2")"
      shift 2
      ;;
    --strata-repo-dir)
      [[ $# -lt 2 ]] && { echo "Missing argument for $1" >&2; exit 1; }
      STRATA_REPO_DIR="$(normalize_path "$2")"
      shift 2
      ;;
    --target-models-dir)
      [[ $# -lt 2 ]] && { echo "Missing argument for $1" >&2; exit 1; }
      TARGET_MODELS_DIR="$(normalize_path "$2")"
      shift 2
      ;;
    --uuid)
      [[ $# -lt 2 ]] && { echo "Missing argument for $1" >&2; exit 1; }
      FSTAB_UUID="$2"
      shift 2
      ;;
    --uid)
      [[ $# -lt 2 ]] && { echo "Missing argument for $1" >&2; exit 1; }
      FSTAB_UID="$2"
      shift 2
      ;;
    --gid)
      [[ $# -lt 2 ]] && { echo "Missing argument for $1" >&2; exit 1; }
      FSTAB_GID="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "$TARGET_MODELS_DIR" ]]; then
  TARGET_MODELS_DIR="$(normalize_path "${STRATA_REPO_DIR}/models")"
fi

# ------------------------------------------------------------------------------
# Main Execution
# ------------------------------------------------------------------------------
if [[ "$MODE" == "print-fstab" ]]; then
  print_fstab_snippet
  exit 0
fi

log_info "Mode: ${MODE} (K: mount=${KDRIVE_MOUNT}, Strata dir=${STRATA_REPO_DIR}, Target models dir=${TARGET_MODELS_DIR})"

check_os_environment
check_kdrive_mount
check_dirty_bit_logs
discover_models_dir
check_ext4_placement

case "$MODE" in
  check-only)
    log_info "Diagnostics complete: errors=${SAFETY_ERRORS}, warnings=${SAFETY_WARNINGS}"
    if [[ "$SAFETY_ERRORS" -gt 0 ]]; then
      exit 2
    fi
    exit 0
    ;;
  dry-run)
    process_symlinks 0
    log_info "Dry-run complete (no system or filesystem changes made): errors=${SAFETY_ERRORS}, warnings=${SAFETY_WARNINGS}"
    if [[ "$SAFETY_ERRORS" -gt 0 ]]; then
      exit 2
    fi
    exit 0
    ;;
  apply-symlinks)
    if [[ "$SAFETY_ERRORS" -gt 0 ]]; then
      log_err "Aborting --apply-symlinks due to ${SAFETY_ERRORS} safety error(s). Fix errors before creating symlinks."
      exit 2
    fi
    process_symlinks 1
    log_ok "Applied zero-copy symlinks cleanly: warnings=${SAFETY_WARNINGS}"
    exit 0
    ;;
esac
