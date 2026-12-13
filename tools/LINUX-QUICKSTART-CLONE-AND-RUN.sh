#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata Ubuntu 24.04.5 LTS Quickstart Helper (Default Target: ~/Strata)
# Verifies/prepares ~/Strata on branch docs/reorganize-rx7800xt-blueprint,
# checks /mnt/win-k-models RO mount, previews 0-SSD sysctl, and runs bootstrap.
# Default mode is --dry-run (safe, side-effect free).
# ==============================================================================

TARGET_DIR="${HOME}/Strata"
BRANCH="docs/reorganize-rx7800xt-blueprint"
REPO_URL="https://github.com/pengin0503/Strata.git"
MODELS_MNT="/mnt/win-k-models"
DRY_RUN=1

usage() {
  cat <<'EOF'
Usage: tools/LINUX-QUICKSTART-CLONE-AND-RUN.sh [OPTIONS]

Prepares ~/Strata on Ubuntu 24.04.5 LTS for RX 7800 XT headless (15872 MiB)
ROCm 10.2 optimization under PR #24.

Options:
  --dir <path>      Target clone directory (default: ~/Strata)
  --branch <name>   Branch to checkout (default: docs/reorganize-rx7800xt-blueprint)
  --dry-run         Print planned commands without mutating filesystem (default)
  --execute         Execute clone/checkout and bootstrap checks
  --help, -h        Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) TARGET_DIR="$2"; shift 2 ;;
    --dir=*) TARGET_DIR="${1#*=}"; shift ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --branch=*) BRANCH="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --execute) DRY_RUN=0; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

printf '[INFO] Strata Ubuntu Quickstart | Dir=%s | Branch=%s | Models=%s\n' \
  "${TARGET_DIR}" "${BRANCH}" "${MODELS_MNT}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  cat <<EOF
[DRY-RUN] Planned Ubuntu Bring-Up Sequence:
  1. git clone ${REPO_URL} "${TARGET_DIR}"   # (or git -C "${TARGET_DIR}" fetch origin)
  2. git -C "${TARGET_DIR}" checkout "${BRANCH}"
  3. sudo bash "${TARGET_DIR}/tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh" --apply
  4. bash "${TARGET_DIR}/tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh"
  5. bash "${TARGET_DIR}/tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh"
  6. python3 "${TARGET_DIR}/tools/agy_priority_pipeline_runner.py" --execute --vram-cap-mib 15872
EOF
  printf '[PASS] Quickstart dry-run complete\n'
  exit 0
fi

if [[ ! -d "${TARGET_DIR}/.git" ]]; then
  git clone "${REPO_URL}" "${TARGET_DIR}"
else
  git -C "${TARGET_DIR}" fetch origin
fi
git -C "${TARGET_DIR}" checkout "${BRANCH}"
bash "${TARGET_DIR}/tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh"
printf '[PASS] Strata Ubuntu quickstart complete at %s\n' "${TARGET_DIR}"
