#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata Linux Safe hipBLASLt Tuning Wrapper (gfx1101)
# Linux port of tools/tune_hipblaslt_safe.ps1
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

unset HSA_OVERRIDE_GFX_VERSION
unset GPU_MAX_HW_QUEUES

export STRATA_HIP_SAFE_CAP_MIB="${STRATA_HIP_SAFE_CAP_MIB:-15872}"
export STRATA_HC_Q8=0
export STRATA_KV_FP8=0

WORKSPACE_MIB=128
DRY_RUN=1

usage() {
  cat <<'EOF'
Usage: tools/TUNE-HIPBLASLT-SAFE-LINUX.sh [OPTIONS]

Runs safe gfx1101 hipBLASLt tuning under Ubuntu 24.04.5 LTS ROCm 10.2 with
STRATA_HC_Q8=0, STRATA_KV_FP8=0, and 15872 MiB headless VRAM cap.

Options:
  --workspace-mib <int>  hipBLASLt workspace MiB (default: 128)
  --dry-run              Safe dry-run mode (default)
  --execute              Execute tuning script
  --help, -h             Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workspace-mib) WORKSPACE_MIB="$2"; shift 2 ;;
    --workspace-mib=*) WORKSPACE_MIB="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --execute) DRY_RUN=0; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

TUNE_SCRIPT="${REPO_ROOT}/tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh"
printf '[INFO] Safe hipBLASLt Tune | gfx1101 | Cap=%s MiB | Workspace=%s MiB | HC_Q8=0 | KV_FP8=0\n' \
  "${STRATA_HIP_SAFE_CAP_MIB}" "${WORKSPACE_MIB}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '[DRY-RUN] HIPBLASLT_WORKSPACE_MIB=%s bash "%s"\n' "${WORKSPACE_MIB}" "${TUNE_SCRIPT}"
else
  HIPBLASLT_WORKSPACE_MIB="${WORKSPACE_MIB}" bash "${TUNE_SCRIPT}"
fi
printf '[PASS] Safe hipBLASLt wrapper complete\n'
