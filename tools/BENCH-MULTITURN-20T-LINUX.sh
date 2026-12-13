#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata Linux 20-Turn Multi-Turn Benchmark Wrapper
# Linux port of tools/BENCH-MULTITURN-20T-WIN11.ps1 wrapping tools/bench_multiturn_20t.py
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

unset HSA_OVERRIDE_GFX_VERSION
unset GPU_MAX_HW_QUEUES

TURNS=20
VRAM_CAP_MIB=15872
ENDPOINT="http://127.0.0.1:8080/v1/chat/completions"
DRY_RUN=1
OS_TAG="[Linux-ROCm10.2-headless]"

usage() {
  cat <<'EOF'
Usage: tools/BENCH-MULTITURN-20T-LINUX.sh [OPTIONS]

Wraps cross-platform tools/bench_multiturn_20t.py under Ubuntu 24.04.5 LTS ROCm 10.2.

Options:
  --turns <int>         Number of turns (default: 20)
  --vram-cap-mib <int>  STRATA_HIP_SAFE_CAP_MIB (default: 15872)
  --endpoint <url>      Server endpoint (default: http://127.0.0.1:8080/v1/chat/completions)
  --dry-run             Safe dry-run mode (default)
  --execute             Execute against running Strata server
  --help, -h            Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --turns) TURNS="$2"; shift 2 ;;
    --turns=*) TURNS="${1#*=}"; shift ;;
    --vram-cap-mib) VRAM_CAP_MIB="$2"; shift 2 ;;
    --vram-cap-mib=*) VRAM_CAP_MIB="${1#*=}"; shift ;;
    --endpoint) ENDPOINT="$2"; shift 2 ;;
    --endpoint=*) ENDPOINT="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --execute) DRY_RUN=0; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

[[ "${VRAM_CAP_MIB}" == "15360" ]] && OS_TAG="[Linux-ROCm10.2-display]"
export STRATA_HIP_SAFE_CAP_MIB="${VRAM_CAP_MIB}"

PY_BENCH="${REPO_ROOT}/tools/bench_multiturn_20t.py"
if [[ ! -f "${PY_BENCH}" ]]; then
  printf '[ERROR] Missing cross-platform bench script: %s\n' "${PY_BENCH}" >&2
  exit 2
fi

printf '[INFO] Multi-Turn 20T Bench | OS=%s | Cap=%s MiB | Turns=%s\n' "${OS_TAG}" "${VRAM_CAP_MIB}" "${TURNS}"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '[DRY-RUN] STRATA_HIP_SAFE_CAP_MIB=%s python3 "%s" --endpoint "%s" --turns %s\n' \
    "${VRAM_CAP_MIB}" "${PY_BENCH}" "${ENDPOINT}" "${TURNS}"
else
  python3 "${PY_BENCH}" --endpoint "${ENDPOINT}" --turns "${TURNS}"
fi
printf '[PASS] Multi-turn wrapper complete\n'
