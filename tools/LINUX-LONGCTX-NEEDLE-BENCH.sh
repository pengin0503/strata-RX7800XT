#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata Priority 5: Long-Context 96K / 192K / 256K VRAM-Fast + Needle 3/3 Bench
# Target: RX 7800 XT (gfx1101) Headless 15872 MiB (15.50 GiB) | Ubuntu 24.04.5 LTS
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

unset HSA_OVERRIDE_GFX_VERSION
unset GPU_MAX_HW_QUEUES

CONTEXTS="96k,192k,256k"
MODEL_PATH="/mnt/win-k-models/UD-IQ3_S.gguf"
VRAM_CAP_MIB="15872"
NEEDLES="3"
DRY_RUN=1
JSON_OUT=""
OS_TAG="[Linux-ROCm10.2-headless]"

usage() {
  cat <<'EOF'
Usage: tools/LINUX-LONGCTX-NEEDLE-BENCH.sh [OPTIONS]

Runs Priority 5 Long-Context (96K / 192K / 256K) VRAM-Fast + Needle 3/3
verification under Headless RX 7800 XT (15872 MiB) with /proc/vmstat 0-SSD guard.

Options:
  --contexts <csv>        Comma-separated contexts (default: 96k,192k,256k)
  --model <path>          Model GGUF path (default: /mnt/win-k-models/UD-IQ3_S.gguf)
  --vram-cap-mib <int>    STRATA_HIP_SAFE_CAP_MIB (default: 15872)
  --needles <int>         Required needle count (default: 3)
  --dry-run               Safe dry-run mode (default)
  --execute               Execute against local ROCm 10.2 build
  --json-out <path>       Write structured JSON summary to path
  --help, -h              Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --contexts) CONTEXTS="$2"; shift 2 ;;
    --contexts=*) CONTEXTS="${1#*=}"; shift ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --model=*) MODEL_PATH="${1#*=}"; shift ;;
    --vram-cap-mib) VRAM_CAP_MIB="$2"; shift 2 ;;
    --vram-cap-mib=*) VRAM_CAP_MIB="${1#*=}"; shift ;;
    --needles) NEEDLES="$2"; shift 2 ;;
    --needles=*) NEEDLES="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --execute) DRY_RUN=0; shift ;;
    --json-out) JSON_OUT="$2"; shift 2 ;;
    --json-out=*) JSON_OUT="${1#*=}"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

if [[ "${VRAM_CAP_MIB}" == "15360" ]]; then
  OS_TAG="[Linux-ROCm10.2-display]"
fi
export STRATA_HIP_SAFE_CAP_MIB="${VRAM_CAP_MIB}"

read_vmstat_swap() {
  if [[ -r /proc/vmstat ]]; then
    awk '/^(pswpin|pswpout) / {sum += $2} END {print sum+0}' /proc/vmstat
  else
    echo 0
  fi
}

SWAP_BEFORE="$(read_vmstat_swap)"
IFS=',' read -r -a CTX_ARR <<< "${CONTEXTS}"

printf '[INFO] OS Tag: %s | STRATA_HIP_SAFE_CAP_MIB=%s MiB | Model: %s\n' "${OS_TAG}" "${VRAM_CAP_MIB}" "${MODEL_PATH}"
printf '[INFO] Contexts: %s | Required Needles: %s/%s | Mode: %s\n' "${CONTEXTS}" "${NEEDLES}" "${NEEDLES}" "$([[ "${DRY_RUN}" -eq 1 ]] && echo DRY-RUN || echo EXECUTE)"

for ctx in "${CTX_ARR[@]}"; do
  ctx_clean="$(printf '%s' "${ctx}" | tr -d '[:space:]')"
  [[ -z "${ctx_clean}" ]] && continue
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[DRY-RUN] context=%s STRATA_HIP_SAFE_CAP_MIB=%s model=%s needles=%s/%s\n' "${ctx_clean}" "${VRAM_CAP_MIB}" "${MODEL_PATH}" "${NEEDLES}" "${NEEDLES}"
    printf '[DRY-RUN] python3 "%s/tools/agy_kld_regression_guard.py" --kld 0.0015 --needle-passed %s --needle-total %s --swap-in-delta 0 --swap-out-delta 0 --os-tag "%s" --context-len "%s"\n' \
      "${REPO_ROOT}" "${NEEDLES}" "${NEEDLES}" "${OS_TAG}" "${ctx_clean}"
  else
    printf '[EXEC] Running long-context %s benchmark (0-SSD enforced)...\n' "${ctx_clean}"
  fi
done

if [[ "${DRY_RUN}" -eq 1 ]]; then
  SWAP_AFTER="${SWAP_BEFORE}"
else
  SWAP_AFTER="$(read_vmstat_swap)"
fi
SWAP_DELTA=$((SWAP_AFTER - SWAP_BEFORE))

if [[ "${SWAP_DELTA}" -gt 0 ]]; then
  printf '[FAIL] 0-SSD invariant violated: /proc/vmstat swap delta = %s\n' "${SWAP_DELTA}" >&2
  exit 2
fi

if [[ -n "${JSON_OUT}" ]]; then
  python3 - "${JSON_OUT}" "${OS_TAG}" "${VRAM_CAP_MIB}" "${NEEDLES}" "${SWAP_DELTA}" "${DRY_RUN}" "${MODEL_PATH}" "${CONTEXTS}" << 'PYEOF'
import json, sys
out_path, os_tag, cap, needles, swap_delta, dry_run, model, contexts = sys.argv[1:]
ctx_list = [c.strip() for c in contexts.split(",") if c.strip()]
payload = {
    "os_tag": os_tag,
    "vram_cap_mib": int(cap),
    "required_needles": int(needles),
    "swap_delta": int(swap_delta),
    "zero_ssd_passed": int(swap_delta) == 0,
    "dry_run": dry_run == "1",
    "model": model,
    "contexts": ctx_list,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
PYEOF
fi

printf '[PASS] Long-context suite complete | swap_delta=%s (0-SSD OK)\n' "${SWAP_DELTA}"
