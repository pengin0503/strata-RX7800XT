#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata Linux 0-SSD Zero-Spill Audit
# Linux port of tools/zero_spill_audit.ps1
# Enforces vm.swappiness=0, SwapTotal=0, STRATA_DRIVE_TEMP unset, VRAM cap <= 15872
# ==============================================================================

JSON_MODE=0
SIMULATE=""
VRAM_CAP_MIB="${STRATA_HIP_SAFE_CAP_MIB:-15872}"

usage() {
  cat <<'EOF'
Usage: tools/ZERO-SPILL-AUDIT-LINUX.sh [OPTIONS]

Audits strict 0-SSD invariants on Ubuntu 24.04.5 LTS.

Options:
  --json            Emit JSON verdict
  --simulate-clean  Simulate clean 0-SSD environment (exit 0)
  --simulate-spill  Simulate swap/spill violation (exit 2)
  --help, -h        Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --json) JSON_MODE=1; shift ;;
    --simulate-clean) SIMULATE="clean"; shift ;;
    --simulate-spill) SIMULATE="spill"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

PASSED=1
REASONS=()

if [[ "${SIMULATE}" == "clean" ]]; then
  PASSED=1
  REASONS=("All 0-SSD invariants verified (simulated)")
elif [[ "${SIMULATE}" == "spill" ]]; then
  PASSED=0
  REASONS=("SwapTotal > 0 (simulated)" "STRATA_DRIVE_TEMP is set (simulated)")
else
  swappiness="$(cat /proc/sys/vm/swappiness 2>/dev/null || echo 60)"
  swap_total="$(awk '/^SwapTotal:/ {print $2+0}' /proc/meminfo 2>/dev/null || echo 1)"
  if [[ "${swappiness}" != "0" ]]; then
    PASSED=0; REASONS+=("vm.swappiness=${swappiness} (expected 0)")
  fi
  if [[ "${swap_total}" != "0" ]]; then
    PASSED=0; REASONS+=("SwapTotal=${swap_total} kB (expected 0)")
  fi
  if [[ -n "${STRATA_DRIVE_TEMP:-}" ]]; then
    PASSED=0; REASONS+=("STRATA_DRIVE_TEMP must be unset")
  fi
  if [[ "${VRAM_CAP_MIB}" -gt 15872 ]]; then
    PASSED=0; REASONS+=("STRATA_HIP_SAFE_CAP_MIB=${VRAM_CAP_MIB} exceeds 15872 MiB ceiling")
  fi
  [[ "${PASSED}" -eq 1 ]] && REASONS=("All 0-SSD invariants verified")
fi

VERDICT="PASS"
EXIT_CODE=0
if [[ "${PASSED}" -eq 0 ]]; then
  VERDICT="FAIL"
  EXIT_CODE=2
fi

if [[ "${JSON_MODE}" -eq 1 ]]; then
  python3 - "${VERDICT}" "${REASONS[@]}" << 'PYEOF'
import json, sys
verdict = sys.argv[1]
reasons = sys.argv[2:]
print(json.dumps({"verdict": verdict, "zero_ssd_passed": verdict == "PASS", "reasons": reasons}, indent=2))
PYEOF
else
  printf 'Zero-Spill 0-SSD Audit: %s\n' "${VERDICT}"
  for r in "${REASONS[@]}"; do
    printf '  - %s\n' "${r}"
  done
fi

exit "${EXIT_CODE}"
