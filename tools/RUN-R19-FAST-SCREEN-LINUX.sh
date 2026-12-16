#!/usr/bin/env bash
# RX 7800 XT (gfx1101) R19 Fast Measurement, Roofline & Triage Loop (Ubuntu 24.04.5 / ROCm 10.2)
# Usage:
#   bash tools/RUN-R19-FAST-SCREEN-LINUX.sh --dry-run
#   bash tools/RUN-R19-FAST-SCREEN-LINUX.sh --exact-only --out r19_triage_plan.json
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DRY_RUN=0
EXACT_ONLY=""
OUT_JSON="r19_triage_plan.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --exact-only) EXACT_ONLY="--exact-only"; shift ;;
    --out) [[ $# -ge 2 && -n "$2" ]] || { echo "--out needs a path" >&2; exit 2; }; OUT_JSON="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "[1/4] Running R19 hardware-free Python Roofline & triage unit tests..."
python3 -m unittest tools/test_rx7800xt_r19_roofline_triage.py

echo "[2/4] Running the R19 C++20 prototype self-test..."
bash tools/RUN-R20-R21-R22-ALL-TESTS-LINUX.sh r19

echo "[3/4] Running static shared-memory alignment & invariant audits..."
if [[ -f tools/audit_shared_align.py ]]; then
  python3 tools/audit_shared_align.py --summary || true
fi

echo "[4/4] Generating R19 Roofline summary & unmeasured contrast catalog -> ${OUT_JSON}"
python3 tools/rx7800xt_r19_roofline_triage.py --mode summary ${EXACT_ONLY} --out "${OUT_JSON}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN COMPLETE] No physical benchmark was run. ${OUT_JSON} is metadata only."
  exit 0
fi

echo "For a physical comparison, use a registered bench_swift_q4lite.py --arm with pinned assets. See docs/SWIFT_Q4LITE_AB.md."
