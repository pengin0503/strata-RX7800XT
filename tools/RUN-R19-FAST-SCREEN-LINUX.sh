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
    --out) OUT_JSON="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "[1/4] Running R19 hardware-free Python Roofline & triage unit tests..."
python3 -m unittest tools/test_rx7800xt_r19_roofline_triage.py

echo "[2/4] Compiling & running R19 C++20 primitives self-test (exact norm pruning, adaptive-T, MoE dedup)..."
TMP_BIN="$(mktemp /tmp/r19_primitives_test.XXXXXX)"
trap 'rm -f "$TMP_BIN"' EXIT
g++ -std=c++20 -O2 -Wall -Wextra -Iengine/include \
    engine/tests/r19_nine_pillar_primitives_test.cpp -o "$TMP_BIN"
"$TMP_BIN"

echo "[3/4] Running static shared-memory alignment & invariant audits..."
if [[ -f tools/audit_shared_align.py ]]; then
  python3 tools/audit_shared_align.py --summary || true
fi

echo "[4/4] Generating R19 Roofline summary & prioritized physical screening plan -> ${OUT_JSON}"
python3 tools/rx7800xt_r19_roofline_triage.py --mode summary ${EXACT_ONLY} --out "${OUT_JSON}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN COMPLETE] Review ${OUT_JSON}, then run matched ABBA arms via tools/bench_swift_q4lite.py or tools/swift_structural_search.py."
  exit 0
fi

echo "Next step: run the top prioritized arm from ${OUT_JSON} with matched --expert-cache-slots and --decode-wall-receipt."
