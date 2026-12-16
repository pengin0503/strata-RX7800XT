#!/usr/bin/env bash
# RX 7800 XT (gfx1101) R20+R21 20-Lane Cumulative Verification Suite
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TMP_DIR="$(mktemp -d /tmp/strata_r20_r21_tests.XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "=== [1/3] Compiling & running ALL 15 C++20 primitive suites (R20 + R21) ==="
for src in engine/tests/r20_*.cpp engine/tests/r21_*.cpp; do
  name="$(basename "$src" .cpp)"
  echo "  -> $name"
  g++ -std=c++20 -O2 -Wall -Wextra -Iengine/include "$src" -o "${TMP_DIR}/${name}"
  "${TMP_DIR}/${name}"
done

echo ""
echo "=== [2/3] Running ALL 5 Python unittest suites (R20 + R21) ==="
PYTHONPATH="tools:${PYTHONPATH:-}" python3 -m unittest \
  tools/test_r20_prefill_decode_arena_planner.py \
  tools/test_r20_fast_ab_receipt_verifier.py \
  tools/test_r20_roofline_counter_inverter.py \
  tools/test_r20_pareto_arm_search.py \
  tools/test_r21_cumulative_elimination_ledger.py

echo ""
echo "=== [3/3] Running R21 Cumulative Roofline Ledger & Hard-Invariant Audit ==="
python3 tools/r21_cumulative_elimination_ledger.py --summary
echo "ALL 20 R20+R21 LANES PASSED."
