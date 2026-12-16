#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/3] Compiling & Running All R20+R21+R22 C++20 Test Suites ==="
CPP_COUNT=0
for t in engine/tests/r20_*_test.cpp engine/tests/r21_*_test.cpp engine/tests/r22_*_test.cpp; do
  [ -f "$t" ] || continue
  bin="/tmp/$(basename "$t" .cpp)"
  echo "  -> $t"
  g++ -std=c++20 -O2 -Wall -Wextra -Iengine/include "$t" -o "$bin"
  "$bin"
  CPP_COUNT=$((CPP_COUNT + 1))
done
echo "C++20 PASS: ${CPP_COUNT} suites"

echo "=== [2/3] Running All R20+R21+R22 Python Unit Test Suites ==="
python3 -m unittest discover -s tools -p "test_r2*.py" -v

echo "=== [3/3] Running R22 Cumulative Roofline Ledger Summary ==="
python3 tools/r22_cumulative_elimination_ledger.py
