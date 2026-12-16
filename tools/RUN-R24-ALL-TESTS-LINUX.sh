#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${TMPDIR:-/tmp}/strata_r24_gpu_mcu_tests"
mkdir -p "$BUILD_DIR"

echo "=== [R24 GPU-MCU] Compiling & Running 9 C++20 Test Suites (g++ -std=c++20 -O2 -Wall -Wextra) ==="
CPP_TESTS=(
  "tests/r24_gfx1101_cu_partition_test.cpp"
  "tests/r24_aql_doorbell_chain_test.cpp"
  "tests/r24_micro_fsm_lifecycle_test.cpp"
  "tests/r24_autonomous_decode_burst_test.cpp"
  "tests/r24_in_wgp_dynamic_moe_test.cpp"
  "tests/r24_in_wgp_constrained_sampling_test.cpp"
  "tests/r24_spec_autonomous_loop_test.cpp"
  "tests/r24_online_hidden_monitor_steering_test.cpp"
  "tests/r24_gpu_mcu_runtime_flags_test.cpp"
)

for src in "${CPP_TESTS[@]}"; do
  name="$(basename "$src" .cpp)"
  echo "--- [$name] ---"
  g++ -std=c++20 -O2 -Wall -Wextra -I"$ROOT_DIR" "$ROOT_DIR/$src" -o "$BUILD_DIR/$name"
  "$BUILD_DIR/$name"
done

echo "=== [R24 GPU-MCU] Running Python Verification & Roofline Ledger Suites ==="
PYTHONPATH="$ROOT_DIR/tools:${PYTHONPATH:-}" python3 -m unittest discover -s "$ROOT_DIR/tests" -p "test_r24_*.py" -v
python3 "$ROOT_DIR/tools/r24_gpu_mcu_roofline_ledger.py"

echo "=== [R24 GPU-MCU] ALL 11 SUITES PASSED ==="
