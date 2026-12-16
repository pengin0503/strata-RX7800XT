#!/usr/bin/env bash
# RX 7800 XT (gfx1101) R20 10-Lane 9-Pillar Unified Verification Suite
# Compiles and runs all 6 C++20 hardware-free primitive suites and all 4 Python
# unittest suites across Lanes 01–10.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TMP_DIR="$(mktemp -d /tmp/strata_r20_tests.XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "=== [1/2] Compiling & running R20 C++20 primitive tests (Lanes 01, 02, 03, 04, 06, 07) ==="
CPP_TESTS=(
  "engine/tests/r20_gdn_compact_decode_test.cpp"
  "engine/tests/r20_q6_head_norm_prune_test.cpp"
  "engine/tests/r20_moe_cross_row_dma_test.cpp"
  "engine/tests/r20_moe_shared_fusion_plan_test.cpp"
  "engine/tests/r20_adaptive_spec_engine_test.cpp"
  "engine/tests/r20_qsa_kv_hot_window_test.cpp"
)

for src in "${CPP_TESTS[@]}"; do
  name="$(basename "$src" .cpp)"
  echo "  -> Building & running ${name}..."
  g++ -std=c++20 -O2 -Wall -Wextra -Iengine/include "$src" -o "${TMP_DIR}/${name}"
  "${TMP_DIR}/${name}"
done

echo ""
echo "=== [2/2] Running R20 Python unittest suites (Lanes 05, 08, 09, 10) ==="
PYTHONPATH="tools:${PYTHONPATH:-}" python3 -m unittest \
  tools/test_r20_prefill_decode_arena_planner.py \
  tools/test_r20_fast_ab_receipt_verifier.py \
  tools/test_r20_roofline_counter_inverter.py \
  tools/test_r20_pareto_arm_search.py

echo ""
echo "ALL 10 R20 LANES PASSED."
