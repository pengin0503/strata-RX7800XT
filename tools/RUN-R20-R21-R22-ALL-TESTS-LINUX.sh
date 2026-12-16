#!/usr/bin/env bash
# Linux HOST contracts, not GPU performance tests. Preserve the original
# cumulative R20/R21/R22 scopes and the separate R19 and R24 entry points.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() { echo "usage: $0 [r19|r20|r21|r22|r24|all]" >&2; exit 2; }
(( $# <= 1 )) || usage
suite=${1-r22}
case "$suite" in
  r19|r20|r24) rounds=("$suite") ;;
  r21) rounds=(r20 r21) ;;
  r22) rounds=(r20 r21 r22) ;;
  all) rounds=(r19 r20 r21 r22 r24) ;;
  *) usage ;;
esac

# One private build per invocation. For incremental builds use the same
# rNN_host targets in an existing -DSTRATA_CHECKS_ONLY=HOST build tree.
build=$(mktemp -d "${TMPDIR:-/tmp}/strata-host.XXXXXXXX")
trap 'rm -rf -- "$build"' EXIT
cmake -S engine -B "$build" -DSTRATA_CHECKS_ONLY=HOST \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG"
cmake --build "$build" --target "${rounds[@]/%/_host}" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
labels=$(IFS='|'; echo "${rounds[*]}")
ctest --test-dir "$build" -L "^($labels)$" --no-tests=error --output-on-failure

# R19's fast-screen caller owns its Python triage and report.
[[ $suite != r19 ]] || exit 0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/tools:$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"
modules=()
shopt -s failglob
for round in "${rounds[@]}"; do
  [[ $round != r19 ]] || continue
  dir=tools
  [[ $round != r24 ]] || dir=tests
  for path in "$dir/test_${round}_"*.py; do
    modules+=("${path##*/}")
  done
done
python3 -m unittest -v "${modules[@]%.py}"

case "$suite" in
  r21|all) python3 tools/r21_cumulative_elimination_ledger.py --summary ;;
esac
case "$suite" in
  r22|all) python3 tools/r22_cumulative_elimination_ledger.py ;;
esac
case "$suite" in
  r24|all) python3 tools/r24_gpu_mcu_roofline_ledger.py ;;
esac
