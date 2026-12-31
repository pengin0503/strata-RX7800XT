#!/usr/bin/env bash
# Run Nano's model-free kernel parity fixtures on gfx1101. No model downloads.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-}" in
  -h|--help)
    printf '%s\n' 'Usage: bash tools/RUN-NEMOCHONK-BOARD-LINUX.sh [build-directory]' \
      'Requires Linux, a ROCm HIP SDK, CMake >= 3.21 and a gfx1101 Wave32 GPU.' \
      'No model files are needed. Missing hardware fails the run.'
    exit 0 ;;
  -*) echo "Unknown option: $1" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo 'Specify at most one build directory' >&2; exit 2; fi
if [[ "$(uname -s)" != Linux ]]; then echo 'Linux is required' >&2; exit 2; fi
if [[ "${HSA_OVERRIDE_GFX_VERSION+x}" ]]; then
  echo 'Unset HSA_OVERRIDE_GFX_VERSION to verify the physical board' >&2
  exit 2
fi
# Configured but unused swap does not invalidate the board check. Measure
# actual occupied swap and page-in/out counters instead.
swap_unused() {
  awk 'NR==1 { header=($1=="Filename" && $4=="Used"); next }
       NF != 5 || $4 !~ /^[0-9]+$/ || $4 != 0 { bad=1 }
       END { exit !(header && !bad) }' /proc/swaps
}
swap_counters() {
  awk '$1=="pswpin" && $2~/^[0-9]+$/ { i=$2; ni++ }
       $1=="pswpout" && $2~/^[0-9]+$/ { o=$2; no++ }
       END { if (ni!=1 || no!=1) exit 1; print i, o }' /proc/vmstat
}
if ! swap_unused || ! swap_before="$(swap_counters)"; then
  echo 'Cannot verify zero actual Linux swap use and counters' >&2
  exit 2
fi
if (( $# == 0 )); then
  build="$(mktemp -d "${TMPDIR:-/tmp}/strata-nano-board.XXXXXXXX")"
  trap 'rm -rf -- "$build"' EXIT
else
  build="$1"
fi
cmake -S "$root/engine/src/nemochonk/board_tests" -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --parallel 3
# CTest otherwise treats a missing GPU (77) as a successful skip.
STRATA_REQUIRE_RX7800XT=1 ctest --test-dir "$build" --no-tests=error --verbose -R '^nemochonk_board_(router|gdp|dsa|prefill|dequant)$'
if ! swap_unused || ! swap_after="$(swap_counters)" || [[ "$swap_after" != "$swap_before" ]]; then
  echo 'Linux swap was occupied or paging counters changed during the board check' >&2
  exit 2
fi
