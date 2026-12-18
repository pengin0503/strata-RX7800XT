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
if ! awk 'NR==1 && $1=="Filename" { header=1 } END { exit !(header && NR==1) }' /proc/swaps; then
  echo 'Cannot verify that Linux swap is off' >&2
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
STRATA_REQUIRE_RX7800XT=1 ctest --test-dir "$build" --no-tests=error --verbose -R '^nemochonk_board_(router|gdp|dsa)$'
