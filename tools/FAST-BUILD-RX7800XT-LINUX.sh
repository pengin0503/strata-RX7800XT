#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata RX 7800 XT (gfx1101, ROCm 10.2) Fast Incremental Build Loop
#
# Reuses a persistent build directory (default: <repo>/build-rx7800xt-fast),
# auto-detects Ninja + mold/lld, validates the ROCm/HIP compiler cache key
# before enabling ccache/sccache, supports target-scoped rebuilds (--target),
# optional host pre-gate (--precheck), clean-build verification (--clean-check),
# and logs cold vs. warm phase timings to a JSONL ledger.
#
# Examples:
#   tools/FAST-BUILD-RX7800XT-LINUX.sh --dry-run
#   tools/FAST-BUILD-RX7800XT-LINUX.sh --target strata --precheck
#   tools/FAST-BUILD-RX7800XT-LINUX.sh --target hip_pf_cover_test --build-tests
#   tools/FAST-BUILD-RX7800XT-LINUX.sh --clean-check --target strata
#   tools/FAST-BUILD-RX7800XT-LINUX.sh --verify-cache-key
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

# Enforce RX 7800 XT (gfx1101) runtime/build hygiene (never override gfx arch or hw queues).
unset HSA_OVERRIDE_GFX_VERSION
unset GPU_MAX_HW_QUEUES

if ! command -v python3 >/dev/null 2>&1; then
  printf '[ERROR] python3 is required to run tools/rx7800xt_build_loop_timer.py\n' >&2
  exit 127
fi

exec python3 "${SCRIPT_DIR}/rx7800xt_build_loop_timer.py" \
  --repo-root "${REPO_ROOT}" \
  "$@"
