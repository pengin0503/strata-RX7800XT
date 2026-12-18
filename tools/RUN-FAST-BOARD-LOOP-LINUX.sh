#!/usr/bin/env bash
# ==============================================================================
# RUN-FAST-BOARD-LOOP-LINUX.sh
#
# Thin single-entry Linux wrapper for tools/rx7800xt_fast_board_loop.py on
# Ubuntu 24.04.5 LTS + ROCm 10.2 (RX 7800 XT / gfx1101).
#
# Enforces clean ROCm environment hygiene (unsets HSA_OVERRIDE_GFX_VERSION and
# GPU_MAX_HW_QUEUES) and delegates all 4 stages (preflight -> focused smoke ->
# controlled paired A/B -> structured JSON+MD report) to Python.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
LOOP_PY="${SCRIPT_DIR}/rx7800xt_fast_board_loop.py"

if [[ ! -f "${LOOP_PY}" ]]; then
  echo "ERROR: missing runner script: ${LOOP_PY}" >&2
  exit 2
fi

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
if [[ -d "${ROCM_PATH}" ]]; then
  export ROCM_PATH
  export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/lib/llvm/bin:${PATH}"
  export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# Clean hazardous overrides for native gfx1101 KFD execution.
unset HSA_OVERRIDE_GFX_VERSION GPU_MAX_HW_QUEUES

# Auto-detect native gfx1101 HIP device index when HIP_VISIBLE_DEVICES is unset.
if [[ -z "${HIP_VISIBLE_DEVICES:-}" ]] && command -v rocminfo >/dev/null 2>&1; then
  GFX1101_IDX="$(rocminfo 2>/dev/null | awk '
    function flush_agent() {
      if (in_agent && is_gpu) {
        if (arch == "gfx1101") { print gpu_idx; found=1; exit 0 }
        gpu_idx++
      }
    }
    /^[[:space:]]*Agent[[:space:]]+[0-9]+/ { flush_agent(); in_agent=1; is_gpu=0; arch="" }
    in_agent && /^[[:space:]]*Device Type:[[:space:]]*GPU/ { is_gpu=1 }
    in_agent && /^[[:space:]]*Name:[[:space:]]*gfx[0-9a-z]+/ { if (arch == "") arch=$2 }
    END { if (!found) flush_agent() }
  ' || true)"
  if [[ "${GFX1101_IDX}" =~ ^[0-9]+$ ]]; then
    export HIP_VISIBLE_DEVICES="${GFX1101_IDX}"
    export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-${GFX1101_IDX}}"
  fi
fi

exec python3 "${LOOP_PY}" "$@"
