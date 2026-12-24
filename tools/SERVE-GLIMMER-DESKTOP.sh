#!/usr/bin/env bash
# Launch Muse Glimmer 1.5-30B (RX 7800 XT, DFlash-2, 256K Q8_0 Global KV, optional LoRAs)
# as an OpenAI-compatible SSE server for the Strata Desktop App & external clients.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BIN="${STRATA_GLIMMER_BIN:-${REPO_ROOT}/build-glimmer-ninja/strata-glimmer}"
MODEL_DIR="${STRATA_GLIMMER_MODEL_DIR:-${HOME}/muse-glimmer-1.5}"
if [[ -f "${MODEL_DIR}/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf" ]]; then
  MODEL="${STRATA_GLIMMER_MODEL:-${MODEL_DIR}/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf}"
else
  MODEL="${STRATA_GLIMMER_MODEL:-${MODEL_DIR}/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf}"
fi
DFLASH="${MODEL_DIR}/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
HOST="${STRATA_GLIMMER_HOST:-127.0.0.1}"
PORT="${STRATA_GLIMMER_PORT:-8088}"
CTX="${STRATA_GLIMMER_CTX:-262144}"

if [[ ! -x "${BIN}" ]]; then
  echo "[SERVE-GLIMMER] Building strata-glimmer first..."
  bash "${REPO_ROOT}/tools/FAST-BUILD-GLIMMER-LINUX.sh" strata-glimmer
fi

unset STRATA_DRIVE_TEMP GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION
export LD_LIBRARY_PATH="/opt/rocm/lib:/opt/rocm/core-10.2/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

ARGS=(--serve --host "${HOST}" --port "${PORT}" --ctx "${CTX}" --model "${MODEL}")
if [[ "${STRATA_GLIMMER_NO_DFLASH2:-0}" != "1" && -f "${DFLASH}" ]]; then
  ARGS+=(--dflash-model "${DFLASH}")
fi

# Pass any extra CLI args (e.g., --lora PATH[:SCALE]) straight through
exec "${BIN}" "${ARGS[@]}" "$@"
