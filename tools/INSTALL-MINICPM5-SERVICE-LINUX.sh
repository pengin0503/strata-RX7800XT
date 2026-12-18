#!/usr/bin/env bash
# ==============================================================================
# INSTALL-MINICPM5-SERVICE-LINUX.sh
# Generates and optionally installs a user-level systemd unit (strata-minicpm5.service)
# wrapping tools/SERVE-MINICPM5-RX7800XT-LINUX.sh with:
#   - MemorySwapMax=0 (strict 0-SSD / zero swap policy)
#   - LimitMEMLOCK=infinity
#   - HSA_OVERRIDE_GFX_VERSION & GPU_MAX_HW_QUEUES unset (native gfx1101)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVE_SCRIPT="${SCRIPT_DIR}/SERVE-MINICPM5-RX7800XT-LINUX.sh"

UNIT_NAME="strata-minicpm5.service"
UNIT_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
PRESET="256k-q5-vram"
MODEL_PATH=""
DRAFT_MODEL=""
DSPARK_QUANT="bf16"
CTX_LEN=""
KV_TYPE=""
HOST="127.0.0.1"
PORT="8080"
SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
NO_DSPARK=0
ENABLE_OPT=0
ENABLE_QWEN4_PORTS=0
PIN_ZEN5_CORES=0
INSTALL=0
ENABLE_NOW=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: INSTALL-MINICPM5-SERVICE-LINUX.sh [OPTIONS]

Options:
  --model PATH          Path to MiniCPM5 GGUF model (required unless --dry-run)
  --draft-model PATH    Optional DSpark draft GGUF path
  --dspark-quant FMT    DSpark draft quant: bf16 (default) | q4_k_m
  --preset NAME         Serve preset (default: 256k-q5-vram)
  --ctx N               Context length override
  --kv FMT              KV format override (octave3 | q4_0 | k8v4 | q8_0 | f16)
  --no-dspark           Disable DSpark speculative decoding
  --enable-opt          Enable core 6 STRATA_MINICPM5_* RDNA3/DSpark flags
  --enable-qwen4-ports  Enable 6 Qwen4-ported STRATA_MINICPM5_* flags
  --pin-zen5-cores      Pin to Ryzen 7 9700X physical cores 0-6
  --host ADDR           Bind host (default: 127.0.0.1)
  --port N              Bind port (default: 8080)
  --server-bin PATH     llama-server binary path (default: llama-server)
  --unit-name NAME      systemd unit filename (default: strata-minicpm5.service)
  --unit-dir DIR        User systemd directory (default: ~/.config/systemd/user)
  --install             Write unit file and run systemctl --user daemon-reload
  --enable              Implies --install and runs systemctl --user enable --now
  --dry-run             Print generated unit and systemctl commands without modifying disk
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)              MODEL_PATH="$2"; shift 2 ;;
    --draft-model|--draft) DRAFT_MODEL="$2"; shift 2 ;;
    --dspark-quant)       DSPARK_QUANT="$2"; shift 2 ;;
    --preset)             PRESET="$2"; shift 2 ;;
    --ctx)                CTX_LEN="$2"; shift 2 ;;
    --kv)                 KV_TYPE="$2"; shift 2 ;;
    --no-dspark)          NO_DSPARK=1; shift ;;
    --enable-opt)         ENABLE_OPT=1; shift ;;
    --enable-qwen4-ports) ENABLE_QWEN4_PORTS=1; shift ;;
    --pin-zen5-cores)     PIN_ZEN5_CORES=1; shift ;;
    --host)               HOST="$2"; shift 2 ;;
    --port)               PORT="$2"; shift 2 ;;
    --server-bin)         SERVER_BIN="$2"; shift 2 ;;
    --unit-name)          UNIT_NAME="$2"; shift 2 ;;
    --unit-dir)           UNIT_DIR="$2"; shift 2 ;;
    --install)            INSTALL=1; shift ;;
    --enable)             INSTALL=1; ENABLE_NOW=1; shift ;;
    --dry-run)            DRY_RUN=1; shift ;;
    -h|--help)            usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case "${DSPARK_QUANT,,}" in
  bf16|q4_k_m) DSPARK_QUANT="${DSPARK_QUANT,,}" ;;
  *) echo "Error: invalid --dspark-quant '${DSPARK_QUANT}' (expected bf16 or q4_k_m)" >&2; exit 2 ;;
esac

if [[ -z "${MODEL_PATH}" ]]; then
  if [[ ${DRY_RUN} -eq 1 ]]; then
    MODEL_PATH="${HOME}/models/minicpm5/MiniCPM5-15B-A2.5B-Q5_K_M.gguf"
  else
    echo "Error: --model PATH is required" >&2
    exit 2
  fi
fi

EXEC_ARGS=(
  "${SERVE_SCRIPT}"
  --preset "${PRESET}"
  --model "${MODEL_PATH}"
  --dspark-quant "${DSPARK_QUANT}"
  --host "${HOST}"
  --port "${PORT}"
  --server-bin "${SERVER_BIN}"
)

[[ -n "${DRAFT_MODEL}" ]] && EXEC_ARGS+=(--draft-model "${DRAFT_MODEL}")
[[ -n "${CTX_LEN}" ]] && EXEC_ARGS+=(--ctx "${CTX_LEN}")
[[ -n "${KV_TYPE}" ]] && EXEC_ARGS+=(--kv "${KV_TYPE}")
[[ ${NO_DSPARK} -eq 1 ]] && EXEC_ARGS+=(--no-dspark)
[[ ${ENABLE_OPT} -eq 1 ]] && EXEC_ARGS+=(--enable-opt)
[[ ${ENABLE_QWEN4_PORTS} -eq 1 ]] && EXEC_ARGS+=(--enable-qwen4-ports)
[[ ${PIN_ZEN5_CORES} -eq 1 ]] && EXEC_ARGS+=(--pin-zen5-cores)

EXEC_LINE=""
for arg in "${EXEC_ARGS[@]}"; do
  if [[ "${arg}" =~ [[:space:]\"\'\\] ]]; then
    EXEC_LINE+=" $(printf '%q' "${arg}")"
  else
    EXEC_LINE+=" ${arg}"
  fi
done
EXEC_LINE="${EXEC_LINE# }"

UNIT_CONTENT="[Unit]
Description=Strata MiniCPM5-15B-A2.5B + DSpark Inference Server (RX 7800 XT gfx1101)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$(cd "${SCRIPT_DIR}/.." && pwd)
# Native gfx1101 (RX 7800 XT): ensure HSA_OVERRIDE_GFX_VERSION and GPU_MAX_HW_QUEUES remain unset
UnsetEnvironment=HSA_OVERRIDE_GFX_VERSION GPU_MAX_HW_QUEUES
ExecStart=${EXEC_LINE}
Restart=on-failure
RestartSec=5
# Strict 0-SSD / zero-swap memory policy
MemorySwapMax=0
LimitMEMLOCK=infinity

[Install]
WantedBy=default.target"

UNIT_PATH="${UNIT_DIR}/${UNIT_NAME}"

echo "=== Strata MiniCPM5 User systemd Unit (${UNIT_NAME}) ==="
echo "  Target path : ${UNIT_PATH}"
echo ""
printf '%s\n' "${UNIT_CONTENT}"
echo ""

if [[ ${DRY_RUN} -eq 1 ]]; then
  echo "[dry-run] Would write unit to: ${UNIT_PATH}"
  echo "[dry-run] Would run: systemctl --user daemon-reload"
  if [[ ${ENABLE_NOW} -eq 1 ]]; then
    echo "[dry-run] Would run: systemctl --user enable --now ${UNIT_NAME}"
  fi
  exit 0
fi

if [[ ${INSTALL} -eq 0 ]]; then
  echo "Note: pass --install to write ${UNIT_PATH}, or --enable to install and start it."
  exit 0
fi

mkdir -p "${UNIT_DIR}"
printf '%s\n' "${UNIT_CONTENT}" > "${UNIT_PATH}"
echo "[OK] Wrote ${UNIT_PATH}"

if command -v systemctl >/dev/null 2>&1; then
  systemctl --user daemon-reload
  echo "[OK] systemctl --user daemon-reload"
  if [[ ${ENABLE_NOW} -eq 1 ]]; then
    systemctl --user enable --now "${UNIT_NAME}"
    echo "[OK] systemctl --user enable --now ${UNIT_NAME}"
  fi
else
  echo "[WARN] systemctl not found in PATH; unit written to ${UNIT_PATH} without daemon-reload" >&2
fi
