#!/usr/bin/env bash
# ==============================================================================
# DOWNLOAD-MINICPM5-STACK-LINUX.sh
# Turnkey GGUF Stack Downloader for MiniCPM5-15B-A2.5B + DSpark on Linux
#   - Main target: bartowski/MiniCPM5-15B-A2.5B-GGUF
#       Q5_K_M (default), Q4_K_M, IQ4_NL, Q4_K_L, Q4_K_S, IQ4_XS
#   - Draft target: openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF
#       bf16 (default: MiniCPM5-15B-A2.5B-DSpark.gguf, 862,445,472 B)
#       q4_k_m (optional extra VRAM headroom) or --dspark-url <custom>
# ==============================================================================
set -euo pipefail

DEST_DIR="${STRATA_MODELS_DIR:-${HOME}/models/minicpm5}"
QUANT="Q5_K_M"
DSPARK_QUANT="bf16"
DSPARK_URL=""
MIRROR="hf"
DRY_RUN=0

MAIN_REPO="bartowski/MiniCPM5-15B-A2.5B-GGUF"
DSPARK_REPO="openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF"
DSPARK_BF16_FILE="MiniCPM5-15B-A2.5B-DSpark.gguf"
DSPARK_BF16_BYTES=862445472

usage() {
  cat <<'EOF'
Usage: DOWNLOAD-MINICPM5-STACK-LINUX.sh [OPTIONS]

Options:
  --dir PATH            Target download directory (default: ~/models/minicpm5)
  --quant NAME          Main model quant: Q5_K_M (default) | Q4_K_M | IQ4_NL | Q4_K_L | Q4_K_S | IQ4_XS
  --dspark-quant FMT    DSpark draft quant: bf16 (default, 862,445,472 B) | q4_k_m | none
  --dspark-url URL      Custom direct URL for DSpark GGUF (overrides --dspark-quant repo lookup)
  --mirror NAME         Download mirror: hf (default) | modelscope
  --dry-run             Print resolved URLs, sizes, and commands without downloading
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir)          DEST_DIR="$2"; shift 2 ;;
    --quant)        QUANT="$2"; shift 2 ;;
    --dspark-quant) DSPARK_QUANT="$2"; shift 2 ;;
    --dspark-url)   DSPARK_URL="$2"; shift 2 ;;
    --mirror)       MIRROR="$2"; shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

QUANT_UPPER="${QUANT^^}"
MAIN_FILE=""
MAIN_EXPECTED_BYTES=0
MAIN_STRICT_SIZE=1

case "${QUANT_UPPER}" in
  Q5_K_M) MAIN_FILE="MiniCPM5-15B-A2.5B-Q5_K_M.gguf"; MAIN_EXPECTED_BYTES=11634537760; MAIN_STRICT_SIZE=1 ;;
  Q4_K_M) MAIN_FILE="MiniCPM5-15B-A2.5B-Q4_K_M.gguf"; MAIN_EXPECTED_BYTES=9775936800;  MAIN_STRICT_SIZE=1 ;;
  IQ4_NL) MAIN_FILE="MiniCPM5-15B-A2.5B-IQ4_NL.gguf"; MAIN_EXPECTED_BYTES=9775936800;  MAIN_STRICT_SIZE=1 ;;
  Q4_K_L) MAIN_FILE="MiniCPM5-15B-A2.5B-Q4_K_L.gguf"; MAIN_EXPECTED_BYTES=10590000000; MAIN_STRICT_SIZE=0 ;;
  Q4_K_S) MAIN_FILE="MiniCPM5-15B-A2.5B-Q4_K_S.gguf"; MAIN_EXPECTED_BYTES=9120000000;  MAIN_STRICT_SIZE=0 ;;
  IQ4_XS) MAIN_FILE="MiniCPM5-15B-A2.5B-IQ4_XS.gguf"; MAIN_EXPECTED_BYTES=8550000000;  MAIN_STRICT_SIZE=0 ;;
  *)
    echo "Error: invalid --quant '${QUANT}' (supported: Q5_K_M, Q4_K_M, IQ4_NL, Q4_K_L, Q4_K_S, IQ4_XS)" >&2
    exit 2
    ;;
esac

DSPARK_QUANT_LOWER="${DSPARK_QUANT,,}"
DSPARK_FILE=""
DSPARK_EXPECTED_BYTES=0
DSPARK_STRICT_SIZE=0

if [[ -n "${DSPARK_URL}" ]]; then
  DSPARK_FILE="$(basename "${DSPARK_URL%%\?*}")"
  [[ -z "${DSPARK_FILE}" || "${DSPARK_FILE}" == "/" ]] && DSPARK_FILE="MiniCPM5-15B-A2.5B-DSpark-custom.gguf"
  echo "[WARN] Using custom --dspark-url; official BF16 (${DSPARK_BF16_FILE}, ${DSPARK_BF16_BYTES} B) is recommended for max acceptance rate." >&2
else
  case "${DSPARK_QUANT_LOWER}" in
    bf16)
      DSPARK_FILE="${DSPARK_BF16_FILE}"
      DSPARK_EXPECTED_BYTES="${DSPARK_BF16_BYTES}"
      DSPARK_STRICT_SIZE=1
      ;;
    q4_k_m)
      DSPARK_FILE="MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf"
      DSPARK_EXPECTED_BYTES=0
      DSPARK_STRICT_SIZE=0
      echo "[WARN] --dspark-quant q4_k_m selected for extra VRAM headroom; official BF16 (${DSPARK_BF16_FILE}) is recommended for max acceptance rate." >&2
      ;;
    none)
      DSPARK_FILE=""
      ;;
    *)
      echo "Error: invalid --dspark-quant '${DSPARK_QUANT}' (supported: bf16, q4_k_m, none)" >&2
      exit 2
      ;;
  esac
fi

MIRROR_LOWER="${MIRROR,,}"
case "${MIRROR_LOWER}" in
  hf|huggingface)
    MIRROR_BASE="https://huggingface.co"
    MAIN_URL="${MIRROR_BASE}/${MAIN_REPO}/resolve/main/${MAIN_FILE}"
    DSPARK_RESOLVED_URL="${DSPARK_URL:-${MIRROR_BASE}/${DSPARK_REPO}/resolve/main/${DSPARK_FILE}}"
    ;;
  modelscope)
    MIRROR_BASE="https://modelscope.cn/models"
    MAIN_URL="${MIRROR_BASE}/${MAIN_REPO}/resolve/master/${MAIN_FILE}"
    DSPARK_RESOLVED_URL="${DSPARK_URL:-${MIRROR_BASE}/${DSPARK_REPO}/resolve/master/${DSPARK_FILE}}"
    ;;
  *)
    echo "Error: invalid --mirror '${MIRROR}' (supported: hf, modelscope)" >&2
    exit 2
    ;;
esac

detect_downloader() {
  if [[ "${MIRROR_LOWER}" == "hf" || "${MIRROR_LOWER}" == "huggingface" ]]; then
    if command -v hf >/dev/null 2>&1; then
      echo "hf"
      return 0
    fi
    if command -v huggingface-cli >/dev/null 2>&1; then
      echo "huggingface-cli"
      return 0
    fi
  fi
  if command -v curl >/dev/null 2>&1; then
    echo "curl"
    return 0
  fi
  echo "none"
}

DOWNLOADER="$(detect_downloader)"

file_size_bytes() {
  local path="$1"
  if stat -c%s "$path" >/dev/null 2>&1; then
    stat -c%s "$path"
  else
    wc -c < "$path" | tr -d '[:space:]'
  fi
}

verify_gguf_file() {
  local path="$1" expected="$2" strict="$3" label="$4"
  if [[ ! -f "$path" ]]; then
    echo "Error: missing downloaded file for ${label}: ${path}" >&2
    return 1
  fi
  local actual magic
  actual="$(file_size_bytes "$path")"
  magic="$(head -c 4 "$path" 2>/dev/null || true)"
  if [[ "${magic}" != "GGUF" ]]; then
    echo "Error: ${label} (${path}) does not have a valid GGUF header" >&2
    return 1
  fi
  if (( strict == 1 && expected > 0 )); then
    if (( actual != expected )); then
      echo "Error: ${label} size mismatch: got ${actual} B, expected ${expected} B" >&2
      return 1
    fi
    echo "[OK] ${label}: ${path} (${actual} B exact match, GGUF verified)"
  elif (( expected > 0 )); then
    local min_bytes=$(( expected * 80 / 100 ))
    if (( actual < min_bytes )); then
      echo "Error: ${label} appears truncated: got ${actual} B (< 80% of nominal ${expected} B)" >&2
      return 1
    fi
    echo "[OK] ${label}: ${path} (${actual} B, nominal ~${expected} B, GGUF verified)"
  else
    if (( actual <= 0 )); then
      echo "Error: ${label} is empty: ${path}" >&2
      return 1
    fi
    echo "[OK] ${label}: ${path} (${actual} B, GGUF verified)"
  fi
}

download_repo_file() {
  local repo="$1" filename="$2" url="$3" dest_path="$4"
  if [[ -n "${DSPARK_URL}" && "${dest_path}" == *"${DSPARK_FILE}" ]]; then
    curl -fL --retry 3 --retry-delay 2 -C - -o "${dest_path}" "${url}"
    return 0
  fi
  case "${DOWNLOADER}" in
    hf)
      hf download "${repo}" "${filename}" --local-dir "${DEST_DIR}"
      ;;
    huggingface-cli)
      huggingface-cli download "${repo}" "${filename}" --local-dir "${DEST_DIR}"
      ;;
    curl)
      curl -fL --retry 3 --retry-delay 2 -C - -o "${dest_path}" "${url}"
      ;;
    *)
      echo "Error: neither hf, huggingface-cli, nor curl is available in PATH" >&2
      exit 1
      ;;
  esac
}

echo "=== MiniCPM5-15B-A2.5B + DSpark Stack Downloader ==="
echo "  Target dir   : ${DEST_DIR}"
echo "  Mirror       : ${MIRROR_LOWER} (${MIRROR_BASE})"
echo "  Downloader   : ${DOWNLOADER}"
echo "  Main model   : ${MAIN_REPO}/${MAIN_FILE} (expected: ${MAIN_EXPECTED_BYTES} B, strict=${MAIN_STRICT_SIZE})"
echo "  Main URL     : ${MAIN_URL}"
if [[ -n "${DSPARK_FILE}" ]]; then
  echo "  DSpark draft : ${DSPARK_QUANT_LOWER} -> ${DSPARK_FILE} (expected: ${DSPARK_EXPECTED_BYTES} B, strict=${DSPARK_STRICT_SIZE})"
  echo "  DSpark URL   : ${DSPARK_RESOLVED_URL}"
else
  echo "  DSpark draft : disabled (--dspark-quant none)"
fi

if [[ ${DRY_RUN} -eq 1 ]]; then
  echo "  [dry-run] Would ensure directory '${DEST_DIR}' and download:"
  echo "    - ${DEST_DIR}/${MAIN_FILE}"
  if [[ -n "${DSPARK_FILE}" ]]; then
    echo "    - ${DEST_DIR}/${DSPARK_FILE}"
  fi
  exit 0
fi

if [[ "${DOWNLOADER}" == "none" ]]; then
  echo "Error: no downloader found (install huggingface_hub[cli] or curl)" >&2
  exit 1
fi

mkdir -p "${DEST_DIR}"

MAIN_DEST="${DEST_DIR}/${MAIN_FILE}"
echo "Downloading main model: ${MAIN_FILE} ..."
download_repo_file "${MAIN_REPO}" "${MAIN_FILE}" "${MAIN_URL}" "${MAIN_DEST}"
verify_gguf_file "${MAIN_DEST}" "${MAIN_EXPECTED_BYTES}" "${MAIN_STRICT_SIZE}" "Main (${QUANT_UPPER})"

if [[ -n "${DSPARK_FILE}" ]]; then
  DSPARK_DEST="${DEST_DIR}/${DSPARK_FILE}"
  echo "Downloading DSpark draft model: ${DSPARK_FILE} ..."
  download_repo_file "${DSPARK_REPO}" "${DSPARK_FILE}" "${DSPARK_RESOLVED_URL}" "${DSPARK_DEST}"
  verify_gguf_file "${DSPARK_DEST}" "${DSPARK_EXPECTED_BYTES}" "${DSPARK_STRICT_SIZE}" "DSpark (${DSPARK_QUANT_LOWER})"
fi

echo "Done. Models ready in ${DEST_DIR}"
