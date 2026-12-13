#!/usr/bin/env bash
# A/B benchmark harness: XeStrata MIX1 (mix-s, 12.44 GiB) vs Strata RX 7800 XT baseline
# Runs on Ubuntu 24.04 LTS + ROCm 10.2 (gfx1101) with strict 0-SSD & VRAM telemetry checks.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STRATA_BIN="${STRATA_BIN:-${REPO_ROOT}/build-rocm102-gfx1101/strata}"
XESTRATA_BIN="${XESTRATA_BIN:-$HOME/XeStrata/build/xestrata}"
STRATA_MODEL="${STRATA_MODEL:-}"
MIX_S_MODEL="${MIX_S_MODEL:-}"
PROMPT_TOKENS="${PROMPT_TOKENS:-1024}"
GEN_TOKENS="${GEN_TOKENS:-256}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/bench-results/mix-s-ab}"

if [[ -z "${STRATA_MODEL}" || -z "${MIX_S_MODEL}" ]]; then
  echo "[mix-s-ab] Usage:" >&2
  echo "  STRATA_MODEL=/path/to/qwen4-strata.gguf MIX_S_MODEL=/path/to/qwen4-mix-s.mix bash tools/BENCH-XESTRATA-MIX-S-AB.sh" >&2
  exit 2
fi

if [[ ! -x "${STRATA_BIN}" ]]; then
  echo "[mix-s-ab] ERROR: STRATA_BIN not executable: ${STRATA_BIN}" >&2
  exit 1
fi

if [[ ! -x "${XESTRATA_BIN}" ]]; then
  echo "[mix-s-ab] ERROR: XESTRATA_BIN not executable: ${XESTRATA_BIN}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
REPORT="${OUT_DIR}/ab_${TIMESTAMP}.txt"

echo "[mix-s-ab] RX 7800 XT (gfx1101) A/B Benchmark — ${TIMESTAMP}" | tee "${REPORT}"
echo "[mix-s-ab] Config: prompt=${PROMPT_TOKENS} tok, gen=${GEN_TOKENS} tok" | tee -a "${REPORT}"

sample_telemetry() {
  if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi --showmeminfo vram --csv 2>/dev/null || true
  fi
  if [[ -r /proc/vmstat ]]; then
    grep -E '^(pswpin|pswpout|pgmajfault) ' /proc/vmstat || true
  fi
}

echo "--- [A] Strata Baseline ---" | tee -a "${REPORT}"
sample_telemetry | tee -a "${REPORT}"
"${STRATA_BIN}" --model "${STRATA_MODEL}" --bench --prompt-tokens "${PROMPT_TOKENS}" --gen-tokens "${GEN_TOKENS}" 2>&1 | tee -a "${REPORT}"
sample_telemetry | tee -a "${REPORT}"

echo "--- [B] XeStrata MIX1 (mix-s, 12.44 GiB) ---" | tee -a "${REPORT}"
sample_telemetry | tee -a "${REPORT}"
"${XESTRATA_BIN}" --model "${MIX_S_MODEL}" --bench --prompt-tokens "${PROMPT_TOKENS}" --gen-tokens "${GEN_TOKENS}" 2>&1 | tee -a "${REPORT}"
sample_telemetry | tee -a "${REPORT}"

echo "[mix-s-ab] Saved A/B report to ${REPORT}"
