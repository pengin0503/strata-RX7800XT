#!/usr/bin/env bash
# ==============================================================================
# APPLY-MINICPM5-PATCH.sh
# Checks and applies tools/patches/minicpm5_moe_arch.patch idempotently onto
# strata-llama and verifies runtime-wired STRATA_MINICPM5_* hooks across the
# 9 target strata-llama / ggml-cuda source files.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_FILE="${SCRIPT_DIR}/patches/minicpm5_moe_arch.patch"
LLAMA_DIR="${REPO_ROOT}/engine/third_party/strata-llama"

CHECK_ONLY=0
DRY_RUN=0
SKIP_HOOK_VERIFY=0

usage() {
  cat <<'EOF'
Usage: APPLY-MINICPM5-PATCH.sh [OPTIONS]

Options:
  --check             Check patch status and verify STRATA_MINICPM5_* runtime
                      hooks across strata-llama without modifying files.
  --dry-run           Print planned patch actions and hook scan results without
                      modifying files.
  --skip-hook-verify  Only check/apply minicpm5_moe_arch.patch; skip verifying
                      STRATA_MINICPM5_* hooks in strata-llama sources.
  -h, --help          Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)            CHECK_ONLY=1; shift ;;
    --dry-run)          DRY_RUN=1; shift ;;
    --skip-hook-verify) SKIP_HOOK_VERIFY=1; shift ;;
    -h|--help)          usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ! -f "${PATCH_FILE}" ]]; then
  echo "ERROR: Patch file not found: ${PATCH_FILE}" >&2
  exit 1
fi

cd "${REPO_ROOT}"

# ------------------------------------------------------------------------------
# 1. Check / apply minicpm5_moe_arch.patch
# ------------------------------------------------------------------------------
PATCH_STATUS=0
if git apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
  echo "[OK] minicpm5_moe_arch.patch is already applied."
elif git apply --check "${PATCH_FILE}" >/dev/null 2>&1; then
  if [[ ${CHECK_ONLY} -eq 1 ]]; then
    echo "[OK] minicpm5_moe_arch.patch is not yet applied and can be applied cleanly."
  elif [[ ${DRY_RUN} -eq 1 ]]; then
    echo "[DRY-RUN] Would apply: git apply ${PATCH_FILE}"
  else
    git apply "${PATCH_FILE}"
    echo "[OK] Applied minicpm5_moe_arch.patch cleanly."
  fi
else
  echo "[FAIL] minicpm5_moe_arch.patch neither applies cleanly nor reverses cleanly." >&2
  git apply --check "${PATCH_FILE}" || true
  PATCH_STATUS=1
fi

# ------------------------------------------------------------------------------
# 2. Verify runtime-wired STRATA_MINICPM5_* hooks across strata-llama
# ------------------------------------------------------------------------------
HOOK_FILES=(
  "src/models/minicpm5-moe.cpp"
  "src/models/dflash.cpp"
  "src/llama-kv-cache.cpp"
  "src/llama-context.cpp"
  "src/llama-model.cpp"
  "ggml/src/ggml-cuda/fattn.cu"
  "ggml/src/ggml-cuda/fattn-tile.cuh"
  "ggml/src/ggml-cuda/mmq.cu"
  "ggml/src/ggml-cuda/topk-moe.cu"
)

HOOK_STATUS=0
if [[ ${SKIP_HOOK_VERIFY} -eq 0 ]]; then
  echo ""
  echo "Verifying STRATA_MINICPM5_* runtime hooks in ${LLAMA_DIR}:"
  missing_count=0
  wired_count=0
  for rel in "${HOOK_FILES[@]}"; do
    fpath="${LLAMA_DIR}/${rel}"
    if [[ ! -f "${fpath}" ]]; then
      echo "  [MISSING FILE]  ${rel}"
      missing_count=$((missing_count + 1))
      continue
    fi
    match_count="$({ grep -Eo 'STRATA_MINICPM5_[A-Z0-9_]+' "${fpath}" || true; } | wc -l | tr -d ' ')"
    if [[ "${match_count}" -gt 0 ]]; then
      echo "  [OK]            ${rel} (${match_count} hook reference(s))"
      wired_count=$((wired_count + 1))
    else
      echo "  [MISSING HOOKS] ${rel} (0 STRATA_MINICPM5_* references)"
      missing_count=$((missing_count + 1))
    fi
  done
  echo "Hook verification summary: ${wired_count}/${#HOOK_FILES[@]} files wired."
  if [[ ${missing_count} -gt 0 ]]; then
    if [[ ${DRY_RUN} -eq 1 ]]; then
      echo "[DRY-RUN WARN] ${missing_count} file(s) missing STRATA_MINICPM5_* runtime hooks."
    else
      echo "[FAIL] ${missing_count} file(s) missing STRATA_MINICPM5_* runtime hooks." >&2
      HOOK_STATUS=1
    fi
  fi
fi

if [[ ${PATCH_STATUS} -ne 0 || ${HOOK_STATUS} -ne 0 ]]; then
  exit 1
fi
exit 0
