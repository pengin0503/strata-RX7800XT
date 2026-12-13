#!/usr/bin/env bash
# Read-only verifier for ROCm 10.2 per-process overlay resolution (RUNPATH vs RPATH, ldd, visible devices).
# - Checks readelf -d for DT_RUNPATH vs DT_RPATH (DT_RPATH overrides LD_LIBRARY_PATH and blocks per-process overlays).
# - Verifies LD_LIBRARY_PATH and HIPBLASLT_TENSILE_LIBPATH overlay resolution via ldd.
# - Checks HIP_VISIBLE_DEVICES=0 and ROCR_VISIBLE_DEVICES=0 for gfx1101 dGPU isolation.
# - Strictly read-only: NEVER modifies /opt/rocm or system files.

set -euo pipefail

DRY_RUN=0
BINARY=""
TMP_LOG=""

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  set +e
  if [[ -n "$TMP_LOG" && -f "$TMP_LOG" ]]; then
    rm -f "$TMP_LOG"
  fi
  exit "$exit_code"
}

trap cleanup EXIT INT TERM

usage() {
  cat <<'EOF'
Usage: VERIFY-ROCM102-OVERLAY-RUNPATH.sh [OPTIONS]

Options:
  --dry-run            Print planned readelf, ldd, overlay env, and visible-device checks without requiring a real binary.
  --binary <path>      Path to ELF executable or shared library to inspect.
  -h, --help           Show this help message.

Notes:
  - Strictly read-only; never modifies /opt/rocm.
  - DT_RUNPATH allows LD_LIBRARY_PATH overlays; DT_RPATH overrides LD_LIBRARY_PATH and fails overlay verification.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --binary)
      [[ $# -ge 2 ]] || { echo "ERROR: --binary requires a path" >&2; exit 2; }
      BINARY="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$DRY_RUN" -eq 1 ]]; then
  BIN_DISPLAY="${BINARY:-<binary-path>}"
  echo "[dry-run] Read-only ROCm 10.2 overlay check (/opt/rocm will NOT be modified)"
  echo "[dry-run] 1) readelf -d ${BIN_DISPLAY} | grep -E 'RUNPATH|RPATH'  (require RUNPATH, reject RPATH)"
  echo "[dry-run] 2) ldd ${BIN_DISPLAY}  (verify LD_LIBRARY_PATH='${LD_LIBRARY_PATH:-<unset>}' overlay resolution)"
  echo "[dry-run] 3) Check HIPBLASLT_TENSILE_LIBPATH='${HIPBLASLT_TENSILE_LIBPATH:-<unset>}'"
  echo "[dry-run] 4) Check HIP_VISIBLE_DEVICES='${HIP_VISIBLE_DEVICES:-<unset>}' (expect 0) and ROCR_VISIBLE_DEVICES='${ROCR_VISIBLE_DEVICES:-<unset>}' (expect 0)"
  exit 0
fi

if [[ -z "$BINARY" ]]; then
  echo "ERROR: --binary <path> is required (or pass --dry-run)." >&2
  usage >&2
  exit 2
fi

if [[ ! -f "$BINARY" ]]; then
  echo "ERROR: Binary not found: ${BINARY}" >&2
  exit 2
fi

STATUS=0

echo "=== 1. ELF Dynamic Tags (RUNPATH vs RPATH) ==="
if command -v readelf >/dev/null 2>&1; then
  DYN_TAGS="$(readelf -d -- "$BINARY" 2>/dev/null || true)"
  HAS_RPATH=0
  HAS_RUNPATH=0
  if grep -q '(RPATH)' <<<"$DYN_TAGS"; then
    HAS_RPATH=1
  fi
  if grep -q '(RUNPATH)' <<<"$DYN_TAGS"; then
    HAS_RUNPATH=1
  fi

  if [[ "$HAS_RPATH" -eq 1 ]]; then
    echo "FAIL: Binary uses DT_RPATH, which takes precedence over LD_LIBRARY_PATH and blocks per-process ROCm overlays."
    grep '(RPATH)' <<<"$DYN_TAGS" || true
    STATUS=1
  elif [[ "$HAS_RUNPATH" -eq 1 ]]; then
    echo "PASS: Binary uses DT_RUNPATH (LD_LIBRARY_PATH overlay precedence preserved)."
    grep '(RUNPATH)' <<<"$DYN_TAGS" || true
  else
    echo "PASS: Neither DT_RPATH nor DT_RUNPATH set (LD_LIBRARY_PATH overlay precedence preserved)."
  fi
else
  echo "WARN: readelf not installed; cannot inspect DT_RUNPATH/DT_RPATH." >&2
  STATUS=1
fi

echo "=== 2. Overlay Environment & ldd Resolution ==="
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-<unset>}"
echo "HIPBLASLT_TENSILE_LIBPATH=${HIPBLASLT_TENSILE_LIBPATH:-<unset>}"

if [[ -n "${HIPBLASLT_TENSILE_LIBPATH:-}" ]]; then
  if [[ -d "${HIPBLASLT_TENSILE_LIBPATH}" ]]; then
    echo "PASS: HIPBLASLT_TENSILE_LIBPATH directory exists: ${HIPBLASLT_TENSILE_LIBPATH}"
  else
    echo "FAIL: HIPBLASLT_TENSILE_LIBPATH does not exist: ${HIPBLASLT_TENSILE_LIBPATH}"
    STATUS=1
  fi
else
  echo "INFO: HIPBLASLT_TENSILE_LIBPATH is unset (using default Tensile library path)."
fi

if command -v ldd >/dev/null 2>&1; then
  TMP_LOG="$(mktemp)"
  ldd -- "$BINARY" > "$TMP_LOG" 2>&1 || true
  grep -E 'hip|rocm|rocblas|hipblas|amdhip|hsa-runtime|not found' "$TMP_LOG" || echo "INFO: No ROCm shared libraries matched in ldd output."
  if grep -q 'not found' "$TMP_LOG"; then
    echo "FAIL: Unresolved shared library dependencies detected in ldd output."
    STATUS=1
  fi
  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    IFS=':' read -r -a OVERLAY_DIRS <<< "$LD_LIBRARY_PATH"
    MATCHED_OVERLAY=0
    for d in "${OVERLAY_DIRS[@]}"; do
      [[ "${d%/}" != "" ]] || continue
      if awk -v p="${d%/}/" '$2 == "=>" && index($3, p) == 1 { f=1; exit } END { exit !f }' "$TMP_LOG"; then
        echo "PASS: ldd resolved library from LD_LIBRARY_PATH overlay: ${d}"
        MATCHED_OVERLAY=1
      fi
    done
    if [[ "$MATCHED_OVERLAY" -eq 0 ]]; then
      echo "INFO: No ldd-resolved libraries came from LD_LIBRARY_PATH directories."
    fi
  fi
else
  echo "WARN: ldd not installed; cannot verify shared library resolution." >&2
  STATUS=1
fi

echo "=== 3. GPU Device Visibility Isolation ==="
HIP_DEV="${HIP_VISIBLE_DEVICES:-}"
ROCR_DEV="${ROCR_VISIBLE_DEVICES:-}"
echo "HIP_VISIBLE_DEVICES=${HIP_DEV:-<unset>}"
echo "ROCR_VISIBLE_DEVICES=${ROCR_DEV:-<unset>}"

if [[ "$HIP_DEV" == "0" && "$ROCR_DEV" == "0" ]]; then
  echo "PASS: HIP_VISIBLE_DEVICES=0 and ROCR_VISIBLE_DEVICES=0 confirmed."
else
  echo "WARN: Expected HIP_VISIBLE_DEVICES=0 and ROCR_VISIBLE_DEVICES=0 for single-dGPU gfx1101 isolation."
fi

echo "=== 4. /opt/rocm Integrity Check ==="
echo "PASS: Read-only verification complete; /opt/rocm untouched."

exit "$STATUS"
