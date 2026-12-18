#!/usr/bin/env bash
# Ubuntu 24.04.5 LTS + ROCm 10.2 (amdrocm10.2-gfx1101) one-command real-hardware
# GGUF fetch, SHA-256 verification, gfx1101 build + 12/12 self-test, and live
# TTFT / decode tok/s / 0-SSD swap-delta benchmark automation for
# NemoChonk-Nano-95B-A7B on AMD Radeon RX 7800 XT (16 GiB VRAM, 64 MiB MALL, 32 GiB DDR5).

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
NEMOCHONK_SRC_DIR="${REPO_ROOT}/engine/src/nemochonk"
BUILD_DIR="${NEMOCHONK_BUILD_DIR:-${REPO_ROOT}/build/nemochonk}"
LIVE_RUNNER_SCRIPT="${REPO_ROOT}/tools/nemochonk_day0_live_runner.py"

QUANT="IQ3_XXS"
MODEL_DIR="${NEMOCHONK_MODEL_DIR:-${REPO_ROOT}/models/nemochonk-95b}"
HF_REPO="${NEMOCHONK_HF_REPO:-mistralai/NemoChonk-Nano-95B-A7B-GGUF}"
EXPECTED_SHA256=""
PORT="8095"
DRY_RUN=0
SKIP_DOWNLOAD=0
SKIP_BUILD=0

OS_RELEASE_PATH="${NEMOCHONK_OS_RELEASE_PATH:-/etc/os-release}"
VM_SWAPPINESS_PATH="${NEMOCHONK_VM_SWAPPINESS_PATH:-/proc/sys/vm/swappiness}"
VMSTAT_PATH="${NEMOCHONK_VMSTAT_PATH:-/proc/vmstat}"
ROCM_VERSION_PATH="${NEMOCHONK_ROCM_VERSION_PATH:-/opt/rocm/.info/version}"

SERVER_PID=""
CURL_AUTH_CFG=""
JOBS="8"
if command -v nproc >/dev/null 2>&1; then
  JOBS="$(nproc)"
fi

print_help() {
  cat <<'EOF'
Usage: nemochonk_95b_gguf_fetch_and_bench.sh [OPTIONS]

Ubuntu 24.04.5 LTS + ROCm 10.2 (amdrocm10.2-gfx1101) real-hardware GGUF fetch,
SHA-256 verify, gfx1101 build + 12/12 --self-test, and live benchmark runner
for NemoChonk-Nano-95B-A7B (RX 7800 XT 16 GiB VRAM + 32 GiB DDR5, 0-SSD).

Options:
  --quant <IQ3_XXS|IQ2_S|Q4_K>   GGUF quantization preset (default: IQ3_XXS)
  --model-dir <dir>              Directory to store/read the GGUF model
  --hf-repo <org/repo>           Hugging Face repository ID
  --sha256 <hex>                 Optional 64-char SHA-256 checksum to verify GGUF
  --port <1-65535>               Loopback server port (default: 8095)
  --dry-run                      Print full resolved plan and exit 0 (no network/GPU)
  --skip-download                Skip Hugging Face download step
  --skip-build                   Skip CMake/ROCm build and --self-test step
  -h, --help                     Show this help message and exit
EOF
}

log_info() {
  printf '[nemochonk-fetch-bench] %s\n' "$1"
}

log_warn() {
  printf '[nemochonk-fetch-bench][WARN] %s\n' "$1" >&2
}

log_err() {
  printf '[nemochonk-fetch-bench][ERROR] %s\n' "$1" >&2
}

is_positive_int() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

is_non_negative_int() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

is_valid_sha256() {
  [[ "$1" =~ ^[0-9a-fA-F]{64}$ ]]
}

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run]'
    local arg
    for arg in "$@"; do
      if [[ "${arg}" == *"Authorization:"* || "${arg}" == *"Bearer "* ]]; then
        printf ' %q' "[REDACTED_AUTH_HEADER]"
      else
        printf ' %q' "${arg}"
      fi
    done
    printf '\n'
    return 0
  fi
  "$@"
}

cleanup_server() {
  if [[ -n "${CURL_AUTH_CFG}" && -f "${CURL_AUTH_CFG}" ]]; then
    rm -f -- "${CURL_AUTH_CFG}" || true
    CURL_AUTH_CFG=""
  fi
  if [[ -n "${SERVER_PID}" ]]; then
    if kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
      log_info "Stopping strata-nemochonk server (pid=${SERVER_PID})..."
      kill "${SERVER_PID}" >/dev/null 2>&1 || true
      wait "${SERVER_PID}" >/dev/null 2>&1 || true
    fi
    SERVER_PID=""
  fi
}

trap 'cleanup_server' EXIT INT TERM

read_vmstat_counter() {
  local key="$1"
  if [[ -r "${VMSTAT_PATH}" ]]; then
    local val=""
    val="$(awk -v k="${key}" '$1 == k {print $2; exit}' "${VMSTAT_PATH}" 2>/dev/null || true)"
    if is_non_negative_int "${val}"; then
      printf '%s\n' "${val}"
      return 0
    fi
  fi
  printf '0\n'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quant)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--quant requires one of: IQ3_XXS, IQ2_S, Q4_K"
        exit 2
      fi
      QUANT="$2"
      shift 2
      ;;
    --model-dir)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--model-dir requires a non-empty directory path"
        exit 2
      fi
      MODEL_DIR="$2"
      shift 2
      ;;
    --hf-repo)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--hf-repo requires a non-empty Hugging Face repo (e.g. org/repo)"
        exit 2
      fi
      HF_REPO="$2"
      shift 2
      ;;
    --sha256)
      if [[ $# -lt 2 ]] || ! is_valid_sha256 "$2"; then
        log_err "--sha256 requires a 64-character hexadecimal SHA-256 digest"
        exit 2
      fi
      EXPECTED_SHA256="$2"
      shift 2
      ;;
    --port)
      if [[ $# -lt 2 ]] || ! is_positive_int "$2" || [[ "$2" -gt 65535 ]]; then
        log_err "--port requires an integer between 1 and 65535"
        exit 2
      fi
      PORT="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --skip-download)
      SKIP_DOWNLOAD=1
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    -h|--help)
      print_help
      exit 0
      ;;
    *)
      log_err "Unknown option: $1 (use --help for usage)"
      exit 2
      ;;
  esac
done

GGUF_FILENAME=""
QUANT_NOTE=""
case "${QUANT}" in
  IQ3_XXS)
    GGUF_FILENAME="NemoChonk-Nano-95B-A7B-IQ3_XXS.gguf"
    QUANT_NOTE="0-SSD default for 16 GiB VRAM + 32 GiB DDR5 (~41 GiB total)"
    ;;
  IQ2_S)
    GGUF_FILENAME="NemoChonk-Nano-95B-A7B-IQ2_S.gguf"
    QUANT_NOTE="Ultra-compact 0-SSD preset (~31 GiB total, max KV headroom)"
    ;;
  Q4_K)
    GGUF_FILENAME="NemoChonk-Nano-95B-A7B-Q4_K.gguf"
    QUANT_NOTE="High-precision Q4_K (~54 GiB; verify mixed-tier/0-SSD residency)"
    ;;
  *)
    log_err "Unsupported --quant '${QUANT}'. Allowed values: IQ3_XXS, IQ2_S, Q4_K"
    exit 2
    ;;
esac

MODEL_PATH="${MODEL_DIR}/${GGUF_FILENAME}"
HF_RESOLVE_URL="https://huggingface.co/${HF_REPO}/resolve/main/${GGUF_FILENAME}"
BASE_URL="http://127.0.0.1:${PORT}"
HEALTH_URL="http://127.0.0.1:${PORT}/health"

# Export mandatory Mistral5#13 ROCm 10.2 environment variables
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-256}"
export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"

# ---------------------------------------------------------------------------
# Step 1: Preflight checks (Ubuntu 24.04.5, ROCm 10.2, gfx1101, 0-SSD, O_DIRECT)
# ---------------------------------------------------------------------------
preflight_checks() {
  log_info "=== [1/5] Preflight: Ubuntu 24.04.5 + ROCm 10.2 (gfx1101) + 0-SSD ==="

  local os_pretty="unknown"
  if [[ -r "${OS_RELEASE_PATH}" ]]; then
    os_pretty="$(awk -F= '/^PRETTY_NAME=/ {gsub(/"/, "", $2); print $2; exit}' "${OS_RELEASE_PATH}" 2>/dev/null || printf 'unknown')"
  fi
  if [[ "${os_pretty}" == *"24.04.5"* ]]; then
    log_info "OS check: ${os_pretty} (OK)"
  else
    log_warn "OS check: detected '${os_pretty}' (target reference: Ubuntu 24.04.5 LTS)."
  fi

  local hipcc_path=""
  if command -v hipcc >/dev/null 2>&1; then
    hipcc_path="$(command -v hipcc)"
  elif [[ -x "/opt/rocm/bin/hipcc" ]]; then
    hipcc_path="/opt/rocm/bin/hipcc"
  fi

  local rocm_ver="not-detected"
  if [[ -r "${ROCM_VERSION_PATH}" ]]; then
    rocm_ver="$(head -n 1 "${ROCM_VERSION_PATH}" | tr -d '\r\n')"
  fi
  log_info "ROCm check: version=${rocm_ver} | hipcc=${hipcc_path:-not-found} (target: amdrocm10.2-gfx1101)"

  local rocminfo_has_gfx1101=0
  if command -v rocminfo >/dev/null 2>&1; then
    local rocminfo_out=""
    rocminfo_out="$(rocminfo 2>/dev/null || true)"
    if [[ "${rocminfo_out}" == *"gfx1101"* ]]; then
      rocminfo_has_gfx1101=1
      log_info "rocminfo check: native gfx1101 agent detected."
    else
      log_warn "rocminfo check: gfx1101 not listed; exporting HSA_OVERRIDE_GFX_VERSION=11.0.1."
      export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.0.1}"
    fi
  else
    if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
      log_info "rocminfo not found; preserving HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION}."
    else
      log_info "rocminfo not found; will export HSA_OVERRIDE_GFX_VERSION=11.0.1 when needed on non-native probes."
    fi
  fi

  if [[ "${rocminfo_has_gfx1101}" -eq 1 && -z "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    log_info "HSA_OVERRIDE_GFX_VERSION: unset (native gfx1101; fallback HSA_OVERRIDE_GFX_VERSION=11.0.1 not needed)."
  elif [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    log_info "HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION}"
  fi

  log_info "Exported ROCm env (Mistral5#13): VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB} PYTORCH_HIP_ALLOC_CONF=${PYTORCH_HIP_ALLOC_CONF}"

  # vm.swappiness=0 & 0-SSD swap check
  if [[ -r "${VM_SWAPPINESS_PATH}" ]]; then
    local swappiness=""
    swappiness="$(head -n 1 "${VM_SWAPPINESS_PATH}" | tr -d '[:space:]')"
    if is_non_negative_int "${swappiness}"; then
      if [[ "${swappiness}" -ne 0 ]]; then
        log_warn "0-SSD swap warning: vm.swappiness=${swappiness} (expected 0). Run: sudo sysctl -w vm.swappiness=0"
      else
        log_info "0-SSD swap check: vm.swappiness=0 (OK)"
      fi
    else
      log_warn "0-SSD swap warning: unable to parse vm.swappiness from ${VM_SWAPPINESS_PATH}."
    fi
  else
    log_warn "0-SSD swap warning: ${VM_SWAPPINESS_PATH} not readable; verify vm.swappiness=0 manually."
  fi

  # O_DIRECT filesystem alignment check
  local check_dir="${MODEL_DIR}"
  while [[ ! -d "${check_dir}" && "${check_dir}" != "/" ]]; do
    check_dir="$(dirname -- "${check_dir}")"
  done
  local fs_block_size="unknown"
  if command -v stat >/dev/null 2>&1; then
    fs_block_size="$(stat -f -c '%s' "${check_dir}" 2>/dev/null || printf 'unknown')"
  fi
  local odirect_py="unknown"
  if command -v python3 >/dev/null 2>&1; then
    odirect_py="$(python3 -c 'import os; print("supported" if hasattr(os, "O_DIRECT") else "unsupported")' 2>/dev/null || printf 'unknown')"
  fi
  if is_positive_int "${fs_block_size}" && [[ "$((fs_block_size % 4096))" -eq 0 ]]; then
    log_info "O_DIRECT alignment check: path=${check_dir} fs_block_size=${fs_block_size}B (4096B-aligned, os.O_DIRECT=${odirect_py})."
  else
    log_warn "O_DIRECT alignment check: path=${check_dir} fs_block_size=${fs_block_size} (os.O_DIRECT=${odirect_py}); ensure 4096B-aligned ext4/xfs/btrfs for O_DIRECT."
  fi

  if [[ "${QUANT}" == "Q4_K" ]]; then
    log_warn "Quant advisory: Q4_K (~54 GiB) exceeds 16 GiB VRAM + 32 GiB DDR5 unless mixed-tier quantized; IQ3_XXS is recommended for strict 0-SSD."
  fi
}

# ---------------------------------------------------------------------------
# Step 2: Resumable Hugging Face GGUF download + optional SHA-256 verify
# ---------------------------------------------------------------------------
download_and_verify_gguf() {
  log_info "=== [2/5] GGUF Fetch & SHA-256 Verification ==="
  log_info "Quant: ${QUANT} (${QUANT_NOTE})"
  log_info "Repo:  ${HF_REPO} | Target: ${MODEL_PATH}"

  if [[ "${SKIP_DOWNLOAD}" -eq 1 ]]; then
    log_info "Skipping download (--skip-download)."
  else
    run_cmd mkdir -p "${MODEL_DIR}"
    if command -v curl >/dev/null 2>&1; then
      if [[ -n "${HF_TOKEN:-}" ]]; then
        if [[ "${DRY_RUN}" -eq 1 ]]; then
          run_cmd curl -fL -C - --retry 5 --retry-delay 5 -K "[REDACTED_CURL_AUTH_CFG]" -o "${MODEL_PATH}" "${HF_RESOLVE_URL}"
        else
          CURL_AUTH_CFG="$(mktemp)"
          chmod 600 "${CURL_AUTH_CFG}"
          printf 'header = "Authorization: Bearer %s"\n' "${HF_TOKEN}" > "${CURL_AUTH_CFG}"
          run_cmd curl -fL -C - --retry 5 --retry-delay 5 -K "${CURL_AUTH_CFG}" -o "${MODEL_PATH}" "${HF_RESOLVE_URL}"
          rm -f -- "${CURL_AUTH_CFG}" || true
          CURL_AUTH_CFG=""
        fi
      else
        run_cmd curl -fL -C - --retry 5 --retry-delay 5 -o "${MODEL_PATH}" "${HF_RESOLVE_URL}"
      fi
    elif command -v hf >/dev/null 2>&1; then
      run_cmd hf download "${HF_REPO}" "${GGUF_FILENAME}" --local-dir "${MODEL_DIR}"
    elif command -v huggingface-cli >/dev/null 2>&1; then
      run_cmd huggingface-cli download "${HF_REPO}" "${GGUF_FILENAME}" --local-dir "${MODEL_DIR}"
    else
      if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_warn "Neither curl, hf, nor huggingface-cli found on PATH (dry-run continues)."
      else
        log_err "Neither curl, hf, nor huggingface-cli found on PATH; cannot fetch GGUF."
        exit 1
      fi
    fi
  fi

  if [[ -n "${EXPECTED_SHA256}" ]]; then
    log_info "Verifying SHA-256 checksum against ${EXPECTED_SHA256}..."
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      printf '[dry-run] sha256sum %q (expect %s)\n' "${MODEL_PATH}" "${EXPECTED_SHA256}"
    else
      if [[ ! -f "${MODEL_PATH}" ]]; then
        log_err "Model file not found for SHA-256 verification: ${MODEL_PATH}"
        exit 1
      fi
      local actual_sha256=""
      actual_sha256="$(sha256sum "${MODEL_PATH}" | awk '{print $1}')"
      if [[ "${actual_sha256,,}" != "${EXPECTED_SHA256,,}" ]]; then
        log_err "SHA-256 mismatch! expected=${EXPECTED_SHA256} actual=${actual_sha256}"
        exit 1
      fi
      log_info "SHA-256 verified OK (${actual_sha256})."
    fi
  else
    log_info "SHA-256 verification skipped (pass --sha256 <64-hex> to enforce)."
  fi
}

# ---------------------------------------------------------------------------
# Step 3: Build strata-nemochonk (ROCm 10.2 gfx1101) & run --self-test (12/12)
# ---------------------------------------------------------------------------
build_and_selftest() {
  log_info "=== [3/5] Build strata-nemochonk (ROCm 10.2 gfx1101) & --self-test (12/12) ==="
  if [[ "${SKIP_BUILD}" -eq 1 ]]; then
    log_info "Skipping build and --self-test (--skip-build)."
    return 0
  fi

  local cmake_args=(
    -S "${NEMOCHONK_SRC_DIR}"
    -B "${BUILD_DIR}"
    -DCMAKE_BUILD_TYPE=Release
    -DNEMOCHONK_BUILD_CLI=ON
    -DNEMOCHONK_BUILD_TESTS=ON
    -DNEMOCHONK_ENABLE_HIP=ON
    -DGPU_TARGETS=gfx1101
    -DCMAKE_HIP_ARCHITECTURES=gfx1101
    -DCMAKE_HIP_FLAGS=--offload-arch=gfx1101
  )

  run_cmd cmake "${cmake_args[@]}"
  run_cmd cmake --build "${BUILD_DIR}" --parallel "${JOBS}"
  log_info "Running strata-nemochonk --self-test (expecting 12/12 pass)..."
  run_cmd "${BUILD_DIR}/strata-nemochonk" --self-test
}

# ---------------------------------------------------------------------------
# Step 4 & 5: Serve (--serve --warmup-tiles) + Day-0 Live Bench + 0-SSD Swap Delta
# ---------------------------------------------------------------------------
serve_and_bench() {
  log_info "=== [4/5] Launch strata-nemochonk --serve --warmup-tiles (port=${PORT}) ==="
  local pswpin_before=""
  local pswpout_before=""
  pswpin_before="$(read_vmstat_counter "pswpin")"
  pswpout_before="$(read_vmstat_counter "pswpout")"
  log_info "Baseline /proc/vmstat: pswpin=${pswpin_before} pswpout=${pswpout_before}"

  local serve_cmd=(
    "${BUILD_DIR}/strata-nemochonk"
    --serve
    --warmup-tiles
    --model "${MODEL_PATH}"
    --host 127.0.0.1
    --port "${PORT}"
  )

  local bench_cmd=(
    python3
    "${LIVE_RUNNER_SCRIPT}"
    --base-url "${BASE_URL}"
    --model "${MODEL_PATH}"
    --vmstat-path "${VMSTAT_PATH}"
  )

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    run_cmd "${serve_cmd[@]}"
    log_info "=== [5/5] Live Benchmark (TTFT, decode tok/s, /proc/vmstat 0-SSD swap delta) ==="
    run_cmd "${bench_cmd[@]}"
    log_info "Post-bench 0-SSD invariant check: verify delta(pswpin) == 0 and delta(pswpout) == 0 from ${VMSTAT_PATH}."
    return 0
  fi

  if [[ ! -x "${BUILD_DIR}/strata-nemochonk" ]]; then
    log_err "strata-nemochonk binary not found or not executable: ${BUILD_DIR}/strata-nemochonk"
    exit 1
  fi
  if [[ ! -f "${LIVE_RUNNER_SCRIPT}" ]]; then
    log_err "Live runner script not found: ${LIVE_RUNNER_SCRIPT}"
    exit 1
  fi

  "${serve_cmd[@]}" &
  SERVER_PID="$!"
  log_info "Started strata-nemochonk (pid=${SERVER_PID}); waiting for ${HEALTH_URL}..."

  local attempt=0
  local ready=0
  while [[ "${attempt}" -lt 60 ]]; do
    if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
      log_err "strata-nemochonk exited prematurely during startup."
      exit 1
    fi
    if command -v curl >/dev/null 2>&1; then
      if curl -sf "${HEALTH_URL}" >/dev/null 2>&1; then
        ready=1
        break
      fi
    elif command -v python3 >/dev/null 2>&1; then
      if python3 -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=2)' "${HEALTH_URL}" >/dev/null 2>&1; then
        ready=1
        break
      fi
    fi
    attempt="$((attempt + 1))"
    sleep 1
  done

  if [[ "${ready}" -ne 1 ]]; then
    log_err "Timed out waiting for strata-nemochonk health endpoint: ${HEALTH_URL}"
    exit 1
  fi

  log_info "=== [5/5] Live Benchmark (TTFT, decode tok/s, /proc/vmstat 0-SSD swap delta) ==="
  "${bench_cmd[@]}"

  local pswpin_after=""
  local pswpout_after=""
  local delta_in=""
  local delta_out=""
  pswpin_after="$(read_vmstat_counter "pswpin")"
  pswpout_after="$(read_vmstat_counter "pswpout")"
  delta_in="$((pswpin_after - pswpin_before))"
  delta_out="$((pswpout_after - pswpout_before))"
  log_info "Post-bench /proc/vmstat swap delta: pswpin=${delta_in} pswpout=${delta_out}"

  if [[ "${delta_in}" -ne 0 || "${delta_out}" -ne 0 ]]; then
    log_err "0-SSD VIOLATION: non-zero swap delta detected (pswpin=${delta_in}, pswpout=${delta_out}; required pswpin == 0, pswpout == 0)."
    exit 1
  fi
  log_info "0-SSD PASS: pswpin == 0 and pswpout == 0."
}

if [[ "${DRY_RUN}" -ne 1 ]]; then
  log_err "Native --serve still returns synthetic output; live benchmarking is disabled before download. Use --dry-run for the plan or scripts/nemochonk_desktop_real.py for real inference."
  exit 1
fi

log_info "=== NemoChonk-Nano-95B-A7B | Real-Hardware GGUF Fetch, Verify & Live Bench ==="
log_info "Plan: quant=${QUANT} model_dir=${MODEL_DIR} hf_repo=${HF_REPO} port=${PORT} dry_run=${DRY_RUN} skip_download=${SKIP_DOWNLOAD} skip_build=${SKIP_BUILD}"

preflight_checks
download_and_verify_gguf
build_and_selftest
serve_and_bench

log_info "Completed successfully (quant=${QUANT}, port=${PORT}, dry_run=${DRY_RUN})."
