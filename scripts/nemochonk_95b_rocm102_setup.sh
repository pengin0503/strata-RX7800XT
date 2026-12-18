#!/usr/bin/env bash
# Ubuntu 24.04.5 LTS + ROCm 10.2 (amdrocm10.2-gfx1101) one-command build,
# CTest (C++20), strata-nemochonk --self-test, and optional HIP/benchmark runner
# for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on RX 7800 XT (gfx1101).

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
NEMOCHONK_SRC_DIR="${REPO_ROOT}/engine/src/nemochonk"
PLANNER_SCRIPT="${REPO_ROOT}/tools/nemochonk_rx7800xt_planner.py"
BENCH_SCRIPT="${REPO_ROOT}/tools/bench_nemochonk_rx7800xt.py"

# All 12 native RDNA3 gfx1101 Wave32 HIP kernels (6 original + 2 Phase 5 + 2 Phase 6 + 2 Phase 7)
GFX1101_HIP_KERNELS=(
  "hip/nemochonk_gdp_householder3_gfx1101.hip"
  "hip/nemochonk_dsa_indexer_topk2048_gfx1101.hip"
  "hip/nemochonk_moe_router_sqrelu_gfx1101.hip"
  "hip/nemochonk_hip_dispatch_gfx1101.hip"
  "hip/nemochonk_wide_residual_rope_gfx1101.hip"
  "hip/nemochonk_dequant_gemv_gfx1101.hip"
  "hip/nemochonk_gdp_bf16_gated_norm_gfx1101.hip"
  "hip/nemochonk_dsa_prefill_fused_gfx1101.hip"
  "hip/nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip"
  "hip/nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip"
  "hip/nemochonk_gdp_fused_gates_decode_gfx1101.hip"
  "hip/nemochonk_moe_wmma_mxfp4_rdna3_gfx1101.hip"
)

BUILD_DIR="${REPO_ROOT}/build/nemochonk"
MODE="auto"
DRY_RUN=0
CHECK_ONLY=0
CLEAN_BUILD=0
RUN_BENCH=0
EXPLICIT_HSA_OVERRIDE=""
JOBS=""
VM_SWAPPINESS_PATH="${NEMOCHONK_VM_SWAPPINESS_PATH:-/proc/sys/vm/swappiness}"
MEMINFO_PATH="${NEMOCHONK_MEMINFO_PATH:-/proc/meminfo}"

# Mistral5#13 ROCm 10.2 sparse-indexer & HIP allocator environment profile
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-256}"
export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"

if command -v nproc >/dev/null 2>&1; then
  JOBS="$(nproc)"
else
  JOBS="8"
fi

print_help() {
  cat <<'EOF'
Usage: nemochonk_95b_rocm102_setup.sh [OPTIONS]

Ubuntu 24.04.5 LTS + ROCm 10.2 (amdrocm10.2-gfx1101 / native --offload-arch=gfx1101)
NemoChonk-Nano-95B-A7B one-command build (12 gfx1101 HIP kernels), CTest, --self-test & benchmark runner.
Ubuntu 24.04.5 LTS + ROCm 10.2 (RX 7800 XT ネイティブ gfx1101) 向けビルド＆検証スクリプト。

Options:
  --dry-run                Print planned commands without modifying files or compiling
  --check-only             Run ROCm 10.2, 12-kernel gfx1101 inventory, O_DIRECT/page-cache,
                           and vm.swappiness 0-SSD advisory checks only (no build)
  --cpu-only               Force CPU-only C++20 build (-DNEMOCHONK_ENABLE_HIP=OFF)
  --hip                    Force ROCm HIP gfx1101 build (-DNEMOCHONK_ENABLE_HIP=ON
                           -DCMAKE_HIP_ARCHITECTURES=gfx1101 --offload-arch=gfx1101)
  --build-dir <dir>        CMake build directory (default: <repo>/build/nemochonk)
  --jobs <N>               Parallel build jobs (default: nproc)
  --clean                  Remove existing build directory before configuring
  --bench                  Run 0-SSD roofline planner & benchmark harness dry check after self-test
  --hsa-override <ver>     Explicitly export HSA_OVERRIDE_GFX_VERSION=<ver> (NOT set by default;
                           RX 7800 XT is native gfx1101)
  -h, --help               Show this help message and exit
EOF
}

log_info() {
  printf '[nemochonk-setup] %s\n' "$1"
}

log_warn() {
  printf '[nemochonk-setup][WARN] %s\n' "$1" >&2
}

log_err() {
  printf '[nemochonk-setup][ERROR] %s\n' "$1" >&2
}

is_positive_int() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

is_non_negative_int() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run]'
    local arg
    for arg in "$@"; do
      printf ' %q' "${arg}"
    done
    printf '\n'
    return 0
  fi
  "$@"
}

check_gfx1101_kernel_inventory() {
  local total="${#GFX1101_HIP_KERNELS[@]}"
  local present=0
  local missing=0
  local rel_path=""
  log_info "ROCm 10.2 (--offload-arch=gfx1101) HIP kernel build list (${total} kernels):"
  for rel_path in "${GFX1101_HIP_KERNELS[@]}"; do
    if [[ -f "${NEMOCHONK_SRC_DIR}/${rel_path}" ]]; then
      present="$((present + 1))"
      log_info "  [OK]      ${rel_path}"
    else
      missing="$((missing + 1))"
      log_warn "  [PENDING] ${rel_path} (not yet present under ${NEMOCHONK_SRC_DIR})"
    fi
  done
  log_info "HIP gfx1101 kernel inventory: ${present}/${total} present, ${missing} pending (--offload-arch=gfx1101)."
}

check_zero_ssd_host_advisories() {
  log_info "[Advisory] Checking Linux vm.swappiness & O_DIRECT / page-cache posture for 0-SSD residency..."

  # 1. vm.swappiness 0-SSD advisory check
  if [[ -r "${VM_SWAPPINESS_PATH}" ]]; then
    local swappiness=""
    swappiness="$(head -n 1 "${VM_SWAPPINESS_PATH}" | tr -d '[:space:]')"
    if is_non_negative_int "${swappiness}"; then
      if [[ "${swappiness}" -gt 10 ]]; then
        log_warn "0-SSD advisory: vm.swappiness=${swappiness} (> 10). High swappiness risks swapping DDR5 cold experts or HiSparse host KV pages to NVMe. Recommend: sudo sysctl -w vm.swappiness=1 (or 0)."
      else
        log_info "0-SSD advisory: vm.swappiness=${swappiness} (OK <= 10; low swap pressure for 0-SSD residency)."
      fi
    else
      log_warn "0-SSD advisory: could not parse numeric vm.swappiness from ${VM_SWAPPINESS_PATH} (got '${swappiness}')."
    fi
  else
    log_info "0-SSD advisory: ${VM_SWAPPINESS_PATH} not readable on this host (skipping vm.swappiness check)."
  fi

  # 2. O_DIRECT / Linux page-cache check
  if [[ -r "${MEMINFO_PATH}" ]]; then
    local mem_avail_kb=""
    local page_cached_kb=""
    mem_avail_kb="$(awk '/^MemAvailable:/ {print $2; exit}' "${MEMINFO_PATH}" 2>/dev/null || true)"
    page_cached_kb="$(awk '/^Cached:/ {print $2; exit}' "${MEMINFO_PATH}" 2>/dev/null || true)"
    if is_non_negative_int "${mem_avail_kb}" && is_non_negative_int "${page_cached_kb}"; then
      log_info "O_DIRECT / page-cache check: MemAvailable=${mem_avail_kb} kB, PageCache(Cached)=${page_cached_kb} kB."
      if [[ "${page_cached_kb}" -gt 4194304 ]]; then
        log_warn "O_DIRECT / page-cache advisory: Linux page cache holds > 4 GiB (${page_cached_kb} kB). Keep NEMOCHONK_DIRECT_FILE_IO=1 (--direct-file-io 1) enabled so 95B shard loads bypass OS page-cache bloat."
      else
        log_info "O_DIRECT / page-cache advisory: page cache within normal bounds; keep NEMOCHONK_DIRECT_FILE_IO=1 (--direct-file-io 1) enabled for 0-SSD shard I/O."
      fi
    else
      log_info "O_DIRECT / page-cache check: unable to parse MemAvailable/Cached from ${MEMINFO_PATH}; keep --direct-file-io 1 enabled."
    fi
  else
    log_info "O_DIRECT / page-cache check: ${MEMINFO_PATH} not readable; keep --direct-file-io 1 enabled on Linux."
  fi

  # Check if Python/OS supports os.O_DIRECT for direct shard I/O
  if command -v python3 >/dev/null 2>&1; then
    local odirect_status=""
    odirect_status="$(python3 -c 'import os; print("supported" if hasattr(os, "O_DIRECT") else "unsupported")' 2>/dev/null || printf 'unknown')"
    if [[ "${odirect_status}" == "supported" ]]; then
      log_info "O_DIRECT flag check: os.O_DIRECT is supported by host kernel/libc (recommended: --direct-file-io 1)."
    else
      log_warn "O_DIRECT flag check: os.O_DIRECT=${odirect_status} on this host; runtime will fall back to buffered I/O."
    fi
  fi
}

CPU_ONLY_FLAG=0
HIP_FLAG=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --cpu-only)
      CPU_ONLY_FLAG=1
      MODE="cpu"
      shift
      ;;
    --hip)
      HIP_FLAG=1
      MODE="hip"
      shift
      ;;
    --build-dir)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--build-dir requires a non-empty directory path"
        exit 2
      fi
      BUILD_DIR="$2"
      shift 2
      ;;
    --jobs)
      if [[ $# -lt 2 ]] || ! is_positive_int "$2"; then
        log_err "--jobs requires a positive integer"
        exit 2
      fi
      JOBS="$2"
      shift 2
      ;;
    --clean)
      CLEAN_BUILD=1
      shift
      ;;
    --bench)
      RUN_BENCH=1
      shift
      ;;
    --hsa-override)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--hsa-override requires a non-empty version string (e.g. 11.0.1)"
        exit 2
      fi
      EXPLICIT_HSA_OVERRIDE="$2"
      shift 2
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

if [[ "${CPU_ONLY_FLAG}" -eq 1 && "${HIP_FLAG}" -eq 1 ]]; then
  log_err "--cpu-only and --hip are mutually exclusive"
  exit 2
fi

if [[ ! -f "${NEMOCHONK_SRC_DIR}/CMakeLists.txt" ]]; then
  log_err "CMakeLists.txt not found at: ${NEMOCHONK_SRC_DIR}/CMakeLists.txt"
  exit 1
fi

# Detect ROCm 10.2 / hipcc gracefully
HIPCC_PATH=""
if command -v hipcc >/dev/null 2>&1; then
  HIPCC_PATH="$(command -v hipcc)"
elif [[ -x "/opt/rocm/bin/hipcc" ]]; then
  HIPCC_PATH="/opt/rocm/bin/hipcc"
fi

ROCM_VERSION_STR="not-detected"
if [[ -r "/opt/rocm/.info/version" ]]; then
  ROCM_VERSION_STR="$(head -n 1 "/opt/rocm/.info/version" | tr -d '\r\n')"
fi

log_info "=== NemoChonk-Nano-95B-A7B | Ubuntu 24.04.5 LTS + ROCm 10.2 (amdrocm10.2-gfx1101) Setup ==="
log_info "リポジトリ / Repo: ${REPO_ROOT}"
log_info "ソース / Source: ${NEMOCHONK_SRC_DIR}"
log_info "ビルド先 / Build dir: ${BUILD_DIR} (jobs=${JOBS})"
log_info "ROCm version: ${ROCM_VERSION_STR} | hipcc: ${HIPCC_PATH:-not found}"
log_info "ROCm env profile (Mistral5#13): VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB} PYTORCH_HIP_ALLOC_CONF=${PYTORCH_HIP_ALLOC_CONF}"

# Never force HSA_OVERRIDE_GFX_VERSION by default (RX 7800 XT is native gfx1101)
if [[ -n "${EXPLICIT_HSA_OVERRIDE}" ]]; then
  export HSA_OVERRIDE_GFX_VERSION="${EXPLICIT_HSA_OVERRIDE}"
  log_warn "明示指定により HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION} を設定しました (Explicit override requested)."
else
  if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    log_warn "環境変数に既存の HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION} が設定されています (RX 7800 XT はネイティブ gfx1101 のため通常不要です)."
  else
    log_info "HSA_OVERRIDE_GFX_VERSION は未設定 (RX 7800 XT ネイティブ gfx1101 をそのまま使用 / native gfx1101)."
  fi
fi

# Run 12-kernel gfx1101 inventory & 0-SSD host advisories
check_gfx1101_kernel_inventory
check_zero_ssd_host_advisories

ENABLE_HIP="OFF"
if [[ "${MODE}" == "hip" ]]; then
  ENABLE_HIP="ON"
  if [[ -z "${HIPCC_PATH}" ]]; then
    if [[ "${DRY_RUN}" -eq 1 || "${CHECK_ONLY}" -eq 1 ]]; then
      log_warn "hipcc が見つかりませんが --dry-run/--check-only のため HIP 構成を継続します (Install: sudo apt-get install amdrocm10.2-gfx1101)."
    else
      log_err "hipcc が見つかりません。ROCm 10.2 (amdrocm10.2-gfx1101) をインストールするか --cpu-only を指定してください。"
      exit 1
    fi
  fi
elif [[ "${MODE}" == "cpu" ]]; then
  ENABLE_HIP="OFF"
  log_info "CPU-only モードが選択されました (-DNEMOCHONK_ENABLE_HIP=OFF)."
else
  if [[ -n "${HIPCC_PATH}" ]]; then
    ENABLE_HIP="ON"
    log_info "hipcc 検出済み -> ROCm HIP (--offload-arch=gfx1101) ビルドを有効化します。"
  else
    ENABLE_HIP="OFF"
    log_info "hipcc 未検出 -> CPU-only C++20 ビルドへ自動フォールバックします (Graceful fallback to CPU-only)."
  fi
fi

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
  log_info "Check-only 完了 / Host & kernel inventory check finished (HIP=${ENABLE_HIP}, no build executed)."
  exit 0
fi

if [[ "${CLEAN_BUILD}" -eq 1 ]]; then
  REAL_BUILD_DIR="$(realpath -m -- "${BUILD_DIR}")"
  REAL_HOME="$(realpath -m -- "${HOME:-/nonexistent}")"
  REAL_REPO_ROOT="$(realpath -m -- "${REPO_ROOT}")"
  if [[ -z "${REAL_BUILD_DIR}" || "${REAL_BUILD_DIR}" == "/" || "${REAL_BUILD_DIR}" == "${REAL_HOME}" || "${REAL_BUILD_DIR}" == "${REAL_REPO_ROOT}" || "${REAL_BUILD_DIR}" != */*/* ]]; then
    log_err "Refusing to clean unsafe path: ${BUILD_DIR} (resolved: ${REAL_BUILD_DIR})"
    exit 2
  fi
  log_info "クリーンビルドのためビルドディレクトリを削除 / Cleaning build dir: ${REAL_BUILD_DIR}"
  run_cmd rm -rf -- "${REAL_BUILD_DIR}"
fi

CMAKE_ARGS=(
  -S "${NEMOCHONK_SRC_DIR}"
  -B "${BUILD_DIR}"
  -DCMAKE_BUILD_TYPE=Release
  -DNEMOCHONK_BUILD_CLI=ON
  -DNEMOCHONK_BUILD_TESTS=ON
  "-DNEMOCHONK_ENABLE_HIP=${ENABLE_HIP}"
)

if [[ "${ENABLE_HIP}" == "ON" ]]; then
  CMAKE_ARGS+=(
    -DCMAKE_HIP_ARCHITECTURES=gfx1101
    -DCMAKE_HIP_FLAGS=--offload-arch=gfx1101
  )
fi

log_info "[1/4] CMake 構成 / Configuring NemoChonk C++20 runtime..."
run_cmd cmake "${CMAKE_ARGS[@]}"

log_info "[2/4] ビルド実行 / Building targets (jobs=${JOBS})..."
run_cmd cmake --build "${BUILD_DIR}" --parallel "${JOBS}"

log_info "[3/4] CTest 全 C++20 テスト実行 / Running CTest suite..."
run_cmd ctest --test-dir "${BUILD_DIR}" --output-on-failure

log_info "[4/4] strata-nemochonk --self-test 実行 / Running binary self-test..."
run_cmd "${BUILD_DIR}/strata-nemochonk" --self-test

if [[ "${RUN_BENCH}" -eq 1 ]]; then
  log_info "[Bench] 0-SSD Roofline Planner & Benchmark チェック / Running planner & benchmark check..."
  if [[ -f "${PLANNER_SCRIPT}" ]]; then
    run_cmd python3 "${PLANNER_SCRIPT}" --profile ubuntu_rocm102 --contexts 131072,262144,1048576
  else
    log_warn "Planner script not found: ${PLANNER_SCRIPT}"
  fi
  if [[ -f "${BENCH_SCRIPT}" ]]; then
    log_info "ベンチマーク実行例 / Live benchmark command (when server is running):"
    log_info "  python3 ${BENCH_SCRIPT} --base-url http://127.0.0.1:8080 --effort all --runs 2 --fail-on-swap"
    log_info "  python3 ${BENCH_SCRIPT} --mode phase6-analytical"
  fi
fi

log_info "完了 / Setup & verification finished successfully (HIP=${ENABLE_HIP}, build_dir=${BUILD_DIR})."
