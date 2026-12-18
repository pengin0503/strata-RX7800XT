#!/usr/bin/env bash
# Strata Desktop sidecar launcher for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
# Binds strictly to 127.0.0.1 loopback by default and runs tools/nemochonk_rx7800xt_planner.py
# pre-flight check to verify 0-SSD residency fit before starting strata-nemochonk.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PLANNER_SCRIPT="${REPO_ROOT}/tools/nemochonk_rx7800xt_planner.py"

HOST="127.0.0.1"
PORT="8080"
MODEL_PATH=""
CTX="131072"
EFFORT="low"
THREADS="8"
MTP_MAX="2"
PROFILE="ubuntu_rocm102"
BUILD_DIR="${REPO_ROOT}/build/nemochonk"
BIN_PATH=""
TRUNK_CODEC=""
HOT_CODEC=""
COLD_CODEC=""
DRY_RUN=0

# Phase 5/6 opt-in / default-recommended env-var & CLI controls
PREFIX_CACHING_MODE="${NEMOCHONK_PREFIX_CACHING_MODE:-snapshot}"
DRAFT_LM_HEAD_QUANT="${NEMOCHONK_DRAFT_LM_HEAD_QUANT:-mxfp4}"
HISPARSE_HOST_KV="${NEMOCHONK_HISPARSE_HOST_KV:-1}"
MALL_64MIB="${NEMOCHONK_MALL_64MIB:-1}"
DIRECT_FILE_IO="${NEMOCHONK_DIRECT_FILE_IO:-1}"
SAM_CASCADE="${NEMOCHONK_SAM_CASCADE:-1}"

print_help() {
  cat <<'EOF'
Usage: nemochonk_95b_strata_desktop_launch.sh [OPTIONS]

Launch strata-nemochonk as a local OpenAI-compatible sidecar for Strata Desktop
with mandatory 0-SSD pre-flight verification via tools/nemochonk_rx7800xt_planner.py.
Strata Desktop 向けに 127.0.0.1 ループバックで strata-nemochonk を起動するランチャー。

Options:
  --host <addr>                    Bind address (default: 127.0.0.1 loopback)
  --port <port>                    TCP port in 1..65535 (default: 8080)
  --model <path.gguf>              Model checkpoint path (.gguf, .safetensors, or directory)
  --ctx <tokens>                   Context length in 1..1048576 (default: 131072)
  --effort <level>                 Default reasoning effort: low|high|max (default: low)
  --threads <N>                    CPU worker threads for DDR5 cold experts (default: 8)
  --mtp-max <0..3>                 Max MTP speculative draft depth (default: 2)
  --profile <name>                 Planner hardware profile (default: ubuntu_rocm102)
  --trunk-codec <name>             Optional trunk quantization codec override
  --hot-codec <name>               Optional VRAM hot-expert codec override
  --cold-codec <name>              Optional DDR5 cold-expert codec override
  --prefix-caching-mode <mode>     Prefix cache mode: snapshot|standard|off
                                   (env: NEMOCHONK_PREFIX_CACHING_MODE, default: snapshot)
  --draft-lm-head-quant <fmt>      MTP draft LM head quantization: mxfp4|fp8|fp16|fp32
                                   (env: NEMOCHONK_DRAFT_LM_HEAD_QUANT, default: mxfp4)
  --hisparse-host-kv <0|1>         Enable HiSparse host-offloaded KV cache
                                   (env: NEMOCHONK_HISPARSE_HOST_KV, default: 1)
  --mall-64mib <0|1>               Enable RX 7800 XT 64 MiB MALL hot-expert residency hints
                                   (env: NEMOCHONK_MALL_64MIB, default: 1)
  --direct-file-io <0|1>           Enable O_DIRECT shard loading to bypass OS page-cache bloat
                                   (env: NEMOCHONK_DIRECT_FILE_IO, default: 1)
  --sam-cascade <0|1>              Enable SAM suffix-automaton speculative draft cascade
                                   (env: NEMOCHONK_SAM_CASCADE, default: 1)
  --build-dir <dir>                Build directory containing strata-nemochonk
                                   (default: <repo>/build/nemochonk)
  --bin <path>                     Explicit path to strata-nemochonk binary
  --dry-run                        Run 0-SSD pre-flight check and print launch command without starting server
  -h, --help                       Show this help message and exit
EOF
}

log_info() {
  printf '[strata-desktop-launch] %s\n' "$1"
}

log_warn() {
  printf '[strata-desktop-launch][WARN] %s\n' "$1" >&2
}

log_err() {
  printf '[strata-desktop-launch][ERROR] %s\n' "$1" >&2
}

is_positive_int() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

is_binary_flag() {
  [[ "$1" == "0" || "$1" == "1" ]]
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--host requires a non-empty address"
        exit 2
      fi
      HOST="$2"
      shift 2
      ;;
    --port)
      if [[ $# -lt 2 ]] || ! is_positive_int "$2" || [[ "$2" -gt 65535 ]]; then
        log_err "--port must be an integer in 1..65535"
        exit 2
      fi
      PORT="$2"
      shift 2
      ;;
    --model)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--model requires a non-empty path"
        exit 2
      fi
      MODEL_PATH="$2"
      shift 2
      ;;
    --ctx)
      if [[ $# -lt 2 ]] || ! is_positive_int "$2" || [[ "$2" -gt 1048576 ]]; then
        log_err "--ctx must be an integer in 1..1048576"
        exit 2
      fi
      CTX="$2"
      shift 2
      ;;
    --effort)
      if [[ $# -lt 2 ]]; then
        log_err "--effort requires a value (low|high|max)"
        exit 2
      fi
      case "$2" in
        low|high|max)
          EFFORT="$2"
          ;;
        *)
          log_err "--effort must be one of: low, high, max (got: $2)"
          exit 2
          ;;
      esac
      shift 2
      ;;
    --threads)
      if [[ $# -lt 2 ]] || ! is_positive_int "$2" || [[ "$2" -gt 256 ]]; then
        log_err "--threads must be an integer in 1..256"
        exit 2
      fi
      THREADS="$2"
      shift 2
      ;;
    --mtp-max)
      if [[ $# -lt 2 ]] || ! [[ "$2" =~ ^[0-3]$ ]]; then
        log_err "--mtp-max must be an integer in 0..3"
        exit 2
      fi
      MTP_MAX="$2"
      shift 2
      ;;
    --profile)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--profile requires a non-empty profile name"
        exit 2
      fi
      PROFILE="$2"
      shift 2
      ;;
    --trunk-codec)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--trunk-codec requires a non-empty codec name"
        exit 2
      fi
      TRUNK_CODEC="$2"
      shift 2
      ;;
    --hot-codec)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--hot-codec requires a non-empty codec name"
        exit 2
      fi
      HOT_CODEC="$2"
      shift 2
      ;;
    --cold-codec)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--cold-codec requires a non-empty codec name"
        exit 2
      fi
      COLD_CODEC="$2"
      shift 2
      ;;
    --prefix-caching-mode)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--prefix-caching-mode requires a value (snapshot|standard|off)"
        exit 2
      fi
      PREFIX_CACHING_MODE="$2"
      shift 2
      ;;
    --draft-lm-head-quant)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--draft-lm-head-quant requires a value (mxfp4|fp8|fp16|fp32)"
        exit 2
      fi
      DRAFT_LM_HEAD_QUANT="$2"
      shift 2
      ;;
    --hisparse-host-kv)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--hisparse-host-kv requires 0 or 1"
        exit 2
      fi
      HISPARSE_HOST_KV="$2"
      shift 2
      ;;
    --mall-64mib)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--mall-64mib requires 0 or 1"
        exit 2
      fi
      MALL_64MIB="$2"
      shift 2
      ;;
    --direct-file-io)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--direct-file-io requires 0 or 1"
        exit 2
      fi
      DIRECT_FILE_IO="$2"
      shift 2
      ;;
    --sam-cascade)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--sam-cascade requires 0 or 1"
        exit 2
      fi
      SAM_CASCADE="$2"
      shift 2
      ;;
    --build-dir)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--build-dir requires a non-empty directory path"
        exit 2
      fi
      BUILD_DIR="$2"
      shift 2
      ;;
    --bin)
      if [[ $# -lt 2 || -z "$2" ]]; then
        log_err "--bin requires a non-empty binary path"
        exit 2
      fi
      BIN_PATH="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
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

# Validate Phase 5/6 flags (covers both env-var and CLI inputs)
case "${PREFIX_CACHING_MODE}" in
  block|snapshot)
    ;;
  *)
    log_err "--prefix-caching-mode / NEMOCHONK_PREFIX_CACHING_MODE must be one of: block, snapshot (got: ${PREFIX_CACHING_MODE})"
    exit 2
    ;;
esac

case "${DRAFT_LM_HEAD_QUANT}" in
  none|fp8|mxfp4|q4_0)
    ;;
  *)
    log_err "--draft-lm-head-quant / NEMOCHONK_DRAFT_LM_HEAD_QUANT must be one of: none, fp8, mxfp4, q4_0 (got: ${DRAFT_LM_HEAD_QUANT})"
    exit 2
    ;;
esac

if ! is_binary_flag "${HISPARSE_HOST_KV}"; then
  log_err "--hisparse-host-kv / NEMOCHONK_HISPARSE_HOST_KV must be 0 or 1 (got: ${HISPARSE_HOST_KV})"
  exit 2
fi
if ! is_binary_flag "${MALL_64MIB}"; then
  log_err "--mall-64mib / NEMOCHONK_MALL_64MIB must be 0 or 1 (got: ${MALL_64MIB})"
  exit 2
fi
if ! is_binary_flag "${DIRECT_FILE_IO}"; then
  log_err "--direct-file-io / NEMOCHONK_DIRECT_FILE_IO must be 0 or 1 (got: ${DIRECT_FILE_IO})"
  exit 2
fi
if ! is_binary_flag "${SAM_CASCADE}"; then
  log_err "--sam-cascade / NEMOCHONK_SAM_CASCADE must be 0 or 1 (got: ${SAM_CASCADE})"
  exit 2
fi

if [[ -z "${BIN_PATH}" ]]; then
  BIN_PATH="${BUILD_DIR}/strata-nemochonk"
fi

if [[ "${HOST}" != "127.0.0.1" && "${HOST}" != "localhost" && "${HOST}" != "::1" ]]; then
  log_warn "Non-loopback bind address requested (${HOST}); 127.0.0.1 loopback is strongly recommended for Strata Desktop."
fi

if [[ ! -f "${PLANNER_SCRIPT}" ]]; then
  log_err "0-SSD planner script not found: ${PLANNER_SCRIPT}"
  exit 1
fi

log_info "=== Strata Desktop Sidecar Launcher | NemoChonk-Nano-95B-A7B ==="
log_info "[Pre-flight] 0-SSD 収容検証を実行中 / Running 0-SSD fit check (profile=${PROFILE}, ctx=${CTX})..."

PLANNER_ARGS=(
  "${PLANNER_SCRIPT}"
  --profile "${PROFILE}"
  --contexts "${CTX}"
  --json
)
if [[ -n "${TRUNK_CODEC}" ]]; then
  PLANNER_ARGS+=(--trunk-codec "${TRUNK_CODEC}")
fi
if [[ -n "${HOT_CODEC}" ]]; then
  PLANNER_ARGS+=(--hot-expert-codec "${HOT_CODEC}")
fi
if [[ -n "${COLD_CODEC}" ]]; then
  PLANNER_ARGS+=(--cold-expert-codec "${COLD_CODEC}")
fi

PLANNER_JSON="$(python3 "${PLANNER_ARGS[@]}")"

PREFLIGHT_SUMMARY="$(
  python3 -c '
import json, sys
data = json.load(sys.stdin)
plans = data.get("plans") or []
if not plans:
    print("ERROR: planner returned no plans", file=sys.stderr)
    sys.exit(1)
row = plans[0]
ctx_tok = row.get("context_tokens")
if not row.get("zero_ssd_feasible", False):
    reason = row.get("reason", "0-SSD residency check failed")
    print("ERROR: 0-SSD VIOLATION at ctx={}: {}".format(ctx_tok, reason), file=sys.stderr)
    sys.exit(3)
p = row["plan"]
m = row["memory"]
r = row["roofline"]
print(
    "0-SSD FIT OK | ctx={} | trunk={} hot={} cold={} | "
    "VRAM={:.2f} GiB RAM={:.2f} GiB spill={} B | est={:.2f} tok/s".format(
        ctx_tok,
        p["trunk_codec"],
        p["hot_expert_codec"],
        p["cold_expert_codec"],
        m["total_vram_gib"],
        m["total_ram_gib"],
        m["ssd_spill_bytes"],
        r["effective_tok_s"],
    )
)
' <<<"${PLANNER_JSON}"
)"

log_info "[Pre-flight] ${PREFLIGHT_SUMMARY}"

SERVER_URL="http://${HOST}:${PORT}/v1"
log_info "Strata Desktop 接続先 URL / Strata Desktop Connection URL: ${SERVER_URL}"
log_info "CPU worker threads (DDR5 cold experts): ${THREADS} (OMP_NUM_THREADS=${THREADS}, NEMOCHONK_CPU_THREADS=${THREADS})"
log_info "Phase 5/6 flags: prefix_cache=${PREFIX_CACHING_MODE} draft_lm_head=${DRAFT_LM_HEAD_QUANT} hisparse_host_kv=${HISPARSE_HOST_KV} mall_64mib=${MALL_64MIB} direct_file_io=${DIRECT_FILE_IO} sam_cascade=${SAM_CASCADE}"

CMD=(
  "${BIN_PATH}"
  --serve
  --host "${HOST}"
  --port "${PORT}"
  --ctx "${CTX}"
  --effort "${EFFORT}"
  --mtp-max "${MTP_MAX}"
  --prefix-caching-mode "${PREFIX_CACHING_MODE}"
  --draft-lm-head-quant "${DRAFT_LM_HEAD_QUANT}"
)
if [[ "${HISPARSE_HOST_KV}" == "1" ]]; then
  CMD+=(--hisparse-host-kv)
fi
if [[ "${MALL_64MIB}" == "1" ]]; then
  CMD+=(--mall-64mib)
fi
if [[ "${DIRECT_FILE_IO}" == "1" ]]; then
  CMD+=(--direct-file-io)
fi
if [[ "${SAM_CASCADE}" == "1" ]]; then
  CMD+=(--sam-cascade)
fi

if [[ -n "${MODEL_PATH}" ]]; then
  CMD+=(--model "${MODEL_PATH}")
fi
if [[ -n "${TRUNK_CODEC}" ]]; then
  CMD+=(--trunk-codec "${TRUNK_CODEC}")
fi
if [[ -n "${HOT_CODEC}" ]]; then
  CMD+=(--hot-codec "${HOT_CODEC}")
fi
if [[ -n "${COLD_CODEC}" ]]; then
  CMD+=(--cold-codec "${COLD_CODEC}")
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '[dry-run] OMP_NUM_THREADS=%q NEMOCHONK_CPU_THREADS=%q NEMOCHONK_PREFIX_CACHING_MODE=%q NEMOCHONK_DRAFT_LM_HEAD_QUANT=%q NEMOCHONK_HISPARSE_HOST_KV=%q NEMOCHONK_MALL_64MIB=%q NEMOCHONK_DIRECT_FILE_IO=%q NEMOCHONK_SAM_CASCADE=%q' \
    "${THREADS}" "${THREADS}" "${PREFIX_CACHING_MODE}" "${DRAFT_LM_HEAD_QUANT}" "${HISPARSE_HOST_KV}" "${MALL_64MIB}" "${DIRECT_FILE_IO}" "${SAM_CASCADE}"
  for arg in "${CMD[@]}"; do
    printf ' %q' "${arg}"
  done
  printf '\n'
  log_info "Dry-run 完了 / Dry-run verified (0-SSD fit confirmed, server not started)."
  exit 0
fi

if [[ ! -x "${BIN_PATH}" ]]; then
  log_err "strata-nemochonk binary not found or not executable: ${BIN_PATH}"
  log_err "Run scripts/nemochonk_95b_rocm102_setup.sh first to build it."
  exit 1
fi

if [[ -n "${MODEL_PATH}" && ! -e "${MODEL_PATH}" ]]; then
  log_err "Specified --model path does not exist: ${MODEL_PATH}"
  exit 1
fi

export OMP_NUM_THREADS="${THREADS}"
export NEMOCHONK_CPU_THREADS="${THREADS}"
export NEMOCHONK_PREFIX_CACHING_MODE="${PREFIX_CACHING_MODE}"
export NEMOCHONK_DRAFT_LM_HEAD_QUANT="${DRAFT_LM_HEAD_QUANT}"
export NEMOCHONK_HISPARSE_HOST_KV="${HISPARSE_HOST_KV}"
export NEMOCHONK_MALL_64MIB="${MALL_64MIB}"
export NEMOCHONK_DIRECT_FILE_IO="${DIRECT_FILE_IO}"
export NEMOCHONK_SAM_CASCADE="${SAM_CASCADE}"

log_info "起動中 / Starting strata-nemochonk sidecar on ${SERVER_URL} ..."
exec "${CMD[@]}"
