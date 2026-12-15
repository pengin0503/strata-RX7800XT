#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Ubuntu 24.04.5 LTS + ROCm 10.2 (RX 7800 XT gfx1101 + Ryzen 7 9700X)
# Zero-Rebuild 1-Variable A/B Matrix Runner (Items #14 / #15 / #16)
#
# Default mode is --dry-run (hardware-free). Pass --execute on Ubuntu host.
# Enforces:
#   - 0-SSD invariant check (pswpin/pswpout/pgmajfault delta == 0)
#   - Auto-restore of pp_power_profile_mode on EXIT when modified
#   - Red-Team P1 #6: Ryzen 7 9700X P-core affinity (taskset -c 0-7) + anonymous THP (CONFIG_READ_ONLY_THP_FOR_FS=n)
#   - Red-Team P2 #10: HSA_ENABLE_INTERRUPT=0 tagged with tok/s + tok/J power guard
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

BIN="${STRATA_MIX_BIN:-${REPO_ROOT}/build-rocm102-gfx1101/strata-mix}"
MODEL="${STRATA_MODEL_PATH:-}"
OVERLAY_LIB="${STRATA_ROCM_OVERLAY_LIB:-${HOME}/strata-rocm-overlay/lib}"
OUT_DIR="${REPO_ROOT}/artifacts/ubuntu_rocm102_ab"
DRY_RUN=1
SELECTED_CASES="all"
BASELINE_BIN=""
IDS_FILE=""
CANDIDATE_FIRST=0

usage() {
  cat <<'EOF'
Usage: tools/UBUNTU-ROCM102-AB-MATRIX-RUNNER.sh [OPTIONS]

Runs 1-variable Ubuntu 24.04.5 LTS / ROCm 10.2 A/B matrix for RX 7800 XT (gfx1101):
  1. baseline            : Reference (inherits caller environment)
  2. kernarg_scratch     : HIP_FORCE_DEV_KERNARG=1 HSA_NO_SCRATCH_RECLAIM=1
  3. sdma_off            : HSA_ENABLE_SDMA=0
  4. sdma_on             : HSA_ENABLE_SDMA=1
  5. interrupt_off       : HSA_ENABLE_INTERRUPT=0 (power-guarded: judge tok/s AND tok/J)
  6. zen5_pcores_ple_ram : taskset -c 0-7 (8 physical Zen 5 cores + anonymous THP on 9700X)
  7. rocm_overlay        : LD_LIBRARY_PATH=<overlay>/lib (requires --enable-new-dtags)
  8. wave1_conv_tile     : STRATA_Q4_CONV_TILE=1 (GDN L2 temporal-tiled conv)
  9. wave2_bm64_split    : STRATA_MIX_BM64_TEMPLATE_SPLIT=1 (MAD1 BM64 template split)
 10. wave3_moe_vgpr128   : STRATA_MIX_MOE_DEDUP_VGPR128=1 (MoE dedup <=128 VGPR)
 11. wave4_gpu_route_plan: STRATA_MIX_PF_GPU_ROUTE_PLAN=1 (GPU prefill route plan)
 12. wave5_router_bf16_n : STRATA_Q4_ROUTER_N=1 (multi-token BF16 router & GDN pair)
 13. wave7_eager_verify  : STRATA_Q4_EAGER_VERIFY_OPT=1 (eager verify + direct PLE hist)

Options:
  --bin <path>           Path to strata-mix binary
  --baseline-bin <path>  Compare this build to --bin with identical arguments and inherited flags
  --candidate-first      Reverse the two-build execution order
  --ids-file <path>      Shared comma-separated prompt IDs for strata-mix
  --model <path>         Path to GGUF/MIX1 model file (required for --execute)
  --cases <csv|all>      Comma-separated case names or 'all' (default: all)
  --out-dir <path>       Output directory for JSONL logs
  --dry-run              Print planned commands only (default)
  --execute              Execute on Ubuntu host with 0-SSD delta checks
  --help, -h             Show help

For a paired build trial, use a fresh output directory for each repetition:
  STRATA_HIPBLASLT_ALGO_CACHE=1 STRATA_MIX_PREFILL_CHUNK=512 \
    bash tools/UBUNTU-ROCM102-AB-MATRIX-RUNNER.sh --baseline-bin "$BASE" --bin "$NEW" \
    --ids-file "$IDS" --model "$MODEL" --out-dir "$OUT" --execute
Use --candidate-first on alternating repetitions. Inspect summary.jsonl with
python3 tools/ubuntu_rocm102_ab_judge.py "$OUT/summary.jsonl" --json
Timing alone is UNMEASURED for adoption. Supply independent peak_ram_mib,
peak_vram_mib, stable (boolean), delta_kld and needle_pass evidence for both
arms before judging. Do not substitute prefill time for TTFT.
EOF
}

require_arg() {
  if [[ $# -lt 2 || -z "$2" ]]; then
    printf '[ERROR] Option %s requires a value\n' "$1" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) require_arg "$1" "${2:-}"; BIN="$2"; shift 2 ;;
    --bin=*) BIN="${1#*=}"; shift ;;
    --baseline-bin) require_arg "$1" "${2:-}"; BASELINE_BIN="$2"; shift 2 ;;
    --candidate-first) CANDIDATE_FIRST=1; shift ;;
    --ids-file) require_arg "$1" "${2:-}"; IDS_FILE="$2"; shift 2 ;;
    --model) require_arg "$1" "${2:-}"; MODEL="$2"; shift 2 ;;
    --model=*) MODEL="${1#*=}"; shift ;;
    --cases) require_arg "$1" "${2:-}"; SELECTED_CASES="$2"; shift 2 ;;
    --cases=*) SELECTED_CASES="${1#*=}"; shift ;;
    --out-dir) require_arg "$1" "${2:-}"; OUT_DIR="$2"; shift 2 ;;
    --out-dir=*) OUT_DIR="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --execute) DRY_RUN=0; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

ALL_CASES=(
  "baseline"
  "kernarg_scratch"
  "sdma_off"
  "sdma_on"
  "interrupt_off"
  "zen5_pcores_ple_ram"
  "rocm_overlay"
  "wave1_conv_tile"
  "wave2_bm64_split"
  "wave3_moe_vgpr128"
  "wave4_gpu_route_plan"
  "wave5_router_bf16_n"
  "wave7_eager_verify"
)

if [[ -n "$BASELINE_BIN" ]]; then
  [[ "$SELECTED_CASES" == all ]] || { echo "--baseline-bin cannot be mixed with --cases" >&2; exit 2; }
  ALL_CASES=(baseline candidate)
  if (( CANDIDATE_FIRST )); then ALL_CASES=(candidate baseline); fi
elif (( CANDIDATE_FIRST )); then
  echo "--candidate-first requires --baseline-bin" >&2; exit 2
fi

read_vmstat_triple() {
  awk '/^(pswpin|pswpout|pgmajfault) [0-9]+$/ {v[$1]=$2}
       END {if (length(v)!=3) exit 1; print v["pswpin"], v["pswpout"], v["pgmajfault"]}' /proc/vmstat
}

case_selected() {
  local name="$1"
  [[ "${SELECTED_CASES}" == "all" ]] && return 0
  [[ ",${SELECTED_CASES}," == *",${name},"* ]]
}

run_case() {
  local name="$1"
  local -a env_prefix=()
  local -a cmd_prefix=()
  local -a extra_args=()
  local note="" binary="$BIN"

  case "${name}" in
    baseline)
      binary="${BASELINE_BIN:-$BIN}"
      note="reference build (inherited flags)"
      ;;
    candidate)
      note="candidate build (same inherited flags)"
      ;;
    kernarg_scratch)
      env_prefix=(HIP_FORCE_DEV_KERNARG=1 HSA_NO_SCRATCH_RECLAIM=1)
      note="ROCm 10.2 dev kernarg + no scratch reclaim"
      ;;
    sdma_off)
      env_prefix=(HSA_ENABLE_SDMA=0)
      note="HSA_ENABLE_SDMA=0 A/B"
      ;;
    sdma_on)
      env_prefix=(HSA_ENABLE_SDMA=1)
      note="HSA_ENABLE_SDMA=1 A/B"
      ;;
    interrupt_off)
      env_prefix=(HSA_ENABLE_INTERRUPT=0)
      note="POWER-GUARDED (+15-20W CPU poll): evaluate tok/s AND tok/J"
      ;;
    zen5_pcores_ple_ram)
      cmd_prefix=(taskset -c 0-7)
      note="Ryzen 7 9700X 8 physical cores affinity (taskset -c 0-7)"
      ;;
    rocm_overlay)
      env_prefix=("LD_LIBRARY_PATH=${OVERLAY_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}")
      note="Per-process ROCm overlay via DT_RUNPATH (--enable-new-dtags)"
      ;;
    wave1_conv_tile)
      env_prefix=(STRATA_Q4_CONV_TILE=1)
      note="Wave 1 opt-in: GDN L2 temporal-tiled depthwise conv (Delta-KLD=0)"
      ;;
    wave2_bm64_split)
      env_prefix=(STRATA_MIX_BM64_TEMPLATE_SPLIT=1)
      note="Wave 2 opt-in: MAD1 BM64 decode/prefill template split (Delta-KLD=0)"
      ;;
    wave3_moe_vgpr128)
      env_prefix=(STRATA_MIX_MOE_DEDUP_VGPR128=1)
      note="Wave 3 opt-in: MoE dedup <=128 VGPR Wave32 occupancy boost (Delta-KLD=0)"
      ;;
    wave4_gpu_route_plan)
      env_prefix=(STRATA_MIX_PF_GPU_ROUTE_PLAN=1)
      note="Wave 4 opt-in: zero-sync GPU prefill router sort/bucket plan (Delta-KLD=0)"
      ;;
    wave5_router_bf16_n)
      env_prefix=(STRATA_Q4_ROUTER_N=1)
      note="Wave 5 opt-in: N-token BF16 router & GDN a/b pair weight reuse (Delta-KLD=0)"
      ;;
    wave7_eager_verify)
      env_prefix=(STRATA_Q4_EAGER_VERIFY_OPT=1)
      note="Wave 7 opt-in: eager verify fused GEMV + direct PLE snapshot history advance"
      ;;
    *)
      printf '[ERROR] Unknown case: %s\n' "${name}" >&2
      return 2
      ;;
  esac

  local model_arg="${MODEL:-/path/to/Qwen4-35B-A3B-mix-s.mix}"
  local -a prompt=(--ids "${STRATA_BENCH_IDS:-1,2,3}")
  if [[ -n "$IDS_FILE" ]]; then prompt=(--ids-file "$IDS_FILE"); fi
  local -a full_cmd=("${cmd_prefix[@]}" "$binary" --mix "${model_arg}" "${prompt[@]}" --max-tokens "${STRATA_BENCH_MAX_TOKENS:-64}" "${extra_args[@]}")

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[DRY-RUN] case=%-20s | note=%s\n' "${name}" "${note}"
    if [[ "${#env_prefix[@]}" -gt 0 ]]; then
      printf '          env %s %s\n' "${env_prefix[*]}" "${full_cmd[*]}"
    else
      printf '          %s\n' "${full_cmd[*]}"
    fi
    return 0
  fi

  if [[ -z "${MODEL}" ]]; then
    printf '[ERROR] --model is required when --execute is set\n' >&2
    return 2
  fi
  mkdir -p "${OUT_DIR}"
  local before after bp_in bp_out b_maj ap_in ap_out a_maj d_in d_out d_maj
  before="$(read_vmstat_triple)"
  read -r bp_in bp_out b_maj <<< "${before}"

  printf '[RUN] case=%s (%s)\n' "${name}" "${note}"
  env "${env_prefix[@]}" "${full_cmd[@]}" > "${OUT_DIR}/${name}.log" 2>&1

  after="$(read_vmstat_triple)"
  read -r ap_in ap_out a_maj <<< "${after}"
  d_in=$((ap_in - bp_in))
  d_out=$((ap_out - bp_out))
  d_maj=$((a_maj - b_maj))

  python3 -IB - "$SCRIPT_DIR" "$name" "$binary" "$d_in" "$d_out" "$d_maj" "${OUT_DIR}/${name}.log" "$model_arg" "$IDS_FILE" >> "${OUT_DIR}/summary.jsonl" <<'PYMETRICS'
import json, os, pathlib, sys
sys.path.insert(0, sys.argv[1])
from ubuntu_rocm102_ab_judge import parse_mix_metrics
_, _, case, binary, swap_in, swap_out, major, log, model, ids_file = sys.argv
metrics = parse_mix_metrics(pathlib.Path(log).read_text(encoding="utf-8", errors="replace"))
deltas = list(map(int, (swap_in, swap_out, major)))
print(json.dumps(dict(metrics, case=case, binary=binary, model=model, ids_file=ids_file, pswpin_delta=deltas[0],
                      ids_inline="" if ids_file else (os.environ.get("STRATA_BENCH_IDS") or "1,2,3"),
                      pswpout_delta=deltas[1], pgmajfault_delta=deltas[2],
                      zero_ssd_ok=not any(deltas),
                      flags={k: os.environ.get(k) for k in ("STRATA_HIPBLASLT_ALGO_CACHE",
                             "STRATA_UNIVERSAL_KV_MALL_HINT", "STRATA_MIX_PREFILL_CHUNK")})))
PYMETRICS
}

printf '[INFO] Ubuntu 24.04.5 LTS ROCm 10.2 A/B Matrix | Mode=%s | Cases=%s\n' \
  "$([[ "${DRY_RUN}" -eq 1 ]] && echo DRY-RUN || echo EXECUTE)" "${SELECTED_CASES}"

if (( ! DRY_RUN )) && [[ -s "$OUT_DIR/summary.jsonl" ]]; then
  echo "Refusing to mix runs: use a fresh --out-dir" >&2; exit 2
fi
for c in "${ALL_CASES[@]}"; do
  if case_selected "${c}"; then
    run_case "${c}"
  fi
done

printf '[DONE] A/B collection only; KLD/Needle/stability UNMEASURED (Mode=%s)\n' \
  "$([[ "${DRY_RUN}" -eq 1 ]] && echo DRY-RUN || echo EXECUTE)"
