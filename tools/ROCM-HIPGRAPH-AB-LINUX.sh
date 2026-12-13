#!/usr/bin/env bash
# Reproducible same-day interleaved A/B runner (A -> B -> A -> B) for
# Ubuntu 24.04.5 LTS + ROCm 10.2 KFD on Radeon RX 7800 XT (gfx1101).
#
# Compares:
#   A (baseline)            : STRATA_HIP_GRAPH=0
#   B (Linux KFD candidate) : STRATA_HIP_GRAPH=1
#
# Enforces Linux KFD topology VRAM caps (headless: 15872 MiB, display: 15360 MiB),
# clean environment invariants, and pre/post /proc/vmstat 0-SSD swap delta checks.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DETECTOR_SCRIPT="${SCRIPT_DIR}/DETECT-GFX1101-HEADLESS-LINUX.sh"

DRY_RUN=0
ROUNDS=2
TOPOLOGY="auto"
BINARY="./build-linux-gfx1101/strata"
MODEL="/mnt/win-k-models/Qwen4-35B-A3B/IQ3_XXS.gguf"
OUT_DIR="build-linux-gfx1101/hipgraph-ab"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: tools/ROCM-HIPGRAPH-AB-LINUX.sh [OPTIONS] [-- EXTRA_STRATA_ARGS...]

Reproducible same-day interleaved A/B runner (A -> B -> A -> B) on
Ubuntu 24.04.5 LTS + ROCm 10.2 KFD for RX 7800 XT (gfx1101):
  A (baseline)            : STRATA_HIP_GRAPH=0
  B (Linux KFD candidate) : STRATA_HIP_GRAPH=1

Options:
  --dry-run                         Print the full interleaved A/B execution plan,
                                    resolved env vars, VRAM cap, and pre/post swap
                                    check commands without requiring a GPU or model
                                    file; exits 0.
  --rounds <N>                      Number of interleaved A/B rounds (default: 2,
                                    meaning A1 -> B1 -> A2 -> B2).
  --topology {auto,headless,display}
                                    Linux KFD VRAM cap topology (default: auto;
                                    delegates to tools/DETECT-GFX1101-HEADLESS-LINUX.sh
                                    when available).
                                      headless -> 15872 MiB
                                      display  -> 15360 MiB
  --binary <path>                   Path to Strata binary
                                    (default: ./build-linux-gfx1101/strata).
  --model <path>                    Path to GGUF model
                                    (default: /mnt/win-k-models/Qwen4-35B-A3B/IQ3_XXS.gguf).
  --out-dir <dir>                   Output directory for logs and summary
                                    (default: build-linux-gfx1101/hipgraph-ab).
  -h, --help                        Show this help message and exit 0.
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --rounds)
      [[ $# -ge 2 ]] || die "--rounds requires a positive integer argument"
      ROUNDS="$2"
      shift 2
      ;;
    --rounds=*)
      ROUNDS="${1#*=}"
      shift
      ;;
    --topology)
      [[ $# -ge 2 ]] || die "--topology requires one of: auto, headless, display"
      TOPOLOGY="$2"
      shift 2
      ;;
    --topology=*)
      TOPOLOGY="${1#*=}"
      shift
      ;;
    --binary)
      [[ $# -ge 2 ]] || die "--binary requires a path argument"
      BINARY="$2"
      shift 2
      ;;
    --binary=*)
      BINARY="${1#*=}"
      shift
      ;;
    --model)
      [[ $# -ge 2 ]] || die "--model requires a path argument"
      MODEL="$2"
      shift 2
      ;;
    --model=*)
      MODEL="${1#*=}"
      shift
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || die "--out-dir requires a directory argument"
      OUT_DIR="$2"
      shift 2
      ;;
    --out-dir=*)
      OUT_DIR="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    *)
      die "Unknown option: $1 (use --help for usage)"
      ;;
  esac
done

if ! [[ "${ROUNDS}" =~ ^[1-9][0-9]*$ ]]; then
  die "--rounds must be a positive integer (got: '${ROUNDS}')"
fi

resolve_topology() {
  local requested="$1"
  local detected_output=""

  case "${requested}" in
    headless|display)
      printf '%s\n' "${requested}"
      return 0
      ;;
    auto)
      if [[ -x "${DETECTOR_SCRIPT}" ]]; then
        detected_output="$("${DETECTOR_SCRIPT}" 2>/dev/null || true)"
      elif [[ -f "${DETECTOR_SCRIPT}" ]]; then
        detected_output="$(bash "${DETECTOR_SCRIPT}" 2>/dev/null || true)"
      fi

      if printf '%s\n' "${detected_output}" | grep -Eiq '(^|[=[:space:]])(headless|15872)([[:space:]]|$)'; then
        printf 'headless\n'
      elif printf '%s\n' "${detected_output}" | grep -Eiq '(^|[=[:space:]])(display|15360)([[:space:]]|$)'; then
        printf 'display\n'
      else
        printf 'display\n'
      fi
      return 0
      ;;
    *)
      die "Invalid --topology '${requested}'. Expected one of: auto, headless, display"
      ;;
  esac
}

RESOLVED_TOPOLOGY="$(resolve_topology "${TOPOLOGY}")"
case "${RESOLVED_TOPOLOGY}" in
  headless)
    VRAM_CAP_MIB=15872
    ;;
  display)
    VRAM_CAP_MIB=15360
    ;;
  *)
    die "Internal error: unexpected resolved topology '${RESOLVED_TOPOLOGY}'"
    ;;
esac

unset GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION STRATA_DRIVE_TEMP

export STRATA_HIP_SAFE_CAP_MIB="${VRAM_CAP_MIB}"
export STRATA_HC_Q8=0
export STRATA_KV_FP8=0

export STRATA_EXP_MODE_DEC=7
export STRATA_DECODE_MEGA_FUSE=1
export STRATA_QSA_DECODE_PERMLANE=1
export STRATA_GDN_STATE_VEC2=1
export STRATA_PF_HC_FUSE=1
export STRATA_GDN_CHUNKED=1
export STRATA_GDN_FUSE_GFX11=1

SWAP_READ_CMD="awk '/^(pswpin|pswpout)[[:space:]]/ {print \$1\"=\"\$2}' /proc/vmstat"

read_vmstat_swap() {
  if [[ ! -r /proc/vmstat ]]; then
    printf 'ERROR: /proc/vmstat is not readable; cannot verify 0-SSD swap invariant.\n' >&2
    return 1
  fi
  local pswpin pswpout
  pswpin="$(awk '$1 == "pswpin" {print $2; exit}' /proc/vmstat)"
  pswpout="$(awk '$1 == "pswpout" {print $2; exit}' /proc/vmstat)"
  if [[ -z "${pswpin}" || -z "${pswpout}" ]]; then
    printf 'ERROR: failed to parse pswpin/pswpout from /proc/vmstat.\n' >&2
    return 1
  fi
  printf '%s %s\n' "${pswpin}" "${pswpout}"
}

verify_zero_swap_delta() {
  local label="$1"
  local pre_in="$2"
  local pre_out="$3"
  local post_in="$4"
  local post_out="$5"

  local delta_in=$((post_in - pre_in))
  local delta_out=$((post_out - pre_out))

  if [[ "${delta_in}" -ne 0 || "${delta_out}" -ne 0 ]]; then
    printf 'REJECTED [%s]: 0-SSD swap invariant violated! /proc/vmstat delta: pswpin=+%d pswpout=+%d (pre=%d/%d post=%d/%d)\n' \
      "${label}" "${delta_in}" "${delta_out}" "${pre_in}" "${pre_out}" "${post_in}" "${post_out}" >&2
    return 1
  fi
  printf 'PASS [%s]: 0-SSD swap invariant verified (pswpin_delta=0, pswpout_delta=0)\n' "${label}"
}

format_extra_args() {
  local out=""
  local arg
  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    for arg in "${EXTRA_ARGS[@]}"; do
      out+=" $(printf '%q' "${arg}")"
    done
  fi
  printf '%s' "${out}"
}

print_dry_run_plan() {
  local extra_str
  extra_str="$(format_extra_args)"

  cat <<EOF
=== ROCm 10.2 KFD HIP Graph Interleaved A/B Plan (DRY RUN) ===
Target        : Ubuntu 24.04.5 LTS + ROCm 10.2 KFD (RX 7800 XT / gfx1101)
Topology      : ${RESOLVED_TOPOLOGY} (requested: ${TOPOLOGY})
VRAM Cap      : ${VRAM_CAP_MIB} MiB
Rounds        : ${ROUNDS} (interleaved A -> B per round)
Binary        : ${BINARY}
Model         : ${MODEL}
Output Dir    : ${OUT_DIR}

[Hard Environment Invariants]
unset GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION STRATA_DRIVE_TEMP
export STRATA_HIP_SAFE_CAP_MIB=${STRATA_HIP_SAFE_CAP_MIB}
export STRATA_HC_Q8=${STRATA_HC_Q8}
export STRATA_KV_FP8=${STRATA_KV_FP8}

[Recommended Baseline Opt-In Flags]
export STRATA_EXP_MODE_DEC=${STRATA_EXP_MODE_DEC}
export STRATA_DECODE_MEGA_FUSE=${STRATA_DECODE_MEGA_FUSE}
export STRATA_QSA_DECODE_PERMLANE=${STRATA_QSA_DECODE_PERMLANE}
export STRATA_GDN_STATE_VEC2=${STRATA_GDN_STATE_VEC2}
export STRATA_PF_HC_FUSE=${STRATA_PF_HC_FUSE}
export STRATA_GDN_CHUNKED=${STRATA_GDN_CHUNKED}
export STRATA_GDN_FUSE_GFX11=${STRATA_GDN_FUSE_GFX11}

[0-SSD Swap Delta Check (/proc/vmstat pswpin/pswpout)]
PRE_SWAP_CMD  : ${SWAP_READ_CMD}
POST_SWAP_CMD : ${SWAP_READ_CMD}
INVARIANT     : delta(pswpin) == 0 && delta(pswpout) == 0 (reject run if non-zero)

[Interleaved Execution Schedule]
EOF

  local r
  for ((r = 1; r <= ROUNDS; r++)); do
    printf 'Step A%d (baseline):            pre-swap(%s) -> STRATA_HIP_GRAPH=0 %q -m %q%s -> post-swap(delta==0) -> %q\n' \
      "${r}" "${SWAP_READ_CMD}" "${BINARY}" "${MODEL}" "${extra_str}" "${OUT_DIR}/A${r}.log"
    printf 'Step B%d (Linux KFD candidate): pre-swap(%s) -> STRATA_HIP_GRAPH=1 %q -m %q%s -> post-swap(delta==0) -> %q\n' \
      "${r}" "${SWAP_READ_CMD}" "${BINARY}" "${MODEL}" "${extra_str}" "${OUT_DIR}/B${r}.log"
  done
}

if [[ "${DRY_RUN}" -eq 1 ]]; then
  print_dry_run_plan
  exit 0
fi

[[ -x "${BINARY}" ]] || die "Binary not found or not executable: ${BINARY}"
[[ -r "${MODEL}" ]] || die "Model file not found or not readable: ${MODEL}"
[[ -r /proc/vmstat ]] || die "/proc/vmstat is required for 0-SSD swap delta checks"

mkdir -p "${OUT_DIR}"
SUMMARY_TSV="${OUT_DIR}/summary.tsv"
printf 'step\tarm\thip_graph\tcap_mib\telapsed_sec\tpswpin_delta\tpswpout_delta\tstatus\tlog_file\n' > "${SUMMARY_TSV}"

run_arm() {
  local label="$1"
  local arm_name="$2"
  local hip_graph="$3"
  local log_file="${OUT_DIR}/${label}.log"

  local pre_in pre_out post_in post_out
  read -r pre_in pre_out < <(read_vmstat_swap)

  printf '>>> Running %s (%s): STRATA_HIP_GRAPH=%s STRATA_HIP_SAFE_CAP_MIB=%s\n' \
    "${label}" "${arm_name}" "${hip_graph}" "${STRATA_HIP_SAFE_CAP_MIB}"

  local start_ns end_ns elapsed_sec
  start_ns="$(date +%s%N)"

  set +e
  STRATA_HIP_GRAPH="${hip_graph}" "${BINARY}" -m "${MODEL}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} > "${log_file}" 2>&1
  local rc=$?
  set -e

  end_ns="$(date +%s%N)"
  elapsed_sec="$(awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN { printf "%.3f", (e - s) / 1e9 }')"

  read -r post_in post_out < <(read_vmstat_swap)
  local delta_in=$((post_in - pre_in))
  local delta_out=$((post_out - pre_out))

  if [[ "${rc}" -ne 0 ]]; then
    printf '%s\t%s\t%s\t%s\t%s\t%d\t%d\tFAILED_RC_%d\t%s\n' \
      "${label}" "${arm_name}" "${hip_graph}" "${STRATA_HIP_SAFE_CAP_MIB}" "${elapsed_sec}" "${delta_in}" "${delta_out}" "${rc}" "${log_file}" \
      >> "${SUMMARY_TSV}"
    printf 'ERROR [%s]: strata exited with status %d (see %s)\n' "${label}" "${rc}" "${log_file}" >&2
    exit "${rc}"
  fi

  if ! verify_zero_swap_delta "${label}" "${pre_in}" "${pre_out}" "${post_in}" "${post_out}"; then
    printf '%s\t%s\t%s\t%s\t%s\t%d\t%d\tREJECTED_SWAP\t%s\n' \
      "${label}" "${arm_name}" "${hip_graph}" "${STRATA_HIP_SAFE_CAP_MIB}" "${elapsed_sec}" "${delta_in}" "${delta_out}" "${log_file}" \
      >> "${SUMMARY_TSV}"
    exit 1
  fi

  printf '%s\t%s\t%s\t%s\t%s\t%d\t%d\tPASS\t%s\n' \
    "${label}" "${arm_name}" "${hip_graph}" "${STRATA_HIP_SAFE_CAP_MIB}" "${elapsed_sec}" "${delta_in}" "${delta_out}" "${log_file}" \
    >> "${SUMMARY_TSV}"
}

for ((r = 1; r <= ROUNDS; r++)); do
  run_arm "A${r}" "baseline" 0
  run_arm "B${r}" "linux_kfd_candidate" 1
done

printf 'Completed %d interleaved A/B round(s). Summary written to %s\n' "${ROUNDS}" "${SUMMARY_TSV}"
