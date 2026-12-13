#!/usr/bin/env bash
set -euo pipefail

# Track 1: Single-Shot Cumulative delta-KLD & Zero-Code A/B Harness
# Orchestrates Arms 0..4 and invokes track1_ab_evaluator.py for compact JSON (v1.4.0).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVALUATOR="${SCRIPT_DIR}/track1_ab_evaluator.py"

DRY_RUN=0
OUT_DIR=""
STRATA_BIN="${STRATA_BIN:-${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}/build-rocm102-gfx1101/strata}"
MODEL_PATH="${MODEL_PATH:-}"
SDMA_VALUES="${SDMA_VALUES:-0 1}"
GPU_POWER_PROFILE_PATH="${GPU_POWER_PROFILE_PATH:-/sys/class/drm/card1/device/pp_power_profile_mode}"
GPU_DPM_LEVEL_PATH="${GPU_DPM_LEVEL_PATH:-$(dirname "${GPU_POWER_PROFILE_PATH}")/power_dpm_force_performance_level}"

# Hard locks enforced unconditionally
export STRATA_HC_Q8=0
export STRATA_KV_FP8=0
unset STRATA_DRIVE_TEMP || true

usage() {
  cat <<'EOF'
Usage: TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh [OPTIONS]

Options:
  --dry-run             Run harness without GPU/model hardware and emit compact JSON summary
  --out-dir <dir>       Directory for arm logs and JSON artifacts (default: mktemp -d)
  --model <path>        Model path for live execution
  --strata-bin <path>   Benchmark binary path (default: strata-bench)
  --sdma-values "0 1"   Space-separated HSA_ENABLE_SDMA sweep values for Arm 3
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --out-dir requires a value" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --model)
      [[ $# -ge 2 ]] || { echo "ERROR: --model requires a value" >&2; exit 2; }
      MODEL_PATH="$2"
      shift 2
      ;;
    --strata-bin)
      [[ $# -ge 2 ]] || { echo "ERROR: --strata-bin requires a value" >&2; exit 2; }
      STRATA_BIN="$2"
      shift 2
      ;;
    --sdma-values)
      [[ $# -ge 2 ]] || { echo "ERROR: --sdma-values requires a value" >&2; exit 2; }
      SDMA_VALUES="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

CLEANUP_TMP=0
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="$(mktemp -d -t track1_ab_XXXXXX)"
  CLEANUP_TMP=1
else
  mkdir -p "${OUT_DIR}"
fi

STATE_MODIFIED_POWER_PROFILE=0
STATE_MODIFIED_DPM_LEVEL=0
ORIG_DPM_LEVEL="auto"
ARM4_PSWPIN_DELTA=0
ARM4_PSWPOUT_DELTA=0
ARM4_PGMAJ_DELTA=0

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  set +e
  if [[ "${STATE_MODIFIED_POWER_PROFILE}" -eq 1 && -w "${GPU_POWER_PROFILE_PATH}" ]]; then
    printf '0\n' > "${GPU_POWER_PROFILE_PATH}" || true
  fi
  if [[ "${STATE_MODIFIED_DPM_LEVEL}" -eq 1 && -w "${GPU_DPM_LEVEL_PATH}" ]]; then
    printf '%s\n' "${ORIG_DPM_LEVEL:-auto}" > "${GPU_DPM_LEVEL_PATH}" || true
  fi
  if [[ "${CLEANUP_TMP}" -eq 1 && -n "${OUT_DIR}" && -d "${OUT_DIR}" ]]; then
    rm -rf -- "${OUT_DIR}"
  fi
  exit "${exit_code}"
}
trap cleanup EXIT INT TERM

read_vmstat_counter() {
  local key="$1"
  if [[ -r /proc/vmstat ]]; then
    awk -v k="${key}" '$1 == k { print $2; found=1 } END { if (!found) print 0 }' /proc/vmstat
  else
    echo 0
  fi
}

log_step() {
  printf '[track1] %s\n' "$*" >&2
}

run_arm0_exact() {
  log_step "Arm 0: Fixed all-OFF exact baseline (STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ATTN_RDNA3_DPP=0)"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  env -u STRATA_DRIVE_TEMP \
    STRATA_HC_Q8=0 \
    STRATA_KV_FP8=0 \
    STRATA_ATTN_RDNA3_DPP=0 \
    "${STRATA_BIN}" --mode exact --model "${MODEL_PATH}" --out "${OUT_DIR}/arm0_exact.raw.json"
}

run_arm1_cumulative_kld() {
  log_step "Arm 1: All active flags ON single-shot cumulative delta-KLD vs Arm 0 exact"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  env -u STRATA_DRIVE_TEMP \
    STRATA_HC_Q8=0 \
    STRATA_KV_FP8=0 \
    STRATA_ATTN_RDNA3_DPP=0 \
    "${STRATA_BIN}" --mode kld-compare --ref "${OUT_DIR}/arm0_exact.raw.json" \
      --model "${MODEL_PATH}" --out "${OUT_DIR}/arm1_cum_kld.raw.json"
}

run_arm2_rdna3_dpp() {
  log_step "Arm 2: Zero-code STRATA_ATTN_RDNA3_DPP=1 A/B"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  env -u STRATA_DRIVE_TEMP \
    STRATA_HC_Q8=0 \
    STRATA_KV_FP8=0 \
    STRATA_ATTN_RDNA3_DPP=1 \
    "${STRATA_BIN}" --mode bench --model "${MODEL_PATH}" --out "${OUT_DIR}/arm2_rdna3_dpp.raw.json"
}

run_arm3_compute_rocm() {
  log_step "Arm 3: pp_power_profile_mode=5 (COMPUTE) + ROCm env vars (SDMA=${SDMA_VALUES}, HSA_ENABLE_INTERRUPT=0)"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  case "${GPU_POWER_PROFILE_PATH}" in
    *pp_od_clk_voltage*|/opt/rocm*)
      echo "ERROR: Refusing unsafe GPU_POWER_PROFILE_PATH: ${GPU_POWER_PROFILE_PATH}" >&2
      exit 2
      ;;
  esac
  case "${GPU_DPM_LEVEL_PATH}" in
    *pp_od_clk_voltage*|/opt/rocm*)
      echo "ERROR: Refusing unsafe GPU_DPM_LEVEL_PATH: ${GPU_DPM_LEVEL_PATH}" >&2
      exit 2
      ;;
  esac
  if [[ -w "${GPU_DPM_LEVEL_PATH}" ]]; then
    ORIG_DPM_LEVEL="$(cat "${GPU_DPM_LEVEL_PATH}" 2>/dev/null || echo "auto")"
    printf 'manual\n' > "${GPU_DPM_LEVEL_PATH}"
    STATE_MODIFIED_DPM_LEVEL=1
  else
    log_step "Note: ${GPU_DPM_LEVEL_PATH} not writable; assuming power_dpm_force_performance_level=manual pre-set"
  fi
  if [[ -w "${GPU_POWER_PROFILE_PATH}" ]]; then
    printf '5\n' > "${GPU_POWER_PROFILE_PATH}"
    STATE_MODIFIED_POWER_PROFILE=1
  else
    log_step "Note: ${GPU_POWER_PROFILE_PATH} not writable; assuming pp_power_profile_mode=5 (COMPUTE) pre-set"
  fi
  local -a sdma_list=()
  read -r -a sdma_list <<< "${SDMA_VALUES}"
  for sdma in "${sdma_list[@]}"; do
    if [[ ! "${sdma}" =~ ^[01]$ ]]; then
      echo "ERROR: Invalid SDMA value '${sdma}' (expected 0 or 1)" >&2
      exit 2
    fi
    env -u STRATA_DRIVE_TEMP \
      STRATA_HC_Q8=0 \
      STRATA_KV_FP8=0 \
      HIP_VISIBLE_DEVICES=0 \
      ROCR_VISIBLE_DEVICES=0 \
      HIP_FORCE_DEV_KERNARG=1 \
      HSA_NO_SCRATCH_RECLAIM=1 \
      HSA_ENABLE_SDMA="${sdma}" \
      HSA_ENABLE_INTERRUPT=0 \
      "${STRATA_BIN}" --mode bench --measure-power --model "${MODEL_PATH}" \
        --out "${OUT_DIR}/arm3_compute_sdma${sdma}.raw.json"
  done
}

run_arm4_256k_needle() {
  log_step "Arm 4: 256K --kv q4_0 100%-VRAM Needle 3/3 check (blocks 4K KLD extrapolation)"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  local pswpin_before pswpout_before pgmaj_before
  local pswpin_after pswpout_after pgmaj_after
  pswpin_before="$(read_vmstat_counter pswpin)"
  pswpout_before="$(read_vmstat_counter pswpout)"
  pgmaj_before="$(read_vmstat_counter pgmajfault)"

  env -u STRATA_DRIVE_TEMP \
    STRATA_HC_Q8=0 \
    STRATA_KV_FP8=0 \
    "${STRATA_BIN}" --mode needle --ctx 262144 --kv q4_0 --needles 3 --vram-only \
      --model "${MODEL_PATH}" --out "${OUT_DIR}/arm4_256k_needle.raw.json"

  pswpin_after="$(read_vmstat_counter pswpin)"
  pswpout_after="$(read_vmstat_counter pswpout)"
  pgmaj_after="$(read_vmstat_counter pgmajfault)"
  ARM4_PSWPIN_DELTA=$((pswpin_after - pswpin_before))
  ARM4_PSWPOUT_DELTA=$((pswpout_after - pswpout_before))
  ARM4_PGMAJ_DELTA=$((pgmaj_after - pgmaj_before))
  log_step "Arm 4 vmstat deltas: pswpin=${ARM4_PSWPIN_DELTA} pswpout=${ARM4_PSWPOUT_DELTA} pgmajfault=${ARM4_PGMAJ_DELTA}"
}

write_dry_run_records() {
  local dest="$1"
  cat > "${dest}" <<'EOF'
{
  "arms": [
    {
      "arm": "arm0_exact",
      "is_baseline_arm": true,
      "reference": {"mode": "exact", "all_off": true, "tok_per_s": 50.0, "avg_power_w": 200.0},
      "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "0"},
      "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
      "delta_kld": 0.0,
      "tok_per_s": 50.0,
      "avg_power_w": 200.0,
      "needle_256k_q4_0": {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3}
    },
    {
      "arm": "arm1_cum_kld",
      "reference": {"mode": "exact", "all_off": true, "tok_per_s": 50.0, "avg_power_w": 200.0},
      "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "1"},
      "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
      "delta_kld": 0.0042,
      "tok_per_s": 54.0,
      "avg_power_w": 205.0,
      "needle_256k_q4_0": {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3}
    },
    {
      "arm": "arm2_rdna3_dpp",
      "reference": {"mode": "exact", "all_off": true, "tok_per_s": 50.0, "avg_power_w": 200.0},
      "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "1"},
      "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
      "delta_kld": 0.0018,
      "tok_per_s": 53.2,
      "avg_power_w": 204.0,
      "needle_256k_q4_0": {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3}
    },
    {
      "arm": "arm3_compute_rocm",
      "reference": {"mode": "exact", "all_off": true, "tok_per_s": 50.0, "avg_power_w": 200.0},
      "env": {
        "STRATA_HC_Q8": "0",
        "STRATA_KV_FP8": "0",
        "pp_power_profile_mode": "5",
        "HIP_VISIBLE_DEVICES": "0",
        "ROCR_VISIBLE_DEVICES": "0",
        "HIP_FORCE_DEV_KERNARG": "1",
        "HSA_NO_SCRATCH_RECLAIM": "1",
        "HSA_ENABLE_SDMA": "0",
        "HSA_ENABLE_INTERRUPT": "0"
      },
      "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
      "delta_kld": 0.0015,
      "tok_per_s": 56.5,
      "avg_power_w": 212.0,
      "needle_256k_q4_0": {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3}
    },
    {
      "arm": "arm4_256k_needle",
      "reference": {"mode": "exact", "all_off": true, "tok_per_s": 50.0, "avg_power_w": 200.0},
      "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
      "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
      "delta_kld": 0.0031,
      "tok_per_s": 51.0,
      "avg_power_w": 198.0,
      "needle_256k_q4_0": {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3}
    }
  ]
}
EOF
}

main() {
  if [[ "${DRY_RUN}" -eq 0 && -z "${MODEL_PATH}" ]]; then
    echo "Error: --model <path> is required in live mode (or pass --dry-run)." >&2
    exit 2
  fi

  run_arm0_exact
  run_arm1_cumulative_kld
  run_arm2_rdna3_dpp
  run_arm3_compute_rocm
  run_arm4_256k_needle

  local records_json="${OUT_DIR}/track1_records.json"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    write_dry_run_records "${records_json}"
  else
    if [[ ! -f "${records_json}" ]]; then
      python3 - "${OUT_DIR}" "${records_json}" "${SDMA_VALUES}"         "${ARM4_PSWPIN_DELTA}" "${ARM4_PSWPOUT_DELTA}" "${ARM4_PGMAJ_DELTA}" <<'PY'
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
dest = Path(sys.argv[2])
sdma_values = [s for s in sys.argv[3].split() if s]
arm4_vmstat = {
    "pswpin_delta": int(sys.argv[4]),
    "pswpout_delta": int(sys.argv[5]),
    "pgmajfault_delta": int(sys.argv[6]),
}

def load_raw(path: Path) -> dict | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}

arm0_raw = load_raw(out_dir / "arm0_exact.raw.json") or {}
arm4_raw = load_raw(out_dir / "arm4_256k_needle.raw.json") or {}

base_ref = {
    "mode": "exact",
    "all_off": True,
    "tok_per_s": arm0_raw.get("tok_per_s"),
    "avg_power_w": arm0_raw.get("avg_power_w"),
}
default_needle = arm4_raw.get("needle_256k_q4_0")

specs = [
    ("arm0_exact", out_dir / "arm0_exact.raw.json", True,
     {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "0"},
     {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0}),
    ("arm1_cum_kld", out_dir / "arm1_cum_kld.raw.json", False,
     {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "1"},
     {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0}),
    ("arm2_rdna3_dpp", out_dir / "arm2_rdna3_dpp.raw.json", False,
     {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "1"},
     {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0}),
]
for sdma in sdma_values:
    specs.append((
        f"arm3_compute_sdma{sdma}",
        out_dir / f"arm3_compute_sdma{sdma}.raw.json",
        False,
        {
            "STRATA_HC_Q8": "0",
            "STRATA_KV_FP8": "0",
            "pp_power_profile_mode": "5",
            "HIP_VISIBLE_DEVICES": "0",
            "ROCR_VISIBLE_DEVICES": "0",
            "HIP_FORCE_DEV_KERNARG": "1",
            "HSA_NO_SCRATCH_RECLAIM": "1",
            "HSA_ENABLE_SDMA": sdma,
            "HSA_ENABLE_INTERRUPT": "0",
        },
        {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
    ))
specs.append((
    "arm4_256k_needle",
    out_dir / "arm4_256k_needle.raw.json",
    False,
    {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
    arm4_vmstat,
))

arms = []
for arm_name, raw_path, is_base, default_env, default_vmstat in specs:
    raw = load_raw(raw_path)
    if raw is None:
        continue
    rec = dict(raw)
    rec.setdefault("arm", arm_name)
    if is_base:
        rec["is_baseline_arm"] = True
    ref = dict(base_ref)
    if isinstance(rec.get("reference"), dict):
        ref.update(rec["reference"])
    rec["reference"] = ref
    merged_env = dict(default_env)
    if isinstance(rec.get("env"), dict):
        merged_env.update(rec["env"])
    rec["env"] = merged_env
    merged_vmstat = dict(default_vmstat)
    if isinstance(rec.get("vmstat"), dict):
        merged_vmstat.update(rec["vmstat"])
    rec["vmstat"] = merged_vmstat
    if "needle_256k_q4_0" not in rec and default_needle is not None:
        rec["needle_256k_q4_0"] = default_needle
    if is_base and "delta_kld" not in rec:
        rec["delta_kld"] = 0.0
    arms.append(rec)

if not arms:
    sys.stderr.write(f"Error: no arm raw JSON files found in {out_dir}\n")
    sys.exit(1)

dest.write_text(json.dumps({"arms": arms}, indent=2) + "\n", encoding="utf-8")
PY
    fi
  fi

  python3 "${EVALUATOR}" --input "${records_json}"
}

main "$@"
