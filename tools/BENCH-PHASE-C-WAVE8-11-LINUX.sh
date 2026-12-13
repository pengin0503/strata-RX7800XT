#!/usr/bin/env bash
# Phase C (Wave 8-11) 1-variable Linux A/B benchmark & invariant runner for RX 7800 XT (gfx1101).
# Supports --dry-run on hardware-free CI machines.
set -euo pipefail

SUITE="all"
OS_PROFILE="linux-display"
DRY_RUN=0
BIN="${STRATA_MIX_BIN:-./build-linux-rocm/strata-mix}"
MODEL="${STRATA_MIX_MODEL:-/mnt/k-drive/Qwen4-35B-A3B-MIX1/Qwen4-35B-A3B-mix-s.mix}"
PLE="${STRATA_MIX_PLE:-/mnt/k-drive/Qwen4-35B-A3B-MIX1/Qwen4-35B-A3B-PLE-Q5_1.gguf}"

usage() {
  cat <<'EOF'
Usage: tools/BENCH-PHASE-C-WAVE8-11-LINUX.sh [options]
  --suite <kv-ab|wave8-dpp|wave9-prefill|frspec-ja-ab|all>
  --os-profile <linux-display|linux-headless|ubuntu_2404_display|ubuntu_2404_headless>
  --bin <path-to-strata-mix>
  --model <path-to-mix-s.mix>
  --ple <path-to-ple.gguf>
  --dry-run
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite) SUITE="$2"; shift 2 ;;
    --os-profile) OS_PROFILE="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --ple) PLE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

case "$OS_PROFILE" in
  linux-display|ubuntu_2404_display)
    OS_PROFILE="linux-display"
    SAFE_CAP_MIB=15360
    CHUNK_192K=256
    ;;
  linux-headless|ubuntu_2404_headless)
    OS_PROFILE="linux-headless"
    SAFE_CAP_MIB=15872
    CHUNK_192K=1536
    ;;
  *) echo "Unsupported --os-profile: $OS_PROFILE" >&2; exit 2 ;;
esac

# Enforce hard 0-SSD and precision locks.
unset STRATA_DRIVE_TEMP || true
export STRATA_HC_Q8=0
export STRATA_KV_FP8=0
export STRATA_HIP_SAFE_CAP_MIB="$SAFE_CAP_MIB"
export STRATA_MIX_DEDUP_MOE=1
export STRATA_MIX_FUSE_DENSE_PROJ=1

read_vmstat_swap() {
  if [[ -r /proc/vmstat ]]; then
    awk '/^pswpin /{in_v=$2} /^pswpout /{out_v=$2} /^pgmajfault /{maj_v=$2} END{printf "%d %d %d\n", in_v+0, out_v+0, maj_v+0}' /proc/vmstat
  else
    echo "0 0 0"
  fi
}

run_arm() {
  local label="$1"
  local extra_env="$2"
  shift 2
  local -a cmd=("$BIN" --model "$MODEL" --ple "$PLE" --graph 1 "$@")

  echo "=== [ARM] ${label} (cap=${SAFE_CAP_MIB}MiB) ==="
  echo "ENV: STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_HIP_SAFE_CAP_MIB=${SAFE_CAP_MIB} ${extra_env}"
  echo "CMD: ${cmd[*]}"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    return 0
  fi

  local before_in before_out before_maj after_in after_out after_maj
  read -r before_in before_out before_maj < <(read_vmstat_swap)
  # shellcheck disable=SC2086
  env -u STRATA_DRIVE_TEMP ${extra_env} "${cmd[@]}"
  read -r after_in after_out after_maj < <(read_vmstat_swap)

  local d_in=$((after_in - before_in))
  local d_out=$((after_out - before_out))
  local d_maj=$((after_maj - before_maj))
  echo "0-SSD CHECK (${label}): pswpin_delta=${d_in} pswpout_delta=${d_out} pgmajfault_delta=${d_maj}"
  if [[ "$d_in" -ne 0 || "$d_out" -ne 0 || "$d_maj" -ne 0 ]]; then
    echo "ERROR: 0-SSD invariant violated in arm ${label}!" >&2
    return 1
  fi
}

run_kv_ab() {
  run_arm "kv-96k-int8" "STRATA_MIX_PREFILL_CHUNK=1024" --ctx 98304 --kv int8
  run_arm "kv-192k-k8v4" "STRATA_MIX_PREFILL_CHUNK=${CHUNK_192K}" --ctx 196608 --kv k8v4
  # 256K k8v4 (12.437 GiB weights + 1.92 GiB KV) requires chunk=256 and fits within the 512 MiB
  # safety margin on linux-headless (15360 MiB safe ceiling); on linux-display it enters the margin.
  if [[ "$OS_PROFILE" == "linux-display" ]]; then
    echo "NOTE: kv-256k-k8v4-capped enters the 512 MiB safety margin on linux-display; use --os-profile linux-headless for full 512 MiB headroom."
  fi
  run_arm "kv-256k-k8v4-capped" "STRATA_MIX_PREFILL_CHUNK=256" --ctx 262144 --kv k8v4
}

run_wave8_dpp() {
  run_arm "wave8-baseline-off" "STRATA_MIX_DPP_REDUCE=0 STRATA_MIX_MOE_DOWN_W2=0 STRATA_MIX_MICRO_FUSE=0" --ctx 32768 --kv fp16
  run_arm "wave8a-dpp-only" "STRATA_MIX_DPP_REDUCE=1 STRATA_MIX_MOE_DOWN_W2=1 STRATA_MIX_MICRO_FUSE=0" --ctx 32768 --kv fp16
  run_arm "wave8b-micro-fuse" "STRATA_MIX_DPP_REDUCE=1 STRATA_MIX_MOE_DOWN_W2=1 STRATA_MIX_MICRO_FUSE=1" --ctx 32768 --kv fp16
}

run_wave9_prefill() {
  run_arm "wave9-prefill-off" "STRATA_MIX_PF_FUSE=0 STRATA_MIX_QSA_WMMA_FA=0" --ctx 32768 --kv fp16
  run_arm "wave9a-pf-fuse" "STRATA_MIX_PF_FUSE=1 STRATA_MIX_QSA_WMMA_FA=0" --ctx 32768 --kv fp16
  run_arm "wave9c-qsa-wmma-fa" "STRATA_MIX_PF_FUSE=1 STRATA_MIX_QSA_WMMA_FA=1" --ctx 98304 --kv int8
}

run_frspec_ja_ab() {
  # 3-way A/B to detect 64 MiB MALL eviction between 48K-default, 48K-ja-rebalanced, and 56K-ja.
  run_arm "frspec-48k-default" "STRATA_MTP_FRSPEC_48K=1 STRATA_MTP_FRSPEC_PROFILE=default" --ctx 32768 --kv fp16
  run_arm "frspec-48k-ja-rebalanced" "STRATA_MTP_FRSPEC_48K=1 STRATA_MTP_FRSPEC_PROFILE=48k-ja" --ctx 32768 --kv fp16
  run_arm "frspec-56k-ja-mall" "STRATA_MTP_FRSPEC_PROFILE=ja" --ctx 32768 --kv fp16
}

case "$SUITE" in
  kv-ab) run_kv_ab ;;
  wave8-dpp) run_wave8_dpp ;;
  wave9-prefill) run_wave9_prefill ;;
  frspec-ja-ab) run_frspec_ja_ab ;;
  all)
    run_kv_ab
    run_wave8_dpp
    run_wave9_prefill
    run_frspec_ja_ab
    ;;
  *) echo "Unknown --suite: $SUITE" >&2; usage; exit 2 ;;
esac
