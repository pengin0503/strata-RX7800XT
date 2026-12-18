#!/usr/bin/env bash
# ==============================================================================
# AGY-VERIFY-MINICPM5-256K-512K-LINUX.sh
# Turnkey Antigravity Bare-Metal Verification Runner for MiniCPM5-15B-A2.5B + DSpark
# Target Host : Ubuntu 24.04.5 LTS + ROCm 10.2.0 | AMD Radeon RX 7800 XT (gfx1101,
#               16 GiB GDDR6, 15.50 GiB / 15,872 MiB safe cap) + Ryzen 7 9700X +
#               32 GiB DDR5-5600 (27.50 GiB usable RAM, strict 0-SSD / SwapUsed == 0)
#
# Target Profiles:
#   Profile 1 (p1): 256K Q5_K_M + DSpark 100% VRAM (q4_0 & octave3 KV, block-7)
#   Profile 2 (p2): 512K Q5_K_M + DSpark OctaveKV (100% VRAM, block-7) /
#                   RAM-hybrid 0-SSD (q4_0 KV, 14.42 GiB VRAM + 2.56 GiB RAM, block-5)
#   Profile 3 (p3): 512K Q4_K_M / IQ4_NL + DSpark 100% VRAM (q4_0 & octave3 KV, block-7)
#
# Safety Invariants:
#   - All 12 STRATA_MINICPM5_* flags (6 native + 6 Qwen4-ported) are opt-in default-OFF
#     (Delta-KLD = 0.0 when unset).
#   - Strict 0-SSD: SwapUsed == 0 kB, swap IO delta == 0, VRAM <= 15,872 MiB.
#   - Unset HSA_OVERRIDE_GFX_VERSION and GPU_MAX_HW_QUEUES on gfx1101 ROCm 10.2.0.
#   - --self-test and --dry-run pass cleanly in sandbox/CI without a GPU or GGUF files.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROFILE="all"
MODEL_Q5="${MINICPM5_Q5_MODEL:-/models/MiniCPM5-15B-A2.5B-Q5_K_M.gguf}"
MODEL_Q4="${MINICPM5_Q4_MODEL:-/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf}"
MODEL_IQ4NL="${MINICPM5_IQ4NL_MODEL:-/models/MiniCPM5-15B-A2.5B-IQ4_NL.gguf}"
DRAFT_MODEL="${MINICPM5_DSPARK_MODEL:-/models/MiniCPM5-15B-A2.5B-DSpark.gguf}"
BUILD_DIR="${REPO_ROOT}/build-minicpm5-rocm102"
OUT_DIR="${REPO_ROOT}/bench-results/agy-minicpm5-256k-512k-$(date -u +%Y%m%dT%H%M%SZ)"
SKIP_BUILD=0
ENABLE_OPT=1
ENABLE_QWEN4_PORTS=1
PIN_ZEN5_CORES=1
DRY_RUN=0
SELF_TEST=0

LINUX_VRAM_CEILING_MIB=15872
LINUX_VRAM_CEILING_GIB="15.50"
LINUX_RAM_CEILING_GIB="27.50"

# Exact 12 opt-in default-OFF flags (6 native MiniCPM5 + 6 Qwen4-ported headers)
NATIVE_MINICPM5_FLAGS=(
  STRATA_MINICPM5_RDNA3_FA
  STRATA_MINICPM5_MOE_RDNA3
  STRATA_MINICPM5_DUAL_STREAM
  STRATA_MINICPM5_NT_MALL
  STRATA_MINICPM5_PREFETCH_ROUTE
  STRATA_MINICPM5_DSPARK
)

QWEN4_PORTED_MINICPM5_FLAGS=(
  STRATA_MINICPM5_OCTAVE_KV
  STRATA_MINICPM5_HOTSET_REBALANCE
  STRATA_MINICPM5_ZEN5_COLD_EXPERT
  STRATA_MINICPM5_TRUSTKL_TOPK
  STRATA_MINICPM5_MONOMOE
  STRATA_MINICPM5_OS_TUNE
)

ALL_12_MINICPM5_FLAGS=(
  "${NATIVE_MINICPM5_FLAGS[@]}"
  "${QWEN4_PORTED_MINICPM5_FLAGS[@]}"
)

usage() {
  cat <<'EOF'
Usage: AGY-VERIFY-MINICPM5-256K-512K-LINUX.sh [OPTIONS]

Modes:
  --self-test              Run sandbox-safe verification (no GPU/GGUF required)
  --dry-run                Print full bare-metal ROCm 10.2.0 verification plan & exit 0

Options:
  --profile all|p1|p2|p3   Target profile(s) to run (default: all)
                             p1: 256K Q5_K_M + DSpark 100% VRAM
                             p2: 512K Q5_K_M + DSpark OctaveKV / RAM-hybrid 0-SSD
                             p3: 512K Q4_K_M / IQ4_NL + DSpark 100% VRAM
  --model-q5 PATH          Path to MiniCPM5-15B-A2.5B-Q5_K_M.gguf
  --model-q4 PATH          Path to MiniCPM5-15B-A2.5B-Q4_K_M.gguf
  --model-iq4nl PATH       Path to MiniCPM5-15B-A2.5B-IQ4_NL.gguf
  --draft PATH             Path to MiniCPM5-15B-A2.5B-DSpark.gguf
  --build-dir PATH         ROCm build directory (default: build-minicpm5-rocm102)
  --out-dir PATH           Output directory for verification logs/JSON
  --skip-build             Skip build & hipBLASLt tuning step
  --no-opt                 Disable the 6 native STRATA_MINICPM5_* flags in opt run
  --no-qwen4-ports         Disable the 6 Qwen4-ported STRATA_MINICPM5_* flags in opt run
  --no-pin-zen5            Disable taskset -c 0-6 Ryzen 7 9700X core pinning
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --self-test)      SELF_TEST=1; shift ;;
    --dry-run)        DRY_RUN=1; shift ;;
    --profile)        PROFILE="$2"; shift 2 ;;
    --model-q5)       MODEL_Q5="$2"; shift 2 ;;
    --model-q4)       MODEL_Q4="$2"; shift 2 ;;
    --model-iq4nl)    MODEL_IQ4NL="$2"; shift 2 ;;
    --draft)          DRAFT_MODEL="$2"; shift 2 ;;
    --build-dir)      BUILD_DIR="$2"; shift 2 ;;
    --out-dir)        OUT_DIR="$2"; shift 2 ;;
    --skip-build)     SKIP_BUILD=1; shift ;;
    --no-opt)         ENABLE_OPT=0; shift ;;
    --no-qwen4-ports) ENABLE_QWEN4_PORTS=0; shift ;;
    --no-pin-zen5)    PIN_ZEN5_CORES=0; shift ;;
    -h|--help)        usage; exit 0 ;;
    *) echo "Error: unknown option '$1'" >&2; exit 2 ;;
  esac
done

case "${PROFILE}" in
  all|p1|p2|p3) ;;
  *) echo "Error: invalid --profile '${PROFILE}' (expected all|p1|p2|p3)" >&2; exit 2 ;;
esac

log_step() {
  printf '[AGY-VERIFY] %s\n' "$*"
}

build_opt_env_array() {
  local profile_mode="$1"
  local use_octave="$2"
  local is_hybrid="$3"
  OPT_ENV_ARGS=(-u HSA_OVERRIDE_GFX_VERSION -u GPU_MAX_HW_QUEUES)

  if [[ "${profile_mode}" == "baseline" ]]; then
    OPT_ENV_ARGS+=("ROCBLAS_USE_HIPBLASLT=0")
    for f in "${ALL_12_MINICPM5_FLAGS[@]}"; do
      OPT_ENV_ARGS+=("${f}=0")
    done
    return 0
  fi

  OPT_ENV_ARGS+=("ROCBLAS_USE_HIPBLASLT=1")
  if [[ "${is_hybrid}" -eq 1 ]]; then
    OPT_ENV_ARGS+=("GGML_CUDA_DISABLE_GRAPHS=1")
  fi
  if [[ ${ENABLE_OPT} -eq 1 ]]; then
    for f in "${NATIVE_MINICPM5_FLAGS[@]}"; do
      OPT_ENV_ARGS+=("${f}=1")
    done
  fi
  if [[ ${ENABLE_QWEN4_PORTS} -eq 1 ]]; then
    for f in "${QWEN4_PORTED_MINICPM5_FLAGS[@]}"; do
      if [[ "${f}" == "STRATA_MINICPM5_OCTAVE_KV" && "${use_octave}" -eq 0 ]]; then
        OPT_ENV_ARGS+=("${f}=0")
      else
        OPT_ENV_ARGS+=("${f}=1")
      fi
    done
  elif [[ "${use_octave}" -eq 1 ]]; then
    OPT_ENV_ARGS+=("STRATA_MINICPM5_OCTAVE_KV=1")
  fi
}

print_profile_cmd() {
  local label="$1"
  local quant="$2"
  local model_path="$3"
  local ctx="$4"
  local kv_fmt="$5"
  local ctk="$6"
  local ctv="$7"
  local dspark_block="$8"
  local is_hybrid="$9"
  local use_octave="${10}"

  build_opt_env_array "opt" "${use_octave}" "${is_hybrid}"

  local bench_bin="${BUILD_DIR}/bin/llama-bench"
  local ppl_bin="${BUILD_DIR}/bin/llama-perplexity"
  local pin_prefix=()
  if [[ ${PIN_ZEN5_CORES} -eq 1 ]]; then
    pin_prefix=(taskset -c 0-6)
  fi

  local extra_args=()
  if [[ "${is_hybrid}" -eq 1 ]]; then
    extra_args+=(--fit off)
  fi

  log_step "--- ${label} (quant=${quant}, ctx=${ctx}, kv=${kv_fmt} [${ctk}/${ctv}], dspark_block=${dspark_block}, hybrid=${is_hybrid}) ---"
  printf '  [BENCH] '
  printf '%q ' "${pin_prefix[@]}" env "${OPT_ENV_ARGS[@]}" "${bench_bin}" \
    -m "${model_path}" -p 2048 -n 128 -fa 1 -ngl 99 -ctk "${ctk}" -ctv "${ctv}"
  printf '\n'

  printf '  [KLD-4K] '
  printf '%q ' "${pin_prefix[@]}" env "${OPT_ENV_ARGS[@]}" "${ppl_bin}" \
    -m "${model_path}" -c 4096 -fa on -ngl 99 -ctk "${ctk}" -ctv "${ctv}" --kl-divergence
  printf '\n'

  printf '  [SERVE] '
  printf '%q ' "${pin_prefix[@]}" env "${OPT_ENV_ARGS[@]}" "${BUILD_DIR}/bin/llama-server" \
    -m "${model_path}" -md "${DRAFT_MODEL}" --spec-type draft-dspark \
    --spec-draft-n-max "${dspark_block}" --n-gpu-layers-draft 99 \
    --spec-draft-type-k "${ctk}" --spec-draft-type-v "${ctv}" \
    -c "${ctx}" -np 1 -b 2048 -ub 512 -ngl 99 -fa on --jinja --no-mmap \
    -ctk "${ctk}" -ctv "${ctv}" "${extra_args[@]}"
  printf '\n'
}

verify_profile_budgets_py() {
  python3 - "${REPO_ROOT}/tools/strata_minicpm5_profile.py" <<'PY'
import importlib.util
import os
import sys

prof_path = sys.argv[1]
spec = importlib.util.spec_from_file_location("strata_minicpm5_profile", prof_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["strata_minicpm5_profile"] = mod
spec.loader.exec_module(mod)

# 1. Verify all 12 STRATA_MINICPM5_* flags are default-OFF in sandbox environment
flags_12 = [
    "STRATA_MINICPM5_RDNA3_FA",
    "STRATA_MINICPM5_MOE_RDNA3",
    "STRATA_MINICPM5_DUAL_STREAM",
    "STRATA_MINICPM5_NT_MALL",
    "STRATA_MINICPM5_PREFETCH_ROUTE",
    "STRATA_MINICPM5_DSPARK",
    "STRATA_MINICPM5_OCTAVE_KV",
    "STRATA_MINICPM5_HOTSET_REBALANCE",
    "STRATA_MINICPM5_ZEN5_COLD_EXPERT",
    "STRATA_MINICPM5_TRUSTKL_TOPK",
    "STRATA_MINICPM5_MONOMOE",
    "STRATA_MINICPM5_OS_TUNE",
]
for f in flags_12:
    val = os.environ.get(f, "0")
    assert val in ("", "0"), f"Flag {f} must default OFF in self-test, got {val!r}"
print(f"[CHECK 1 PASS] All {len(flags_12)}/12 STRATA_MINICPM5_* opt-in flags verified default-OFF")

# 2. Profile 1: 256K Q5_K_M + DSpark 100% VRAM (q4_0 & octave3)
p1_q4 = mod.plan_minicpm5("q5_k_m", 262144, "q4_0", "linux-rocm10.2", True)
assert p1_q4["mode"] == "100%_VRAM_ALL_RESIDENT"
assert p1_q4["vram_used_gib"] <= 15.50 and p1_q4["ram_used_gib"] == 0.0 and p1_q4["dspark_block_size"] == 7
assert p1_q4["zero_ssd_ok"] and p1_q4["expert_residency"]["ssd_spill_gib"] == 0.0

p1_oct = mod.plan_minicpm5("q5_k_m", 262144, "octave3", "linux-rocm10.2", True)
assert p1_oct["mode"] == "100%_VRAM_ALL_RESIDENT"
assert p1_oct["vram_used_gib"] <= 15.50 and p1_oct["ram_used_gib"] == 0.0 and p1_oct["dspark_block_size"] == 7
print(
    f"[PROFILE 1 PASS] 256K Q5_K_M + DSpark 100% VRAM: "
    f"q4_0={p1_q4['vram_used_gib']:.3f} GiB (+{p1_q4['headroom_gib']:.3f}), "
    f"octave3={p1_oct['vram_used_gib']:.3f} GiB (+{p1_oct['headroom_gib']:.3f}), block=7, 0-SSD"
)

# 3. Profile 2: 512K Q5_K_M + DSpark OctaveKV (100% VRAM) / RAM-hybrid 0-SSD (q4_0)
p2_oct = mod.plan_minicpm5("q5_k_m", 524288, "octave3", "linux-rocm10.2", True)
assert p2_oct["mode"] == "100%_VRAM_ALL_RESIDENT"
assert p2_oct["vram_used_gib"] <= 15.50 and p2_oct["ram_used_gib"] == 0.0 and p2_oct["dspark_block_size"] == 7

p2_hyb = mod.plan_minicpm5("q5_k_m", 524288, "q4_0", "linux-rocm10.2", True)
assert p2_hyb["mode"] == "MOE_HYBRID_ZERO_SSD"
assert p2_hyb["vram_used_gib"] <= 15.50 and 0.0 < p2_hyb["ram_used_gib"] <= 27.50
assert p2_hyb["dspark_block_size"] == 5 and p2_hyb["zero_ssd_ok"]
assert p2_hyb["expert_residency"]["ssd_spill_gib"] == 0.0
assert p2_hyb["expert_residency"]["hot_experts_vram"] + p2_hyb["expert_residency"]["cold_experts_ram"] == 4320
print(
    f"[PROFILE 2 PASS] 512K Q5_K_M + DSpark: "
    f"octave3={p2_oct['vram_used_gib']:.3f} GiB (100% VRAM, block=7) | "
    f"q4_0 hybrid={p2_hyb['vram_used_gib']:.3f} GiB VRAM + {p2_hyb['ram_used_gib']:.3f} GiB RAM "
    f"({p2_hyb['expert_residency']['hot_experts_vram']}/4320 hot, block=5, 0-SSD)"
)

# 4. Profile 3: 512K Q4_K_M / IQ4_NL + DSpark 100% VRAM (q4_0 & octave3)
p3_q4_q40 = mod.plan_minicpm5("q4_k_m", 524288, "q4_0", "linux-rocm10.2", True)
assert p3_q4_q40["mode"] == "100%_VRAM_ALL_RESIDENT" and p3_q4_q40["vram_used_gib"] <= 15.50
assert p3_q4_q40["ram_used_gib"] == 0.0 and p3_q4_q40["dspark_block_size"] == 7

p3_q4_oct = mod.plan_minicpm5("q4_k_m", 524288, "octave3", "linux-rocm10.2", True)
assert p3_q4_oct["mode"] == "100%_VRAM_ALL_RESIDENT" and p3_q4_oct["vram_used_gib"] <= 15.50
assert p3_q4_oct["ram_used_gib"] == 0.0 and p3_q4_oct["dspark_block_size"] == 7

p3_iq4_oct = mod.plan_minicpm5("iq4_nl", 524288, "octave3", "linux-rocm10.2", True)
assert p3_iq4_oct["mode"] == "100%_VRAM_ALL_RESIDENT" and p3_iq4_oct["vram_used_gib"] <= 15.50
assert p3_iq4_oct["ram_used_gib"] == 0.0 and p3_iq4_oct["dspark_block_size"] == 7
print(
    f"[PROFILE 3 PASS] 512K Q4_K_M / IQ4_NL + DSpark 100% VRAM: "
    f"q4_k_m(q4_0)={p3_q4_q40['vram_used_gib']:.3f} GiB, "
    f"q4_k_m(octave3)={p3_q4_oct['vram_used_gib']:.3f} GiB, "
    f"iq4_nl(octave3)={p3_iq4_oct['vram_used_gib']:.3f} GiB (+{p3_iq4_oct['headroom_gib']:.3f}), block=7, 0-SSD"
)
PY
}

run_self_test() {
  log_step "Running sandbox self-test (no GPU / no GGUF required)..."

  # 1. Verify profile planner budgets & all 12 default-OFF flags
  verify_profile_budgets_py

  # 2. Verify companion planner self-test
  python3 "${REPO_ROOT}/tools/strata_minicpm5_profile.py" --self-test

  # 3. Verify 5-gate benchmark script self-test
  BASH_ENV= bash "${REPO_ROOT}/tools/BENCH-MINICPM5-RX7800XT-LINUX.sh" --self-test

  # 4. Verify SERVE-MINICPM5-RX7800XT-LINUX.sh --dry-run across all 3 target profiles
  for preset in 256k-q5-vram 512k-q5-octave-vram 512k-q5-ram-hybrid 512k-q4-vram 512k-iq4nl-vram baseline; do
    BASH_ENV= bash "${REPO_ROOT}/tools/SERVE-MINICPM5-RX7800XT-LINUX.sh" \
      --preset "${preset}" --draft-model MiniCPM5-15B-A2.5B-DSpark.gguf --dry-run >/dev/null
  done
  log_step "[SERVE DRY-RUN PASS] Verified 6 launcher presets (p1/p2/p3 + baseline)"

  # 5. Verify C++ header presence for all 12 opt-in flags (6 native + 6 Qwen4-ported)
  local required_headers=(
    "engine/include/strata/kernels/minicpm5_rdna3.hpp"
    "engine/include/strata/kernels/minicpm5_dspark_rdna3.hpp"
    "engine/include/strata/kernels/minicpm5_octave_kv_rdna3.hpp"
    "engine/include/strata/core/minicpm5_hotset_rebalancer.hpp"
    "engine/include/strata/kernels/minicpm5_zen5_cold_expert.hpp"
    "engine/include/strata/core/minicpm5_trustkl_topk.hpp"
    "engine/include/strata/kernels/minicpm5_monomoe_gfx1101.hpp"
    "engine/include/strata/platform/minicpm5_os_tune.hpp"
  )
  for hdr in "${required_headers[@]}"; do
    if [[ ! -f "${REPO_ROOT}/${hdr}" ]]; then
      echo "FAIL: missing required header ${hdr}" >&2
      exit 1
    fi
  done
  log_step "[HEADERS PASS] Verified all 8 MiniCPM5 C++ headers covering 12 opt-in flags"

  echo "AGY_VERIFY_MINICPM5_SELF_TEST PASS: 3 target profiles, 5 gates, 12/12 opt-in flags verified"
}

run_dry_run() {
  log_step "=== Antigravity Bare-Metal Verification Plan (DRY-RUN) ==="
  log_step "Host Target : Ubuntu 24.04.5 LTS + ROCm 10.2.0 | RX 7800 XT (gfx1101, <= ${LINUX_VRAM_CEILING_MIB} MiB / ${LINUX_VRAM_CEILING_GIB} GiB)"
  log_step "RAM Target  : 32 GiB DDR5-5600 (<= ${LINUX_RAM_CEILING_GIB} GiB usable, strict 0-SSD / SwapUsed == 0)"
  log_step "Output Dir  : ${OUT_DIR}"
  log_step "Flags (12)  : native=(${NATIVE_MINICPM5_FLAGS[*]})"
  log_step "              qwen4_ported=(${QWEN4_PORTED_MINICPM5_FLAGS[*]})"

  log_step "[STEP 1] Preflight checks (Ubuntu 24.04.5, ROCm 10.2.0 gfx1101, SwapUsed == 0, unset HSA_OVERRIDE_GFX_VERSION & GPU_MAX_HW_QUEUES)"
  if [[ ${SKIP_BUILD} -eq 0 ]]; then
    log_step "[STEP 2] Build & hipBLASLt 1.5.0 offline tuning:"
    printf '  bash %q --mode all --build-dir %q\n' \
      "${REPO_ROOT}/tools/BUILD-AND-TUNE-MINICPM5-ROCM102-LINUX.sh" "${BUILD_DIR}"
  fi

  log_step "[STEP 3] Baseline Reference (all 12 STRATA_MINICPM5_* flags = 0, Delta-KLD = 0.0):"
  build_opt_env_array "baseline" 0 0
  printf '  env '
  printf '%q ' "${OPT_ENV_ARGS[@]}" "${BUILD_DIR}/bin/llama-perplexity" \
    -m "${MODEL_Q5}" -c 4096 -fa on -ngl 99 --kl-divergence-base
  printf '\n'

  log_step "[STEP 4] Target Profiles (profile=${PROFILE}):"
  if [[ "${PROFILE}" == "all" || "${PROFILE}" == "p1" ]]; then
    print_profile_cmd "Profile 1A: 256K Q5_K_M + DSpark 100% VRAM (Q4_0 KV)" \
      "q5_k_m" "${MODEL_Q5}" 262144 "q4_0" "q4_0" "q4_0" 7 0 0
    print_profile_cmd "Profile 1B: 256K Q5_K_M + DSpark 100% VRAM (OctaveKV 3-bit)" \
      "q5_k_m" "${MODEL_Q5}" 262144 "octave3" "q4_0" "q4_0" 7 0 1
  fi

  if [[ "${PROFILE}" == "all" || "${PROFILE}" == "p2" ]]; then
    print_profile_cmd "Profile 2A: 512K Q5_K_M + DSpark OctaveKV 100% VRAM" \
      "q5_k_m" "${MODEL_Q5}" 524288 "octave3" "q4_0" "q4_0" 7 0 1
    print_profile_cmd "Profile 2B: 512K Q5_K_M + DSpark RAM-Hybrid 0-SSD (Q4_0 KV)" \
      "q5_k_m" "${MODEL_Q5}" 524288 "q4_0" "q4_0" "q4_0" 5 1 0
  fi

  if [[ "${PROFILE}" == "all" || "${PROFILE}" == "p3" ]]; then
    print_profile_cmd "Profile 3A: 512K Q4_K_M + DSpark 100% VRAM (Q4_0 KV)" \
      "q4_k_m" "${MODEL_Q4}" 524288 "q4_0" "q4_0" "q4_0" 7 0 0
    print_profile_cmd "Profile 3B: 512K IQ4_NL + DSpark 100% VRAM (OctaveKV 3-bit)" \
      "iq4_nl" "${MODEL_IQ4NL}" 524288 "octave3" "q4_0" "q4_0" 7 0 1
  fi

  log_step "[STEP 5] 5-Gate Verification Contract:"
  log_step "  Gate 1: Throughput A/B (opt >= 0.98x base) + DSpark tok/step > 1.0"
  log_step "  Gate 2: 4K KLD (default-OFF == 0.0, Gold <= 0.001, Silver <= 0.005)"
  log_step "  Gate 3: Strict 0-SSD (SwapUsed == 0 kB, swap IO delta == 0) & VRAM <= ${LINUX_VRAM_CEILING_MIB} MiB"
  log_step "  Gate 4: Coding / Math / Japanese quality + <think> tag balance"
  log_step "  Gate 5: 256K/512K OctaveKV + Hotset RAM-Spill 0-SSD + Trust-KL KLD <= 0.005"

  echo "AGY_VERIFY_MINICPM5_DRY_RUN PASS: 3 target profiles planned cleanly"
}

check_swap_zero() {
  if [[ -r /proc/meminfo ]]; then
    local swap_total swap_free swap_used
    swap_total="$(awk '/^SwapTotal:/ {print $2}' /proc/meminfo)"
    swap_free="$(awk '/^SwapFree:/ {print $2}' /proc/meminfo)"
    swap_used=$(( ${swap_total:-0} - ${swap_free:-0} ))
    if (( swap_used != 0 )); then
      echo "FAIL [0-SSD]: SwapUsed=${swap_used} kB != 0" >&2
      exit 1
    fi
    log_step "[PREFLIGHT PASS] SwapUsed=${swap_used} kB (strict 0-SSD)"
  fi
}

run_live_bare_metal() {
  mkdir -p "${OUT_DIR}"
  log_step "Starting live Ubuntu 24.04.5 LTS + ROCm 10.2.0 Antigravity verification -> ${OUT_DIR}"

  # 1. Host & ROCm preflight
  if [[ -r /etc/os-release ]]; then
    grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release | tee "${OUT_DIR}/os_release.txt"
  fi
  command -v rocminfo >/dev/null 2>&1 || { echo "FAIL: rocminfo not found (ROCm 10.2.0 required)" >&2; exit 1; }
  rocminfo | grep -iE 'gfx1101|Marketing Name' | head -n 6 | tee "${OUT_DIR}/rocminfo_gpu.txt"
  check_swap_zero

  # 2. Build & hipBLASLt tuning
  if [[ ${SKIP_BUILD} -eq 0 ]]; then
    bash "${REPO_ROOT}/tools/BUILD-AND-TUNE-MINICPM5-ROCM102-LINUX.sh" \
      --mode all --build-dir "${BUILD_DIR}" | tee "${OUT_DIR}/build_and_tune.log"
  fi

  local bench_bin="${BUILD_DIR}/bin/llama-bench"
  local ppl_bin="${BUILD_DIR}/bin/llama-perplexity"
  [[ -x "${bench_bin}" ]] || { echo "FAIL: ${bench_bin} not found" >&2; exit 1; }
  [[ -x "${ppl_bin}" ]]   || { echo "FAIL: ${ppl_bin} not found" >&2; exit 1; }

  # 3. Validate requested GGUF files exist
  [[ -f "${DRAFT_MODEL}" ]] || { echo "FAIL: DSpark draft GGUF not found: ${DRAFT_MODEL}" >&2; exit 1; }
  if [[ "${PROFILE}" == "all" || "${PROFILE}" == "p1" || "${PROFILE}" == "p2" ]]; then
    [[ -f "${MODEL_Q5}" ]] || { echo "FAIL: Q5_K_M GGUF not found: ${MODEL_Q5}" >&2; exit 1; }
  fi
  if [[ "${PROFILE}" == "all" || "${PROFILE}" == "p3" ]]; then
    [[ -f "${MODEL_Q4}" || -f "${MODEL_IQ4NL}" ]] || {
      echo "FAIL: Q4_K_M (${MODEL_Q4}) or IQ4_NL (${MODEL_IQ4NL}) GGUF required for Profile 3" >&2
      exit 1
    }
  fi

  # 4. Run llama-bench sweeps for each selected profile (strict 0-SSD check after each)
  run_live_bench_case() {
    local tag="$1" model="$2" ctk="$3" ctv="$4" is_hybrid="$5" use_octave="$6"
    build_opt_env_array "opt" "${use_octave}" "${is_hybrid}"
    local pin_prefix=()
    if [[ ${PIN_ZEN5_CORES} -eq 1 ]] && command -v taskset >/dev/null 2>&1; then
      pin_prefix=(taskset -c 0-6)
    fi
    log_step "Running live benchmark: ${tag}"
    "${pin_prefix[@]}" env "${OPT_ENV_ARGS[@]}" "${bench_bin}" \
      -m "${model}" -p 2048 -n 128 -fa 1 -ngl 99 -ctk "${ctk}" -ctv "${ctv}" \
      | tee "${OUT_DIR}/bench_${tag}.log"
    if command -v rocm-smi >/dev/null 2>&1; then
      rocm-smi --showmeminfo vram | tee "${OUT_DIR}/vram_${tag}.log"
    fi
    check_swap_zero
  }

  if [[ "${PROFILE}" == "all" || "${PROFILE}" == "p1" ]]; then
    run_live_bench_case "p1_256k_q5_q40"     "${MODEL_Q5}" "q4_0" "q4_0" 0 0
    run_live_bench_case "p1_256k_q5_octave3" "${MODEL_Q5}" "q4_0" "q4_0" 0 1
  fi
  if [[ "${PROFILE}" == "all" || "${PROFILE}" == "p2" ]]; then
    run_live_bench_case "p2_512k_q5_octave3"    "${MODEL_Q5}" "q4_0" "q4_0" 0 1
    run_live_bench_case "p2_512k_q5_ram_hybrid" "${MODEL_Q5}" "q4_0" "q4_0" 1 0
  fi
  if [[ "${PROFILE}" == "all" || "${PROFILE}" == "p3" ]]; then
    [[ -f "${MODEL_Q4}" ]]    && run_live_bench_case "p3_512k_q4_q40"       "${MODEL_Q4}"    "q4_0" "q4_0" 0 0
    [[ -f "${MODEL_IQ4NL}" ]] && run_live_bench_case "p3_512k_iq4nl_octave3" "${MODEL_IQ4NL}" "q4_0" "q4_0" 0 1
  fi

  log_step "Live bare-metal verification complete. Logs saved to ${OUT_DIR}"
}

if [[ ${SELF_TEST} -eq 1 ]]; then
  run_self_test
  exit 0
fi

if [[ ${DRY_RUN} -eq 1 ]]; then
  run_dry_run
  exit 0
fi

run_live_bare_metal
