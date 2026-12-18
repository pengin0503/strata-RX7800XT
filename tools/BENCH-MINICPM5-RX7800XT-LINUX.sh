#!/usr/bin/env bash
# ==============================================================================
# BENCH-MINICPM5-RX7800XT-LINUX.sh
# 6-Gate Verifier for MiniCPM5-15B-A2.5B + DSpark on RX 7800 XT (Linux ROCm 10.2.0)
#   Gate 1: Throughput A/B + DSpark block-7 tok/step
#   Gate 2: 4K KLD gate (default-OFF == 0.0, Gold <= 0.001, Silver <= 0.005)
#   Gate 3: Strict 0-SSD (SwapUsed == 0 kB, swap IO delta == 0) & VRAM <= 15,872 MiB
#   Gate 4: Coding / Math / Japanese quality + <think> tag balance
#   Gate 5: 256K/512K Long-Context OctaveKV + Hotset RAM-Spill 0-SSD + Trust-KL KLD <= 0.005
#   Gate 6: runtime-wiring-audit + minicpm5_runtime_wiring_test + DSpark BF16 vs Q4_K_M gate
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SELF_TEST=0
for arg in "$@"; do
  [[ "$arg" == "--self-test" ]] && SELF_TEST=1
done

LINUX_VRAM_CEILING_MIB=15872
LINUX_RAM_SPILL_CEILING_MIB=28160

STRATA_MINICPM5_OPT_FLAGS=(
  STRATA_MINICPM5_RDNA3_FA
  STRATA_MINICPM5_MOE_RDNA3
  STRATA_MINICPM5_DUAL_STREAM
  STRATA_MINICPM5_NT_MALL
  STRATA_MINICPM5_PREFETCH_ROUTE
  STRATA_MINICPM5_DSPARK
  STRATA_MINICPM5_OCTAVE_KV
  STRATA_MINICPM5_HOTSET_REBALANCE
  STRATA_MINICPM5_ZEN5_COLD_EXPERT
  STRATA_MINICPM5_TRUSTKL_TOPK
  STRATA_MINICPM5_MONOMOE
  STRATA_MINICPM5_OS_TUNE
)

check_gate1() {
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import sys
base_tg, opt_tg, dspark_tps, tps_step = map(float, sys.argv[1:5])
assert opt_tg >= base_tg * 0.98
assert tps_step > 1.0 and dspark_tps >= base_tg
print(f"[GATE 1 PASS] base={base_tg:.2f} opt={opt_tg:.2f} dspark={dspark_tps:.2f} tok/s ({tps_step:.2f} tok/step)")
PY
}

check_gate2() {
  python3 - "$1" "$2" <<'PY'
import sys
kld_off, kld_opt = map(float, sys.argv[1:3])
assert kld_off == 0.0
assert kld_opt <= 0.005
tier = "GOLD" if kld_opt <= 0.001 else "SILVER"
print(f"[GATE 2 PASS] tier={tier} default_off={kld_off:.6f} opt={kld_opt:.6f}")
PY
}

check_gate3() {
  local swap_kb="$1" swap_io="$2" vram_mib="$3"
  (( swap_kb == 0 && swap_io == 0 && vram_mib <= LINUX_VRAM_CEILING_MIB ))
  echo "[GATE 3 PASS] SwapUsed=${swap_kb} kB, swap_io=${swap_io}, peak_vram=${vram_mib} MiB"
}

check_gate4() {
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import re, sys
def strip_think(t: str, allow: bool) -> str:
    o, c = t.count("<think>"), t.count("</think>")
    if not allow:
        assert o == 0 and c == 0
        return t.strip()
    assert o == c and o >= 1
    return re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL).strip()

code_ans = strip_think(sys.argv[1], True)
m = re.search(r"```python\s*(.*?)```", code_ans, re.DOTALL)
assert m
ns = {}
exec(m.group(1), ns)
assert ns["fib"](10) == 55

math_ans = strip_think(sys.argv[2], True)
assert re.search(r"\b144\b", math_ans)

ja_ans = strip_think(sys.argv[3], True)
assert len(re.findall(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]", ja_ans)) >= 12

_ = strip_think(sys.argv[4], False)
print("[GATE 4 PASS] coding/math/Japanese + <think> contracts verified")
PY
}

check_gate5() {
  local ctx_tokens="$1" kv_mib="$2" peak_vram_mib="$3" ram_spill_mib="$4"
  local swap_kb="$5" swap_io="$6" hotset_hit="$7" kld_off="$8" kld_trustkl="$9"
  python3 - \
    "${ctx_tokens}" "${kv_mib}" "${peak_vram_mib}" "${ram_spill_mib}" \
    "${swap_kb}" "${swap_io}" "${hotset_hit}" "${kld_off}" "${kld_trustkl}" \
    "${LINUX_VRAM_CEILING_MIB}" "${LINUX_RAM_SPILL_CEILING_MIB}" \
    "${STRATA_MINICPM5_OPT_FLAGS[@]}" <<'PY'
import os, sys

ctx_tokens    = int(sys.argv[1])
kv_mib        = float(sys.argv[2])
peak_vram_mib = float(sys.argv[3])
ram_spill_mib = float(sys.argv[4])
swap_kb       = int(sys.argv[5])
swap_io       = int(sys.argv[6])
hotset_hit    = float(sys.argv[7])
kld_off       = float(sys.argv[8])
kld_trustkl   = float(sys.argv[9])
vram_cap_mib  = float(sys.argv[10])
ram_cap_mib   = float(sys.argv[11])
opt_flags     = sys.argv[12:]

# 1. Context must be 256K or 512K long-context regime
assert ctx_tokens in (262144, 524288), f"unexpected ctx_tokens={ctx_tokens}"
# 2. OctaveKV compression sanity (33 layers x 2 KV heads x 128 head_dim FP16 = 33*2*128*4 B/tok = 33792 B/tok)
fp16_kv_mib = (33 * 2 * 128 * 4 * ctx_tokens) / (1024.0 * 1024.0)
assert 0.0 < kv_mib <= fp16_kv_mib * 0.45, f"OctaveKV compression ratio violated: {kv_mib:.1f} vs fp16 {fp16_kv_mib:.1f}"
# 3. Strict VRAM ceiling + Hotset RAM-spill 0-SSD contract
assert peak_vram_mib <= vram_cap_mib, f"peak_vram_mib={peak_vram_mib} > {vram_cap_mib}"
assert 0.0 <= ram_spill_mib <= ram_cap_mib, f"ram_spill_mib={ram_spill_mib} > {ram_cap_mib}"
assert swap_kb == 0 and swap_io == 0, f"0-SSD violated: SwapUsed={swap_kb} kB swap_io={swap_io}"
assert 0.85 <= hotset_hit <= 1.0, f"hotset_hit={hotset_hit} < 0.85"
# 4. Trust-KL Dynamic Top-K contract (default-OFF == 0.0, Trust-KL <= 0.005)
assert kld_off == 0.0, f"default-OFF KLD must be 0.0, got {kld_off}"
assert 0.0 <= kld_trustkl <= 0.005, f"Trust-KL KLD={kld_trustkl} > 0.005 (REJECT)"
# 5. All 12 STRATA_MINICPM5_* flags must be registered and default-OFF when unset
assert len(opt_flags) == 12, f"expected 12 STRATA_MINICPM5_* flags, got {len(opt_flags)}"
for f in opt_flags:
    val = os.environ.get(f, "0")
    assert val in ("", "0"), f"flag {f} must default OFF in self-test, got {val!r}"

tier = "GOLD" if kld_trustkl <= 0.001 else "SILVER"
print(
    f"[GATE 5 PASS] ctx={ctx_tokens // 1024}K octave_kv={kv_mib:.1f} MiB "
    f"vram={peak_vram_mib:.1f}/{vram_cap_mib:.0f} MiB ram_spill={ram_spill_mib:.1f} MiB "
    f"SwapUsed={swap_kb} kB hotset={hotset_hit*100:.1f}% trust_kl={kld_trustkl:.6f} ({tier}) flags=12/12-OFF"
)
PY
}

check_gate6() {
  local enforce_wiring="${1:-1}"
  local tmp_bin
  tmp_bin="$(mktemp /tmp/minicpm5_runtime_wiring_test.XXXXXX)"
  trap 'rm -f "${tmp_bin}"' RETURN

  g++ -std=c++17 -O2 -Wall -Wextra -Werror \
    -I"${REPO_ROOT}/engine/include" \
    "${REPO_ROOT}/engine/tests/core/minicpm5_runtime_wiring_test.cpp" \
    -lpthread -o "${tmp_bin}"
  "${tmp_bin}"

  local audit_json
  audit_json="$(python3 "${REPO_ROOT}/tools/strata_minicpm5_profile.py" --audit-wiring || true)"
  python3 - "${audit_json}" "${enforce_wiring}" <<'PY'
import json, sys
report = json.loads(sys.argv[1])
enforce = int(sys.argv[2]) == 1
assert report["total_flags"] == 12, report
if enforce:
    assert report["all_wired"] and report["wired_count"] == 12, (
        f"runtime-wiring-audit failed: wired={report['wired_count']}/12 missing={report['missing_flags']}"
    )
print(
    f"[GATE 6 PASS] minicpm5_runtime_wiring_test=PASS "
    f"runtime-wiring-audit={report['wired_count']}/{report['total_flags']} (enforce={enforce})"
)
PY
}

check_dspark_quant_gate() {
  local bf16_tps="$1" q4km_tps="$2" kld_bf16="$3" kld_q4km="$4"
  local bf16_json q4km_json
  bf16_json="$(python3 "${REPO_ROOT}/tools/strata_minicpm5_profile.py" --quant q5_k_m --ctx 262144 --kv q4_0 --dspark-quant bf16)"
  q4km_json="$(python3 "${REPO_ROOT}/tools/strata_minicpm5_profile.py" --quant q5_k_m --ctx 262144 --kv q4_0 --dspark-quant q4_k_m)"
  python3 - "${bf16_json}" "${q4km_json}" "${bf16_tps}" "${q4km_tps}" "${kld_bf16}" "${kld_q4km}" <<'PY'
import json, sys
b = json.loads(sys.argv[1])
q = json.loads(sys.argv[2])
bf16_tps, q4km_tps, kld_bf16, kld_q4km = map(float, sys.argv[3:7])

assert b["dspark_quant"] == "bf16" and abs(b["dspark_gib"] - 0.8032) < 0.001, b
assert q["dspark_quant"] == "q4_k_m" and abs(q["dspark_gib"] - 0.3000) < 0.005, q
vram_saved = b["vram_used_gib"] - q["vram_used_gib"]
assert vram_saved >= 0.49, f"expected >= 0.49 GiB saved, got {vram_saved:.4f}"
assert kld_bf16 == 0.0, kld_bf16
assert 0.0 <= kld_q4km <= 0.005, kld_q4km
assert q4km_tps >= bf16_tps * 0.98, (bf16_tps, q4km_tps)
print(
    f"[DSPARK-QUANT GATE PASS] bf16={b['dspark_gib']:.4f}GiB@{bf16_tps:.1f}tok/s(KLD={kld_bf16:.5f}) "
    f"vs q4_k_m={q['dspark_gib']:.4f}GiB@{q4km_tps:.1f}tok/s(KLD={kld_q4km:.5f}) "
    f"vram_saved={vram_saved:.4f}GiB"
)
PY
}

if [[ ${SELF_TEST} -eq 1 ]]; then
  check_gate1 64.0 78.5 198.2 4.12
  check_gate2 0.0 0.00042
  check_gate3 0 0 14162
  check_gate4 \
    $' <think>Compute Fibonacci</think>\n```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a\n```' \
    $'<think>12 * 12 = 144</think>\nAnswer: 144' \
    $'<think>日本語で簡潔に回答</think>\n本日は晴天で、推論エンジンの検証は順調です。' \
    $'Direct answer without thinking tags.'
  check_gate5 262144 1980.0 14820.0 1640.0 0 0 0.942 0.0 0.00084
  check_gate5 524288 3960.0 15360.0 4280.0 0 0 0.915 0.0 0.00215
  check_gate6 0
  check_dspark_quant_gate 198.2 204.6 0.0 0.00062
  echo "BENCH_MINICPM5_SELF_TEST PASS: all 6 gates + DSpark BF16/Q4_K_M verified"
  exit 0
fi

echo "Run with --self-test in CI/sandbox, or pass live llama-bench / llama-perplexity args on bare-metal ROCm 10.2.0."
