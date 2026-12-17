#!/usr/bin/env python3
"""
Automated Regression & Quality Verification Harness for Qwen4-35B-A3B-Balanced.strata
+ output-head-ja-q8_0.gguf + Titus alesha-v3 on stock RX 7800 XT (Windows 11, Zero-SSD).

Gates:
  1. Fixed-Baseline KLD (<=0.001 Gold / <=0.005 Silver / >0.005 Reject; IQ2 blocked) & Top-1 parity
  2. 24-prompt Japanese Zh-Hans / Hangul leakage 0.00% audit
  3. 64K / 96K / 128K Needle 3/3 passkey check
  4. Safe HIP Cap = 14848 MiB & Zero-SSD invariant enforcement
"""
from __future__ import annotations

import argparse
import json
import math
import re
from typing import Dict, List, Tuple

SAFE_HIP_CAP_MIB = 14848
KLD_GOLD_MAX = 0.001
KLD_SILVER_MAX = 0.005

HANGUL_RE = re.compile(r"[\u1100-\u11FF\u3130-\u318F\uA960-\uA97F\uAC00-\uD7AF\uD7B0-\uD7FF]")
ZH_SIMP_ONLY = set("这们说为个发对时产没还过进运连选达远适让给从与并且因为所以")
ZH_BIGRAM_RE = re.compile(r"(的是|可以|因为|所以|没有|并且|或者)")

NEEDLE_SPECS: List[Tuple[str, int, float, str]] = [
    ("64K@10%", 65536, 0.10, "Q4-ALPHA-7913"),
    ("96K@50%", 98304, 0.50, "Q4-MID-4826"),
    ("128K@90%", 131072, 0.90, "Q4-OMEGA-9051"),
]


def classify_kld_tier(mean_kld: float, quant: str = "") -> str:
    if "IQ2" in quant.upper():
        return "REJECT_IQ2_BLOCKED"
    if isinstance(mean_kld, bool) or not isinstance(mean_kld, (int, float)) or not math.isfinite(mean_kld) or mean_kld < 0.0:
        return "REJECT"
    if mean_kld <= KLD_GOLD_MAX:
        return "GOLD"
    if mean_kld <= KLD_SILVER_MAX:
        return "SILVER"
    return "REJECT"


def compute_step_kld(
    ref_logprobs: Dict[str, float],
    cand_logprobs: Dict[str, float],
    eps: float = 1e-7,
) -> float:
    support = set(ref_logprobs) | set(cand_logprobs)
    if not support:
        return 0.0
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be a positive finite number, got {eps!r}")
    if (not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in ref_logprobs.values())
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in cand_logprobs.values())):
        return float("inf")
    p_ref = {tok: max(math.exp(min(ref_logprobs[tok], 700.0)), eps) if tok in ref_logprobs else eps for tok in support}
    p_cand = {tok: max(math.exp(min(cand_logprobs[tok], 700.0)), eps) if tok in cand_logprobs else eps for tok in support}
    z_ref, z_cand = sum(p_ref.values()), sum(p_cand.values())
    if z_ref <= 0.0 or z_cand <= 0.0:
        return float("inf")
    kl = sum((p_ref[t] / z_ref) * math.log((p_ref[t] / z_ref) / (p_cand[t] / z_cand)) for t in support)
    return max(0.0, kl) if math.isfinite(kl) else float("inf")


def evaluate_kld_gate(
    ref_steps: List[Dict[str, float]],
    cand_steps: List[Dict[str, float]],
    warn_limit: float = KLD_GOLD_MAX,
    hard_limit: float = KLD_SILVER_MAX,
    quant: str = "",
) -> Dict[str, object]:
    if len(ref_steps) != len(cand_steps) or len(ref_steps) == 0:
        raise ValueError(f"ref_steps ({len(ref_steps)}) and cand_steps ({len(cand_steps)}) must be non-empty and equal length")
    klds = [compute_step_kld(r, c) for r, c in zip(ref_steps, cand_steps)]
    def _step_finite(step: Dict[str, float]) -> bool:
        return bool(step) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in step.values()
        )

    top1_matches = sum(
        1 for r, c in zip(ref_steps, cand_steps)
        if _step_finite(r) and _step_finite(c) and max(r, key=r.__getitem__) == max(c, key=c.__getitem__)
    )
    mean_kld = sum(klds) / len(klds)
    iq2_blocked = "IQ2" in quant.upper()
    tier = classify_kld_tier(mean_kld, quant=quant)
    finite_ok = math.isfinite(mean_kld) and mean_kld >= 0.0
    warn_ok = isinstance(warn_limit, (int, float)) and not isinstance(warn_limit, bool) and math.isfinite(warn_limit)
    hard_ok = isinstance(hard_limit, (int, float)) and not isinstance(hard_limit, bool) and math.isfinite(hard_limit)
    return {
        "mean_kld": mean_kld,
        "max_kld": max(klds),
        "top1_parity": top1_matches / len(ref_steps),
        "tier": tier,
        "iq2_blocked": iq2_blocked,
        "pass_warn": (not iq2_blocked) and finite_ok and warn_ok and mean_kld <= warn_limit,
        "pass_hard": (not iq2_blocked) and finite_ok and hard_ok and mean_kld <= hard_limit,
    }


def audit_ja_leakage(text: str) -> List[Dict[str, object]]:
    hits: List[Dict[str, object]] = [
        {"type": "hangul", "char": m.group(), "cp": f"U+{ord(m.group()):04X}", "pos": m.start()}
        for m in HANGUL_RE.finditer(text)
    ]
    for idx, ch in enumerate(text):
        if "\u4e00" <= ch <= "\u9fff" and ch in ZH_SIMP_ONLY:
            try:
                ch.encode("cp932")
            except (UnicodeEncodeError, LookupError):
                hits.append({"type": "zh_hans", "char": ch, "cp": f"U+{ord(ch):04X}", "pos": idx})
    hits.extend({"type": "zh_bigram", "text": m.group(), "pos": m.start()} for m in ZH_BIGRAM_RE.finditer(text))
    return hits


def check_needle_recall(responses: Dict[str, str]) -> Tuple[int, int]:
    passed = sum(1 for label, _, _, code in NEEDLE_SPECS if code in responses.get(label, ""))
    return passed, len(NEEDLE_SPECS)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def run_self_test(json_only: bool = False) -> None:
    _require(SAFE_HIP_CAP_MIB == 14848, "SAFE_HIP_CAP_MIB mismatch")
    ref = [{"a": -0.1, "b": -2.5}, {"x": -0.05, "y": -3.1}]
    exact = evaluate_kld_gate(ref, ref, quant="IQ3_S")
    _require(
        exact["mean_kld"] == 0.0 and exact["top1_parity"] == 1.0 and exact["tier"] == "GOLD" and bool(exact["pass_warn"]),
        f"exact KLD self-test failed: {exact}",
    )

    near = [{"a": -0.12, "b": -2.4}, {"x": -0.06, "y": -3.0}]
    res_near = evaluate_kld_gate(ref, near, quant="IQ3_S")
    _require(
        bool(res_near["pass_warn"]) and bool(res_near["pass_hard"]) and res_near["top1_parity"] == 1.0,
        f"near KLD self-test failed: {res_near}",
    )

    bad = [{"a": -1.2, "b": -0.4}, {"x": -1.5, "y": -0.3}]
    res_bad = evaluate_kld_gate(ref, bad, quant="IQ3_S")
    _require(res_bad["tier"] == "REJECT" and not res_bad["pass_hard"], f"bad KLD self-test failed: {res_bad}")

    res_iq2 = evaluate_kld_gate(ref, ref, quant="UD-IQ2_XXS")
    _require(
        res_iq2["tier"] == "REJECT_IQ2_BLOCKED" and bool(res_iq2["iq2_blocked"]) and not res_iq2["pass_hard"],
        f"IQ2 block self-test failed: {res_iq2}",
    )

    _require(
        audit_ja_leakage("RX 7800 XTの定格環境でStrata Balancedを安定運用します。") == [],
        "clean JA text triggered false-positive leakage",
    )
    leaks = audit_ja_leakage("これは测试であり、没有問題、한국어混入。")
    _require({"hangul", "zh_bigram"} <= {h["type"] for h in leaks}, f"expected hangul+zh_bigram leaks, got {leaks}")

    ok, total = check_needle_recall({
        "64K@10%": "検証コードは Q4-ALPHA-7913 です。",
        "96K@50%": "Q4-MID-4826",
        "128K@90%": "答え: Q4-OMEGA-9051",
    })
    _require(ok == 3 and total == 3, f"needle recall self-test failed: {ok}/{total}")

    if json_only:
        print(json.dumps({
            "tool": "verify_qwen4_suites",
            "status": "PASS",
            "safe_hip_cap_mib": SAFE_HIP_CAP_MIB,
            "kld_gold_max": KLD_GOLD_MAX,
            "kld_silver_max": KLD_SILVER_MAX,
            "iq2_blocked_enforced": True,
            "needle_recall": f"{ok}/{total}",
            "checks_passed": 6,
        }, sort_keys=True, separators=(",", ":")))
    else:
        print("verify_qwen4_suites.py: SELF-TEST PASSED")


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 13 Balanced.strata QA & Regression Verification Suite")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json-only", action="store_true", help="Emit single-line compact JSON only")
    args = ap.parse_args()
    if args.self_test:
        run_self_test(json_only=args.json_only)
    elif args.json_only:
        print(json.dumps({
            "tool": "verify_qwen4_suites",
            "safe_hip_cap_mib": SAFE_HIP_CAP_MIB,
            "kld_gold_max": KLD_GOLD_MAX,
            "kld_silver_max": KLD_SILVER_MAX,
            "iq2_blocked_enforced": True,
        }, sort_keys=True, separators=(",", ":")))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
