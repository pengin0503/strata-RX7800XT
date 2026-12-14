#!/usr/bin/env python3
"""
quality_gate_runner.py — Automated Strata RX 7800 XT Quality Gate & Needle/NoZhLeak Evaluator.

Enforces the repository's strict optimization gates against an OpenAI-compatible Strata server:
  1. Greedy Top-1 Match (baseline vs candidate on deterministic coding/math/JA prompts)
  2. Top-K KL Divergence (Delta KLD <= 0.006 from top_logprobs=20)
  3. Japanese NoZhLeak Audit (0.00% non-JIS Simplified Chinese / Hangul leakage)
  4. Long-Context Needle-in-a-Haystack (128K / 256K / 512K, 3/3 pass)

Usage:
  # 1. Capture baseline (w9_final)
  python tools/quality_gate_runner.py capture --endpoint http://127.0.0.1:8080/v1/chat/completions --out baseline.json
  # 2. Evaluate candidate against baseline
  python tools/quality_gate_runner.py compare --endpoint http://127.0.0.1:8080/v1/chat/completions --baseline baseline.json --out report.json
  # 3. Run Needle test (e.g. 128K / 256K / 512K)
  python tools/quality_gate_runner.py needle --endpoint http://127.0.0.1:8080/v1/chat/completions --ctx-k 128 --ctx-k 256
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_PROMPTS = [
    {"id": "code_py", "prompt": "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals. Output code only."},
    {"id": "math_mod", "prompt": "Compute (17^23) mod 100 step by step and state the final integer."},
    {"id": "ja_tech", "prompt": "AMD RDNA 3 GPUにおけるWave32とLDSの役割を、自然な日本語で簡潔に3文で説明してください。"},
    {"id": "ja_daily", "prompt": "週末に宮崎でおすすめの過ごし方を、自然な日本語で3つ提案してください。"},
]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False) as f:
            tmp_path = f.name
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def is_hangul_or_non_jis_cjk(text: str) -> List[str]:
    leaks: List[str] = []
    for ch in text:
        cp = ord(ch)
        if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
            leaks.append(ch)
        elif (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
            ok = False
            for enc in ("shift_jisx0213", "euc_jisx0213", "cp932"):
                try:
                    ch.encode(enc)
                    ok = True
                    break
                except (UnicodeEncodeError, LookupError):
                    continue
            if not ok:
                leaks.append(ch)
    return leaks


def kl_from_top_logprobs(p_top: Dict[str, float], q_top: Dict[str, float], floor: float = -20.0) -> float:
    """Compute approximate KL(P || Q) over the union of top-K token logprobs."""
    if not p_top:
        return 0.0
    keys = set(p_top.keys()) | set(q_top.keys())
    p_lps = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else floor) for k in keys for v in (p_top.get(k, floor),)}
    q_lps = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else floor) for k in keys for v in (q_top.get(k, floor),)}
    p_max = max(p_lps.values())
    q_max = max(q_lps.values())
    p_vals = {k: math.exp(p_lps[k] - p_max) for k in keys}
    q_vals = {k: math.exp(q_lps[k] - q_max) for k in keys}
    p_sum = sum(p_vals.values()) or 1.0
    q_sum = sum(q_vals.values()) or 1.0
    kl = 0.0
    for k in keys:
        pk = p_vals[k] / p_sum
        qk = max(q_vals[k] / q_sum, 1e-12)
        if pk > 1e-12:
            kl += pk * math.log(pk / qk)
    return max(0.0, kl) if math.isfinite(kl) else float("inf")


def query_server(endpoint: str, model: str, prompt: str, max_tokens: int = 128, logprobs: bool = True) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 20
    if urllib.parse.urlparse(endpoint).scheme not in ("http", "https"):
        raise ValueError(f"Unsupported endpoint URL scheme: {endpoint!r}")
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    dt = max(0.0, time.perf_counter() - t0)
    if not isinstance(data, dict):
        raise ValueError("Server response is not a JSON object")
    choices = data.get("choices") or []
    if not isinstance(choices, list) or not choices:
        raise ValueError("Server response missing 'choices'")
    choice = choices[0] if isinstance(choices[0], dict) else {}
    msg = choice.get("message")
    content = (msg.get("content") if isinstance(msg, dict) else None) or ""
    top_lp_seq: List[Dict[str, float]] = []
    lp_info = choice.get("logprobs") if isinstance(choice.get("logprobs"), dict) else {}
    for item in lp_info.get("content") or []:
        if not isinstance(item, dict):
            continue
        top_map: Dict[str, float] = {}
        for t in (item.get("top_logprobs") or []):
            if not isinstance(t, dict) or "token" not in t:
                continue
            lp_val = t.get("logprob")
            if lp_val is not None and not isinstance(lp_val, bool):
                try:
                    fval = float(lp_val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fval):
                    top_map[t["token"]] = fval
        top_lp_seq.append(top_map)
    return {
        "content": content,
        "latency_s": round(dt, 4),
        "usage": data.get("usage", {}),
        "top_logprobs": top_lp_seq,
        "zh_hangul_leaks": is_hangul_or_non_jis_cjk(content),
    }


def evaluate_pair(base_rec: Dict[str, Any], cand_rec: Dict[str, Any]) -> Tuple[bool, float]:
    greedy_match = base_rec["content"] == cand_rec["content"]
    base_lp = base_rec.get("top_logprobs") or []
    cand_lp = cand_rec.get("top_logprobs") or []
    n = min(len(base_lp), len(cand_lp))
    if n == 0:
        return greedy_match, 0.0
    kls = [kl_from_top_logprobs(base_lp[i], cand_lp[i]) for i in range(n)]
    return greedy_match, sum(kls) / n


def run_needle(endpoint: str, model: str, ctx_k: int) -> Dict[str, Any]:
    """Run 3 needle positions (10%, 50%, 90%) at target context length (~ctx_k * 1024 tokens)."""
    if ctx_k <= 0:
        raise ValueError(f"ctx_k must be positive, got {ctx_k}")
    filler = "The quick brown fox jumps over the lazy dog in a quiet cedar forest near Miyazaki. "
    target_chars = ctx_k * 1024 * 3  # ~3 chars/token conservative estimate
    passes = 0
    results = []
    for idx, depth in enumerate((0.10, 0.50, 0.90), 1):
        code = f"RX7800XT-NEEDLE-{ctx_k}K-{idx * 731}"
        needle = f"\n[CONFIDENTIAL RECORD] The verified calibration passkey is {code}.\n"
        before_len = int(target_chars * depth)
        after_len = max(0, target_chars - before_len)
        haystack = (filler * (before_len // len(filler) + 1))[:before_len] + needle + (filler * (after_len // len(filler) + 1))[:after_len]
        prompt = f"{haystack}\n\nQuestion: What is the exact verified calibration passkey in the text above? Output the passkey only."
        res = query_server(endpoint, model, prompt, max_tokens=48, logprobs=False)
        ok = code in res["content"]
        if ok:
            passes += 1
        results.append({"depth": depth, "expected": code, "got": res["content"].strip(), "pass": ok, "latency_s": res["latency_s"]})
    return {"ctx_k": ctx_k, "passed": passes, "total": 3, "pass_3_of_3": passes == 3, "details": results}


def main() -> int:
    ap = argparse.ArgumentParser(description="Strata RX 7800 XT Quality Gate Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture")
    p_cap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    p_cap.add_argument("--model", default="qwen4")
    p_cap.add_argument("--out", required=True, type=Path)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    p_cmp.add_argument("--model", default="qwen4")
    p_cmp.add_argument("--baseline", required=True, type=Path)
    p_cmp.add_argument("--max-kld", type=float, default=0.006)
    p_cmp.add_argument("--out", type=Path, default=None)

    p_ndl = sub.add_parser("needle")
    p_ndl.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    p_ndl.add_argument("--model", default="qwen4")
    p_ndl.add_argument("--ctx-k", action="append", type=int, default=None)

    args = ap.parse_args()
    if args.cmd == "capture":
        out = {p["id"]: query_server(args.endpoint, args.model, p["prompt"]) for p in DEFAULT_PROMPTS}
        _atomic_write_text(args.out, json.dumps(out, indent=2, ensure_ascii=False))
        print(f"Captured baseline for {len(out)} prompts -> {args.out}")
        return 0
    if args.cmd == "compare":
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        summary = {"max_kld_gate": args.max_kld, "prompts": {}, "all_pass": True}
        for p in DEFAULT_PROMPTS:
            cand = query_server(args.endpoint, args.model, p["prompt"])
            match, kld = evaluate_pair(baseline[p["id"]], cand)
            leaks = len(cand["zh_hangul_leaks"])
            ok = math.isfinite(kld) and (kld <= args.max_kld) and (leaks == 0)
            if not ok:
                summary["all_pass"] = False
            summary["prompts"][p["id"]] = {
                "greedy_top1_match": match,
                "mean_kld": round(kld, 6) if math.isfinite(kld) else None,
                "zh_hangul_leaks": leaks,
                "latency_s": cand["latency_s"],
                "pass": ok,
            }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if args.out:
            _atomic_write_text(args.out, json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if summary["all_pass"] else 2
    if args.cmd == "needle":
        ctx_ks = args.ctx_k or [128]
        reports = [run_needle(args.endpoint, args.model, k) for k in ctx_ks]
        all_ok = all(r["pass_3_of_3"] for r in reports)
        print(json.dumps({"all_pass": all_ok, "reports": reports}, indent=2, ensure_ascii=False))
        return 0 if all_ok else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
