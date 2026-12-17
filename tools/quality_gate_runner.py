#!/usr/bin/env python3
"""
quality_gate_runner.py — Automated Strata RX 7800 XT Quality Gate & Needle/NoZhLeak Evaluator.

Enforces the repository's strict optimization gates against an OpenAI-compatible Strata server:
  1. Greedy Top-1 Match (baseline vs candidate on deterministic coding/math/JA prompts)
  2. Approximate top-K KL (<= 0.006; complete aligned top_logprobs=20, not full-vocab KLD)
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
import hashlib
import json
import math
import os
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TOP_K = 20
CAPTURE_SCHEMA = 2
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


def _finite_logprob(value):
    if type(value) not in (int, float):
        raise ValueError("invalid token logprob")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("invalid token logprob") from exc
    if not math.isfinite(value) or value > 0:
        raise ValueError("invalid token logprob")
    return value


def _token_hex(row):
    raw = row.get("bytes") if isinstance(row, dict) else None
    if not isinstance(raw, list) or any(type(b) is not int or not 0 <= b < 256 for b in raw):
        raise ValueError("missing or invalid native token bytes")
    return bytes(raw).hex()


def _hex_bytes(text):
    if not isinstance(text, str):
        raise ValueError("missing or invalid native token bytes")
    raw = bytes.fromhex(text)
    if raw.hex() != text:
        raise ValueError("missing or invalid native token bytes")
    return raw


def validate_quality_record(record):
    if not isinstance(record, dict):
        raise ValueError("invalid quality record")
    content, keys, rows = (record.get(k) for k in ("content", "selected_tokens_hex", "top_logprobs"))
    usage = record.get("usage")
    chosen = record.get("selected_logprobs")
    if (not isinstance(content, str) or not content.strip() or record.get("finish_reason") != "stop"
            or not isinstance(usage, dict) or not isinstance(keys, list) or not isinstance(rows, list)
            or not isinstance(chosen, list) or not keys or len(keys) != len(rows) or len(rows) != len(chosen)):
        raise ValueError("empty, unfinished or incomplete quality evidence")
    details = usage.get("completion_tokens_details")
    prompt, completion, total = (usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
    if (any(type(n) is not int for n in (prompt, completion, total))
            or prompt <= 0 or completion < len(keys) or total != prompt + completion
            or not isinstance(details, dict) or type(details.get("reasoning_tokens")) is not int
            or details["reasoning_tokens"] != 0):
        raise ValueError("incomplete usage or hidden reasoning in a no-thinking quality run")
    pieces = [_hex_bytes(token) for token in keys]
    if not all(pieces) or b"".join(pieces) != content.encode("utf-8"):
        raise ValueError("logprobs do not cover the complete visible answer")
    for key, value, row in zip(keys, chosen, rows, strict=True):
        own = _finite_logprob(value)
        if not isinstance(row, dict) or len(row) != TOP_K:
            raise ValueError("missing or incomplete top-logprob row")
        for token, value in row.items():
            _hex_bytes(token)
            _finite_logprob(value)
        if own + 1e-6 < max(row.values()) or (key in row and abs(row[key] - own) > 1e-6):
            raise ValueError("selected token is not the reported greedy top-1")


def capture_conditions(model, max_tokens):
    if not model or max_tokens < 1:
        raise ValueError("require a model and positive generation budget")
    corpus = json.dumps(DEFAULT_PROMPTS, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {"model": model, "max_tokens": max_tokens, "temperature": 0.0, "seed": 42,
            "reasoning_effort": "off", "top_logprobs": TOP_K,
            "prompt_suite_sha256": hashlib.sha256(corpus.encode("utf-8")).hexdigest()}


def query_server(endpoint: str, model: str, prompt: str, max_tokens: int = 128, logprobs: bool = True) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "seed": 42,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = TOP_K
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
    content = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(content, str) or (logprobs and msg.get("reasoning_content")):
        raise ValueError("missing visible answer or unexpected hidden reasoning")
    result = {
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "latency_s": round(dt, 4),
        "usage": data.get("usage", {}),
        "zh_hangul_leaks": is_hangul_or_non_jis_cjk(content),
    }
    if logprobs:
        entries = choice.get("logprobs")
        entries = entries.get("content") if isinstance(entries, dict) else None
        if not isinstance(entries, list):
            raise ValueError("missing token logprobs")
        keys, chosen, rows = [], [], []
        for item in entries:
            keys.append(_token_hex(item))
            chosen.append(_finite_logprob(item.get("logprob")))
            alternatives = item.get("top_logprobs")
            if not isinstance(alternatives, list) or len(alternatives) != TOP_K:
                raise ValueError("missing or incomplete top-logprob row")
            row = {}
            for token in alternatives:
                key = _token_hex(token)
                if key in row:
                    raise ValueError("duplicate top-logprob token bytes")
                row[key] = _finite_logprob(token.get("logprob"))
            rows.append(row)
        result.update(selected_tokens_hex=keys, selected_logprobs=chosen, top_logprobs=rows)
        validate_quality_record(result)
    return result


def evaluate_pair(base_rec: Dict[str, Any], cand_rec: Dict[str, Any]) -> Tuple[bool, Optional[float]]:
    validate_quality_record(base_rec)
    validate_quality_record(cand_rec)
    for key in ("prompt_tokens", "completion_tokens"):
        if base_rec["usage"][key] != cand_rec["usage"][key]:
            raise ValueError(f"unmatched {key} counters")
    if (base_rec["content"] != cand_rec["content"]
            or base_rec["selected_tokens_hex"] != cand_rec["selected_tokens_hex"]):
        # After a token differs, later probabilities are conditional on a
        # different history; comparing the shorter common prefix is not a pass.
        return False, None
    values = [kl_from_top_logprobs(p, q)
              for p, q in zip(base_rec["top_logprobs"], cand_rec["top_logprobs"], strict=True)]
    return True, math.fsum(values) / len(values)


def run_needle(endpoint: str, model: str, ctx_k: int) -> Dict[str, Any]:
    """Run 3 needle positions (10%, 50%, 90%) at target context length (~ctx_k * 1024 tokens)."""
    if ctx_k <= 0:
        raise ValueError(f"ctx_k must be positive, got {ctx_k}")
    words = (" the", " city", " record", " file", " field", " page", " value", " year", " zone", " item")
    target_tokens = ctx_k * 1024
    def filler(n):
        full, tail = divmod(n, len(words))
        return "".join(words) * full + "".join(words[:tail])

    passes = 0
    results = []
    for idx, depth in enumerate((0.10, 0.50, 0.90), 1):
        code = f"RX7800XT-NEEDLE-{ctx_k}K-{idx * 731}"
        needle = f"\n[CONFIDENTIAL RECORD] The verified calibration passkey is {code}.\n"
        before = int(target_tokens * depth)
        haystack = filler(before) + needle + filler(target_tokens - before)
        prompt = f"{haystack}\n\nQuestion: What is the exact verified calibration passkey in the text above? Output the passkey only."
        res = query_server(endpoint, model, prompt, max_tokens=48, logprobs=False)
        usage = res.get("usage")
        measured = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        measured = measured if type(measured) is int and measured > 0 else None
        answer = res["content"].strip()
        exact = answer == code and res.get("finish_reason") == "stop"
        covered = measured is not None and measured >= target_tokens
        ok = exact and covered
        passes += ok
        results.append({"depth": depth, "expected": code, "got": answer, "answer_exact": exact,
                        "prompt_tokens_measured": measured, "prompt_covered": covered,
                        "pass": ok, "latency_s": res["latency_s"]})
    return {"ctx_k": ctx_k, "required_prompt_tokens": target_tokens, "depth_scope": "filler-word fraction",
            "passed": passes, "total": 3, "pass_3_of_3": passes == 3, "details": results}


def main() -> int:
    ap = argparse.ArgumentParser(description="Strata RX 7800 XT Quality Gate Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture")
    p_cap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    p_cap.add_argument("--model", default="qwen4")
    p_cap.add_argument("--out", required=True, type=Path)
    p_cap.add_argument("--max-tokens", type=int, default=128)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    p_cmp.add_argument("--model", default="qwen4")
    p_cmp.add_argument("--baseline", required=True, type=Path)
    p_cmp.add_argument("--max-kld", type=float, default=0.006)
    p_cmp.add_argument("--max-tokens", type=int, default=128)
    p_cmp.add_argument("--out", type=Path, default=None)

    p_ndl = sub.add_parser("needle")
    p_ndl.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    p_ndl.add_argument("--model", default="qwen4")
    p_ndl.add_argument("--ctx-k", action="append", type=int, default=None)

    args = ap.parse_args()
    if args.cmd in ("capture", "compare"):
        conditions = capture_conditions(args.model, args.max_tokens)
        ids = {p["id"] for p in DEFAULT_PROMPTS}
        if args.cmd == "capture":
            records = {p["id"]: query_server(args.endpoint, args.model, p["prompt"], max_tokens=args.max_tokens)
                       for p in DEFAULT_PROMPTS}
            out = {"schema": CAPTURE_SCHEMA, "conditions": conditions, "records": records}
            _atomic_write_text(args.out, json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))
            print(f"Captured baseline for {len(records)} prompts -> {args.out}")
            return 0
        if not math.isfinite(args.max_kld) or args.max_kld < 0:
            raise ValueError("max KLD must be finite and nonnegative")
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        if (not isinstance(baseline, dict) or baseline.get("schema") != CAPTURE_SCHEMA
                or baseline.get("conditions") != conditions or not isinstance(baseline.get("records"), dict)
                or set(baseline["records"]) != ids):
            raise ValueError("baseline conditions or schema differ; capture a fresh baseline")
        summary = {"max_kld_gate": args.max_kld, "comparison": "aligned top-20 KL approximation",
                   "conditions": conditions, "prompts": {}, "all_pass": True}
        for p in DEFAULT_PROMPTS:
            item = summary["prompts"][p["id"]] = {"pass": False}
            try:
                cand = query_server(args.endpoint, args.model, p["prompt"], max_tokens=args.max_tokens)
                match, kld = evaluate_pair(baseline["records"][p["id"]], cand)
                leaks = len(cand["zh_hangul_leaks"])
                valid_kl = kld is not None and math.isfinite(kld)
                item.update(
                    greedy_top1_match=match, mean_kld=round(kld, 6) if valid_kl else None,
                    zh_hangul_leaks=leaks, latency_s=cand["latency_s"],
                )
                item["pass"] = match and valid_kl and kld <= args.max_kld and leaks == 0
            except ValueError as exc:
                item["evidence_error"] = str(exc)
            summary["all_pass"] &= item["pass"]
        print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
        if args.out:
            _atomic_write_text(args.out, json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if summary["all_pass"] else 2
    if args.cmd == "needle":
        ctx_ks = args.ctx_k or [128]
        reports = [run_needle(args.endpoint, args.model, k) for k in ctx_ks]
        all_ok = all(r["pass_3_of_3"] for r in reports)
        print(json.dumps({"all_pass": all_ok, "reports": reports}, indent=2, ensure_ascii=False))
        return 0 if all_ok else 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, OverflowError) as exc:
        raise SystemExit(f"Quality gate stopped: {exc}")
