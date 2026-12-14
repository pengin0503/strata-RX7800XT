#!/usr/bin/env python3
"""
task_quality_harness.py — 18-Task Quality + Token Efficiency Evaluator
Evaluates JA naturalness & ZH/Kanji leak (LPFchan LoRA trigger), executable Python pass@1,
reasoning accuracy, thinking/answer token breakdown, TTFT, wall time, and 31 JPY/kWh cost.
Stdlib-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ZH_FUNC_WORDS = (
    "没有", "不是", "可以", "我们", "因为", "所以", "但是", "如果", "已经", "非常", "怎么", "什么", "为什么",
    "可以通过", "进行优化", "需要注意的",
)
ZH_IT_VOCAB = ("信息", "软件", "硬件", "内存", "显卡", "服务器", "代码", "网络", "数据", "手机", "解决方案")
RE_ZH_PARTICLE_DE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]的[\u3040-\u309F\u30A0-\u30FF]")


def detect_leaks(text: str) -> Dict[str, List[str]]:
    hard_non_jis: List[str] = []
    hard_hangul_cyr: List[str] = []
    for ch in text:
        cp = ord(ch)
        if (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F) or (0xAC00 <= cp <= 0xD7AF) or (0x0400 <= cp <= 0x04FF):
            hard_hangul_cyr.append(ch)
        elif (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
            try:
                ch.encode("cp932")
            except UnicodeEncodeError:
                hard_non_jis.append(ch)
    soft_func = [w for w in ZH_FUNC_WORDS if w in text]
    if RE_ZH_PARTICLE_DE.search(text):
        soft_func.append("的(context)")
    soft_vocab = [w for w in ZH_IT_VOCAB if w in text]
    return {
        "hard_non_jis": hard_non_jis,
        "hard_hangul_cyr": hard_hangul_cyr,
        "soft_zh_func": soft_func,
        "soft_zh_vocab": soft_vocab,
    }


def score_ja(answer: str, checks: Dict[str, Any], finish_reason: str) -> Tuple[float, Dict[str, Any]]:
    leaks = detect_leaks(answer)
    hard_cnt = len(leaks["hard_non_jis"]) + len(leaks["hard_hangul_cyr"])
    soft_cnt = len(leaks["soft_zh_func"]) + len(leaks["soft_zh_vocab"])

    # Hiragana ratio (excluding URLs/code)
    clean = re.sub(r"```.*?```", "", answer, flags=re.DOTALL)
    clean_no_ws = re.sub(r"\s+", "", clean)
    hira = sum(1 for c in clean_no_ws if 0x3040 <= ord(c) <= 0x309F)
    hira_ratio = (hira / len(clean_no_ws)) if clean_no_ws else 0.0

    score = 100.0
    score -= min(60.0, hard_cnt * 20.0)
    score -= min(30.0, soft_cnt * 10.0)
    if not (0.20 <= hira_ratio <= 0.78):
        score -= 15.0
    if finish_reason == "length" and not clean.rstrip().endswith(("。", "！", "？", "」", ".")):
        score -= 20.0

    for kw in checks.get("must_include", []):
        if kw not in answer:
            score -= 10.0
    if "exact_sentences" in checks:
        sents = [s for s in re.split(r"[。！？\n]+", clean) if s.strip()]
        if len(sents) != checks["exact_sentences"]:
            score -= 10.0
    if "min_chars" in checks and len(clean_no_ws) < checks["min_chars"]:
        score -= 10.0
    if "max_chars" in checks and len(clean_no_ws) > checks["max_chars"]:
        score -= 10.0
    if "bullet_count" in checks:
        bullets = [ln for ln in clean.splitlines() if ln.strip().startswith("- ")]
        if len(bullets) != checks["bullet_count"]:
            score -= 10.0

    return max(0.0, round(score, 1)), {"leaks": leaks, "hira_ratio": round(hira_ratio, 3), "hard_cnt": hard_cnt, "soft_cnt": soft_cnt}


def extract_python_code(answer: str) -> str:
    m = re.findall(r"```python\s*\n(.*?)```", answer, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    m2 = re.findall(r"```\s*\n(.*?)```", answer, flags=re.DOTALL)
    if m2:
        return m2[-1].strip()
    return answer.strip()


def run_code_tests(answer: str, tests: List[str]) -> Tuple[bool, int, int, str]:
    code = extract_python_code(answer)
    if not code:
        return False, 0, len(tests), "EXTRACT_FAIL"
    passed = 0
    err_kind = "OK"
    with tempfile.TemporaryDirectory() as td:
        sol_p = Path(td) / "solution.py"
        sol_p.write_text(code, encoding="utf-8")
        for idx, t_src in enumerate(tests):
            runner = (
                "import socket, os, sys\n"
                "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
                "os.system = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('blocked'))\n"
                "from solution import *\n"
                f"{t_src}\n"
            )
            tp = Path(td) / f"t_{idx}.py"
            tp.write_text(runner, encoding="utf-8")
            try:
                proc = subprocess.run([sys.executable, "-I", str(tp)], cwd=td, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5)
                if proc.returncode == 0:
                    passed += 1
                else:
                    err_kind = "SYNTAX_ERROR" if "SyntaxError" in proc.stderr else ("ASSERTION_FAIL" if "AssertionError" in proc.stderr else "RUNTIME_ERROR")
            except subprocess.TimeoutExpired:
                err_kind = "TIMEOUT"
    return passed == len(tests), passed, len(tests), err_kind


def score_reason(answer: str, expected: str) -> Tuple[bool, str]:
    m = re.findall(r"FINAL_ANSWER:\s*([^\s\r\n]+)", answer)
    extracted = m[-1].strip() if m else ""
    return extracted == expected, extracted


def split_think_answer(content: str, reasoning_content: str) -> Tuple[str, str, bool]:
    if reasoning_content:
        return reasoning_content, content, False
    m = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip(), False
    if "<think>" in content and "</think>" not in content:
        return content.split("<think>", 1)[1].strip(), "", True
    return "", content, False


def compute_server_auto_cap(max_tokens: int, reasoning_budget: Optional[int]) -> Optional[int]:
    if (reasoning_budget is None or reasoning_budget <= 0) and max_tokens >= 1024:
        reserve = min(max(512, max_tokens // 4), max_tokens // 2)
        return max_tokens - reserve
    return None


def build_payload(
    model: str,
    prompt: str,
    max_tokens: int,
    thinking: bool,
    stream: bool,
    reasoning_budget: Optional[int] = None,
    temperature: float = 0.0,
    seed: int = 42,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if not thinking:
        payload["reasoning_effort"] = "off"
    if reasoning_budget is not None and reasoning_budget > 0:
        payload["reasoning_budget_tokens"] = int(reasoning_budget)
    return payload


def call_endpoint(
    endpoint: str,
    model: str,
    prompt: str,
    max_tokens: int,
    thinking: bool,
    stream: bool,
    reasoning_budget: Optional[int] = None,
    temperature: float = 0.0,
    seed: int = 42,
) -> Dict[str, Any]:
    payload = build_payload(
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        thinking=thinking,
        stream=stream,
        reasoning_budget=reasoning_budget,
        temperature=temperature,
        seed=seed,
    )

    if urllib.parse.urlparse(endpoint).scheme not in ("http", "https"):
        raise ValueError(f"Unsupported endpoint URL scheme: {endpoint!r}")
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft_s: Optional[float] = None
    c_parts, r_parts = [], []
    usage: Dict[str, Any] = {}
    finish_reason = "stop"

    with urllib.request.urlopen(req, timeout=300) as resp:
        if stream:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                try:
                    ev = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                choices = ev.get("choices") or []
                ch = choices[0] if (isinstance(choices, list) and choices and isinstance(choices[0], dict)) else {}
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if ttft_s is None and (delta.get("content") or delta.get("reasoning_content")):
                    ttft_s = time.perf_counter() - t0
                if delta.get("content"):
                    c_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    r_parts.append(delta["reasoning_content"])
                if ev.get("usage"):
                    usage = ev["usage"]
        else:
            ev = json.loads(resp.read().decode("utf-8", errors="replace"))
            ttft_s = time.perf_counter() - t0
            ch = (ev.get("choices") or [{}])[0]
            finish_reason = ch.get("finish_reason") or "stop"
            msg = ch.get("message") or {}
            c_parts.append(msg.get("content") or "")
            r_parts.append(msg.get("reasoning_content") or "")
            usage = ev.get("usage") or {}

    wall_s = time.perf_counter() - t0
    ttft_val = ttft_s if ttft_s is not None else wall_s
    think_txt, ans_txt, truncated = split_think_answer("".join(c_parts), "".join(r_parts))
    comp_tok = int(usage.get("completion_tokens") or 0)
    think_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    ans_tok = max(0, comp_tok - think_tok) if comp_tok else 0
    decode_tok_s_approx = round(comp_tok / max(wall_s - ttft_val, 0.001), 2)
    return {
        "think_text": think_txt,
        "answer_text": ans_txt,
        "think_truncated": truncated,
        "think_tokens": think_tok,
        "answer_tokens": ans_tok,
        "completion_tokens": comp_tok,
        "ttft_s": round(ttft_val, 3),
        "wall_s": round(wall_s, 3),
        "finish_reason": finish_reason,
        "answer_truncated": finish_reason == "length",
        "decode_tok_s_approx": decode_tok_s_approx,
    }


def _self_test() -> None:
    leaks = detect_leaks("これは日本語ですが软件と这が混ざりました。")
    assert "这" in leaks["hard_non_jis"] and "软件" in leaks["soft_zh_vocab"]
    ok, p, tot, _ = run_code_tests("```python\ndef merge_intervals(x):\n    return x\n```", ["assert merge_intervals([]) == []"])
    assert ok and p == 1 and tot == 1
    r_ok, ext = score_reason("途中式...\nFINAL_ANSWER: 23\n", "23")
    assert r_ok and ext == "23"
    print("task_quality_harness self-test OK")


def aggregate_summary(
    results: List[Dict[str, Any]],
    *,
    arm: str,
    dataset_sha256: str,
    endpoint: str = "",
    model: str = "",
    max_tokens: int = 2048,
    reasoning_budget: Optional[int] = None,
    temperature: float = 0.0,
    seed: int = 42,
    repeats: int = 1,
) -> Dict[str, Any]:
    ja_items = [x for x in results if x["category"] == "ja"]
    code_items = [x for x in results if x["category"] == "code"]
    reason_items = [x for x in results if x["category"] == "reason"]
    hard_leaks = sum(x.get("hard_cnt", 0) for x in ja_items)
    soft_leaks = sum(x.get("soft_cnt", 0) for x in ja_items)
    ja_scores = [x["score"] for x in ja_items if isinstance(x.get("score"), (int, float)) and not isinstance(x.get("score"), bool) and math.isfinite(x["score"])]
    ja_mean = statistics.mean(ja_scores) if ja_scores else 0.0
    ja_pass = sum(1 for x in ja_items if x["pass"])
    code_pass = sum(1 for x in code_items if x["pass"])
    reason_pass = sum(1 for x in reason_items if x["pass"])
    total_pass = sum(1 for x in results if x["pass"])
    n_items = len(results)

    think_trunc_cnt = sum(1 for x in results if x.get("think_truncated"))
    ans_trunc_cnt = sum(1 for x in results if x.get("answer_truncated", x.get("finish_reason") == "length"))

    # Preserve exact original grade thresholds (scaled by repeats when repeats > 1)
    rep_scale = max(1, int(repeats))
    grade = "REJECT"
    if (
        hard_leaks == 0
        and ja_mean >= 90
        and (code_pass / rep_scale) >= 5
        and (reason_pass / rep_scale) >= 5
        and think_trunc_cnt == 0
    ):
        grade = "GOLD"
    elif (
        hard_leaks == 0
        and ja_mean >= 80
        and (code_pass / rep_scale) >= 4
        and (reason_pass / rep_scale) >= 4
        and (think_trunc_cnt / rep_scale) <= 1
    ):
        grade = "SILVER"

    think_tokens_list = [x["think_tokens"] for x in results]
    answer_tokens_list = [x["answer_tokens"] for x in results]
    total_comp_tokens = sum(x.get("completion_tokens", x["think_tokens"] + x["answer_tokens"]) for x in results)
    total_wall_s = sum(x["wall_s"] for x in results)

    eff_budget = int(reasoning_budget) if (reasoning_budget is not None and reasoning_budget > 0) else None
    server_auto_cap = compute_server_auto_cap(max_tokens, eff_budget)

    summary: Dict[str, Any] = {
        "arm": arm,
        "bench_sha256": dataset_sha256[:16],
        "conditions": {
            "endpoint": endpoint,
            "model": model,
            "arm": arm,
            "max_tokens": max_tokens,
            "reasoning_budget": eff_budget,
            "temperature": temperature,
            "seed": seed,
            "repeats": rep_scale,
            "dataset_sha256": dataset_sha256,
            "server_auto_cap": server_auto_cap,
        },
        "grade": grade,
        "overall_pass": f"{total_pass}/{n_items}",
        "overall_pass_rate": round(total_pass / n_items, 4) if n_items else 0.0,
        "ja_score_mean": round(ja_mean, 1),
        "ja_answer_hard_leaks": hard_leaks,
        "ja_answer_soft_leaks": soft_leaks,
        "lora_trigger_recommended": (hard_leaks > 0 or soft_leaks >= 2),
        "ja_pass_at_1": f"{ja_pass}/{len(ja_items)}",
        "code_pass_at_1": f"{code_pass}/{len(code_items)}",
        "reason_pass_at_1": f"{reason_pass}/{len(reason_items)}",
        "category_pass_counts": {
            "ja": {"passed": ja_pass, "total": len(ja_items)},
            "code": {"passed": code_pass, "total": len(code_items)},
            "reason": {"passed": reason_pass, "total": len(reason_items)},
        },
        "answer_truncation_rate": round(ans_trunc_cnt / n_items, 4) if n_items else 0.0,
        "think_truncation_rate": round(think_trunc_cnt / n_items, 4) if n_items else 0.0,
        "think_tokens_total": sum(think_tokens_list),
        "answer_tokens_total": sum(answer_tokens_list),
        "think_tokens_median": statistics.median(think_tokens_list) if think_tokens_list else 0,
        "answer_tokens_median": statistics.median(answer_tokens_list) if answer_tokens_list else 0,
        "total_wall_s": round(total_wall_s, 2),
        "aggregate_output_tok_s": round(total_comp_tokens / total_wall_s, 2) if total_wall_s > 0 else 0.0,
        "items": results,
    }

    if rep_scale > 1:
        by_id: Dict[str, List[bool]] = {}
        for x in results:
            by_id.setdefault(x["id"], []).append(bool(x["pass"]))
        item_pass_rates = {iid: round(sum(vals) / len(vals), 4) for iid, vals in by_id.items()}
        summary["item_pass_rates"] = item_pass_rates
        for x in results:
            x["pass_rate"] = item_pass_rates[x["id"]]

    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Strata 18-Task Quality & Token Efficiency Harness")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8095/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--arm", default="baseline")
    ap.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent / "datasets" / "strata_task_bench_v1.json")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--reasoning-budget", type=int, default=None, help="Thinking token budget (>0 sends reasoning_budget_tokens; omitted or 0 omits it)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=1, help="Number of times to run the full dataset")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return 0

    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")

    eff_budget = args.reasoning_budget if (args.reasoning_budget is not None and args.reasoning_budget > 0) else None
    server_auto_cap = compute_server_auto_cap(args.max_tokens, eff_budget)
    if server_auto_cap is not None:
        print(
            f"WARNING: No --reasoning-budget set with max_tokens={args.max_tokens} >= 1024; "
            f"Strata server answer_room will auto-cap thinking at {server_auto_cap} tokens "
            f"(this run is NOT unlimited).",
            flush=True,
        )

    dataset_bytes = args.dataset.read_bytes()
    dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
    ds = json.loads(dataset_bytes.decode("utf-8"))
    results = []
    for rep in range(1, args.repeats + 1):
        for item in ds["items"]:
            r = call_endpoint(
                args.endpoint,
                args.model,
                item["prompt"],
                args.max_tokens,
                not args.no_thinking,
                not args.no_stream,
                reasoning_budget=eff_budget,
                temperature=args.temperature,
                seed=args.seed,
            )
            cat = item["category"]
            rec: Dict[str, Any] = {
                "id": item["id"],
                "category": cat,
                "think_tokens": r["think_tokens"],
                "answer_tokens": r["answer_tokens"],
                "completion_tokens": r["completion_tokens"],
                "think_truncated": r["think_truncated"],
                "finish_reason": r["finish_reason"],
                "answer_truncated": r["answer_truncated"],
                "ttft_s": r["ttft_s"],
                "wall_s": r["wall_s"],
                "decode_tok_s_approx": r["decode_tok_s_approx"],
            }
            if args.repeats > 1:
                rec["repeat"] = rep
            if cat == "ja":
                sc, meta = score_ja(r["answer_text"], item["checks"], r["finish_reason"])
                rec.update({"score": sc, "pass": sc >= 80.0 and meta["hard_cnt"] == 0, **meta})
            elif cat == "code":
                ok, p, tot, kind = run_code_tests(r["answer_text"], item["tests"])
                rec.update({"score": round(100.0 * p / tot, 1) if tot > 0 else 0.0, "pass": ok, "passed_tests": p, "total_tests": tot, "err": kind})
            else:
                ok, ext = score_reason(r["answer_text"], item["expected"])
                rec.update({"score": 100.0 if ok else 0.0, "pass": ok, "extracted": ext, "expected": item["expected"]})
            results.append(rec)
            rep_tag = f" rep={rep}/{args.repeats}" if args.repeats > 1 else ""
            print(
                f"[{item['id']}{rep_tag}] pass={rec['pass']} score={rec['score']} "
                f"think={rec['think_tokens']} ans={rec['answer_tokens']} "
                f"finish={rec['finish_reason']} wall={rec['wall_s']}s"
            )

    summary = aggregate_summary(
        results,
        arm=args.arm,
        dataset_sha256=dataset_sha256,
        endpoint=args.endpoint,
        model=args.model,
        max_tokens=args.max_tokens,
        reasoning_budget=eff_budget,
        temperature=args.temperature,
        seed=args.seed,
        repeats=args.repeats,
    )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = args.out_json.with_name(f".{args.out_json.name}.tmp.{os.getpid()}")
        try:
            tmp_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_path, args.out_json)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
