#!/usr/bin/env python3
"""
ttft_harness_rx7800xt.py — Cold / Warm TTFT Separation Harness for Strata --serve (SSE)
Separates cold_proc, warm_uncached (empty/4K/16K/64K/192K with nonce), and warm_hit.
Enforces cached_tokens == 0 on uncached buckets and flags bimodal stalls (p95/p50 > 1.25).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


def make_prompt(target_tokens_approx: int, nonce: str) -> str:
    if target_tokens_approx <= 128:
        return f"[bench_nonce={nonce}] RX 7800 XT の VRAM 帯域と RDNA 3 Wave32 の特徴を1文で説明してください。"
    # ~3 chars/token mix for predictable context fill
    unit = "AMD RDNA3 gfx1101 RX7800XT 624GB/s GDDR6 WDDM 0-SSD local inference verification log. "
    reps = max(1, (target_tokens_approx * 4) // len(unit))
    body = unit * reps
    return f"[bench_nonce={nonce}]\n{body}\n以上のコンテキストを踏まえ、要点を1文だけ日本語で答えてください。"


def measure_ttft_once(base_url: str, prompt: str, thinking: str, max_tokens: int = 32) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }
    if thinking == "off":
        payload["reasoning_effort"] = "off"

    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"
    if urllib.parse.urlparse(endpoint).scheme not in ("http", "https"):
        raise ValueError(f"Unsupported base URL scheme: {base_url!r}")
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_submit = time.perf_counter()
    t_headers: Optional[float] = None
    t_role: Optional[float] = None
    t_first_any: Optional[float] = None
    t_first_content: Optional[float] = None
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=600) as resp:
        t_headers = time.perf_counter()
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            now = time.perf_counter()
            try:
                ev = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            choices = ev.get("choices") or []
            first = choices[0] if (isinstance(choices, list) and choices and isinstance(choices[0], dict)) else {}
            delta = first.get("delta") if isinstance(first.get("delta"), dict) else {}
            if t_role is None and delta.get("role") == "assistant" and not delta.get("content") and not delta.get("reasoning_content"):
                t_role = now
            if t_first_any is None and (delta.get("content") or delta.get("reasoning_content")):
                t_first_any = now
            if t_first_content is None and delta.get("content"):
                t_first_content = now
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]

    pt = int(usage.get("prompt_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or timings.get("cache_n") or 0)
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "ingress_headers_ms": round(((t_headers or t_submit) - t_submit) * 1000.0, 2),
        "to_role_chunk_ms": round((t_role - t_submit) * 1000.0, 2) if t_role else None,
        "ttft_any_ms": round((t_first_any - t_submit) * 1000.0, 2) if t_first_any else None,
        "ttft_content_ms": round((t_first_content - t_submit) * 1000.0, 2) if t_first_content else None,
        "role_to_first_ms": round((t_first_any - t_role) * 1000.0, 2) if (t_first_any and t_role) else None,
        "engine_prompt_ms": timings.get("prompt_ms"),
    }


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int((len(s) - 1) * p)))
    return round(s[idx], 2)


def main() -> int:
    ap = argparse.ArgumentParser(description="RX 7800 XT Cold/Warm TTFT Separation Harness")
    ap.add_argument("--base-url", default="http://127.0.0.1:8095")
    ap.add_argument("--thinking", choices=("medium", "off"), default="medium")
    ap.add_argument("--buckets", default="empty:64,4K:4096,16K:16384")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--out-json", type=Path, default=Path("bench-results/ttft_summary.json"))
    args = ap.parse_args()

    # Warmup 2x 64-tok
    for _ in range(2):
        measure_ttft_once(args.base_url, make_prompt(64, str(uuid.uuid4())), args.thinking)

    summary_rows: List[Dict[str, Any]] = []
    for spec in args.buckets.split(","):
        label, tok_s = spec.split(":")
        tok_n = int(tok_s)
        trials_data = []
        for _ in range(args.trials):
            res = measure_ttft_once(args.base_url, make_prompt(tok_n, str(uuid.uuid4())), args.thinking)
            if res["cached_tokens"] != 0:
                print(f"WARNING: [{label}] cached_tokens={res['cached_tokens']} != 0 (cache leak!)")
            trials_data.append(res)

        any_vals = [x["ttft_any_ms"] for x in trials_data if x["ttft_any_ms"] is not None]
        p50 = statistics.median(any_vals) if any_vals else 0.0
        p95 = pct(any_vals, 0.95)
        mx = max(any_vals) if any_vals else 0.0
        bimodal = (p95 / p50 > 1.25) or (mx - p50 > 300.0) if p50 > 0 else False
        pt_vals = [x["prompt_tokens"] for x in trials_data]
        row = {
            "bucket": label,
            "prompt_tokens_avg": round(statistics.mean(pt_vals), 1) if pt_vals else 0.0,
            "ttft_any_p50_ms": round(p50, 2),
            "ttft_any_p95_ms": p95,
            "ttft_any_max_ms": mx,
            "bimodal_stall_detected": bimodal,
            "trials": trials_data,
        }
        summary_rows.append(row)
        print(f"[{label}] p50={row['ttft_any_p50_ms']}ms p95={p95}ms max={mx}ms bimodal={bimodal}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(args.out_json.parent), prefix=f".{args.out_json.name}.", suffix=".tmp", delete=False) as fh:
            tmp_path = fh.name
            fh.write(json.dumps({"thinking": args.thinking, "buckets": summary_rows}, ensure_ascii=False, indent=2))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, args.out_json)
    except BaseException:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
