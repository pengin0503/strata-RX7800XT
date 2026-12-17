#!/usr/bin/env python3
"""
bench_multiturn_20t.py — 20-Turn Multi-Turn Session Harness (JA + Code)
Measures per-turn KV/GDN reuse rate, incremental prefill ms, <think> strip rewind mode,
TTFT, 20-turn total wall time, and HWiNFO power/cost (31 JPY/kWh).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import win11_hwinfo_telemetry as hw
except Exception:
    hw = None  # type: ignore[assignment]

RE_REPLACED = re.compile(r"the reply this request replaces is not parked \((\d+) tokens past the turn checkpoint at (\d+)\)")
RE_REWIND = re.compile(r"park not needed \(the rewind keeps (\d+) of (\d+) tokens live; (\d+) past the resume point")
RE_PARK = re.compile(r"conversation cache:.*parked")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False, newline="") as f:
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


RE_THINK = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


def _safe_nonneg_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        if not math.isfinite(f) or f < 0.0:
            return default
        return int(f)
    except (TypeError, ValueError, OverflowError):
        return default


def strip_think(text: str) -> str:
    return RE_THINK.sub("", text).strip()


def run_turn(base_url: str, messages: List[Dict[str, str]], max_tokens: int, seed: int, stderr_fh) -> Dict[str, Any]:
    if stderr_fh is not None:
        stderr_fh.seek(0, 2)
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
    }
    base = base_url.rstrip("/")
    endpoint = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    if urllib.parse.urlparse(endpoint).scheme not in ("http", "https"):
        raise ValueError(f"Unsupported base URL scheme: {base_url!r}")
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_ms: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            choices = ev.get("choices") or []
            first_choice = choices[0] if (isinstance(choices, list) and choices and isinstance(choices[0], dict)) else {}
            raw_delta = first_choice.get("delta")
            delta = raw_delta if isinstance(raw_delta, dict) else {}
            if ttft_ms is None and (delta.get("content") or delta.get("reasoning_content")):
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]

    wall_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
    rewind_mode, discarded_tok = "live", 0
    if stderr_fh is not None:
        err_chunk = stderr_fh.read()
        if m := RE_REPLACED.search(err_chunk):
            rewind_mode, discarded_tok = "reply_replaced", int(m.group(1))
        elif m := RE_REWIND.search(err_chunk):
            rewind_mode, discarded_tok = "rewind_keep", int(m.group(3))
        elif RE_PARK.search(err_chunk):
            rewind_mode = "full_park"

    pt = _safe_nonneg_int(usage.get("prompt_tokens"), 0)
    cached_raw = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    cached = _safe_nonneg_int(cached_raw if cached_raw is not None else timings.get("cache_n"), 0)
    comp_raw = usage.get("completion_tokens")
    comp = _safe_nonneg_int(comp_raw if comp_raw is not None else timings.get("predicted_n"), 0)
    think_n = _safe_nonneg_int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens"), 0)
    prompt_n_raw = timings.get("prompt_n")
    prompt_n = _safe_nonneg_int(prompt_n_raw, max(0, pt - cached)) if prompt_n_raw is not None else max(0, pt - cached)

    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "reuse_pct": round(100.0 * cached / pt, 2) if pt > 0 else 0.0,
        "prompt_n": prompt_n,
        "prompt_ms": timings.get("prompt_ms"),
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "predicted_n": comp,
        "reasoning_n": think_n,
        "answer_n": max(0, comp - think_n),
        "decode_ms": timings.get("predicted_ms"),
        "decode_tps": timings.get("predicted_per_second"),
        "rewind_mode": rewind_mode,
        "discarded_tok": discarded_tok,
        "wall_ms": round(wall_ms, 1),
        "answer_text": "".join(content_parts),
        "reasoning_text": "".join(reasoning_parts),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="20-Turn Multi-Turn Session Bench")
    ap.add_argument("--base-url", default="http://127.0.0.1:8095")
    ap.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent / "datasets" / "multiturn_20t_ja_code.jsonl")
    ap.add_argument("--arm", default="arm_a_strip_think")
    ap.add_argument("--keep-think", action="store_true", help="Arm B: keep <think> in conversation history")
    ap.add_argument("--server-stderr", type=Path, help="Path to strata.exe --serve stderr log")
    ap.add_argument("--use-hwinfo", action="store_true")
    ap.add_argument("--yen-per-kwh", type=float, default=31.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=Path("bench-results/multiturn_20t"))
    args = ap.parse_args()

    if not math.isfinite(args.yen_per_kwh) or args.yen_per_kwh < 0.0:
        raise ValueError(f"--yen-per-kwh must be finite and >= 0, got {args.yen_per_kwh!r}")
    if args.use_hwinfo and hw is None:
        raise RuntimeError("--use-hwinfo requested but win11_hwinfo_telemetry could not be imported")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    system_prompt = (
        "あなたはWindows 11およびAMD Radeon RX 7800 XTに精通したシニアシステムエンジニアです。"
        "日本語の質問には自然な日本語で、コード実装の依頼にはPython 3.11標準ライブラリのみで動作する正確なコードを回答してください。"
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    turn_rows: List[Dict[str, Any]] = []
    samples: List[Any] = []
    stderr_fh = None
    reader = None
    sampler = None
    t_sess_0 = time.perf_counter()

    try:
        stderr_fh = args.server_stderr.open("r", encoding="utf-8", errors="replace") if (args.server_stderr and args.server_stderr.exists()) else None
        reader = hw.HWiNFOSharedMemoryReader() if (args.use_hwinfo and hw is not None) else None
        sampler = hw.PowerSamplerThread(reader, interval_s=0.2) if (reader is not None and hw is not None) else None
        if sampler:
            sampler.start()
        t_sess_0 = time.perf_counter()
        for item in prompts:
            turn = int(item["turn"])
            if item.get("category") == "retry_edit" and len(messages) >= 3:
                # T15: replace last user turn & prior assistant reply to test edit/rewind behavior
                messages = messages[:-2]
            messages.append({"role": "user", "content": item["prompt"]})
            res = run_turn(args.base_url, messages, int(item.get("max_tokens", 384)), args.seed, stderr_fh)
            assistant_msg = res["answer_text"] if not args.keep_think else (
                f"<think>\n{res['reasoning_text']}\n</think>\n{res['answer_text']}" if res["reasoning_text"] else res["answer_text"]
            )
            messages.append({"role": "assistant", "content": strip_think(assistant_msg) if not args.keep_think else assistant_msg})
            row = {k: v for k, v in res.items() if k not in ("answer_text", "reasoning_text")}
            row["turn"] = turn
            row["category"] = item["category"]
            turn_rows.append(row)
            print(f"[T{turn:02d}] pt={row['prompt_tokens']} cached={row['cached_tokens']} ({row['reuse_pct']}%) pp={row['prompt_ms']}ms ttft={row['ttft_ms']}ms dec={row['decode_tps']}tok/s mode={row['rewind_mode']}")
    finally:
        if stderr_fh is not None:
            try:
                stderr_fh.close()
            except OSError:
                pass
        if sampler is not None:
            try:
                samples = sampler.stop()
            except Exception:
                samples = []
        if reader is not None:
            try:
                reader.close()
            except OSError:
                pass

    sess_s = max(0.0, time.perf_counter() - t_sess_0)
    t2_plus = [r for r in turn_rows if r["turn"] >= 2]
    total_out = sum(r["predicted_n"] for r in turn_rows)
    total_uncached_in = sum(r["prompt_n"] for r in turn_rows)
    total_cached_in = sum(r["cached_tokens"] for r in turn_rows)

    csv_path = args.out_dir / f"{args.arm}_turns.csv"
    if turn_rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(turn_rows[0].keys()))
        writer.writeheader()
        writer.writerows(turn_rows)
        _atomic_write_text(csv_path, buf.getvalue())

    reuse_vals = [r["reuse_pct"] for r in t2_plus if isinstance(r.get("reuse_pct"), (int, float)) and not isinstance(r.get("reuse_pct"), bool) and math.isfinite(r["reuse_pct"])]
    prompt_ms_vals = [r["prompt_ms"] for r in t2_plus if isinstance(r.get("prompt_ms"), (int, float)) and not isinstance(r.get("prompt_ms"), bool) and math.isfinite(r["prompt_ms"])]
    ttft_ms_vals = [r["ttft_ms"] for r in t2_plus if isinstance(r.get("ttft_ms"), (int, float)) and not isinstance(r.get("ttft_ms"), bool) and math.isfinite(r["ttft_ms"])]

    summary: Dict[str, Any] = {
        "arm": args.arm,
        "keep_think": args.keep_think,
        "turns": len(turn_rows),
        "session_total_s": round(sess_s, 2),
        "effective_tok_s": round(total_out / sess_s, 2) if (sess_s > 0.0 and math.isfinite(sess_s)) else 0.0,
        "t2_plus_reuse_pct_avg": round(statistics.mean(reuse_vals), 2) if reuse_vals else 0.0,
        "t2_plus_prompt_ms_p50": round(statistics.median(prompt_ms_vals), 1) if prompt_ms_vals else None,
        "t2_plus_ttft_ms_p50": round(statistics.median(ttft_ms_vals), 1) if ttft_ms_vals else None,
        "rewind_counts": {m: sum(1 for r in turn_rows if r["rewind_mode"] == m) for m in ("live", "reply_replaced", "rewind_keep", "full_park")},
    }
    if samples and hw is not None:
        summary["power_and_cost"] = hw.summarize_telemetry_and_cost(
            samples,
            tokens_out=max(1, total_out),
            tokens_in_uncached=total_uncached_in,
            tokens_in_cached=total_cached_in,
            cfg=hw.CostConfig(yen_per_kwh=args.yen_per_kwh),
        )
    _atomic_write_text(args.out_dir / f"{args.arm}_summary.json", json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
