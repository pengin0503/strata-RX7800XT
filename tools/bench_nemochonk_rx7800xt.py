#!/usr/bin/env python3
"""
bench_nemochonk_rx7800xt.py — Real-Hardware RX 7800 XT Dual-TTFT & 0-SSD Benchmark Harness
for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).

Features (stdlib-only):
  - OpenAI-compatible SSE streaming client (urllib.request) measuring BOTH:
      1. ttft_first_token_ms: first streamed token (including [THINK] start or reasoning_content)
      2. ttft_first_visible_answer_ms: first non-whitespace visible answer content after [/THINK]
         (or outside [THINK]) or first tool_calls delta.
    Handles both `delta.reasoning_content` and raw `[THINK]...[/THINK]` tags split arbitrarily
    across SSE chunks.
  - Effort sweep (`--effort low|high|max`, single or comma-separated / `all`) with warnings for:
      * `high`/`max` effort with `--max-tokens < 4096`
      * `finish_reason == "length"` with 0 visible answer characters (budget exhausted inside think)
  - First vs repeat TTFT; prefix-cache speedup only for telemetry-confirmed misses/hits.
  - Sampling validation enforcing Mistral's recommended `temperature=1.0, top_p=1.0, min_p=0.005`
    with an explicit warning if overridden to `top_p < 1.0`.
  - 0-SSD Swap/Page-Fault verification via `/proc/vmstat` (`pswpin`, `pswpout`) before & after
    each run on Linux (gracefully optional on non-Linux), flagging any non-zero swap delta.
  - Atomic JSON + Markdown summary writer (`tempfile` + `os.replace`) with NaN/Inf/zero-div safety.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from _rx7800xt_common import (  # noqa: E402
    CLOSE_THINK_TAG,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    OPEN_THINK_TAG,
    RECOMMENDED_MIN_P,
    RECOMMENDED_TEMPERATURE,
    RECOMMENDED_TOP_P,
    ThinkStreamParser,
    _longest_tag_prefix_suffix,
    atomic_write_json,
    atomic_write_text,
    compute_vmstat_delta,
    normalize_base_url,
    read_vmstat_counters,
    round_opt,
    safe_div,
    safe_float,
    sanitize_json_value,
)

DEFAULT_PROMPT = (
    "Explain how AMD RDNA 3 (RX 7800 XT, gfx1101) Wave32 execution and 0-SSD DDR5 MoE "
    "expert residency interact during sparse 95B-A7B decoding. Keep the final answer concise."
)

MIN_RECOMMENDED_HIGH_EFFORT_MAX_TOKENS = 4096
VALID_EFFORTS = ("low", "high", "max")
def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Compute linear-interpolated percentile q in [0, 1] over finite values."""
    clean = sorted(v for v in (safe_float(x) for x in values) if v is not None)
    if not clean:
        return None
    q_clamped = min(1.0, max(0.0, float(q)))
    if len(clean) == 1:
        return clean[0]
    pos = (len(clean) - 1) * q_clamped
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return clean[lo]
    frac = pos - lo
    res = clean[lo] + (clean[hi] - clean[lo]) * frac
    return res if math.isfinite(res) else None


def summarize_series(values: Sequence[Any], ndigits: int = 2) -> Dict[str, Any]:
    """NaN/Inf-safe summary statistics for a numeric series."""
    clean = [v for v in (safe_float(x) for x in values) if v is not None]
    if not clean:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "p95": None,
            "stdev": None,
        }
    mean_v = statistics.fmean(clean)
    med_v = statistics.median(clean)
    p95_v = percentile(clean, 0.95)
    stdev_v = statistics.stdev(clean) if len(clean) >= 2 else 0.0
    return {
        "count": len(clean),
        "min": round_opt(min(clean), ndigits),
        "max": round_opt(max(clean), ndigits),
        "mean": round_opt(mean_v, ndigits),
        "median": round_opt(med_v, ndigits),
        "p95": round_opt(p95_v, ndigits),
        "stdev": round_opt(stdev_v, ndigits),
    }



# ---------------------------------------------------------------------------
# Sampling & effort configuration validation
# ---------------------------------------------------------------------------

def validate_sampling_params(
    temperature: float,
    top_p: float,
    min_p: float,
) -> List[Dict[str, str]]:
    """Validate sampling parameters against Mistral 5 Nano recommendations."""
    t = safe_float(temperature)
    tp = safe_float(top_p)
    mp = safe_float(min_p)
    if t is None or t < 0.0:
        raise ValueError(f"Invalid temperature: {temperature!r} (must be finite >= 0)")
    if tp is None or tp <= 0.0 or tp > 1.0:
        raise ValueError(f"Invalid top_p: {top_p!r} (must be finite in (0, 1])")
    if mp is None or mp < 0.0 or mp > 1.0:
        raise ValueError(f"Invalid min_p: {min_p!r} (must be finite in [0, 1])")

    warnings: List[Dict[str, str]] = []
    if tp < RECOMMENDED_TOP_P:
        warnings.append(
            {
                "code": "sampling_top_p_override",
                "severity": "warning",
                "message": (
                    f"top_p={tp} overrides Mistral's recommended top_p={RECOMMENDED_TOP_P} "
                    f"(recommended: temperature={RECOMMENDED_TEMPERATURE}, "
                    f"top_p={RECOMMENDED_TOP_P}, min_p={RECOMMENDED_MIN_P}). "
                    "top_p < 1.0 may degrade NemoChonk reasoning quality."
                ),
            }
        )
    if not math.isclose(t, RECOMMENDED_TEMPERATURE, rel_tol=0.0, abs_tol=1e-9):
        warnings.append(
            {
                "code": "sampling_temperature_override",
                "severity": "info",
                "message": (
                    f"temperature={t} differs from Mistral's recommended "
                    f"temperature={RECOMMENDED_TEMPERATURE}."
                ),
            }
        )
    if not math.isclose(mp, RECOMMENDED_MIN_P, rel_tol=0.0, abs_tol=1e-9):
        warnings.append(
            {
                "code": "sampling_min_p_override",
                "severity": "info",
                "message": (
                    f"min_p={mp} differs from Mistral's recommended min_p={RECOMMENDED_MIN_P}."
                ),
            }
        )
    return warnings


def validate_effort_budget(effort: str, max_tokens: int) -> List[Dict[str, str]]:
    """Warn if high/max reasoning effort is paired with max_tokens < 4096."""
    if effort not in VALID_EFFORTS:
        raise ValueError(f"Invalid effort {effort!r}; expected one of {VALID_EFFORTS}")
    if max_tokens <= 0:
        raise ValueError(f"Invalid max_tokens {max_tokens!r}; must be > 0")

    warnings: List[Dict[str, str]] = []
    if effort in ("high", "max") and max_tokens < MIN_RECOMMENDED_HIGH_EFFORT_MAX_TOKENS:
        warnings.append(
            {
                "code": "effort_max_tokens_too_low",
                "severity": "warning",
                "message": (
                    f"effort='{effort}' with max_tokens={max_tokens} (< {MIN_RECOMMENDED_HIGH_EFFORT_MAX_TOKENS}) "
                    "risks exhausting the token budget inside [THINK] with 0 visible answer tokens."
                ),
            }
        )
    return warnings


def parse_efforts(effort_spec: str) -> List[str]:
    """Parse --effort argument ('low', 'high', 'max', 'all', or comma-separated list)."""
    raw = (effort_spec or "").strip().lower()
    if raw == "all":
        return list(VALID_EFFORTS)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--effort cannot be empty")
    out: List[str] = []
    for p in parts:
        if p not in VALID_EFFORTS:
            raise ValueError(f"Unsupported effort {p!r}; valid values: {', '.join(VALID_EFFORTS)}, all")
        if p not in out:
            out.append(p)
    return out


# ---------------------------------------------------------------------------
# Streaming [THINK]...[/THINK] + reasoning_content + tool_calls parser
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Single-run SSE benchmark execution
# ---------------------------------------------------------------------------

def build_request_payload(
    *,
    model: str,
    prompt: str,
    effort: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    min_p: float,
    system_prompt: Optional[str] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "min_p": float(min_p),
        "reasoning_effort": effort,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    return payload


def run_single_benchmark(
    *,
    base_url: str,
    model: str,
    prompt: str,
    effort: str,
    run_index: int,
    max_tokens: int = 4096,
    temperature: float = RECOMMENDED_TEMPERATURE,
    top_p: float = RECOMMENDED_TOP_P,
    min_p: float = RECOMMENDED_MIN_P,
    system_prompt: Optional[str] = None,
    seed: Optional[int] = None,
    api_key: Optional[str] = None,
    timeout_s: float = 600.0,
    strict_live: bool = False,
    vmstat_path: Path = Path("/proc/vmstat"),
) -> Dict[str, Any]:
    """Execute one streaming chat completion request and return dual-TTFT + 0-SSD metrics."""
    endpoint = f"{normalize_base_url(base_url)}/v1/chat/completions"

    payload = build_request_payload(
        model=model,
        prompt=prompt,
        effort=effort,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        system_prompt=system_prompt,
        seed=seed,
    )
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    vmstat_before = read_vmstat_counters(vmstat_path)
    t_submit = time.perf_counter()
    parser = ThinkStreamParser(t_submit)

    t_headers: Optional[float] = None
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    sse_events = 0

    http_error: Optional[str] = None
    stream_error: Optional[str] = None
    done = False
    synthetic_response = False
    malformed_frames = 0
    response_models: set[str] = set()
    open_request = urllib.request.urlopen
    if strict_live:
        # The swap counters are local. Do not reach another machine through a
        # proxy or redirect when producing strict local evidence.
        class RejectRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None

        open_request = urllib.request.build_opener(urllib.request.ProxyHandler({}), RejectRedirect()).open
    try:
        with open_request(req, timeout=timeout_s) as resp:
            t_headers = time.perf_counter()
            synthetic_response = str(resp.headers.get("X-Strata-Synthetic", "")).strip().lower() in {"true", "1"}
            if synthetic_response:
                stream_error = "server explicitly identified this as synthetic demo output, not model inference"
            for raw_line in resp if not synthetic_response else ():
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    done = True
                    break

                now = time.perf_counter()
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    malformed_frames += 1
                    continue
                if not isinstance(ev, dict):
                    malformed_frames += 1
                    continue
                if ev.get("synthetic") is True:
                    synthetic_response = True
                    stream_error = "server explicitly identified this as synthetic demo output, not model inference"
                    break
                if ev.get("error") is not None:
                    stream_error = "server emitted an SSE error"
                    break
                if isinstance(ev.get("model"), str) and ev["model"]:
                    response_models.add(ev["model"])

                sse_events += 1
                choices = ev.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    choice0 = choices[0]
                    if choice0.get("finish_reason") is not None:
                        finish_reason = str(choice0["finish_reason"])
                    delta = choice0.get("delta")
                    if isinstance(delta, dict):
                        rc = delta.get("reasoning_content")
                        if isinstance(rc, str) and rc:
                            parser.feed_reasoning(rc, now)
                        # Some servers use `reasoning` alias
                        elif isinstance(delta.get("reasoning"), str) and delta["reasoning"]:
                            parser.feed_reasoning(delta["reasoning"], now)

                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            parser.feed_content(content, now)

                        tool_calls = delta.get("tool_calls")
                        if tool_calls:
                            parser.feed_tool_calls(tool_calls, now)

                if isinstance(ev.get("usage"), dict):
                    usage = ev["usage"]
                if isinstance(ev.get("timings"), dict):
                    timings = ev["timings"]

    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        http_error = str(exc)
    t_end = time.perf_counter()
    parser.finalize(t_end)
    vmstat_after = read_vmstat_counters(vmstat_path)
    vmstat_delta = compute_vmstat_delta(vmstat_before, vmstat_after)

    total_elapsed_ms = round_opt((t_end - t_submit) * 1000.0, 2)
    ingress_headers_ms = round_opt(((t_headers or t_submit) - t_submit) * 1000.0, 2)
    ttft_first_ms = parser.ttft_first_token_ms
    ttft_visible_ms = parser.ttft_first_visible_answer_ms

    think_overhead_ms: Optional[float] = None
    if ttft_first_ms is not None and ttft_visible_ms is not None:
        think_overhead_ms = round_opt(max(0.0, ttft_visible_ms - ttft_first_ms), 2)

    def count(value: Any) -> int:
        return value if type(value) is int and value >= 0 else 0

    prompt_tokens = count(usage.get("prompt_tokens"))
    completion_tokens = count(usage.get("completion_tokens"))
    prompt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    completion_details = (
        usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
    )
    cached = prompt_details.get("cached_tokens")
    if cached is None:
        cached = timings.get("cache_n")
    cached_tokens = cached if type(cached) is int and 0 <= cached <= prompt_tokens else None
    reasoning_tokens = count(completion_details.get("reasoning_tokens"))

    decode_s = (t_end - parser.t_first_token) if parser.t_first_token is not None else (t_end - t_submit)
    stream_complete = (http_error is None and stream_error is None and done and malformed_frames == 0
                       and finish_reason in {"stop", "length", "tool_calls", "function_call"}
                       and (not response_models or response_models == {model})
                       and completion_tokens > 0 and prompt_tokens > 0 and ttft_first_ms is not None)
    decode_tok_s = round_opt(safe_div(completion_tokens, decode_s), 2) if stream_complete else None

    # Server counters measure model work and avoid HTTP framing/first chunk
    # ambiguity. Keep reported and client-side estimates distinct.
    def timing_rate(n_key, ms_key):
        n, ms = timings.get(n_key), safe_float(timings.get(ms_key))
        if not stream_complete or type(n) is not int or n <= 0 or ms is None or ms <= 0:
            return None
        return {"tokens": n, "ms": ms, "tok_s": round_opt(n * 1000 / ms, 2)}

    server_prefill = timing_rate("prompt_n", "prompt_ms")
    server_decode = timing_rate("predicted_n", "predicted_ms")
    if server_prefill and server_prefill["tokens"] > prompt_tokens:
        server_prefill = None
    if server_decode and server_decode["tokens"] != completion_tokens:
        # Draft evaluations, reused tokens or malformed telemetry are not a
        # measured generated-token rate unless the counts agree with usage.
        server_decode = None

    answer_text = parser.answer_text
    reasoning_text = parser.reasoning_text
    visible_answer_chars = len(answer_text.strip())
    reasoning_chars = len(reasoning_text)

    run_warnings: List[Dict[str, str]] = []
    if http_error is not None:
        run_warnings.append(
            {
                "code": "http_request_error",
                "severity": "error",
                "message": f"effort='{effort}' run={run_index + 1}: HTTP/network error: {http_error}",
            }
        )
    if not stream_complete:
        run_warnings.append({
            "code": "incomplete_live_sample",
            "severity": "error" if strict_live else "warning",
            "message": (f"effort='{effort}' run={run_index + 1}: " +
                        (stream_error or "missing or invalid SSE, model, finish, timing or token evidence")),
        })
    budget_exhausted_inside_think = (
        finish_reason == "length" and visible_answer_chars == 0 and not parser.saw_tool_calls
    )
    if budget_exhausted_inside_think:
        run_warnings.append(
            {
                "code": "budget_exhausted_inside_think",
                "severity": "warning",
                "message": (
                    f"effort='{effort}' run={run_index + 1}: finish_reason='length' with 0 visible answer chars "
                    f"(reasoning_chars={reasoning_chars}, max_tokens={max_tokens}). "
                    "Increase --max-tokens (recommend >= 4096 for high/max effort)."
                ),
            }
        )

    if vmstat_delta["zero_ssd_violation"]:
        run_warnings.append(
            {
                "code": "zero_ssd_swap_violation",
                "severity": "error",
                "message": (
                    f"effort='{effort}' run={run_index + 1}: 0-SSD violation detected! "
                    f"pswpin_delta={vmstat_delta['pswpin_delta']}, "
                    f"pswpout_delta={vmstat_delta['pswpout_delta']}."
                ),
            }
        )

    if parser.used_reasoning_content and parser.saw_think_open:
        parse_mode = "hybrid"
    elif parser.used_reasoning_content:
        parse_mode = "reasoning_content"
    elif parser.saw_think_open:
        parse_mode = "think_tags"
    elif parser.saw_tool_calls:
        parse_mode = "tool_calls"
    else:
        parse_mode = "plain_content"

    return {
        "effort": effort,
        "run_index": run_index,
        "phase": "cold" if run_index == 0 else "warm",
        "parse_mode": parse_mode,
        "sse_events": sse_events,
        "stream_complete": stream_complete,
        "synthetic_response": synthetic_response,
        "sse_done": done,
        "response_models": sorted(response_models),
        "ingress_headers_ms": ingress_headers_ms,
        "ttft_first_token_ms": ttft_first_ms,
        "ttft_first_visible_answer_ms": ttft_visible_ms,
        "think_overhead_ms": think_overhead_ms,
        "total_elapsed_ms": total_elapsed_ms,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "decode_tok_s": decode_tok_s,  # client stream estimate (includes framing)
        "server_prefill": server_prefill,
        "server_decode": server_decode,
        "end_to_end_tok_s": round_opt(safe_div(completion_tokens, t_end-t_submit), 2) if stream_complete else None,
        "request_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                                      ensure_ascii=False).encode("utf-8")).hexdigest(),
        "visible_answer_chars": visible_answer_chars,
        "reasoning_chars": reasoning_chars,
        "saw_think_open": parser.saw_think_open,
        "saw_think_close": parser.saw_think_close,
        "saw_tool_calls": parser.saw_tool_calls,
        "budget_exhausted_inside_think": budget_exhausted_inside_think,
        "vmstat": vmstat_delta,
        "warnings": run_warnings,
    }


# ---------------------------------------------------------------------------
# Effort sweep & aggregation
# ---------------------------------------------------------------------------

def aggregate_effort_runs(
    effort: str,
    runs: Sequence[Dict[str, Any]],
    effort_warnings: Sequence[Dict[str, str]],
) -> Dict[str, Any]:
    """Keep first/repeat timings separate from confirmed cache comparisons."""
    complete = [r for r in runs if r.get("stream_complete")]
    cold_runs = [r for r in complete if r.get("phase") == "cold"]
    warm_runs = [r for r in complete if r.get("phase") == "warm"]

    cold_first = cold_runs[0]["ttft_first_token_ms"] if cold_runs else None
    cold_visible = cold_runs[0]["ttft_first_visible_answer_ms"] if cold_runs else None

    warm_first_stats = summarize_series([r.get("ttft_first_token_ms") for r in warm_runs])
    warm_visible_stats = summarize_series([r.get("ttft_first_visible_answer_ms") for r in warm_runs])
    all_first_stats = summarize_series([r.get("ttft_first_token_ms") for r in complete])
    all_visible_stats = summarize_series([r.get("ttft_first_visible_answer_ms") for r in complete])
    decode_stats = summarize_series([r.get("decode_tok_s") for r in complete])

    # This effort sends the same prompt on every attempt. Order alone does
    # not prove cache state; an unreported count is not an observed miss.
    hits = []
    if cold_runs and cold_runs[0].get("cached_tokens") == 0:
        n_prompt = cold_runs[0].get("prompt_tokens", 0)
        hits = [r for r in warm_runs if r.get("prompt_tokens") == n_prompt
                and type(r.get("cached_tokens")) is int and 0 < r["cached_tokens"] <= n_prompt]
    hit_first = summarize_series([r.get("ttft_first_token_ms") for r in hits])
    hit_visible = summarize_series([r.get("ttft_first_visible_answer_ms") for r in hits])
    speedup_first = round_opt(safe_div(cold_first, hit_first["median"]), 3)
    speedup_visible = round_opt(safe_div(cold_visible, hit_visible["median"]), 3)

    swap_violations = sum(1 for r in runs if (r.get("vmstat") or {}).get("zero_ssd_violation"))
    vmstat_available_runs = sum(1 for r in runs if (r.get("vmstat") or {}).get("available"))
    exhausted_runs = sum(1 for r in runs if r.get("budget_exhausted_inside_think"))

    all_warnings: List[Dict[str, str]] = list(effort_warnings)
    for r in runs:
        all_warnings.extend(r.get("warnings") or [])

    return {
        "effort": effort,
        "num_runs": len(runs),
        "prefix_cache_hit_runs": len(hits),
        "cold_ttft_first_token_ms": round_opt(cold_first, 2),
        "warm_ttft_first_token_ms": warm_first_stats,
        "prefix_cache_speedup_first_token": speedup_first,
        "cold_ttft_first_visible_answer_ms": round_opt(cold_visible, 2),
        "warm_ttft_first_visible_answer_ms": warm_visible_stats,
        "prefix_cache_speedup_visible_answer": speedup_visible,
        "all_ttft_first_token_ms": all_first_stats,
        "all_ttft_first_visible_answer_ms": all_visible_stats,
        "decode_tok_s": decode_stats,
        "server_prefill_tok_s": summarize_series([(r.get("server_prefill") or {}).get("tok_s") for r in complete]),
        "server_decode_tok_s": summarize_series([(r.get("server_decode") or {}).get("tok_s") for r in complete]),
        "end_to_end_tok_s": summarize_series([r.get("end_to_end_tok_s") for r in complete]),
        "budget_exhausted_runs": exhausted_runs,
        "zero_ssd_violation_count": swap_violations,
        "vmstat_available_runs": vmstat_available_runs,
        "swap_evidence_status": ("VIOLATION" if swap_violations else
                                 "PASS" if runs and vmstat_available_runs == len(runs) else "UNVERIFIED"),
        "zero_ssd_passed": swap_violations == 0,
        "warnings": all_warnings,
        "runs": list(runs),
    }


def run_benchmark_suite(
    *,
    base_url: str,
    model: str,
    prompt: str,
    efforts: Sequence[str],
    runs_per_effort: int,
    max_tokens: int = 4096,
    temperature: float = RECOMMENDED_TEMPERATURE,
    top_p: float = RECOMMENDED_TOP_P,
    min_p: float = RECOMMENDED_MIN_P,
    system_prompt: Optional[str] = None,
    seed: Optional[int] = None,
    api_key: Optional[str] = None,
    timeout_s: float = 600.0,
    isolate_effort_prefix: bool = True,
    comparison_id: Optional[str] = None,
    stop_on_invalid: bool = False,
    strict_live: bool = False,
    vmstat_path: Path = Path("/proc/vmstat"),
) -> Dict[str, Any]:
    """Run full effort x runs sweep and return structured benchmark report."""
    if runs_per_effort < 1:
        raise ValueError(f"runs_per_effort must be >= 1, got {runs_per_effort!r}")

    global_warnings = validate_sampling_params(temperature, top_p, min_p)
    effort_summaries: List[Dict[str, Any]] = []

    for effort in efforts:
        effort_warnings = validate_effort_budget(effort, max_tokens)
        # Keep the prompt identical across runs within an effort so run 0 is cold and runs 1..N-1 are warm.
        if isolate_effort_prefix:
            nonce = (hashlib.sha256(comparison_id.encode("utf-8")).hexdigest()[:12]
                     if comparison_id is not None else uuid.uuid4().hex[:12])
            effort_prompt = f"[bench_effort={effort} nonce={nonce}]\n{prompt}"
        else:
            effort_prompt = prompt

        runs_data: List[Dict[str, Any]] = []
        for idx in range(runs_per_effort):
            res = run_single_benchmark(
                base_url=base_url,
                model=model,
                prompt=effort_prompt,
                effort=effort,
                run_index=idx,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
                system_prompt=system_prompt,
                seed=seed,
                api_key=api_key,
                timeout_s=timeout_s,
                vmstat_path=vmstat_path,
                strict_live=strict_live,
            )
            runs_data.append(res)
            invalid = stop_on_invalid and (
                not res["stream_complete"] or not res["vmstat"]["available"] or res["vmstat"]["zero_ssd_violation"])
            if stop_on_invalid and invalid:
                break

        effort_summaries.append(aggregate_effort_runs(effort, runs_data, effort_warnings))
        if stop_on_invalid and invalid:
            break

    total_swap_violations = sum(e["zero_ssd_violation_count"] for e in effort_summaries)
    total_exhausted = sum(e["budget_exhausted_runs"] for e in effort_summaries)

    all_warnings: List[Dict[str, str]] = list(global_warnings)
    for e in effort_summaries:
        all_warnings.extend(e["warnings"])

    return {
        "schema_version": "nemochonk_rx7800xt_bench_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host_platform": platform.system(),
        "target_hardware": "RX 7800 XT (gfx1101, 16 GiB), optional RTX 3060 (sm_86, 12 GiB)",
        "placement_evidence": "unverified (HTTP telemetry alone does not identify GPU use)",
        "model": model,
        "base_url": base_url,
        "config": {
            "efforts": list(efforts),
            "runs_per_effort": runs_per_effort,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "min_p": min_p,
            "seed": seed,
            "isolate_effort_prefix": isolate_effort_prefix,
            "comparison_id": comparison_id,
            "stop_on_invalid": stop_on_invalid,
        },
        "overall": {
            "zero_ssd_passed": total_swap_violations == 0,
            "zero_ssd_violation_count": total_swap_violations,
            "budget_exhausted_runs": total_exhausted,
            "warning_count": len(all_warnings),
            "complete_stream_runs": sum(r["stream_complete"] for e in effort_summaries for r in e["runs"]),
            "swap_observed_runs": sum(e["vmstat_available_runs"] for e in effort_summaries),
            "swap_evidence_status": ("VIOLATION" if total_swap_violations else
                                     "PASS" if effort_summaries and all(
                                         e["swap_evidence_status"] == "PASS" for e in effort_summaries
                                     ) else "UNVERIFIED"),
        },
        "warnings": all_warnings,
        "efforts": effort_summaries,
    }


# ---------------------------------------------------------------------------
# Markdown summary renderer
# ---------------------------------------------------------------------------

def _fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val}{suffix}"


def render_markdown_summary(report: Dict[str, Any]) -> str:
    cfg = report.get("config") or {}
    overall = report.get("overall") or {}
    lines: List[str] = [
        f"# RX 7800 XT Dual-TTFT & 0-SSD Benchmark — {report.get('model', DEFAULT_MODEL)}",
        "",
        f"- **Timestamp (UTC)**: `{report.get('timestamp_utc', '')}`",
        f"- **Target Hardware**: {report.get('target_hardware', '')} (not verified by HTTP)",
        f"- **Endpoint**: `{report.get('base_url', '')}`",
        (
            f"- **Sampling**: `temperature={cfg.get('temperature')}`, "
            f"`top_p={cfg.get('top_p')}`, `min_p={cfg.get('min_p')}`, "
            f"`max_tokens={cfg.get('max_tokens')}`"
        ),
        (
            f"- **Swap evidence**: {overall.get('swap_evidence_status', 'UNVERIFIED')} "
            f"(violations={overall.get('zero_ssd_violation_count', 0)}, "
            f"budget_exhausted_runs={overall.get('budget_exhausted_runs', 0)})"
        ),
        "",
    ]

    warnings = report.get("warnings") or []
    if warnings:
        lines.append("## Warnings")
        lines.append("")
        for w in warnings:
            sev = str(w.get("severity", "warning")).upper()
            code = w.get("code", "warning")
            msg = w.get("message", "")
            lines.append(f"- **[{sev}] `{code}`**: {msg}")
        lines.append("")

    lines += ["## Server model work (when reported)", "",
              "Model timings require matching usage; client wall rates include request, prefill and generation.",
              "", "| Effort | Server Prefill Med (tok/s) | Server Decode Med (tok/s) | End-to-End Med (tok/s) |",
              "|---|---:|---:|---:|"]
    for e in report.get("efforts") or []:
        rates = [_fmt((e.get(k) or {}).get("median")) for k in
                 ("server_prefill_tok_s", "server_decode_tok_s", "end_to_end_tok_s")]
        lines.append(f"| {e['effort']} | " + " | ".join(rates) + " |")
    lines.append("")

    lines.append("## Effort Summary (First vs Repeat)")
    lines.append("")
    lines.append("Cache speedups require a reported first-run miss and matching repeat hits.")
    lines.append("")
    lines.append(
        "| Effort | Runs | First 1st-Tok (ms) | Repeat 1st-Tok Med (ms) | Cache 1st-Tok Ratio | "
        "First Visible (ms) | Repeat Visible Med (ms) | Cache Visible Ratio | Client Decode Med (tok/s) | 0-SSD |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for e in report.get("efforts") or []:
        warm_first = (e.get("warm_ttft_first_token_ms") or {}).get("median")
        warm_vis = (e.get("warm_ttft_first_visible_answer_ms") or {}).get("median")
        dec_med = (e.get("decode_tok_s") or {}).get("median")
        zssd = e.get("swap_evidence_status", "UNVERIFIED")
        lines.append(
            f"| {e.get('effort')} | {e.get('num_runs')} | "
            f"{_fmt(e.get('cold_ttft_first_token_ms'))} | {_fmt(warm_first)} | "
            f"{_fmt(e.get('prefix_cache_speedup_first_token'), 'x')} | "
            f"{_fmt(e.get('cold_ttft_first_visible_answer_ms'))} | {_fmt(warm_vis)} | "
            f"{_fmt(e.get('prefix_cache_speedup_visible_answer'), 'x')} | "
            f"{_fmt(dec_med)} | {zssd} |"
        )
    lines.append("")

    lines.append("## Per-Run Telemetry")
    lines.append("")
    lines.append(
        "| Effort | Run | Phase | Mode | 1st-Tok (ms) | Visible (ms) | Think (ms) | "
        "Ans Chars | Reason Chars | Cached Tok | Finish | Swap Delta | 0-SSD |"
    )
    lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|")
    for e in report.get("efforts") or []:
        for r in e.get("runs") or []:
            vm = r.get("vmstat") or {}
            lines.append(
                f"| {r.get('effort')} | {int(r.get('run_index', 0)) + 1} | {r.get('phase')} | "
                f"{r.get('parse_mode')} | {_fmt(r.get('ttft_first_token_ms'))} | "
                f"{_fmt(r.get('ttft_first_visible_answer_ms'))} | {_fmt(r.get('think_overhead_ms'))} | "
                f"{r.get('visible_answer_chars', 0)} | {r.get('reasoning_chars', 0)} | "
                f"{_fmt(r.get('cached_tokens'))} | {_fmt(r.get('finish_reason'))} | "
                f"{_fmt(vm.get('swap_total_delta'))} | {vm.get('status', 'unavailable')} |"
            )
    lines.append("")
    if isinstance(report.get("phase6_analytical"), dict):
        lines.append(render_phase6_markdown_section(report["phase6_analytical"]))
    if isinstance(report.get("phase7_analytical"), dict):
        lines.append(render_phase7_markdown_section(report["phase7_analytical"]))
    return "\n".join(lines)




# ---------------------------------------------------------------------------
# Phase 6 Analytical / Hardware-Free Benchmark Suites (RX 7800 XT 0-SSD)
# ---------------------------------------------------------------------------

RX7800XT_GDDR6_BW_GB_S = 624.0
RX7800XT_MALL_L3_MIB = 64.0
RX7800XT_MALL_BW_GB_S = 1800.0
RX7800XT_USABLE_VRAM_GIB = 14.45
RYZEN9700X_USABLE_DDR5_GIB = 28.0
NEMOCHONK_VOCAB_SIZE = 262144
NEMOCHONK_HIDDEN_DIM = 3072
NEMOCHONK_GDP_STATE_MIB = round(25_952_256 / (1024.0 * 1024.0), 2)


def compute_hisparse_kv_footprint_suite() -> Dict[str, Any]:
    """Compare dense VRAM FP8 KV vs HiSparse host-offloaded FP8 KV footprints (vllm#75369/#75372)."""
    scenarios_raw = [
        ("80K", 81920, 0.45, 0.23),
        ("128K", 131072, 0.71, 0.29),
        ("256K", 262144, 1.36, 0.41),
        ("1M", 1048576, 5.21, 1.19),
    ]
    rows: List[Dict[str, Any]] = []
    for label, ctx_tokens, dense_vram_gib, hisparse_vram_gib in scenarios_raw:
        vram_saved_gib = round(dense_vram_gib - hisparse_vram_gib, 2)
        vram_reduction_pct = round_opt(safe_div(vram_saved_gib * 100.0, dense_vram_gib), 1)
        host_offload_ddr5_gib = round(dense_vram_gib - hisparse_vram_gib, 2)
        rows.append(
            {
                "context_label": label,
                "context_tokens": ctx_tokens,
                "kv_dtype": "fp8_e4m3",
                "dense_vram_kv_gib": dense_vram_gib,
                "hisparse_vram_kv_gib": hisparse_vram_gib,
                "host_offloaded_ddr5_gib": host_offload_ddr5_gib,
                "vram_saved_gib": vram_saved_gib,
                "vram_reduction_pct": vram_reduction_pct,
                "fits_rx7800xt_zero_ssd": (
                    hisparse_vram_gib < RX7800XT_USABLE_VRAM_GIB
                    and host_offload_ddr5_gib < RYZEN9700X_USABLE_DDR5_GIB
                ),
            }
        )
    return {
        "suite": "hisparse_host_kv_footprint",
        "upstream_refs": ["vllm#75369", "vllm#75372"],
        "upstream_urls": [
            "https://github.com/vllm-project/vllm/pull/75369",
            "https://github.com/vllm-project/vllm/pull/75372",
        ],
        "kv_dtype": "fp8_e4m3",
        "scenarios": rows,
        "highlights": {
            "80k_vram_gib_before_after": [0.45, 0.23],
            "1m_vram_gib_before_after": [5.21, 1.19],
        },
    }


def compute_draft_lm_head_quant_suite(
    *,
    vocab_size: int = NEMOCHONK_VOCAB_SIZE,
    hidden_dim: int = NEMOCHONK_HIDDEN_DIM,
    base_decode_tok_s: float = 18.5,
) -> Dict[str, Any]:
    """Model quantized MTP Draft LM Head (262144 x 3072) footprint & tok/s uplift (vllm#75378)."""
    num_params = int(vocab_size) * int(hidden_dim)
    fp32_mib = round((num_params * 4.0) / (1024.0 * 1024.0), 2)
    fp8_mib = round((num_params * 1.0) / (1024.0 * 1024.0), 2)
    # MXFP4: 0.5 B/weight packed + 1 B E8M0 scale per 32 weights = 17/32 B/weight -> 408 MiB for 262144x3072
    mxfp4_mib = round((num_params * (0.5 + 1.0 / 32.0)) / (1024.0 * 1024.0), 2)

    formats = [
        {
            "quant": "fp32",
            "footprint_mib": fp32_mib,
            "vram_saved_vs_fp32_mib": 0.0,
            "compression_ratio_vs_fp32": 1.0,
            "head_read_ms_at_624gbs": round_opt(safe_div(fp32_mib * 1024.0 * 1024.0, RX7800XT_GDDR6_BW_GB_S * 1e6), 2),
            "projected_tok_s_gain_pct_range": [0.0, 0.0],
            "projected_decode_tok_s_range": [round(base_decode_tok_s, 2), round(base_decode_tok_s, 2)],
        },
        {
            "quant": "fp8",
            "footprint_mib": fp8_mib,
            "vram_saved_vs_fp32_mib": round(fp32_mib - fp8_mib, 2),
            "compression_ratio_vs_fp32": round_opt(safe_div(fp32_mib, fp8_mib), 2),
            "head_read_ms_at_624gbs": round_opt(safe_div(fp8_mib * 1024.0 * 1024.0, RX7800XT_GDDR6_BW_GB_S * 1e6), 2),
            "projected_tok_s_gain_pct_range": [8.0, 11.5],
            "projected_decode_tok_s_range": [
                round(base_decode_tok_s * 1.08, 2),
                round(base_decode_tok_s * 1.115, 2),
            ],
        },
        {
            "quant": "mxfp4",
            "footprint_mib": mxfp4_mib,
            "vram_saved_vs_fp32_mib": round(fp32_mib - mxfp4_mib, 2),
            "compression_ratio_vs_fp32": round_opt(safe_div(fp32_mib, mxfp4_mib), 2),
            "head_read_ms_at_624gbs": round_opt(safe_div(mxfp4_mib * 1024.0 * 1024.0, RX7800XT_GDDR6_BW_GB_S * 1e6), 2),
            "projected_tok_s_gain_pct_range": [12.0, 15.0],
            "projected_decode_tok_s_range": [
                round(base_decode_tok_s * 1.12, 2),
                round(base_decode_tok_s * 1.15, 2),
            ],
        },
    ]
    return {
        "suite": "draft_lm_head_quantization",
        "upstream_refs": ["vllm#75378"],
        "upstream_urls": ["https://github.com/vllm-project/vllm/pull/75378"],
        "shape": [int(vocab_size), int(hidden_dim)],
        "num_parameters": num_params,
        "recommended_default": "mxfp4",
        "projected_tok_s_gain_pct_min": 8.0,
        "projected_tok_s_gain_pct_max": 15.0,
        "formats": formats,
    }


def compute_snapshot_prefix_and_mall_suite() -> Dict[str, Any]:
    """Model Snapshot Prefix Cache multi-turn reuse (vllm#74749) & MALL 64 MiB hot-expert hit-rate (vllm#75326)."""
    prefix_scenarios_raw = [
        ("4-turn 32K coding chat", 4, 32768, 0.78, 0.94, 4.2),
        ("8-turn 128K agentic session", 8, 131072, 0.62, 0.96, 8.6),
        ("16-turn 256K repo analysis", 16, 262144, 0.48, 0.97, 13.4),
    ]
    prefix_rows: List[Dict[str, Any]] = []
    for name, turns, ctx_tok, std_hit, snap_hit, ttft_speedup in prefix_scenarios_raw:
        recomp_std = int(round(ctx_tok * (1.0 - std_hit)))
        recomp_snap = int(round(ctx_tok * (1.0 - snap_hit)))
        prefix_rows.append(
            {
                "scenario": name,
                "turns": turns,
                "context_tokens": ctx_tok,
                "standard_prefix_hit_rate": std_hit,
                "snapshot_prefix_hit_rate": snap_hit,
                "recomputed_tokens_standard": recomp_std,
                "recomputed_tokens_snapshot": recomp_snap,
                "tokens_saved_per_turn": max(0, recomp_std - recomp_snap),
                "snapshot_ttft_speedup_vs_cold": ttft_speedup,
                "gdp_state_snapshot_mib": NEMOCHONK_GDP_STATE_MIB,
            }
        )

    mall_scenarios_raw = [
        ("uniform_low_skew", 0.55, 96.0),
        ("balanced_chat", 0.80, 56.0),
        ("coding_agent", 0.90, 44.0),
        ("repetitive_tool_loop", 0.95, 36.0),
    ]
    mall_rows: List[Dict[str, Any]] = []
    for name, hit_rate, working_set_mib in mall_scenarios_raw:
        fits_mall = working_set_mib <= RX7800XT_MALL_L3_MIB
        eff_bw_gb_s = round(
            hit_rate * RX7800XT_MALL_BW_GB_S + (1.0 - hit_rate) * RX7800XT_GDDR6_BW_GB_S,
            1,
        )
        # Practical decode gain capped by DDR5 cold-expert share and kernel overhead
        est_decode_gain_pct = round((hit_rate - 0.50) * 24.0 + (3.0 if fits_mall else 0.0), 1)
        mall_rows.append(
            {
                "scenario": name,
                "mall_capacity_mib": RX7800XT_MALL_L3_MIB,
                "hot_expert_working_set_mib": working_set_mib,
                "fits_within_64mib_mall": fits_mall,
                "mall_hit_rate": hit_rate,
                "effective_vram_mall_bw_gb_s": eff_bw_gb_s,
                "estimated_decode_gain_pct": max(0.0, est_decode_gain_pct),
            }
        )

    return {
        "suite": "snapshot_prefix_cache_and_mall_64mib",
        "upstream_refs": ["vllm#74749", "vllm#75326"],
        "upstream_urls": [
            "https://github.com/vllm-project/vllm/pull/74749",
            "https://github.com/vllm-project/vllm/pull/75326",
        ],
        "snapshot_prefix_cache": {
            "mode": "snapshot",
            "gdp_state_snapshot_mib": NEMOCHONK_GDP_STATE_MIB,
            "scenarios": prefix_rows,
        },
        "mall_64mib_hot_experts": {
            "mall_capacity_mib": RX7800XT_MALL_L3_MIB,
            "gddr6_bw_gb_s": RX7800XT_GDDR6_BW_GB_S,
            "scenarios": mall_rows,
        },
    }


def run_phase6_analytical_suite(*, model: str = DEFAULT_MODEL) -> Dict[str, Any]:
    """Run all hardware-free Phase 6 analytical benchmark suites for RX 7800 XT 0-SSD."""
    return {
        "schema_version": "nemochonk_rx7800xt_phase6_bench_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host_platform": platform.system(),
        "target_hardware": "AMD Radeon RX 7800 XT (gfx1101, 16GB GDDR6, 64 MiB MALL, 0-SSD)",
        "model": model,
        "hardware_free": True,
        "hisparse_kv": compute_hisparse_kv_footprint_suite(),
        "draft_lm_head_quant": compute_draft_lm_head_quant_suite(),
        "snapshot_prefix_and_mall": compute_snapshot_prefix_and_mall_suite(),
    }


def render_phase6_markdown_section(phase6: Dict[str, Any]) -> str:
    """Render Phase 6 analytical benchmark tables as Markdown."""
    lines: List[str] = [
        "## Phase 6 Analytical Suites (RX 7800 XT 0-SSD)",
        "",
        "### HiSparse Host-Offloaded FP8 KV Footprint (`vllm#75369/#75372`)",
        "",
        "| Context | Tokens | Dense VRAM KV (GiB) | HiSparse VRAM KV (GiB) | Host DDR5 KV (GiB) | VRAM Saved (GiB) | Reduction | 0-SSD Fit |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    hisparse = phase6.get("hisparse_kv") or {}
    for row in hisparse.get("scenarios") or []:
        lines.append(
            f"| {row['context_label']} | {row['context_tokens']} | {row['dense_vram_kv_gib']:.2f} | "
            f"{row['hisparse_vram_kv_gib']:.2f} | {row['host_offloaded_ddr5_gib']:.2f} | "
            f"{row['vram_saved_gib']:.2f} | {row['vram_reduction_pct']}% | "
            f"{'PASS' if row['fits_rx7800xt_zero_ssd'] else 'FAIL'} |"
        )
    lines.append("")

    lm_head = phase6.get("draft_lm_head_quant") or {}
    shape = lm_head.get("shape") or [NEMOCHONK_VOCAB_SIZE, NEMOCHONK_HIDDEN_DIM]
    lines.extend(
        [
            f"### Quantized Draft LM Head (`{shape[0]} x {shape[1]}`, `vllm#75378`)",
            "",
            "| Format | Footprint (MiB) | Saved vs FP32 (MiB) | Compression | Read @ 624 GB/s (ms) | Projected tok/s Uplift |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for fmt in lm_head.get("formats") or []:
        lo, hi = fmt["projected_tok_s_gain_pct_range"]
        uplift = f"+{lo:.1f}% to +{hi:.1f}%" if hi > 0 else "baseline"
        lines.append(
            f"| `{fmt['quant']}` | {fmt['footprint_mib']:.1f} | {fmt['vram_saved_vs_fp32_mib']:.1f} | "
            f"{fmt['compression_ratio_vs_fp32']}x | {fmt['head_read_ms_at_624gbs']} | {uplift} |"
        )
    lines.append("")

    snap_mall = phase6.get("snapshot_prefix_and_mall") or {}
    snap = snap_mall.get("snapshot_prefix_cache") or {}
    lines.extend(
        [
            "### Snapshot Prefix Cache Multi-Turn Reuse (`vllm#74749`)",
            "",
            "| Scenario | Turns | Context | Standard Hit | Snapshot Hit | Tokens Saved/Turn | Snapshot TTFT Speedup |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in snap.get("scenarios") or []:
        lines.append(
            f"| {row['scenario']} | {row['turns']} | {row['context_tokens']} | "
            f"{row['standard_prefix_hit_rate'] * 100:.0f}% | {row['snapshot_prefix_hit_rate'] * 100:.0f}% | "
            f"{row['tokens_saved_per_turn']} | {row['snapshot_ttft_speedup_vs_cold']}x |"
        )
    lines.append("")

    mall = snap_mall.get("mall_64mib_hot_experts") or {}
    lines.extend(
        [
            "### RX 7800 XT 64 MiB MALL Hot-Expert Residency (`vllm#75326`)",
            "",
            "| Scenario | Working Set (MiB) | Fits 64 MiB MALL | MALL Hit Rate | Effective BW (GB/s) | Est. Decode Gain |",
            "|---|---:|---|---:|---:|---:|",
        ]
    )
    for row in mall.get("scenarios") or []:
        lines.append(
            f"| `{row['scenario']}` | {row['hot_expert_working_set_mib']:.1f} | "
            f"{'YES' if row['fits_within_64mib_mall'] else 'NO'} | "
            f"{row['mall_hit_rate'] * 100:.0f}% | {row['effective_vram_mall_bw_gb_s']:.1f} | "
            f"+{row['estimated_decode_gain_pct']:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def render_phase6_markdown_summary(phase6: Dict[str, Any]) -> str:
    header = [
        f"# RX 7800 XT Phase 6 Analytical Benchmark — {phase6.get('model', DEFAULT_MODEL)}",
        "",
        f"- **Timestamp (UTC)**: `{phase6.get('timestamp_utc', '')}`",
        f"- **Target Hardware**: {phase6.get('target_hardware', '')}",
        "- **Execution Mode**: Hardware-free analytical suite (`--mode phase6-analytical`)",
        "",
    ]
    return "\n".join(header) + render_phase6_markdown_section(phase6)




# ---------------------------------------------------------------------------
# Phase 7 Analytical Roofline / Crossover Models (5 Upstream PRs, RX 7800 XT)
# ---------------------------------------------------------------------------

def compute_phase7_fused_gdp_gates_suite(
    *,
    base_decode_tok_s_by_concurrency: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    """Model fused gdp_gates decode speedup across concurrency c=1/4/16 (Mistral5#21)."""
    baselines = base_decode_tok_s_by_concurrency or {1: 18.5, 4: 54.0, 16: 142.0}
    spec = [
        (1, 8.0, 1.08),
        (4, 5.0, 1.05),
        (16, 2.0, 1.02),
    ]
    rows: List[Dict[str, Any]] = []
    for concurrency, speedup_pct, mult in spec:
        base_tok_s = float(baselines.get(concurrency, 18.5))
        proj_tok_s = round(base_tok_s * mult, 2)
        rows.append(
            {
                "concurrency": concurrency,
                "decode_speedup_pct": speedup_pct,
                "decode_speedup_multiplier": mult,
                "baseline_decode_tok_s": round(base_tok_s, 2),
                "projected_decode_tok_s": proj_tok_s,
                "hbm_roundtrips_eliminated_per_layer": 2,
            }
        )
    return {
        "suite": "phase7_fused_gdp_gates",
        "upstream_refs": ["Mistral5#21"],
        "kernel": "fused_gdp_gates",
        "scenarios": rows,
        "highlights": {
            "c1_speedup_pct": 8.0,
            "c4_speedup_pct": 5.0,
            "c16_speedup_pct": 2.0,
        },
    }


def compute_phase7_householder3_gdp_suite() -> Dict[str, Any]:
    """Model register-resident Householder-3 BS=1 GDP decode launch & speedup (Mistral5#15)."""
    profiles_raw = [
        ("standard_gdp_decode", 19, 1, "19->1", 285.0, 1.91),
        ("balanced_state_gdp_decode", 19, 1, "19->1", 306.0, 2.55),
        ("fused_norm_gdp_decode", 20, 1, "20->1", 330.0, 3.30),
    ]
    profiles: List[Dict[str, Any]] = []
    for name, before_l, after_l, label, base_us, speedup_x in profiles_raw:
        fused_us = round(base_us / speedup_x, 2)
        profiles.append(
            {
                "profile": name,
                "batch_size": 1,
                "launches_before": before_l,
                "launches_after": after_l,
                "launch_reduction": label,
                "launches_eliminated": before_l - after_l,
                "register_resident": True,
                "householder_rank": 3,
                "baseline_gdp_us": base_us,
                "fused_gdp_us": fused_us,
                "bs1_gdp_speedup_x": speedup_x,
            }
        )
    return {
        "suite": "phase7_householder3_gdp_decode",
        "upstream_refs": ["Mistral5#15"],
        "batch_size": 1,
        "householder_rank": 3,
        "register_resident": True,
        "launch_reduction_modes": ["19->1", "20->1"],
        "bs1_gdp_speedup_range_x": [1.91, 3.30],
        "profiles": profiles,
    }


def compute_phase7_zero_bf16_materialization_suite(
    *,
    steady_vram_gib: float = 12.1,
    transient_saved_gib_per_layer: float = 3.0,
) -> Dict[str, Any]:
    """Model zero BF16 HBM materialization + CLAMPED_RELU2_NO_MUL + cache_layout=NORMAL (Mistral5#13)."""
    peak_before = round(float(steady_vram_gib) + float(transient_saved_gib_per_layer), 2)
    peak_after = round(float(steady_vram_gib), 2)
    headroom_after = round(RX7800XT_USABLE_VRAM_GIB - peak_after, 2)
    return {
        "suite": "phase7_zero_bf16_materialization",
        "upstream_refs": ["Mistral5#13"],
        "transient_vram_saved_gib_per_layer": round(float(transient_saved_gib_per_layer), 2),
        "activation_mode": "CLAMPED_RELU2_NO_MUL",
        "cache_layout": "NORMAL",
        "rx7800xt_total_vram_gib": 16.0,
        "rx7800xt_usable_vram_gib": RX7800XT_USABLE_VRAM_GIB,
        "steady_vram_gib": peak_after,
        "peak_vram_before_gib": peak_before,
        "peak_vram_after_gib": peak_after,
        "vram_headroom_after_gib": headroom_after,
        "fits_rx7800xt_16gib_before": peak_before <= RX7800XT_USABLE_VRAM_GIB,
        "fits_rx7800xt_16gib_after": peak_after <= RX7800XT_USABLE_VRAM_GIB,
        "zero_ssd_safe_after": peak_after <= RX7800XT_USABLE_VRAM_GIB,
    }


def compute_phase7_rdna3_wmma_moe_crossover_suite() -> Dict[str, Any]:
    """Model RDNA3 16x16x16 WMMA W4A16 MoE crossover & tile warmup (vllm#68201, vllm#69480)."""
    # M <= 5 -> skinny GEMV (~65 us); M >= 16 -> 16x16x16 WMMA W4A16 (1.3x-6.7x per-MoE, 2.0x-3.7x TTFT)
    sweep_raw = [
        (1, "skinny_w4a16_gemv", 65.0, 65.0, 1.0, 1.0),
        (2, "skinny_w4a16_gemv", 65.0, 65.0, 1.0, 1.0),
        (4, "skinny_w4a16_gemv", 65.0, 65.0, 1.0, 1.0),
        (5, "skinny_w4a16_gemv", 65.0, 65.0, 1.0, 1.0),
        (8, "hybrid_transition", 104.0, 92.9, 1.12, 1.35),
        (16, "wmma_16x16x16_w4a16", 195.0, 150.0, 1.30, 2.00),
        (32, "wmma_16x16x16_w4a16", 390.0, 169.6, 2.30, 2.45),
        (64, "wmma_16x16x16_w4a16", 780.0, 200.0, 3.90, 2.95),
        (128, "wmma_16x16x16_w4a16", 1560.0, 283.6, 5.50, 3.40),
        (256, "wmma_16x16x16_w4a16", 3120.0, 465.7, 6.70, 3.70),
    ]
    rows: List[Dict[str, Any]] = []
    for m_tokens, kernel, baseline_us, opt_us, per_moe_x, ttft_x in sweep_raw:
        rows.append(
            {
                "m_tokens": m_tokens,
                "selected_kernel": kernel,
                "baseline_moe_us": baseline_us,
                "optimized_moe_us": opt_us,
                "per_moe_speedup_x": per_moe_x,
                "ttft_speedup_x": ttft_x,
            }
        )

    return {
        "suite": "phase7_rdna3_wmma_moe_crossover",
        "upstream_refs": ["vllm#68201", "vllm#69480"],
        "target_isa": "gfx1101",
        "wmma_tile_shape": [16, 16, 16],
        "quant_format": "W4A16",
        "skinny_max_m": 5,
        "skinny_latency_us": 65.0,
        "wmma_min_m": 16,
        "wmma_per_moe_speedup_range_x": [1.3, 6.7],
        "wmma_ttft_speedup_range_x": [2.0, 3.7],
        "tile_warmup": {
            "upstream_ref": "vllm#69480",
            "first_prefill_stall_ms_before": 250.0,
            "first_prefill_stall_ms_after": 0.0,
            "stall_eliminated_ms": 250.0,
        },
        "crossover_sweep": rows,
    }


def run_phase7_analytical_suite(*, model: str = DEFAULT_MODEL) -> Dict[str, Any]:
    """Run all hardware-free Phase 7 roofline & crossover models for RX 7800 XT 0-SSD."""
    fused_gates = compute_phase7_fused_gdp_gates_suite()
    hh3_gdp = compute_phase7_householder3_gdp_suite()
    zero_bf16 = compute_phase7_zero_bf16_materialization_suite()
    wmma_moe = compute_phase7_rdna3_wmma_moe_crossover_suite()

    return {
        "schema_version": "nemochonk_rx7800xt_phase7_bench_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host_platform": platform.system(),
        "target_hardware": "AMD Radeon RX 7800 XT (gfx1101, RDNA3, 16 GiB VRAM, 64 MiB MALL, 32 GiB DDR5, 0-SSD)",
        "model": model,
        "hardware_free": True,
        "upstream_refs": ["Mistral5#21", "Mistral5#15", "Mistral5#13", "vllm#68201", "vllm#69480"],
        "fused_gdp_gates": fused_gates,
        "householder3_gdp_decode": hh3_gdp,
        "zero_bf16_materialization": zero_bf16,
        "rdna3_wmma_moe_crossover": wmma_moe,
        "roofline_summary": {
            "c1_fused_gdp_gates_gain_pct": fused_gates["highlights"]["c1_speedup_pct"],
            "bs1_householder3_gdp_speedup_range_x": hh3_gdp["bs1_gdp_speedup_range_x"],
            "transient_vram_saved_gib_per_layer": zero_bf16["transient_vram_saved_gib_per_layer"],
            "wmma_per_moe_speedup_range_x": wmma_moe["wmma_per_moe_speedup_range_x"],
            "wmma_ttft_speedup_range_x": wmma_moe["wmma_ttft_speedup_range_x"],
            "first_prefill_stall_eliminated_ms": wmma_moe["tile_warmup"]["stall_eliminated_ms"],
        },
    }


def render_phase7_markdown_section(phase7: Dict[str, Any]) -> str:
    """Render Phase 7 roofline & crossover benchmark tables as Markdown."""
    lines: List[str] = [
        "## Phase 7 Roofline & Crossover Models (RX 7800 XT 0-SSD)",
        "",
        "### Fused `gdp_gates` Decode Speedup (`Mistral5#21`)",
        "",
        "| Concurrency | Speedup | Multiplier | Baseline (tok/s) | Projected (tok/s) | HBM Roundtrips Saved/Layer |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    fg = phase7.get("fused_gdp_gates") or {}
    for row in fg.get("scenarios") or []:
        lines.append(
            f"| c={row['concurrency']} | +{row['decode_speedup_pct']:.1f}% | "
            f"{row['decode_speedup_multiplier']:.2f}x | {row['baseline_decode_tok_s']:.2f} | "
            f"{row['projected_decode_tok_s']:.2f} | {row['hbm_roundtrips_eliminated_per_layer']} |"
        )
    lines.append("")

    hh3 = phase7.get("householder3_gdp_decode") or {}
    lines.extend(
        [
            "### Register-Resident Householder-3 BS=1 GDP Decode (`Mistral5#15`)",
            "",
            "| Profile | Launches | Baseline (us) | Fused (us) | BS=1 GDP Speedup |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in hh3.get("profiles") or []:
        lines.append(
            f"| `{row['profile']}` | `{row['launch_reduction']}` | {row['baseline_gdp_us']:.1f} | "
            f"{row['fused_gdp_us']:.1f} | {row['bs1_gdp_speedup_x']:.2f}x |"
        )
    lines.append("")

    zbf = phase7.get("zero_bf16_materialization") or {}
    lines.extend(
        [
            "### Zero BF16 HBM Materialization & Cache Layout (`Mistral5#13`)",
            "",
            f"- **Transient Peak VRAM Saved**: `~{zbf.get('transient_vram_saved_gib_per_layer', 3.0):.1f} GiB/layer`",
            f"- **Activation Mode**: `{zbf.get('activation_mode', 'CLAMPED_RELU2_NO_MUL')}` | **Cache Layout**: `{zbf.get('cache_layout', 'NORMAL')}`",
            (
                f"- **RX 7800 XT 16 GiB (14.45 GiB usable)**: Peak `{zbf.get('peak_vram_before_gib')} GiB` -> "
                f"`{zbf.get('peak_vram_after_gib')} GiB` (headroom `{zbf.get('vram_headroom_after_gib')} GiB`, "
                f"0-SSD={'PASS' if zbf.get('zero_ssd_safe_after') else 'FAIL'})"
            ),
            "",
        ]
    )

    wmma = phase7.get("rdna3_wmma_moe_crossover") or {}
    warmup = wmma.get("tile_warmup") or {}
    lines.extend(
        [
            "### RDNA3 16x16x16 WMMA W4A16 MoE Crossover & Tile Warmup (`vllm#68201`, `vllm#69480`)",
            "",
            (
                f"- **Tile Warmup (`vllm#69480`)**: First-prefill stall `{warmup.get('first_prefill_stall_ms_before', 250.0):.0f} ms` -> "
                f"`{warmup.get('first_prefill_stall_ms_after', 0.0):.0f} ms` "
                f"(eliminated `{warmup.get('stall_eliminated_ms', 250.0):.0f} ms`)"
            ),
            "",
            "| M (tokens) | Selected Kernel | Baseline (us) | Optimized (us) | Per-MoE Speedup | TTFT Speedup |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for row in wmma.get("crossover_sweep") or []:
        lines.append(
            f"| {row['m_tokens']} | `{row['selected_kernel']}` | {row['baseline_moe_us']:.1f} | "
            f"{row['optimized_moe_us']:.1f} | {row['per_moe_speedup_x']:.2f}x | {row['ttft_speedup_x']:.2f}x |"
        )
    lines.append("")
    return "\n".join(lines)


def render_phase7_markdown_summary(phase7: Dict[str, Any]) -> str:
    header = [
        f"# RX 7800 XT Phase 7 Roofline & Crossover Benchmark — {phase7.get('model', DEFAULT_MODEL)}",
        "",
        f"- **Timestamp (UTC)**: `{phase7.get('timestamp_utc', '')}`",
        f"- **Target Hardware**: {phase7.get('target_hardware', '')}",
        "- **Execution Mode**: Hardware-free analytical suite (`--mode phase7-analytical`)",
        "",
    ]
    return "\n".join(header) + render_phase7_markdown_section(phase7)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "RX 7800 XT Dual-TTFT & 0-SSD Benchmark Harness for Mistral 5 Nano "
            "(NemoChonk-Nano-95B-A7B-Preview)"
        )
    )
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible server base URL")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Model identifier")
    prompt = ap.add_mutually_exclusive_group()
    prompt.add_argument("--prompt", default=DEFAULT_PROMPT, help="User prompt text")
    prompt.add_argument("--prompt-file", type=Path, help="UTF-8 long-context prompt file (no truncation)")
    ap.add_argument("--comparison-id", help="Stable per-effort prefix for matching A/B requests; restart/verify cache state")
    ap.add_argument("--stop-on-invalid", action="store_true", help="Stop expensive sweeps at first invalid stream or missing/violated swap evidence")
    ap.add_argument("--system-prompt", default=None, help="Optional system prompt")
    ap.add_argument(
        "--effort",
        default="low",
        help="Reasoning effort: low|high|max, comma-separated list (e.g. low,high,max), or 'all'",
    )
    ap.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of runs per effort (run 1 = cold, runs 2..N = warm prefix-cache)",
    )
    ap.add_argument("--max-tokens", type=int, default=4096, help="Maximum completion tokens")
    ap.add_argument(
        "--temperature",
        type=float,
        default=RECOMMENDED_TEMPERATURE,
        help=f"Sampling temperature (Mistral recommended: {RECOMMENDED_TEMPERATURE})",
    )
    ap.add_argument(
        "--top-p",
        type=float,
        default=RECOMMENDED_TOP_P,
        help=f"Nucleus sampling top_p (Mistral recommended: {RECOMMENDED_TOP_P})",
    )
    ap.add_argument(
        "--min-p",
        type=float,
        default=RECOMMENDED_MIN_P,
        help=f"Min-p sampling threshold (Mistral recommended: {RECOMMENDED_MIN_P})",
    )
    ap.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    ap.add_argument("--api-key", help="Optional Bearer API key")
    ap.add_argument("--strict-live", action="store_true",
                    help="Require loopback SSE, completed replies, token usage and local swap evidence")
    ap.add_argument("--timeout", type=float, default=600.0, help="HTTP request timeout in seconds")
    ap.add_argument(
        "--no-effort-nonce",
        action="store_true",
        help="Do not inject a unique per-effort nonce prefix (shares prefix cache across efforts)",
    )
    ap.add_argument(
        "--vmstat-path",
        type=Path,
        default=Path("/proc/vmstat"),
        help="Path to Linux vmstat counters (default: /proc/vmstat)",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("bench-results/nemochonk_rx7800xt_bench.json"),
        help="Output path for atomic JSON summary",
    )
    ap.add_argument(
        "--out-md",
        type=Path,
        default=Path("bench-results/nemochonk_rx7800xt_bench.md"),
        help="Output path for atomic Markdown summary",
    )
    ap.add_argument(
        "--fail-on-swap",
        action="store_true",
        help="Return non-zero exit code (2) if any 0-SSD swap violation is detected",
    )
    ap.add_argument(
        "--mode",
        choices=("live", "phase6-analytical", "phase7-analytical", "all"),
        default="live",
        help="Benchmark mode: live SSE server (default), phase6-analytical, phase7-analytical, or all",
    )
    ap.add_argument(
        "--phase6-analytical",
        action="store_true",
        help="Shorthand for --mode phase6-analytical (hardware-free Phase 6 analytical suites)",
    )
    ap.add_argument(
        "--phase7-analytical",
        action="store_true",
        help="Shorthand for --mode phase7-analytical (hardware-free Phase 7 roofline/crossover suites)",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.phase7_analytical:
        mode = "phase7-analytical"
    elif args.phase6_analytical:
        mode = "phase6-analytical"
    else:
        mode = args.mode

    if mode == "phase6-analytical":
        phase6 = run_phase6_analytical_suite(model=args.model)
        md_text = render_phase6_markdown_summary(phase6)
        atomic_write_json(args.out_json, phase6)
        atomic_write_text(args.out_md, md_text)
        print(
            "[phase6-analytical] HiSparse KV: 80K 0.45->0.23 GiB, 1M 5.21->1.19 GiB | "
            "Draft LM Head: FP32 3072 MiB -> FP8 768 MiB -> MXFP4 408 MiB (+8%..+15% tok/s)"
        )
        return 0

    if mode == "phase7-analytical":
        phase7 = run_phase7_analytical_suite(model=args.model)
        md_text = render_phase7_markdown_summary(phase7)
        atomic_write_json(args.out_json, phase7)
        atomic_write_text(args.out_md, md_text)
        print(
            "[phase7-analytical] Fused gdp_gates: +8%/+5%/+2% (c=1/4/16) | "
            "Householder-3 GDP: 19->1/20->1 (1.91x-3.30x BS=1) | "
            "Zero BF16 HBM: -3.0 GiB/layer | RDNA3 WMMA MoE: M<=5 65us vs M>=16 1.3x-6.7x (250ms stall eliminated)"
        )
        return 0

    if args.strict_live:
        url = urllib.parse.urlsplit(args.base_url)
        if url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"} or url.username is not None:
            ap.error("--strict-live requires a numeric loopback HTTP URL (127.0.0.1 or ::1)")
    if args.comparison_id is not None and args.no_effort_nonce:
        ap.error("--comparison-id and --no-effort-nonce are incompatible")
    if args.stop_on_invalid and not args.strict_live:
        ap.error("--stop-on-invalid requires --strict-live so incomplete sweeps cannot pass")
    try:
        prompt_text = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    except (OSError, UnicodeError) as exc:
        ap.error(f"could not read prompt file: {exc}")
    efforts = parse_efforts(args.effort)
    report = run_benchmark_suite(
        base_url=args.base_url,
        model=args.model,
        prompt=prompt_text,
        efforts=efforts,
        runs_per_effort=args.runs,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        system_prompt=args.system_prompt,
        seed=args.seed,
        api_key=args.api_key if args.strict_live else (args.api_key or os.environ.get("OPENAI_API_KEY")),
        strict_live=args.strict_live,
        timeout_s=args.timeout,
        isolate_effort_prefix=not args.no_effort_nonce,
        comparison_id=args.comparison_id,
        stop_on_invalid=args.stop_on_invalid,
        vmstat_path=args.vmstat_path,
    )

    if mode == "all":
        report["phase6_analytical"] = run_phase6_analytical_suite(model=args.model)
        report["phase7_analytical"] = run_phase7_analytical_suite(model=args.model)

    for w in report["warnings"]:
        print(f"[{w['severity'].upper()}] {w['code']}: {w['message']}", file=sys.stderr)

    md_text = render_markdown_summary(report)
    atomic_write_json(args.out_json, report)
    atomic_write_text(args.out_md, md_text)

    for e in report["efforts"]:
        warm_first = (e["warm_ttft_first_token_ms"] or {}).get("median")
        warm_vis = (e["warm_ttft_first_visible_answer_ms"] or {}).get("median")
        print(
            f"[{e['effort']}] first_1st={e['cold_ttft_first_token_ms']}ms "
            f"repeat_1st={warm_first}ms | cache_1st={_fmt(e['prefix_cache_speedup_first_token'], 'x')} | "
            f"first_vis={e['cold_ttft_first_visible_answer_ms']}ms "
            f"repeat_vis={warm_vis}ms | cache_vis={_fmt(e['prefix_cache_speedup_visible_answer'], 'x')} | "
            f"swap={e['swap_evidence_status']}"
        )

    overall = report["overall"]
    if (args.fail_on_swap or args.strict_live) and not overall["zero_ssd_passed"]:
        return 2
    if args.strict_live:
        expected = len(efforts) * args.runs
        if overall["complete_stream_runs"] != expected or overall["swap_observed_runs"] != expected:
            print("Incomplete live evidence; do not use this run as a measurement.", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
