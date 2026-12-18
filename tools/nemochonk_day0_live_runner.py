#!/usr/bin/env python3
"""
nemochonk_day0_live_runner.py — Day-0 Live Hardware Verification & Benchmark Runner
for `strata-nemochonk --serve` (NemoChonk-Nano-95B-A7B on RX 7800 XT, gfx1101, 0-SSD).

Features (Python 3 stdlib only, zero external pip dependencies):
  - Probes `/health`, `/v1/status`, and `/v1/models` on a live or mock `strata-nemochonk` server.
  - Runs 4 live streaming SSE `/v1/chat/completions` scenarios:
      1. Japanese prose (`japanese_prose`)
      2. Code generation (`code_generation`)
      3. Tool-calling JSON (`tool_calling_json`)
      4. Long-context (8K+ prompt) dual-TTFT cold vs warm `SnapshotPrefixCache` (`long_context_dual_ttft`)
  - Measures TTFT (first token & first visible answer in ms), decode tok/s, total tokens,
    and checks `/proc/vmstat` before/after to assert 0-SSD swap delta (`pswpin_delta == 0`,
    `pswpout_delta == 0`).
  - Outputs a machine-readable JSON summary (`--json-out`) and a human-readable table.
  - Supports `--mock` mode (local stdlib `http.server` mimicking `strata-nemochonk`) so CI
    can verify the entire HTTP/SSE client and `/proc/vmstat` delta pipeline with zero GPU/network.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import http.server
import json
import math
import os
import platform
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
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
    ThinkStreamParser as Day0StreamParser,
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

DEFAULT_ARCH = "nemochonk_95b_a7b"
MIN_LONG_CONTEXT_TOKENS = 8192

# ---------------------------------------------------------------------------
# 4 Day-0 Scenarios & Long-Context (8K+) Prompt Builder
# ---------------------------------------------------------------------------

def estimate_token_count(text: str) -> int:
    """Approximate token count (~4 chars/token for ASCII, ~1.5 chars/token for CJK)."""
    if not text:
        return 0
    cjk_chars = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff")
    other_chars = len(text) - cjk_chars
    return max(1, int(math.ceil(other_chars / 4.0 + cjk_chars / 1.5)))


def build_long_context_8k_prompt(target_tokens: int = 8400) -> str:
    """Build a deterministic 8K+ token technical prompt for SnapshotPrefixCache dual-TTFT."""
    target = max(MIN_LONG_CONTEXT_TOKENS, int(target_tokens))
    header = (
        "You are auditing the AMD Radeon RX 7800 XT (gfx1101, RDNA3, 16 GiB GDDR6, 64 MiB MALL, "
        "32 GiB DDR5, 0-SSD) telemetry log for NemoChonk-Nano-95B-A7B. "
        "Below are structured per-layer hardware trace records.\n\n"
    )
    footer = (
        "\nTask: Identify the highest-latency layer index from the trace above and summarize in "
        "two sentences how SnapshotPrefixCache and 64 MiB MALL hot-expert residency preserve 0-SSD."
    )
    chunks: List[str] = [header]
    idx = 0
    while estimate_token_count("".join(chunks) + footer) < target:
        chunks.append(
            f"[trace_record={idx:04d}] layer={idx % 64:02d} arch=gfx1101 wave=32 "
            f"vram_used_mib={11840 + (idx % 64) * 12} mall_hit_rate={0.86 + (idx % 10) * 0.01:.2f} "
            f"ddr5_pinned_mib={22400 + (idx % 16) * 32} gdp_launches=1 moe_kernel=wmma_16x16x16 "
            f"cache_layout=NORMAL pswpin_delta=0 pswpout_delta=0 latency_us={62 + (idx % 17) * 3}\n"
        )
        idx += 1
    chunks.append(footer)
    return "".join(chunks)


def build_day0_scenarios(long_context_target_tokens: int = 8400) -> List[Dict[str, Any]]:
    """Return the 4 canonical Day-0 verification scenarios."""
    long_prompt = build_long_context_8k_prompt(long_context_target_tokens)
    return [
        {
            "id": "japanese_prose",
            "label": "Japanese Prose",
            "kind": "single",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "AMD Radeon RX 7800 XT (16 GiB VRAM / 64 MiB MALL / 32 GiB DDR5) で "
                        "NemoChonk-Nano-95B-A7B を 0-SSD 運用する利点を日本語で簡潔に3文で説明してください。"
                    ),
                }
            ],
            "tools": None,
        },
        {
            "id": "code_generation",
            "label": "Code Generation",
            "kind": "single",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a concise Python 3 function `select_rdna3_moe_kernel(m: int) -> str` "
                        "that returns `'skinny_w4a16_gemv'` when `m <= 5`, `'wmma_16x16x16_w4a16'` "
                        "when `m >= 16`, and `'hybrid_transition'` otherwise."
                    ),
                }
            ],
            "tools": None,
        },
        {
            "id": "tool_calling_json",
            "label": "Tool-Calling JSON",
            "kind": "single",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Check the RX 7800 XT live GPU memory and swap status using the "
                        "`get_gpu_telemetry` tool for device `gfx1101` with `include_vmstat=true`."
                    ),
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_gpu_telemetry",
                        "description": "Query RX 7800 XT VRAM, MALL hit rate, and /proc/vmstat swap deltas.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "device": {"type": "string"},
                                "include_vmstat": {"type": "boolean"},
                            },
                            "required": ["device", "include_vmstat"],
                        },
                    },
                }
            ],
        },
        {
            "id": "long_context_dual_ttft",
            "label": "Long-Context (8K+) Dual-TTFT",
            "kind": "dual_ttft",
            "estimated_prompt_tokens": estimate_token_count(long_prompt),
            "messages": [
                {
                    "role": "user",
                    "content": long_prompt,
                }
            ],
            "tools": None,
        },
    ]


# ---------------------------------------------------------------------------
# HTTP endpoint probes (/health, /v1/status, /v1/models)
# ---------------------------------------------------------------------------

def _build_headers(api_key: Optional[str], *, accept: str = "application/json") -> Dict[str, str]:
    headers = {"Accept": accept}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def probe_json_endpoint(
    base_url: str,
    path: str,
    *,
    api_key: Optional[str] = None,
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    """GET a JSON endpoint and return status, latency, and parsed payload."""
    url = f"{normalize_base_url(base_url)}{path}"

    req = urllib.request.Request(url, headers=_build_headers(api_key), method="GET")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            http_status = int(getattr(resp, "status", 200))
            raw = resp.read().decode("utf-8", errors="replace")
        latency_ms = round_opt((time.perf_counter() - t0) * 1000.0, 2)
        body = json.loads(raw)
        ok = (200 <= http_status < 300) and isinstance(body, dict)
        return {
            "path": path,
            "ok": ok,
            "http_status": http_status,
            "latency_ms": latency_ms,
            "body": body,
            "error": None,
        }
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, OSError) as exc:
        latency_ms = round_opt((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "path": path,
            "ok": False,
            "http_status": getattr(exc, "code", None),
            "latency_ms": latency_ms,
            "body": None,
            "error": str(exc),
        }


def probe_server_endpoints(
    base_url: str,
    *,
    api_key: Optional[str] = None,
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    """Probe /health, /v1/status, and /v1/models and validate expected fields."""
    health = probe_json_endpoint(base_url, "/health", api_key=api_key, timeout_s=timeout_s)
    status = probe_json_endpoint(base_url, "/v1/status", api_key=api_key, timeout_s=timeout_s)
    models = probe_json_endpoint(base_url, "/v1/models", api_key=api_key, timeout_s=timeout_s)

    health_ok = bool(health["ok"] and isinstance(health["body"], dict) and health["body"].get("status") == "ok")
    status_body = status["body"] if isinstance(status["body"], dict) else {}
    status_ok = bool(status["ok"] and status_body.get("ready") is True and status_body.get("loaded") is True)
    models_body = models["body"] if isinstance(models["body"], dict) else {}
    models_data = models_body.get("data") if isinstance(models_body.get("data"), list) else []
    models_ok = bool(models["ok"] and len(models_data) >= 1 and isinstance(models_data[0], dict) and models_data[0].get("id"))

    health["validated"] = health_ok
    status["validated"] = status_ok
    models["validated"] = models_ok

    return {
        "health": health,
        "status": status,
        "models": models,
        "all_ok": health_ok and status_ok and models_ok,
    }


# ---------------------------------------------------------------------------
# SSE Chat Completion Execution
# ---------------------------------------------------------------------------

def execute_sse_completion(
    *,
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 512,
    temperature: float = RECOMMENDED_TEMPERATURE,
    top_p: float = RECOMMENDED_TOP_P,
    min_p: float = RECOMMENDED_MIN_P,
    effort: str = "low",
    tools: Optional[List[Dict[str, Any]]] = None,
    api_key: Optional[str] = None,
    timeout_s: float = 300.0,
    vmstat_path: Path = Path("/proc/vmstat"),
) -> Dict[str, Any]:
    """Send one streaming SSE /v1/chat/completions request and collect telemetry + vmstat delta."""
    endpoint = f"{normalize_base_url(base_url)}/v1/chat/completions"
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
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    headers = _build_headers(api_key, accept="text/event-stream")
    headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    vmstat_before = read_vmstat_counters(vmstat_path)
    t_submit = time.perf_counter()
    parser = Day0StreamParser(t_submit)

    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    sse_events = 0

    http_error: Optional[str] = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                now = time.perf_counter()
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue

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

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    prompt_details = (
        usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    )
    cached_tokens = int(prompt_details.get("cached_tokens") or timings.get("cache_n") or 0)

    decode_s = (t_end - parser.t_first_token) if parser.t_first_token is not None else (t_end - t_submit)
    decode_tok_s = round_opt(safe_div(completion_tokens, decode_s), 2) if completion_tokens > 0 else None

    return {
        "sse_events": sse_events,
        "ttft_first_token_ms": parser.ttft_first_token_ms,
        "ttft_first_visible_answer_ms": parser.ttft_first_visible_answer_ms,
        "total_elapsed_ms": round_opt((t_end - t_submit) * 1000.0, 2),
        "decode_tok_s": decode_tok_s,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "finish_reason": finish_reason,
        "answer_text": parser.answer_text,
        "reasoning_text": parser.reasoning_text,
        "tool_calls": parser.tool_calls,
        "vmstat": vmstat_delta,
        "error": http_error,
    }


def _validate_scenario_output(scenario_id: str, run: Dict[str, Any]) -> Tuple[bool, str]:
    """Verify scenario-specific output quality & structural contract."""
    if run["sse_events"] <= 0:
        return False, "no SSE events received"
    if run["ttft_first_token_ms"] is None:
        return False, "missing first-token TTFT"

    if scenario_id == "japanese_prose":
        ans = run["answer_text"].strip()
        has_jp = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", ans))
        if not ans or not has_jp:
            return False, "expected Japanese prose in visible answer"
        return True, "ok"

    if scenario_id == "code_generation":
        ans = run["answer_text"]
        if "def " not in ans and "return " not in ans and "```" not in ans:
            return False, "expected Python code in visible answer"
        return True, "ok"

    if scenario_id == "tool_calling_json":
        tcs = run.get("tool_calls") or []
        if tcs:
            fn = tcs[0].get("function") or {}
            args_str = str(fn.get("arguments") or "")
            try:
                parsed = json.loads(args_str)
            except json.JSONDecodeError:
                return False, "tool_calls arguments is not valid JSON"
            if not isinstance(parsed, dict) or not fn.get("name"):
                return False, "tool_calls missing function name or JSON object args"
            return True, "ok"
        # Fallback if server returns JSON object directly in content
        try:
            parsed_content = json.loads(run["answer_text"].strip())
            if isinstance(parsed_content, dict):
                return True, "ok"
        except json.JSONDecodeError:
            pass
        return False, "no valid tool_calls or JSON object returned"

    return True, "ok"


# ---------------------------------------------------------------------------
# Built-in stdlib Mock Server (`--mock`) mimicking `strata-nemochonk --serve`
# ---------------------------------------------------------------------------

class MockStrataNemoChonkServer:
    """Local stdlib HTTP/SSE mock mimicking `strata-nemochonk --serve` for CI verification."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        arch: str = DEFAULT_ARCH,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.model = model
        self.arch = arch
        self._lock = threading.Lock()
        self._seen_prompt_hashes: Dict[str, int] = {}
        self.request_log: List[Dict[str, Any]] = []

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path
                if path == "/health":
                    self._send_json(200, {"status": "ok"})
                    return
                if path == "/v1/status":
                    self._send_json(
                        200,
                        {
                            "service": "strata",
                            "loaded": True,
                            "ready": True,
                            "model": parent.model,
                            "arch": parent.arch,
                            "zero_ssd_feasible": True,
                            "vram_mib": 16384,
                            "ram_mib": 32768,
                            "max_context": 262144,
                            "context": {"native": 262144},
                            "mtp_max": 3,
                            "active_requests": 0,
                            "prefix_cache_mode": "snapshot",
                        },
                    )
                    return
                if path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": parent.model,
                                    "object": "model",
                                    "created": 1766016000,
                                    "owned_by": "mistralai",
                                    "arch": parent.arch,
                                    "max_context": 262144,
                                }
                            ],
                        },
                    )
                    return
                self._send_json(404, {"error": {"message": f"Not Found: {path}"}})

            def do_POST(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path
                if path != "/v1/chat/completions":
                    self._send_json(404, {"error": {"message": f"Not Found: {path}"}})
                    return

                length = max(0, int(self.headers.get("Content-Length", "0")))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))

                messages = req.get("messages") or []
                user_text = ""
                for m in messages:
                    if isinstance(m, dict) and m.get("role") == "user":
                        user_text = str(m.get("content") or "")
                prompt_tokens = estimate_token_count(user_text)
                prompt_hash = hashlib.sha256(user_text.encode("utf-8")).hexdigest()[:16]

                with parent._lock:
                    seen_count = parent._seen_prompt_hashes.get(prompt_hash, 0)
                    parent._seen_prompt_hashes[prompt_hash] = seen_count + 1
                    is_warm = seen_count > 0
                    parent.request_log.append(
                        {
                            "path": path,
                            "prompt_tokens": prompt_tokens,
                            "is_warm": is_warm,
                            "has_tools": bool(req.get("tools")),
                        }
                    )

                events = parent._build_mock_sse_events(
                    user_text=user_text,
                    has_tools=bool(req.get("tools")),
                    prompt_tokens=prompt_tokens,
                    is_warm=is_warm,
                )

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for delay_s, ev in events:
                    if delay_s > 0:
                        time.sleep(delay_s)
                    chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._httpd = http.server.ThreadingHTTPServer((host, port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def _chunk(
        self,
        *,
        content: Optional[str] = None,
        reasoning_content: Optional[str] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        finish_reason: Optional[str] = None,
        usage: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        delta: Dict[str, Any] = {}
        if content is not None:
            delta["content"] = content
        if reasoning_content is not None:
            delta["reasoning_content"] = reasoning_content
        if tool_calls is not None:
            delta["tool_calls"] = tool_calls
        ev: Dict[str, Any] = {
            "id": "chatcmpl-day0-mock",
            "object": "chat.completion.chunk",
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            ev["usage"] = usage
        return ev

    def _build_mock_sse_events(
        self,
        *,
        user_text: str,
        has_tools: bool,
        prompt_tokens: int,
        is_warm: bool,
    ) -> List[Tuple[float, Dict[str, Any]]]:
        cached_tokens = prompt_tokens if is_warm else 0

        if has_tools:
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 22,
                "total_tokens": prompt_tokens + 22,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            }
            return [
                (0.008, self._chunk(reasoning_content="Selecting get_gpu_telemetry for gfx1101.")),
                (
                    0.008,
                    self._chunk(
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_day0_gpu_01",
                                "type": "function",
                                "function": {"name": "get_gpu_telemetry", "arguments": '{"device":"gfx1101",'},
                            }
                        ]
                    ),
                ),
                (
                    0.006,
                    self._chunk(
                        tool_calls=[
                            {
                                "index": 0,
                                "function": {"arguments": '"include_vmstat":true}'},
                            }
                        ]
                    ),
                ),
                (0.0, self._chunk(finish_reason="tool_calls", usage=usage)),
            ]

        if prompt_tokens >= MIN_LONG_CONTEXT_TOKENS:
            # Cold run simulates 8K+ prefill cost; warm run simulates SnapshotPrefixCache hit.
            first_delay = 0.008 if is_warm else 0.065
            vis_delay = 0.006 if is_warm else 0.025
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 36,
                "total_tokens": prompt_tokens + 36,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            }
            return [
                (first_delay, self._chunk(reasoning_content="Scanning 8K+ trace records.")),
                (
                    vis_delay,
                    self._chunk(
                        content=(
                            "Layer 16 shows the highest trace latency (110 us). "
                            "SnapshotPrefixCache reuses the 8K+ GDP/KV prefix without recomputation, "
                            "while 64 MiB MALL hot-expert residency keeps all weights within VRAM+DDR5 for 0-SSD."
                        )
                    ),
                ),
                (0.0, self._chunk(finish_reason="stop", usage=usage)),
            ]

        if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", user_text):
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 42,
                "total_tokens": prompt_tokens + 42,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            }
            return [
                (0.008, self._chunk(content="[THINK]RX 7800 XT の 0-SSD 利点を整理。[/THINK]")),
                (
                    0.008,
                    self._chunk(
                        content=(
                            "RX 7800 XTの16 GiB VRAMと64 MiB MALLにホットエキスパートを常駐させることで、"
                            "SSDスワップを完全に排除できます。32 GiB DDR5のピン留め領域と併用することで、"
                            "95B-A7Bモデルでも安定したレイテンシを維持します。結果としてNVMe摩耗ゼロと高速なトークン生成を両立できます。"
                        )
                    ),
                ),
                (0.0, self._chunk(finish_reason="stop", usage=usage)),
            ]

        # Code generation scenario
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 48,
            "total_tokens": prompt_tokens + 48,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        }
        return [
            (0.008, self._chunk(reasoning_content="Implementing RDNA3 MoE crossover selector.")),
            (
                0.008,
                self._chunk(
                    content=(
                        "```python\n"
                        "def select_rdna3_moe_kernel(m: int) -> str:\n"
                        "    if m <= 5:\n"
                        "        return 'skinny_w4a16_gemv'\n"
                        "    if m >= 16:\n"
                        "        return 'wmma_16x16x16_w4a16'\n"
                        "    return 'hybrid_transition'\n"
                        "```\n"
                    )
                ),
            ),
            (0.0, self._chunk(finish_reason="stop", usage=usage)),
        ]

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "MockStrataNemoChonkServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Full Day-0 Suite Orchestration & Table Renderer
# ---------------------------------------------------------------------------

def run_day0_live_suite(
    *,
    base_url: str,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 512,
    temperature: float = RECOMMENDED_TEMPERATURE,
    top_p: float = RECOMMENDED_TOP_P,
    min_p: float = RECOMMENDED_MIN_P,
    effort: str = "low",
    api_key: Optional[str] = None,
    timeout_s: float = 300.0,
    vmstat_path: Path = Path("/proc/vmstat"),
    long_context_target_tokens: int = 8400,
    mode: str = "live",
) -> Dict[str, Any]:
    """Run probes + 4 SSE scenarios + overall 0-SSD /proc/vmstat check."""
    vmstat_suite_before = read_vmstat_counters(vmstat_path)
    probes = probe_server_endpoints(base_url, api_key=api_key, timeout_s=min(30.0, timeout_s))

    scenarios_spec = build_day0_scenarios(long_context_target_tokens=long_context_target_tokens)
    scenario_results: List[Dict[str, Any]] = []
    decode_speeds: List[float] = []
    total_tokens_all = 0
    swap_violations = 0

    for spec in scenarios_spec:
        sid = spec["id"]
        if spec["kind"] == "dual_ttft":
            cold = execute_sse_completion(
                base_url=base_url,
                model=model,
                messages=spec["messages"],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
                effort=effort,
                tools=spec["tools"],
                api_key=api_key,
                timeout_s=timeout_s,
                vmstat_path=vmstat_path,
            )
            warm = execute_sse_completion(
                base_url=base_url,
                model=model,
                messages=spec["messages"],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
                effort=effort,
                tools=spec["tools"],
                api_key=api_key,
                timeout_s=timeout_s,
                vmstat_path=vmstat_path,
            )

            speedup_first = round_opt(safe_div(cold["ttft_first_token_ms"], warm["ttft_first_token_ms"]), 2)
            speedup_vis = round_opt(
                safe_div(cold["ttft_first_visible_answer_ms"], warm["ttft_first_visible_answer_ms"]),
                2,
            )
            cold_ok, cold_msg = _validate_scenario_output(sid, cold)
            warm_ok, warm_msg = _validate_scenario_output(sid, warm)
            prompt_ge_8k = max(cold["prompt_tokens"], spec["estimated_prompt_tokens"]) >= MIN_LONG_CONTEXT_TOKENS
            swap_bad = bool(cold["vmstat"]["zero_ssd_violation"] or warm["vmstat"]["zero_ssd_violation"])
            if swap_bad:
                swap_violations += 1

            ok = cold_ok and warm_ok and prompt_ge_8k and not swap_bad
            reason = "ok" if ok else "; ".join(
                m for m in (cold_msg if not cold_ok else "", warm_msg if not warm_ok else "",
                            "prompt < 8192 tokens" if not prompt_ge_8k else "",
                            "0-SSD swap violation" if swap_bad else "") if m
            )

            for r in (cold, warm):
                total_tokens_all += int(r["total_tokens"])
                if r["decode_tok_s"] is not None:
                    decode_speeds.append(float(r["decode_tok_s"]))

            scenario_results.append(
                {
                    "id": sid,
                    "label": spec["label"],
                    "kind": "dual_ttft",
                    "passed": ok,
                    "reason": reason,
                    "estimated_prompt_tokens": spec["estimated_prompt_tokens"],
                    "cold_ttft_first_token_ms": cold["ttft_first_token_ms"],
                    "warm_ttft_first_token_ms": warm["ttft_first_token_ms"],
                    "prefix_cache_speedup_first_token": speedup_first,
                    "cold_ttft_first_visible_answer_ms": cold["ttft_first_visible_answer_ms"],
                    "warm_ttft_first_visible_answer_ms": warm["ttft_first_visible_answer_ms"],
                    "prefix_cache_speedup_visible_answer": speedup_vis,
                    "warm_cached_tokens": warm["cached_tokens"],
                    "decode_tok_s": warm["decode_tok_s"] or cold["decode_tok_s"],
                    "total_tokens": cold["total_tokens"] + warm["total_tokens"],
                    "zero_ssd_violation": swap_bad,
                    "cold": {k: v for k, v in cold.items() if k not in ("answer_text", "reasoning_text")},
                    "warm": {k: v for k, v in warm.items() if k not in ("answer_text", "reasoning_text")},
                }
            )
        else:
            run = execute_sse_completion(
                base_url=base_url,
                model=model,
                messages=spec["messages"],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
                effort=effort,
                tools=spec["tools"],
                api_key=api_key,
                timeout_s=timeout_s,
                vmstat_path=vmstat_path,
            )
            valid_ok, valid_msg = _validate_scenario_output(sid, run)
            swap_bad = bool(run["vmstat"]["zero_ssd_violation"])
            if swap_bad:
                swap_violations += 1
            ok = valid_ok and not swap_bad
            reason = "ok" if ok else (valid_msg if not valid_ok else "0-SSD swap violation")

            total_tokens_all += int(run["total_tokens"])
            if run["decode_tok_s"] is not None:
                decode_speeds.append(float(run["decode_tok_s"]))

            scenario_results.append(
                {
                    "id": sid,
                    "label": spec["label"],
                    "kind": "single",
                    "passed": ok,
                    "reason": reason,
                    "ttft_first_token_ms": run["ttft_first_token_ms"],
                    "ttft_first_visible_answer_ms": run["ttft_first_visible_answer_ms"],
                    "decode_tok_s": run["decode_tok_s"],
                    "prompt_tokens": run["prompt_tokens"],
                    "completion_tokens": run["completion_tokens"],
                    "total_tokens": run["total_tokens"],
                    "finish_reason": run["finish_reason"],
                    "tool_call_count": len(run["tool_calls"]),
                    "zero_ssd_violation": swap_bad,
                    "vmstat": run["vmstat"],
                }
            )

    vmstat_suite_after = read_vmstat_counters(vmstat_path)
    vmstat_overall = compute_vmstat_delta(vmstat_suite_before, vmstat_suite_after)
    overall_zero_ssd_passed = (swap_violations == 0) and (not vmstat_overall["zero_ssd_violation"])
    all_scenarios_passed = all(s["passed"] for s in scenario_results)
    mean_decode = round_opt(sum(decode_speeds) / len(decode_speeds), 2) if decode_speeds else None

    return {
        "schema_version": "nemochonk_day0_live_runner_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host_platform": platform.system(),
        "target_hardware": "AMD Radeon RX 7800 XT (gfx1101, RDNA3, 16 GiB VRAM, 64 MiB MALL, 32 GiB DDR5, 0-SSD)",
        "mode": mode,
        "base_url": base_url,
        "model": model,
        "probes": probes,
        "scenarios": scenario_results,
        "vmstat_overall": vmstat_overall,
        "overall": {
            "all_probes_passed": probes["all_ok"],
            "all_scenarios_passed": all_scenarios_passed,
            "zero_ssd_passed": overall_zero_ssd_passed,
            "zero_ssd_violation_count": swap_violations + (1 if vmstat_overall["zero_ssd_violation"] else 0),
            "passed": bool(probes["all_ok"] and all_scenarios_passed and overall_zero_ssd_passed),
            "total_tokens": total_tokens_all,
            "mean_decode_tok_s": mean_decode,
        },
    }


def _fmt_val(val: Any, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val}{suffix}"


def render_human_table(report: Dict[str, Any]) -> str:
    """Render a compact human-readable table for CLI and Strata Desktop output."""
    probes = report["probes"]
    vm = report["vmstat_overall"]
    overall = report["overall"]

    lines: List[str] = [
        f"NemoChonk Day-0 Live Runner ({report['mode'].upper()}) — {report['model']}",
        f"Endpoint: {report['base_url']} | Hardware: {report['target_hardware']}",
        "",
        "Endpoint Probes:",
        f"  /health    : {'PASS' if probes['health']['validated'] else 'FAIL'} "
        f"(HTTP {probes['health']['http_status']}, {_fmt_val(probes['health']['latency_ms'], ' ms')})",
        f"  /v1/status : {'PASS' if probes['status']['validated'] else 'FAIL'} "
        f"(HTTP {probes['status']['http_status']}, {_fmt_val(probes['status']['latency_ms'], ' ms')})",
        f"  /v1/models : {'PASS' if probes['models']['validated'] else 'FAIL'} "
        f"(HTTP {probes['models']['http_status']}, {_fmt_val(probes['models']['latency_ms'], ' ms')})",
        "",
        "Streaming SSE Scenarios:",
        f"{'Scenario':<30} | {'TTFT 1st (ms)':>15} | {'TTFT Vis (ms)':>15} | {'Decode (tok/s)':>14} | {'Tokens':>8} | {'0-SSD':<9} | {'Status':<6}",
        f"{'-' * 30}-+-{'-' * 15}-+-{'-' * 15}-+-{'-' * 14}-+-{'-' * 8}-+-{'-' * 9}-+-{'-' * 6}",
    ]

    for sc in report["scenarios"]:
        if sc["kind"] == "dual_ttft":
            ttft_1st = f"{_fmt_val(sc['cold_ttft_first_token_ms'])}/{_fmt_val(sc['warm_ttft_first_token_ms'])}"
            ttft_vis = (
                f"{_fmt_val(sc['cold_ttft_first_visible_answer_ms'])}/"
                f"{_fmt_val(sc['warm_ttft_first_visible_answer_ms'])}"
            )
        else:
            ttft_1st = _fmt_val(sc["ttft_first_token_ms"])
            ttft_vis = _fmt_val(sc["ttft_first_visible_answer_ms"])
        zssd = "VIOLATION" if sc["zero_ssd_violation"] else "PASS"
        status = "PASS" if sc["passed"] else "FAIL"
        lines.append(
            f"{sc['label']:<30} | {ttft_1st:>15} | {ttft_vis:>15} | "
            f"{_fmt_val(sc['decode_tok_s']):>14} | {sc['total_tokens']:>8} | {zssd:<9} | {status:<6}"
        )

    lines.extend(
        [
            "",
            f"0-SSD /proc/vmstat Delta: status={vm['status']} "
            f"(pswpin_delta={_fmt_val(vm['pswpin_delta'])}, pswpout_delta={_fmt_val(vm['pswpout_delta'])})",
            f"Overall Verdict: {'PASS' if overall['passed'] else 'FAIL'} "
            f"(total_tokens={overall['total_tokens']}, mean_decode={_fmt_val(overall['mean_decode_tok_s'], ' tok/s')})",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Day-0 live-server verification & benchmark runner for strata-nemochonk --serve "
            "(NemoChonk-Nano-95B-A7B on RX 7800 XT 0-SSD)."
        )
    )
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Live strata-nemochonk base URL")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Model identifier")
    ap.add_argument(
        "--mock",
        action="store_true",
        help="Spin up a local stdlib mock strata-nemochonk HTTP/SSE server for GPU-free CI verification",
    )
    ap.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path for atomic machine-readable JSON summary",
    )
    ap.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per scenario")
    ap.add_argument("--temperature", type=float, default=RECOMMENDED_TEMPERATURE, help="Sampling temperature")
    ap.add_argument("--top-p", type=float, default=RECOMMENDED_TOP_P, help="Nucleus sampling top_p")
    ap.add_argument("--min-p", type=float, default=RECOMMENDED_MIN_P, help="Min-p sampling threshold")
    ap.add_argument("--effort", default="low", help="Reasoning effort (low|high|max)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"), help="Optional Bearer API key")
    ap.add_argument("--timeout", type=float, default=300.0, help="HTTP timeout in seconds")
    ap.add_argument(
        "--vmstat-path",
        type=Path,
        default=Path("/proc/vmstat"),
        help="Path to Linux /proc/vmstat counters",
    )
    ap.add_argument(
        "--long-context-target-tokens",
        type=int,
        default=8400,
        help="Target token length (>= 8192) for the long-context dual-TTFT scenario",
    )
    ap.add_argument(
        "--allow-swap",
        action="store_true",
        help="Do not fail with exit code 2 when /proc/vmstat detects a non-zero swap delta",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.mock:
        with MockStrataNemoChonkServer(model=args.model) as mock_srv:
            report = run_day0_live_suite(
                base_url=mock_srv.base_url,
                model=args.model,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                min_p=args.min_p,
                effort=args.effort,
                api_key=args.api_key,
                timeout_s=args.timeout,
                vmstat_path=args.vmstat_path,
                long_context_target_tokens=args.long_context_target_tokens,
                mode="mock",
            )
    else:
        report = run_day0_live_suite(
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            effort=args.effort,
            api_key=args.api_key,
            timeout_s=args.timeout,
            vmstat_path=args.vmstat_path,
            long_context_target_tokens=args.long_context_target_tokens,
            mode="live",
        )

    if args.json_out is not None:
        atomic_write_json(args.json_out, report)

    print(render_human_table(report))

    if not args.allow_swap and not report["overall"]["zero_ssd_passed"]:
        return 2
    if not report["overall"]["all_probes_passed"] or not report["overall"]["all_scenarios_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
