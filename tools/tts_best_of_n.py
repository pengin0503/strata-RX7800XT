#!/usr/bin/env python3
"""Lightweight Test-Time Scaling (Best-of-N / Self-Consistency / Execution-Verified) client.

Targets `strata serve` OpenAI-compatible API (`http://127.0.0.1:8080/v1/chat/completions`)
using only the Python 3 standard library (zero external dependencies, opt-in client).

Modes:
  - math / qa : Parallel N-sample generation + final answer extraction (\\boxed{...} /
                Final Answer / last line) + Majority Voting & Log-Probability Weighted Voting.
  - code      : Parallel N-sample generation + fenced code block extraction + automated
                execution verification (`--verify-cmd`, e.g. pytest / python3 -c ...),
                immediately adopting the first candidate passing all tests.

Run built-in mock end-to-end self-test (no live server needed):
  python3 tts_best_of_n.py --self-test
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.server
import json
import math
import os
import re
import shlex
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1/chat/completions"


@dataclass
class Candidate:
    index: int
    content: str
    mean_logprob: Optional[float] = None
    sum_logprob: Optional[float] = None
    token_count: int = 0
    finish_reason: Optional[str] = None
    latency_s: float = 0.0
    error: Optional[str] = None


@dataclass
class VerifyResult:
    passed: bool
    returncode: int
    stdout: str
    stderr: str
    extracted_code: str
    elapsed_s: float


@dataclass
class SelectionResult:
    mode: str
    selected_index: int
    selected_answer: str
    selected_content: str
    verified: Optional[bool]
    vote_summary: Dict[str, Any] = field(default_factory=dict)
    candidates: List[Candidate] = field(default_factory=list)
    verify_results: Dict[int, VerifyResult] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text / Answer / Code Extraction
# ---------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FINAL_ANSWER_PATTERNS = [
    re.compile(r"####\s*([^\n]+)"),
    re.compile(r"(?:final\s+answer|answer|最終回答|答え)\s*[:：]\s*([^\n]+)", re.IGNORECASE),
]
_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_TRAILING_ZERO_FLOAT_RE = re.compile(r"-?\d+\.0+")


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks if any non-empty content remains outside them."""
    stripped = _THINK_RE.sub("", text).strip()
    return stripped if stripped else text.strip()


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract content of the last balanced \\boxed{...} expression."""
    marker = r"\boxed{"
    last_val: Optional[str] = None
    pos = 0
    while True:
        idx = text.find(marker, pos)
        if idx == -1:
            break
        start = idx + len(marker)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            last_val = text[start : i - 1].strip()
            pos = i
        else:
            break
    return last_val


def extract_final_answer(text: str) -> str:
    """Extract final answer from math/QA output: \\boxed{...} -> marker -> last line."""
    body = strip_thinking(text)
    boxed = extract_last_boxed(body)
    if boxed is not None:
        return boxed
    # Also check full text in case boxed only appeared inside thinking block
    boxed_full = extract_last_boxed(text)
    if boxed_full is not None:
        return boxed_full

    for pat in _FINAL_ANSWER_PATTERNS:
        matches = pat.findall(body)
        if matches:
            return matches[-1].strip()

    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def normalize_answer(ans: str) -> str:
    """Normalize an extracted answer for consistent voting."""
    s = ans.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\,", "").replace(r"\!", "").replace(r"\ ", " ")
    s = " ".join(s.split())
    if s.endswith(".") and not (len(s) >= 2 and s[-2].isdigit()):
        s = s[:-1].strip()
    # Normalize simple numeric strings like "42.0" -> "42"
    if _TRAILING_ZERO_FLOAT_RE.fullmatch(s):
        s = s.split(".", 1)[0]
    return s


def extract_code_block(text: str, preferred_lang: str = "python") -> str:
    """Extract the most relevant fenced code block (defaulting to preferred_lang)."""
    body = strip_thinking(text)
    blocks = _FENCE_RE.findall(body)
    if not blocks:
        blocks = _FENCE_RE.findall(text)
    if not blocks:
        return body.strip()

    pref = preferred_lang.lower().strip()
    aliases = {pref}
    if pref in ("python", "py"):
        aliases.update({"python", "py", "python3"})
    elif pref in ("cpp", "c++"):
        aliases.update({"cpp", "c++", "cc", "cxx"})

    matched = [code.strip() for lang, code in blocks if lang.lower().strip() in aliases and code.strip()]
    if matched:
        return matched[-1]
    non_empty = [code.strip() for _, code in blocks if code.strip()]
    return non_empty[-1] if non_empty else body.strip()


# ---------------------------------------------------------------------------
# OpenAI-Compatible API Client
# ---------------------------------------------------------------------------

def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _finite_logprob(cand: Candidate) -> float:
    return float(cand.mean_logprob) if _is_finite_number(cand.mean_logprob) else float("-inf")


def _extract_logprobs(choice: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], int]:
    """Extract (mean_logprob, sum_logprob, token_count) from an OpenAI-compatible choice."""
    lp = choice.get("logprobs")
    if not isinstance(lp, dict):
        return None, None, 0

    raw_vals: List[Any] = []
    content_lps = lp.get("content")
    if isinstance(content_lps, list) and content_lps:
        raw_vals = [item.get("logprob") for item in content_lps if isinstance(item, dict)]
    else:
        tok_lps = lp.get("token_logprobs")
        if isinstance(tok_lps, list) and tok_lps:
            raw_vals = tok_lps

    vals = [float(v) for v in raw_vals if _is_finite_number(v)]
    if vals:
        s = sum(vals)
        return s / len(vals), s, len(vals)
    return None, None, 0


def sample_one(
    index: int,
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: float,
    api_key: Optional[str] = None,
    seed: Optional[int] = None,
    request_logprobs: bool = True,
) -> Candidate:
    """Issue one chat completion request and parse text + optional logprobs."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature) if math.isfinite(temperature) else 0.7,
        "top_p": float(top_p) if math.isfinite(top_p) else 0.95,
        "max_tokens": max(1, int(max_tokens)),
        "stream": False,
    }
    if request_logprobs:
        payload["logprobs"] = True
    if seed is not None:
        payload["seed"] = seed + index

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    scheme = urllib.parse.urlsplit(str(base_url)).scheme.lower()
    if scheme not in ("http", "https"):
        return Candidate(index=index, content="", latency_s=0.0, error=f"unsupported URL scheme: {scheme!r}")
    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    try:
        req_timeout = max(0.1, float(timeout)) if math.isfinite(timeout) else 120.0
        with urllib.request.urlopen(req, timeout=req_timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return Candidate(index=index, content="", latency_s=time.monotonic() - t0, error="invalid JSON response")
        choices = data.get("choices") or []
        if not choices:
            return Candidate(index=index, content="", latency_s=time.monotonic() - t0, error="empty choices")
        ch0 = choices[0]
        msg = ch0.get("message") or {}
        content = msg.get("content")
        if content is None:
            content = ch0.get("text", "")
        mean_lp, sum_lp, tok_cnt = _extract_logprobs(ch0)
        return Candidate(
            index=index,
            content=str(content),
            mean_logprob=mean_lp,
            sum_logprob=sum_lp,
            token_count=tok_cnt,
            finish_reason=ch0.get("finish_reason"),
            latency_s=time.monotonic() - t0,
        )
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return Candidate(index=index, content="", latency_s=time.monotonic() - t0, error=str(exc))


def sample_parallel(
    n: int,
    concurrency: int,
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: float,
    api_key: Optional[str] = None,
    seed: Optional[int] = None,
    request_logprobs: bool = True,
) -> List[Candidate]:
    """Sample N candidates concurrently via ThreadPoolExecutor."""
    if n <= 0:
        return []
    workers = max(1, min(n, concurrency))
    results: List[Optional[Candidate]] = [None] * n
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                sample_one,
                i,
                base_url,
                model,
                messages,
                temperature,
                top_p,
                max_tokens,
                timeout,
                api_key,
                seed,
                request_logprobs,
            ): i
            for i in range(n)
        }
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            results[idx] = fut.result()
    return [c for c in results if c is not None]


# ---------------------------------------------------------------------------
# Mode (a): Math / QA Majority & Log-Probability Weighted Voting
# ---------------------------------------------------------------------------

def select_math_qa(candidates: List[Candidate], voting: str = "logprob") -> SelectionResult:
    """Select best answer via majority voting or log-probability weighted voting.

    voting:
      - "majority": pure count majority (tie-break by highest mean logprob)
      - "logprob" : softmax-stabilized exp(mean_logprob) weighted voting
                    (falls back to uniform weight 1.0 when logprobs unavailable)
    """
    valid = [c for c in candidates if not c.error and c.content.strip()]
    if not valid:
        first_err = candidates[0].error if candidates else "no candidates"
        return SelectionResult(
            mode="math",
            selected_index=-1,
            selected_answer="",
            selected_content="",
            verified=None,
            vote_summary={"error": first_err, "voting": voting},
            candidates=candidates,
        )

    have_lps = [c.mean_logprob for c in valid if c.mean_logprob is not None and math.isfinite(c.mean_logprob)]
    max_lp = max(have_lps) if have_lps else 0.0

    buckets: Dict[str, Dict[str, Any]] = {}
    for c in valid:
        raw_ans = extract_final_answer(c.content)
        norm = normalize_answer(raw_ans)
        if voting == "logprob" and c.mean_logprob is not None and math.isfinite(c.mean_logprob):
            weight = math.exp(max(-50.0, c.mean_logprob - max_lp))
        else:
            weight = 1.0

        b = buckets.setdefault(
            norm,
            {
                "display": raw_ans,
                "count": 0,
                "weight": 0.0,
                "indices": [],
                "best_cand": c,
            },
        )
        b["count"] += 1
        b["weight"] += weight
        b["indices"].append(c.index)
        if _finite_logprob(c) > _finite_logprob(b["best_cand"]):
            b["best_cand"] = c
            b["display"] = raw_ans

    is_maj = voting == "majority"
    winner_norm, winner = max(
        buckets.items(),
        key=lambda kv: (
            kv[1]["count"] if is_maj else kv[1]["weight"],
            kv[1]["weight"] if is_maj else kv[1]["count"],
            _finite_logprob(kv[1]["best_cand"]),
            -kv[1]["best_cand"].index,
        ),
    )

    best_cand: Candidate = winner["best_cand"]
    total_weight = sum(b["weight"] for b in buckets.values())
    summary = {
        "voting": voting,
        "logprobs_available": bool(have_lps),
        "total_valid": len(valid),
        "winner_normalized": winner_norm,
        "winner_votes": winner["count"],
        "winner_weight_share": (winner["weight"] / total_weight) if (math.isfinite(total_weight) and total_weight > 0) else 0.0,
        "tally": {
            k: {"display": v["display"], "count": v["count"], "weight": round(v["weight"], 6), "indices": v["indices"]}
            for k, v in sorted(buckets.items(), key=lambda kv: (-kv[1]["weight"], -kv[1]["count"]))
        },
    }
    return SelectionResult(
        mode="math",
        selected_index=best_cand.index,
        selected_answer=winner["display"],
        selected_content=best_cand.content,
        verified=None,
        vote_summary=summary,
        candidates=candidates,
    )


# ---------------------------------------------------------------------------
# Mode (b): Coding Execution-Verified Best-of-N
# ---------------------------------------------------------------------------

def verify_code_candidate(
    code: str,
    verify_cmd: str,
    code_filename: str = "solution.py",
    verify_timeout: float = 15.0,
) -> VerifyResult:
    """Write extracted code to an isolated temp dir and run verify_cmd."""
    t0 = time.monotonic()
    v_timeout = max(0.1, float(verify_timeout)) if math.isfinite(verify_timeout) else 15.0
    safe_name = Path(code_filename).name or "solution.py"
    if safe_name in ("", ".", ".."):
        safe_name = "solution.py"
    with tempfile.TemporaryDirectory(prefix="tts_verify_") as tmpdir:
        code_path = Path(tmpdir) / safe_name
        code_path.write_text(code, encoding="utf-8")

        try:
            argv = [
                tok.replace("{file}", str(code_path)).replace("{dir}", tmpdir)
                for tok in shlex.split(verify_cmd)
            ]
        except ValueError as exc:
            return VerifyResult(
                passed=False,
                returncode=2,
                stdout="",
                stderr=f"invalid verify_cmd syntax: {exc}",
                extracted_code=code,
                elapsed_s=time.monotonic() - t0,
            )
        if not argv:
            return VerifyResult(
                passed=False,
                returncode=2,
                stdout="",
                stderr="empty verify_cmd",
                extracted_code=code,
                elapsed_s=time.monotonic() - t0,
            )

        _env_allowlist = ("PATH", "HOME", "TMP", "TMPDIR", "TEMP", "PYTHONPATH", "SYSTEMROOT")
        env = {k: os.environ[k] for k in _env_allowlist if k in os.environ}
        env["TTS_CODE_FILE"] = str(code_path)
        env["TTS_WORK_DIR"] = tmpdir
        env["PYTHONPATH"] = tmpdir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

        try:
            proc = subprocess.run(
                argv,
                shell=False,
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=v_timeout,
            )
            return VerifyResult(
                passed=(proc.returncode == 0),
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                extracted_code=code,
                elapsed_s=time.monotonic() - t0,
            )
        except subprocess.TimeoutExpired as exc:
            return VerifyResult(
                passed=False,
                returncode=124,
                stdout=(exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
                stderr=f"verification timed out after {v_timeout:.1f}s",
                extracted_code=code,
                elapsed_s=time.monotonic() - t0,
            )
        except OSError as exc:
            return VerifyResult(
                passed=False,
                returncode=-1,
                stdout="",
                stderr=f"verification command failed to launch: {exc}",
                extracted_code=code,
                elapsed_s=time.monotonic() - t0,
            )


def run_code_best_of_n(
    n: int,
    concurrency: int,
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: float,
    verify_cmd: str,
    code_filename: str = "solution.py",
    preferred_lang: str = "python",
    verify_timeout: float = 15.0,
    api_key: Optional[str] = None,
    seed: Optional[int] = None,
) -> SelectionResult:
    """Sample candidates in parallel, verify each as it finishes, and adopt first PASS."""
    workers = max(1, min(n, concurrency))
    candidates: List[Candidate] = []
    verify_results: Dict[int, VerifyResult] = {}
    winner: Optional[Candidate] = None

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                sample_one,
                i,
                base_url,
                model,
                messages,
                temperature,
                top_p,
                max_tokens,
                timeout,
                api_key,
                seed,
                True,
            ): i
            for i in range(n)
        }
        for fut in concurrent.futures.as_completed(futs):
            cand = fut.result()
            candidates.append(cand)
            if cand.error or not cand.content.strip():
                continue
            code = extract_code_block(cand.content, preferred_lang=preferred_lang)
            vr = verify_code_candidate(
                code=code,
                verify_cmd=verify_cmd,
                code_filename=code_filename,
                verify_timeout=verify_timeout,
            )
            verify_results[cand.index] = vr
            if vr.passed:
                winner = cand
                # Cancel any not-yet-started futures for immediate adoption
                for pending in futs:
                    pending.cancel()
                break

    candidates.sort(key=lambda c: c.index)

    if winner is not None:
        return SelectionResult(
            mode="code",
            selected_index=winner.index,
            selected_answer=verify_results[winner.index].extracted_code,
            selected_content=winner.content,
            verified=True,
            vote_summary={
                "sampled": len(candidates),
                "verified_checked": len(verify_results),
                "passed_index": winner.index,
                "verify_cmd": verify_cmd,
            },
            candidates=candidates,
            verify_results=verify_results,
        )

    # No candidate passed: return highest-logprob valid candidate for inspection
    valid = [c for c in candidates if not c.error and c.content.strip()]
    fallback = max(valid, key=lambda c: (_finite_logprob(c), -c.index)) if valid else None

    return SelectionResult(
        mode="code",
        selected_index=fallback.index if fallback else -1,
        selected_answer=verify_results[fallback.index].extracted_code if (fallback and fallback.index in verify_results) else "",
        selected_content=fallback.content if fallback else "",
        verified=False,
        vote_summary={
            "sampled": len(candidates),
            "verified_checked": len(verify_results),
            "passed_index": None,
            "verify_cmd": verify_cmd,
        },
        candidates=candidates,
        verify_results=verify_results,
    )


# ---------------------------------------------------------------------------
# Built-in Mock Self-Test (--self-test)
# ---------------------------------------------------------------------------

def _make_mock_response(text: str, token_logprobs: List[float]) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
                "logprobs": {
                    "content": [{"token": f"t{i}", "logprob": lp} for i, lp in enumerate(token_logprobs)]
                },
            }
        ],
    }


def run_self_test() -> int:
    """Run offline self-test suite with a local mock OpenAI-compatible HTTP server."""
    # 1. Unit checks: nested \boxed{} & normalization
    assert extract_final_answer(r"<think>draft \boxed{99}</think>Therefore $\boxed{\dfrac{3}{4}}$.") == r"\dfrac{3}{4}"
    assert normalize_answer(r"\dfrac{3}{4}") == r"\frac{3}{4}"
    assert normalize_answer("$42.0$") == "42"
    assert extract_final_answer("Step 1\nFinal Answer: 17") == "17"
    assert extract_final_answer("Line 1\n128") == "128"
    assert "def fib" in extract_code_block("<think>```python\nbad\n```</think>\n```python\ndef fib(n): return n\n```")

    # 2. Spin up local mock OpenAI server
    scenario_lock = threading.Lock()
    scenario_state: Dict[str, Any] = {"responses": [], "idx": 0}

    class MockHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            req_json = json.loads(body) if body else {}
            seed = req_json.get("seed")
            with scenario_lock:
                resps = scenario_state["responses"]
                if isinstance(seed, int) and 0 <= seed < len(resps):
                    payload = resps[seed]
                else:
                    payload = resps[scenario_state["idx"] % len(resps)]
                    scenario_state["idx"] += 1
            out = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    class ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    server = ReusableTCPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}/v1/chat/completions"
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        msgs = [{"role": "user", "content": "What is 6 * 7?"}]

        # 2a. Math/QA Majority Voting test (3 votes for 42 vs 2 votes for 41)
        scenario_state["responses"] = [
            _make_mock_response(r"Let's compute: \boxed{41}", [-0.2, -0.2]),
            _make_mock_response(r"Clearly \boxed{42}", [-0.3, -0.3]),
            _make_mock_response(r"Result: \boxed{42}", [-0.25, -0.25]),
            _make_mock_response(r"Oops \boxed{41}", [-0.2, -0.2]),
            _make_mock_response(r"<think>check</think>Final: \boxed{42.0}", [-0.15, -0.15]),
        ]
        scenario_state["idx"] = 0
        cands = sample_parallel(5, 5, base_url, "mock-model", msgs, 0.7, 0.95, 256, 5.0, seed=0)
        res_maj = select_math_qa(cands, voting="majority")
        assert normalize_answer(res_maj.selected_answer) == "42", f"expected 42, got {res_maj.selected_answer}"
        assert res_maj.vote_summary["winner_votes"] == 3
        assert res_maj.selected_index == 4  # highest logprob among the '42' candidates

        # 2b. Math/QA Log-Probability Weighted Voting test
        # Two low-confidence wrong answers (mean_lp = -3.0) vs one high-confidence right answer (mean_lp = -0.05)
        scenario_state["responses"] = [
            _make_mock_response(r"\boxed{99}", [-3.0, -3.0]),
            _make_mock_response(r"\boxed{99}", [-3.0, -3.0]),
            _make_mock_response(r"\boxed{42}", [-0.05, -0.05]),
        ]
        scenario_state["idx"] = 0
        cands_lp = sample_parallel(3, 3, base_url, "mock-model", msgs, 0.7, 0.95, 256, 5.0, seed=0)
        res_lp = select_math_qa(cands_lp, voting="logprob")
        assert normalize_answer(res_lp.selected_answer) == "42", f"expected 42 under logprob voting, got {res_lp.selected_answer}"
        assert res_lp.vote_summary["logprobs_available"] is True

        # 2c. Coding Execution-Verified Best-of-N test (candidates 0 & 1 buggy, candidate 2 passes)
        scenario_state["responses"] = [
            _make_mock_response("```python\ndef fact(n):\n    return n + 1\n```", [-0.2, -0.2]),
            _make_mock_response("```python\ndef fact(n):\n    return 1 / 0\n```", [-0.1, -0.1]),
            _make_mock_response(
                "<think>use loop</think>\n```python\ndef fact(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r\n```",
                [-0.3, -0.3],
            ),
            _make_mock_response("```python\ndef fact(n):\n    return 0\n```", [-0.2, -0.2]),
        ]
        scenario_state["idx"] = 0
        verify_cmd = f'{shlex.quote(sys.executable)} -c "import solution; assert solution.fact(0)==1 and solution.fact(5)==120"'
        res_code = run_code_best_of_n(
            n=4,
            concurrency=2,
            base_url=base_url,
            model="mock-model",
            messages=[{"role": "user", "content": "Write fact(n) in Python."}],
            temperature=0.7,
            top_p=0.95,
            max_tokens=256,
            timeout=5.0,
            verify_cmd=verify_cmd,
            seed=0,
        )
        assert res_code.verified is True, f"expected verified=True, got {res_code.verify_results}"
        assert res_code.selected_index == 2, f"expected candidate 2, got {res_code.selected_index}"
        assert "def fact(n):" in res_code.selected_answer

        # 2d. Coding failure-path test (all candidates fail -> verified=False, no crash)
        scenario_state["responses"] = [
            _make_mock_response("```python\ndef fact(n): return -1\n```", [-0.4]),
            _make_mock_response("```python\ndef fact(n): return -2\n```", [-0.1]),
        ]
        scenario_state["idx"] = 0
        res_fail = run_code_best_of_n(
            n=2,
            concurrency=2,
            base_url=base_url,
            model="mock-model",
            messages=[{"role": "user", "content": "Write fact(n)."}],
            temperature=0.7,
            top_p=0.95,
            max_tokens=256,
            timeout=5.0,
            verify_cmd=verify_cmd,
            seed=0,
        )
        assert res_fail.verified is False
        assert res_fail.selected_index == 1  # highest logprob fallback
    finally:
        server.shutdown()
        server.server_close()

    print("tts_best_of_n --self-test: ALL 5 TEST SUITES PASSED (extract, majority, logprob, code-pass, code-fail)")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Lightweight Test-Time Scaling (Best-of-N / Self-Consistency / Execution-Verified) client for strata serve."
    )
    p.add_argument("--self-test", action="store_true", help="Run offline mock self-test suite and exit.")
    p.add_argument("--mode", choices=["math", "qa", "code"], default="math", help="Selection mode (default: math).")
    p.add_argument("--voting", choices=["majority", "logprob"], default="logprob", help="Voting rule for math/qa mode (default: logprob).")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"Chat completions endpoint (default: {DEFAULT_BASE_URL}).")
    p.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""), help="Optional Bearer API key.")
    p.add_argument("--model", default="default", help="Model name sent in API payload.")
    p.add_argument("--n", type=int, default=8, help="Number of candidates to sample (default: 8).")
    p.add_argument("--concurrency", type=int, default=4, help="Max concurrent requests (default: 4).")
    p.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7).")
    p.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling (default: 0.95).")
    p.add_argument("--max-tokens", type=int, default=2048, help="Max tokens per candidate (default: 2048).")
    p.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds (default: 120).")
    p.add_argument("--seed", type=int, default=None, help="Optional base RNG seed (candidate i uses seed+i).")
    p.add_argument("--system", default="", help="Optional system prompt.")
    p.add_argument("--prompt", default="", help="User prompt text.")
    p.add_argument("--prompt-file", default="", help="Read user prompt from file (or '-' for stdin).")
    p.add_argument("--verify-cmd", default="", help="Verification command for --mode code (supports {file} and {dir}).")
    p.add_argument("--code-file", default="solution.py", help="Filename written in temp dir for --mode code (default: solution.py).")
    p.add_argument("--lang", default="python", help="Preferred fenced code block language (default: python).")
    p.add_argument("--verify-timeout", type=float, default=15.0, help="Verification command timeout in seconds (default: 15).")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    prompt = args.prompt
    if args.prompt_file:
        if args.prompt_file == "-":
            prompt = sys.stdin.read()
        else:
            prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if not prompt.strip():
        parser.error("--prompt or --prompt-file is required (or pass --self-test).")

    messages: List[Dict[str, str]] = []
    if args.system.strip():
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt})

    if args.mode == "code":
        if not args.verify_cmd.strip():
            parser.error("--verify-cmd is required in --mode code.")
        result = run_code_best_of_n(
            n=args.n,
            concurrency=args.concurrency,
            base_url=args.base_url,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            verify_cmd=args.verify_cmd,
            code_filename=args.code_file,
            preferred_lang=args.lang,
            verify_timeout=args.verify_timeout,
            api_key=args.api_key or None,
            seed=args.seed,
        )
    else:
        cands = sample_parallel(
            n=args.n,
            concurrency=args.concurrency,
            base_url=args.base_url,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            api_key=args.api_key or None,
            seed=args.seed,
            request_logprobs=True,
        )
        result = select_math_qa(cands, voting=args.voting)

    if args.as_json:
        out = {
            "mode": result.mode,
            "selected_index": result.selected_index,
            "selected_answer": result.selected_answer,
            "verified": result.verified,
            "vote_summary": result.vote_summary,
            "candidates": [
                {
                    "index": c.index,
                    "mean_logprob": c.mean_logprob,
                    "token_count": c.token_count,
                    "latency_s": round(c.latency_s, 3),
                    "error": c.error,
                }
                for c in result.candidates
            ],
        }
        print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(f"[tts_best_of_n] mode={result.mode} selected_index={result.selected_index} verified={result.verified}")
        print(f"[tts_best_of_n] summary={json.dumps(result.vote_summary, ensure_ascii=False, allow_nan=False)}")
        print(result.selected_answer)

    if args.mode == "code" and not result.verified:
        return 1
    return 0 if result.selected_index >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
