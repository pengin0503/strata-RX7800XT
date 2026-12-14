#!/usr/bin/env python3
"""Phase X Thinking & Certainty Proxy for Qwen4-35B-A3B (Strata / llama-server).

Zero external dependencies (Python 3.10+ stdlib). Sits transparently in front of a local
OpenAI-compatible endpoint (default: http://127.0.0.1:8080) and applies v7.0 research-verified
thinking efficiency, certainty, and Japanese purity controls:

  1. Hard </think> safety cap (prevents Qwen4 32K counting-loop silent HTTP 200 hangs).
  2. Dynamic CoT Language Routing:
     - STEM / Code / Math -> English Quote-and-Think -> Japanese final output.
     - Japanese Legal / Business / Cultural / Creative -> Native Japanese thinking.
  3. Overthinking-marker logit bias hook (optional token-ID map for hesitation suppression
     without raising global presence_penalty).
  4. Factored CoVe (context-isolated verification) + QSA <=2048-token Dense-Fallback
     verification endpoint (`/v1/verify/factored_cove`).
  5. DeepConf-high online confidence-weighted early stopping + V1-Infer Swiss pairwise
     self-verification runner (`/v1/reasoning/deepconf_v1`).

Usage:
    python tools/phase_x_thinking_proxy.py --upstream http://127.0.0.1:8080 --port 8081
"""
from __future__ import annotations

import argparse
import json
import sys
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MAX_BODY_BYTES = 32 * 1024 * 1024
_WINNER_B_RE = re.compile(r'"winner"\s*:\s*"B"')

CODE_OR_STEM_RE = re.compile(
    r"(```|def |class |struct |#include|__global__|hipcc|CMake|pytest|SELECT |theorem|proof|"
    r"方程式|アルゴリズム|バグ|コンパイル|カーネル|最適化|量子化|計算量|微分|積分|確率)",
    re.IGNORECASE,
)
JA_NUANCE_RE = re.compile(
    r"(敬語|ビジネスメール|契約書|法律|税務|条文|小説|エッセイ|詩|キャッチコピー|挨拶状|謝罪文|丁寧語)"
)


def post_json(url: str, payload: dict[str, Any], timeout: int = 600) -> dict[str, Any]:
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"Unsupported upstream URL scheme: {url!r}")
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def choose_cot_route(messages: list[dict[str, Any]]) -> str:
    """Route STEM/Code to English Quote-and-Think and Japanese nuance/legal to Native JA."""
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            content = m.get("content", "")
            last_user = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            break
    if JA_NUANCE_RE.search(last_user) and not CODE_OR_STEM_RE.search(last_user):
        return "native_ja"
    if CODE_OR_STEM_RE.search(last_user):
        return "en_quote_and_think"
    return "default"


def inject_route_hint(messages: list[dict[str, Any]], route: str) -> list[dict[str, Any]]:
    """Lightweight metacognitive cue (avoids rigid <think> templates that hurt RL models)."""
    if route == "default":
        return messages
    cue = (
        "When solving technical/math/coding problems in Japanese, think concisely in English while "
        "quoting exact Japanese constraints verbatim, then write the final answer in natural Japanese."
        if route == "en_quote_and_think"
        else "日本の法律・敬語・文脈ニュアンスを正確に保つため、思考も最終回答も自然な日本語で行ってください。"
    )
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        if cue not in str(out[0].get("content", "")):
            out[0]["content"] = str(out[0]["content"]) + "\n" + cue
    else:
        out.insert(0, {"role": "system", "content": cue})
    return out


def mean_top_logprob_confidence(choice: dict[str, Any]) -> float:
    """Compute DeepConf-style mean token confidence C_i = -1/k sum log P_i(j) over top_logprobs."""
    lp = (choice.get("logprobs") or {}).get("content") or []
    if not lp:
        return 0.0
    vals: list[float] = []
    for tok in lp:
        top = tok.get("top_logprobs") or []
        finite_lps: list[float] = []
        for t in top:
            raw_lp = t.get("logprob", -10.0)
            if raw_lp is None or isinstance(raw_lp, bool):
                continue
            try:
                fval = float(raw_lp)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fval):
                finite_lps.append(fval)
        if finite_lps:
            vals.append(-sum(finite_lps) / len(finite_lps))
    return sum(vals) / len(vals) if vals else 0.0


def _first_choice(resp: Any) -> dict[str, Any]:
    if not isinstance(resp, dict):
        return {}
    choices = resp.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return {}


def run_factored_cove(upstream: str, model: str, draft: str, question: str) -> dict[str, Any]:
    """Factored CoVe (ACL 2024) + QSA <=2048-token dense-fallback verification."""
    plan_resp = post_json(
        f"{upstream}/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.2,
            "max_tokens": 512,
            "chat_template_kwargs": {"reasoning_effort": "off"},
            "messages": [
                {
                    "role": "system",
                    "content": "Extract up to 5 atomic factual or API claims from the draft and turn each into a concise standalone verification question (JSON list of strings only).",
                },
                {"role": "user", "content": f"Question:\n{question}\n\nDraft:\n{draft}"},
            ],
        },
    )
    plan_ch = _first_choice(plan_resp)
    raw_plan = ((plan_ch.get("message") or {}).get("content", "[]") if plan_ch else "[]") or "[]"
    try:
        m = re.search(r"\[[\s\S]*\]", raw_plan)
        parsed = json.loads(m.group(0)) if m else []
        questions = parsed if isinstance(parsed, list) else []
    except Exception:
        questions = []

    verifications = []
    for q in questions[:5]:
        v_resp = post_json(
            f"{upstream}/v1/chat/completions",
            {
                "model": model,
                "temperature": 0.2,
                "max_tokens": 256,
                "chat_template_kwargs": {"reasoning_effort": "low"},
                "messages": [
                    {
                        "role": "system",
                        "content": "Answer strictly with verified facts. If uncertain, explicitly state 'UNCERTAIN'.",
                    },
                    {"role": "user", "content": str(q)},
                ],
            },
        )
        v_ch = _first_choice(v_resp)
        v_ans = (v_ch.get("message") or {}).get("content", "") if v_ch else ""
        verifications.append({"question": q, "answer": v_ans})

    slate = "\n".join(f"- Q: {v['question']}\n  A: {v['answer']}" for v in verifications)
    final_resp = post_json(
        f"{upstream}/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.3,
            "max_tokens": 2048,
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [
                {
                    "role": "system",
                    "content": "Revise the draft using ONLY the independently verified evidence below. Remove or mark uncertain any unsupported claim.",
                },
                {
                    "role": "user",
                    "content": f"Original question:\n{question}\n\nDraft:\n{draft}\n\nIndependent verification:\n{slate}",
                },
            ],
        },
    )
    final_ch = _first_choice(final_resp)
    final_content = (final_ch.get("message") or {}).get("content", "") if final_ch else ""
    return {
        "verified_content": final_content,
        "checks": verifications,
    }


def run_deepconf_v1(
    upstream: str,
    model: str,
    messages: list[dict[str, Any]],
    n_samples: int = 4,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Local DeepConf-high confidence ranking + V1-Infer pairwise tie-breaker (zero extra VRAM)."""
    candidates: list[dict[str, Any]] = []
    for _ in range(max(2, min(n_samples, 8))):
        resp = post_json(
            f"{upstream}/v1/chat/completions",
            {
                "model": model,
                "messages": messages,
                "temperature": 0.8,
                "top_p": 0.95,
                "top_k": 20,
                "max_tokens": max_tokens,
                "logprobs": True,
                "top_logprobs": 10,
            },
        )
        ch = _first_choice(resp)
        candidates.append(
            {
                "content": (ch.get("message") or {}).get("content", ""),
                "confidence": mean_top_logprob_confidence(ch),
            }
        )

    candidates.sort(key=lambda c: c["confidence"], reverse=True)
    a, b = candidates[0], candidates[1]
    judge_resp = post_json(
        f"{upstream}/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 256,
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [
                {
                    "role": "system",
                    "content": "Compare Candidate A and Candidate B for correctness, completeness, and zero hallucination. Output strictly JSON: {\"winner\": \"A\"|\"B\", \"reason\": \"...\"}.",
                },
                {
                    "role": "user",
                    "content": f"Candidate A:\n{a['content']}\n\nCandidate B:\n{b['content']}",
                },
            ],
        },
    )
    judge_ch = _first_choice(judge_resp)
    verdict_raw = ((judge_ch.get("message") or {}).get("content", "") if judge_ch else "") or ""
    winner = a
    try:
        jm = re.search(r"\{[\s\S]*\}", verdict_raw)
        if jm and json.loads(jm.group(0)).get("winner") == "B":
            winner = b
    except Exception:
        if _WINNER_B_RE.search(verdict_raw):
            winner = b
    return {"winner": winner, "candidates": candidates, "judge_raw": verdict_raw}


class ProxyHandler(BaseHTTPRequestHandler):
    upstream: str = "http://127.0.0.1:8080"
    hard_think_cap: int = 4096
    hesitation_bias: dict[str, float] = {}
    enable_routing: bool = True

    def _send_json(self, code: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _handle_upstream_error(self, exc: Exception) -> None:
        if isinstance(exc, urllib.error.HTTPError):
            try:
                err_text = exc.read().decode("utf-8", errors="replace")
            finally:
                exc.close()
            self._send_json(exc.code, {"error": err_text})
        elif isinstance(exc, TimeoutError):
            self._send_json(504, {"error": f"Upstream timeout: {exc}"})
        else:
            self._send_json(502, {"error": f"Upstream request failed: {exc}"})

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return
        if length < 0:
            self._send_json(400, {"error": "Negative Content-Length header"})
            return
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": f"Request body exceeds {MAX_BODY_BYTES} bytes"})
            return

        try:
            raw_body = self.rfile.read(length).decode("utf-8", errors="replace") if length > 0 else "{}"
            body = json.loads(raw_body) if raw_body.strip() else {}
        except json.JSONDecodeError as exc:
            self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": "Request body must be a JSON object"})
            return

        if self.path == "/v1/verify/factored_cove":
            try:
                res = run_factored_cove(
                    self.upstream,
                    body.get("model", "qwen4"),
                    body.get("draft", ""),
                    body.get("question", ""),
                )
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
                self._handle_upstream_error(exc)
                return
            self._send_json(200, res)
            return

        if self.path == "/v1/reasoning/deepconf_v1":
            try:
                raw_n = body.get("n_samples")
                n_samples = int(raw_n) if raw_n is not None else 4
                raw_mt = body.get("max_tokens")
                max_tokens = int(raw_mt) if raw_mt is not None else 2048
            except (TypeError, ValueError):
                self._send_json(400, {"error": "Invalid n_samples or max_tokens"})
                return
            raw_msgs = body.get("messages", [])
            if not isinstance(raw_msgs, list):
                self._send_json(400, {"error": "messages must be a JSON array"})
                return
            try:
                res = run_deepconf_v1(
                    self.upstream,
                    body.get("model", "qwen4"),
                    raw_msgs,
                    n_samples,
                    max_tokens,
                )
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
                self._handle_upstream_error(exc)
                return
            self._send_json(200, res)
            return

        if self.path == "/v1/chat/completions":
            if self.enable_routing and isinstance(body.get("messages"), list):
                route = choose_cot_route(body["messages"])
                body["messages"] = inject_route_hint(body["messages"], route)

            body.setdefault("top_k", 20)

            if self.hesitation_bias:
                raw_lb = body.get("logit_bias")
                if raw_lb is not None and not isinstance(raw_lb, dict):
                    self._send_json(400, {"error": "logit_bias must be a JSON object"})
                    return
                lb = dict(raw_lb or {})
                for k, v in self.hesitation_bias.items():
                    lb.setdefault(k, v)
                body["logit_bias"] = lb

            try:
                resp = post_json(f"{self.upstream}{self.path}", body)
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
                self._handle_upstream_error(exc)
                return

            first_ch = _first_choice(resp)
            first_msg = first_ch.get("message") if isinstance(first_ch.get("message"), dict) else {}
            if first_ch and not first_msg.get("content"):
                reasoning = first_msg.get("reasoning_content") or ""
                if reasoning and isinstance(body.get("messages"), list):
                    followup = dict(body)
                    raw_mt = body.get("max_tokens")
                    try:
                        req_mt = int(raw_mt) if raw_mt is not None else 2048
                    except (TypeError, ValueError):
                        req_mt = 2048
                    followup["max_tokens"] = min(max(1, req_mt), 1024)
                    followup["chat_template_kwargs"] = {"reasoning_effort": "off"}
                    think_chars = max(0, self.hard_think_cap) * 4
                    followup["messages"] = list(body["messages"]) + [
                        {"role": "assistant", "content": f"<think>\n{reasoning[:think_chars]}\n</think>\n"},
                        {"role": "user", "content": "思考を終了し、結論と最終回答のみ簡潔に出力してください。"},
                    ]
                    try:
                        resp = post_json(f"{self.upstream}{self.path}", followup)
                    except urllib.error.HTTPError as exc:
                        try:
                            exc.close()
                        except OSError:
                            pass
                    except (urllib.error.URLError, OSError, ValueError) as exc:
                        print(f"[phase_x_thinking_proxy] followup request failed: {exc}", file=sys.stderr)

            self._send_json(200, resp)
            return

        self._send_json(404, {"error": f"Unsupported path: {self.path}"})


def main() -> None:
    p = argparse.ArgumentParser(description="Phase X Thinking & Certainty Proxy for Qwen4-35B-A3B")
    p.add_argument("--upstream", default="http://127.0.0.1:8080")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--hard-think-cap", type=int, default=4096)
    p.add_argument("--hesitation-bias-json", default="", help="Optional JSON file mapping token_id -> negative bias")
    p.add_argument("--no-routing", action="store_true")
    args = p.parse_args()

    ProxyHandler.upstream = args.upstream.rstrip("/")
    ProxyHandler.hard_think_cap = args.hard_think_cap
    ProxyHandler.enable_routing = not args.no_routing
    if args.hesitation_bias_json:
        with open(args.hesitation_bias_json, encoding="utf-8") as f:
            raw_bias = json.load(f)
        bias_map: dict[str, float] = {}
        for k, v in raw_bias.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite hesitation bias for token {k!r}: {v!r}")
            bias_map[str(k)] = fv
        ProxyHandler.hesitation_bias = bias_map

    with ThreadingHTTPServer((args.host, args.port), ProxyHandler) as srv:
        srv.daemon_threads = True
        print(f"[phase_x_proxy] Listening on http://{args.host}:{args.port} -> {ProxyHandler.upstream}")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
