#!/usr/bin/env python3
"""
think_budget_sweep.py — Thinking-budget × accuracy × speed sweep orchestrator.
Runs tools/task_quality_harness.py across configured arms and writes per-arm JSON,
sweep.json, and sweep.md. Stdlib-only.
"""
from __future__ import annotations

import argparse
import http.server
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_ARMS: List[Dict[str, Any]] = [
    {"name": "server_reserve_2048", "max_tokens": 2048, "reasoning_budget": None},
    {"name": "app_default_8192", "max_tokens": 8192, "reasoning_budget": None},
    {"name": "budget768", "max_tokens": 8192, "reasoning_budget": 768},
    {"name": "budget2048", "max_tokens": 8192, "reasoning_budget": 2048},
    {"name": "budget4096", "max_tokens": 8192, "reasoning_budget": 4096},
]


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            tf.write(text)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


class _MockChatHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        try:
            length = max(0, int(self.headers.get("Content-Length", "0")))
        except ValueError:
            length = 0
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            req = json.loads(raw_body.decode("utf-8"))
        except Exception:
            req = {}
        if not isinstance(req, dict):
            req = {}

        stream = bool(req.get("stream", False))
        budget = req.get("reasoning_budget_tokens")
        try:
            max_tokens = max(1, int(req.get("max_tokens") or 2048))
        except (TypeError, ValueError):
            max_tokens = 2048
        budget_int: Optional[int] = None
        if budget is not None:
            try:
                budget_int = int(budget)
            except (TypeError, ValueError):
                budget_int = None
        if budget_int is not None and budget_int > 0:
            think_tok = min(budget_int, 120)
        else:
            think_tok = 90 if max_tokens <= 2048 else 150
        ans_tok = 40
        comp_tok = think_tok + ans_tok

        reasoning_text = f"Mock reasoning (budget={budget}, max_tokens={max_tokens})."
        answer_text = "これはモック応答です。FINAL_ANSWER: 42"
        usage = {
            "prompt_tokens": 32,
            "completion_tokens": comp_tok,
            "total_tokens": 32 + comp_tok,
            "completion_tokens_details": {"reasoning_tokens": think_tok},
        }

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            chunks = [
                {
                    "id": "mock-cmpl",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"reasoning_content": reasoning_text}, "finish_reason": None}],
                },
                {
                    "id": "mock-cmpl",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": answer_text}, "finish_reason": "stop"}],
                    "usage": usage,
                },
            ]
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            body = json.dumps(
                {
                    "id": "mock-cmpl",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "reasoning_content": reasoning_text,
                                "content": answer_text,
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def start_mock_server() -> tuple[http.server.ThreadingHTTPServer, str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockChatHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1/chat/completions"


def select_arms(arms_arg: Optional[str]) -> List[Dict[str, Any]]:
    if not arms_arg:
        return list(DEFAULT_ARMS)
    wanted = [a.strip() for a in arms_arg.split(",") if a.strip()]
    by_name = {a["name"]: a for a in DEFAULT_ARMS}
    unknown = [w for w in wanted if w not in by_name]
    if unknown:
        raise ValueError(f"Unknown arm(s): {', '.join(unknown)}. Valid arms: {', '.join(by_name)}")
    return [by_name[w] for w in wanted]


def render_sweep_md(arm_summaries: Sequence[Dict[str, Any]], *, mock: bool = False) -> str:
    lines: List[str] = [
        "# Thinking-Budget Sweep Summary",
        "",
    ]
    if mock:
        lines.append("> **MOCK MODE**: Results below were generated against the local stub server (plumbing proof only, not real GPU/model measurements).")
        lines.append("")
    lines.extend(
        [
            "> **Caution**: 18 items means 1 item = 5.6pp; treat small deltas as noise and prefer `repeats >= 3` for decisions.",
            "",
            "| Arm | Overall Pass % | JA Score Mean | Code Pass | Reason Pass | Answer Trunc % | Think Trunc % | Median Think Tok | Total Wall (s) | Aggregate Output (tok/s) |",
            "| --- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in arm_summaries:
        arm = s.get("arm", "unknown")
        overall_pct = f"{_safe_float(s.get('overall_pass_rate', 0.0)) * 100.0:.1f}%"
        ja_mean = f"{_safe_float(s.get('ja_score_mean', 0.0)):.1f}"
        code_pass = str(s.get("code_pass_at_1", "0/0"))
        reason_pass = str(s.get("reason_pass_at_1", "0/0"))
        ans_trunc_pct = f"{_safe_float(s.get('answer_truncation_rate', 0.0)) * 100.0:.1f}%"
        think_trunc_pct = f"{_safe_float(s.get('think_truncation_rate', 0.0)) * 100.0:.1f}%"
        raw_med = s.get("think_tokens_median", 0)
        med_think = 0 if (raw_med is None or (isinstance(raw_med, float) and not math.isfinite(raw_med))) else raw_med
        wall_s = f"{_safe_float(s.get('total_wall_s', 0.0)):.2f}"
        tok_s = f"{_safe_float(s.get('aggregate_output_tok_s', 0.0)):.2f}"
        lines.append(
            f"| `{arm}` | {overall_pct} | {ja_mean} | {code_pass} | {reason_pass} | "
            f"{ans_trunc_pct} | {think_trunc_pct} | {med_think} | {wall_s} | {tok_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_sweep(
    *,
    endpoint: str,
    model: str,
    dataset: Path,
    repeats: int,
    out_dir: Path,
    arms: Sequence[Dict[str, Any]],
    mock: bool = False,
    arm_timeout_s: float = 3600.0,
) -> Dict[str, Any]:
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if not math.isfinite(arm_timeout_s) or arm_timeout_s <= 0.0:
        raise ValueError(f"arm_timeout_s must be finite and > 0, got {arm_timeout_s}")

    out_dir.mkdir(parents=True, exist_ok=True)
    harness_script = Path(__file__).resolve().parent / "task_quality_harness.py"

    server: Optional[http.server.ThreadingHTTPServer] = None
    active_endpoint = endpoint
    if mock:
        server, active_endpoint = start_mock_server()

    arm_summaries: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    try:
        for arm_cfg in arms:
            arm_name = arm_cfg["name"]
            arm_json = out_dir / f"{arm_name}.json"
            cmd = [
                sys.executable,
                str(harness_script),
                "--endpoint",
                active_endpoint,
                "--model",
                model,
                "--arm",
                arm_name,
                "--dataset",
                str(dataset),
                "--max-tokens",
                str(arm_cfg["max_tokens"]),
                "--repeats",
                str(repeats),
                "--out-json",
                str(arm_json),
            ]
            if arm_cfg.get("reasoning_budget") is not None:
                cmd.extend(["--reasoning-budget", str(arm_cfg["reasoning_budget"])])

            print(f"=== Running arm: {arm_name} (max_tokens={arm_cfg['max_tokens']}, budget={arm_cfg.get('reasoning_budget')}) ===", flush=True)
            subprocess.run(cmd, check=True, timeout=arm_timeout_s)
            arm_summaries.append(json.loads(arm_json.read_text(encoding="utf-8")))
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

    sweep_data: Dict[str, Any] = {
        "mock": mock,
        "endpoint": active_endpoint,
        "model": model,
        "dataset": str(dataset),
        "repeats": repeats,
        "elapsed_s": round(max(0.0, time.perf_counter() - t_start), 2),
        "arms": arm_summaries,
    }
    _atomic_write_text(out_dir / "sweep.json", json.dumps(sweep_data, ensure_ascii=False, indent=2))
    _atomic_write_text(out_dir / "sweep.md", render_sweep_md(arm_summaries, mock=mock))
    return sweep_data


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Strata Thinking-Budget Sweep Runner")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8095/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent / "datasets" / "strata_task_bench_v1.json")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms", default=None, help="Comma-separated subset of arm names")
    ap.add_argument("--mock", action="store_true", help="Run against a local stub OpenAI-compatible server")
    ap.add_argument("--arm-timeout", type=float, default=3600.0, help="Per-arm subprocess timeout in seconds")
    args = ap.parse_args(argv)

    arms = select_arms(args.arms)
    run_sweep(
        endpoint=args.endpoint,
        model=args.model,
        dataset=args.dataset,
        repeats=args.repeats,
        out_dir=args.out_dir,
        arms=arms,
        mock=args.mock,
        arm_timeout_s=args.arm_timeout,
    )
    print(f"Sweep complete: {args.out_dir / 'sweep.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
