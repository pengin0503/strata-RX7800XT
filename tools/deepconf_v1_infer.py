#!/usr/bin/env python3
"""
deepconf_v1_infer.py — DeepConf-high + V1-Infer Pairwise Verification Orchestrator (v7.0 Axis 5 / Phase X).

Implements inference-time compute scaling for RX 7800 XT B=4 parallel slots:
  1. Generates N parallel trajectories (default 4) with `logprobs=True`.
  2. Computes per-trajectory lowest-window group confidence (DeepConf-high) and prunes low-confidence traces.
  3. Runs V1-Infer pairwise tournament verification among surviving candidates in a clean KV cache (LCB-v6 Hard +23.7 pp).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import urllib.parse
import urllib.request
from typing import Any, Dict, List


def group_confidence_score(token_logprobs: List[float], window: int = 16) -> float:
    """DeepConf-high score: minimum sliding-window mean logprob (higher is more confident)."""
    vals = [float(x) for x in token_logprobs if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))]
    if not vals:
        return -10.0
    win = max(1, int(window))
    if len(vals) <= win:
        return sum(vals) / len(vals)
    cur = sum(vals[:win])
    best_min = cur / win
    for i in range(win, len(vals)):
        cur += vals[i] - vals[i - win]
        best_min = min(best_min, cur / win)
    return best_min


def sample_trajectory(endpoint: str, model: str, prompt: str, temp: float = 0.6, seed: int = 0) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "seed": seed,
        "max_tokens": 2048,
        "logprobs": True,
    }
    if urllib.parse.urlparse(endpoint).scheme not in ("http", "https"):
        raise ValueError(f"Unsupported endpoint URL scheme: {endpoint!r}")
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ch = data["choices"][0]
    content = ch["message"]["content"]
    lps: List[float] = []
    for t in ((ch.get("logprobs") or {}).get("content") or []):
        if not isinstance(t, dict):
            continue
        raw_lp = t.get("logprob")
        if isinstance(raw_lp, (int, float)) and not isinstance(raw_lp, bool) and math.isfinite(float(raw_lp)):
            lps.append(float(raw_lp))
    return {"seed": seed, "content": content, "deepconf": group_confidence_score(lps)}


def pairwise_judge(endpoint: str, model: str, prompt: str, a: str, b: str) -> str:
    judge_prompt = (
        f"Task:\n{prompt}\n\n"
        f"Candidate A:\n{a}\n\n"
        f"Candidate B:\n{b}\n\n"
        "Compare Candidate A and Candidate B strictly for correctness, edge cases, and completeness. "
        "Reply with ONLY 'A' or 'B'."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": judge_prompt}],
        "temperature": 0.0,
        "max_tokens": 8,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if urllib.parse.urlparse(endpoint).scheme not in ("http", "https"):
        raise ValueError(f"Unsupported endpoint URL scheme: {endpoint!r}")
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    verdict = data["choices"][0]["message"]["content"].strip().upper()
    return "B" if verdict.startswith("B") else "A"


def select_top_deepconf(trajectories: List[Dict[str, Any]], keep_k: int = 2) -> List[Dict[str, Any]]:
    ranked = sorted(trajectories, key=lambda x: x["deepconf"], reverse=True)
    return ranked[: max(1, min(keep_k, len(ranked)))]


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepConf-high + V1-Infer Orchestrator")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--keep-k", type=int, default=2)
    args = ap.parse_args()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.n_samples) as ex:
        futs = [ex.submit(sample_trajectory, args.endpoint, args.model, args.prompt, 0.6, i) for i in range(args.n_samples)]
        trajs = [f.result() for f in futs]

    survivors = select_top_deepconf(trajs, args.keep_k)
    winner = survivors[0]
    for challenger in survivors[1:]:
        if pairwise_judge(args.endpoint, args.model, args.prompt, winner["content"], challenger["content"]) == "B":
            winner = challenger

    print(json.dumps({"winner_seed": winner["seed"], "winner_deepconf": round(winner["deepconf"], 4), "answer": winner["content"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
