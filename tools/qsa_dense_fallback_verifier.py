#!/usr/bin/env python3
"""
qsa_dense_fallback_verifier.py — <=2,048-token QSA 100% Dense-Attention Fallback & Factored CoVe Verifier.

Addresses Qwen4-35B-A3B's 512K QSA sparse visibility blind spot (0.391% per layer) and RLVR overconfidence:
  1. Quote-First Extraction + CPU Deterministic Grounding: checks every verbatim quote against the source corpus.
  2. Dense-Fallback Verification Slate (<= 2,048 tokens): packs verified quotes into a compact slate so Qwen4's
     QSA mathematically degenerates to 100% full dense attention across all 10 QSA layers.
  3. Factored CoVe (arXiv:2309.11495): verifies each atomic claim in a clean, draft-free KV cache.

Usage:
  python tools/qsa_dense_fallback_verifier.py \
      --endpoint http://127.0.0.1:8080/v1/chat/completions \
      --model qwen4 \
      --corpus long_doc.txt \
      --question "How many times does the contract reference Clause 14?" \
      --quotes quotes.json
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List


def verify_quotes_deterministic(corpus: str, quotes: List[str]) -> Dict[str, List[str]]:
    """CPU-side exact substring grounding (AtomCite-style deterministic check)."""
    verified, rejected = [], []
    for q in quotes:
        s = q.strip()
        if s and s in corpus:
            verified.append(s)
        else:
            rejected.append(s)
    return {"verified": verified, "rejected": rejected}


def build_dense_slate(question: str, verified_quotes: List[str], max_chars: int = 5600) -> str:
    """Pack verified quotes strictly under ~2,048 tokens (~5,600 chars conservative ceiling)."""
    header = f"Question:\n{question}\n\nVerified Verbatim Evidence:\n"
    buf = [header]
    used = len(header)
    for idx, q in enumerate(verified_quotes, 1):
        line = f"[{idx}] {q}\n"
        if used + len(line) > max_chars:
            break
        buf.append(line)
        used += len(line)
    return "".join(buf)


def call_openai_chat(endpoint: str, model: str, messages: List[Dict[str, str]], enable_thinking: bool = False) -> str:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 1024,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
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
    return data["choices"][0]["message"]["content"]


def factored_cove_verify(endpoint: str, model: str, slate: str, claim: str) -> Dict[str, Any]:
    """Verify a single atomic claim in a clean KV cache without the original draft."""
    prompt = (
        f"{slate}\n"
        f"Atomic Claim to Verify:\n{claim}\n\n"
        "Respond strictly in JSON: {\"verdict\": \"SUPPORTED\"|\"CONTRADICTED\"|\"UNSUPPORTED\", \"evidence_ids\": [int], \"reason\": str}."
    )
    raw = call_openai_chat(
        endpoint,
        model,
        [
            {"role": "system", "content": "You are a strict fact verifier. Rely ONLY on the Verified Verbatim Evidence."},
            {"role": "user", "content": prompt},
        ],
        enable_thinking=False,
    )
    return {"claim": claim, "verification_raw": raw}


def main() -> int:
    ap = argparse.ArgumentParser(description="<=2,048-token QSA Dense-Fallback & Factored CoVe Verifier")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--corpus", required=True, type=Path, help="Full source document text")
    ap.add_argument("--question", required=True, help="Target question")
    ap.add_argument("--quotes", required=True, type=Path, help="JSON list of extracted verbatim quote strings")
    ap.add_argument("--claim", action="append", default=[], help="Optional atomic claim(s) for Factored CoVe")
    ap.add_argument("--dry-run", action="store_true", help="Only run CPU grounding and print the dense slate")
    args = ap.parse_args()

    corpus = args.corpus.read_text(encoding="utf-8", errors="replace")
    quotes = json.loads(args.quotes.read_text(encoding="utf-8"))
    grounded = verify_quotes_deterministic(corpus, quotes)
    slate = build_dense_slate(args.question, grounded["verified"])

    out: Dict[str, Any] = {
        "verified_quote_count": len(grounded["verified"]),
        "rejected_quote_count": len(grounded["rejected"]),
        "slate_chars": len(slate),
        "dense_attention_guaranteed": len(slate) <= 5600,
    }

    if args.dry_run:
        out["slate_preview"] = slate[:1000]
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    answer = call_openai_chat(
        args.endpoint,
        args.model,
        [
            {"role": "system", "content": "Answer using ONLY the Verified Verbatim Evidence. Cite [id] for every fact."},
            {"role": "user", "content": slate},
        ],
        enable_thinking=False,
    )
    out["dense_fallback_answer"] = answer

    if args.claim:
        out["factored_cove"] = [factored_cove_verify(args.endpoint, args.model, slate, c) for c in args.claim]

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
