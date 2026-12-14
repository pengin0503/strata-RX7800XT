#!/usr/bin/env python3
"""
tts_ttrsi.py — Test-Time Recursive Self-Improvement (TT-RSI) client for `strata serve`.

Opt-in standalone CLI tool (PR #14 Package E1) targeting Strata's OpenAI-compatible
`/v1/chat/completions` endpoint.

Pipeline:
  1. Initial N-candidate generation (diverse seeds / reasoning lenses).
  2. Iterative rounds (r = 1..max_rounds):
     a. Optional sandboxed Python snippet execution verification (`--verify-python`).
     b. Cross-critique & contradiction detection across candidates.
     c. Synthesis & regeneration resolving detected contradictions and verification failures.
     d. Convergence check & early stopping (or token budget stop).

Zero third-party dependencies: uses only Python 3 standard library (`urllib.request`, etc.),
ready to run on Windows 11 PowerShell without `pip install`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import difflib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class TokenBudget:
    max_total_tokens: int = 8192
    max_tokens_per_call: int = 1024
    prompt_tokens_used: int = 0
    completion_tokens_used: int = 0

    @property
    def total_used(self) -> int:
        return self.prompt_tokens_used + self.completion_tokens_used

    @property
    def remaining(self) -> int:
        return max(0, self.max_total_tokens - self.total_used)

    def exhausted(self) -> bool:
        return self.total_used >= self.max_total_tokens

    def allocate_for_call(self, requested: Optional[int] = None) -> int:
        cap = self.max_tokens_per_call if requested is None else min(requested, self.max_tokens_per_call)
        return max(0, min(cap, self.remaining))

    def record(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens_used += max(0, int(prompt_tokens))
        self.completion_tokens_used += max(0, int(completion_tokens))

    def to_dict(self) -> Dict[str, int]:
        return {
            "max_total_tokens": self.max_total_tokens,
            "max_tokens_per_call": self.max_tokens_per_call,
            "prompt_tokens_used": self.prompt_tokens_used,
            "completion_tokens_used": self.completion_tokens_used,
            "total_used": self.total_used,
            "remaining": self.remaining,
        }


@dataclasses.dataclass
class CodeCheckResult:
    candidate_id: str
    block_index: int
    passed: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class Candidate:
    candidate_id: str
    lens: str
    content: str
    seed: int
    temperature: float
    code_checks: List[CodeCheckResult] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "lens": self.lens,
            "content": self.content,
            "seed": self.seed,
            "temperature": self.temperature,
            "code_checks": [c.to_dict() for c in self.code_checks],
        }


@dataclasses.dataclass
class RoundTrace:
    round_index: int
    critique: str
    contradictions_found: bool
    critic_converged: bool
    synthesized: str
    similarity_to_prev: float
    code_checks: List[CodeCheckResult]
    converged: bool
    tokens_after_round: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_index": self.round_index,
            "critique": self.critique,
            "contradictions_found": self.contradictions_found,
            "critic_converged": self.critic_converged,
            "synthesized": self.synthesized,
            "similarity_to_prev": round(self.similarity_to_prev, 4),
            "code_checks": [c.to_dict() for c in self.code_checks],
            "converged": self.converged,
            "tokens_after_round": self.tokens_after_round,
        }


@dataclasses.dataclass
class TTRSIResult:
    final_answer: str
    stop_reason: str
    rounds_completed: int
    initial_candidates: List[Candidate]
    rounds: List[RoundTrace]
    budget: TokenBudget
    elapsed_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_answer": self.final_answer,
            "stop_reason": self.stop_reason,
            "rounds_completed": self.rounds_completed,
            "initial_candidates": [c.to_dict() for c in self.initial_candidates],
            "rounds": [r.to_dict() for r in self.rounds],
            "budget": self.budget.to_dict(),
            "elapsed_sec": round(self.elapsed_sec, 4),
        }


# ---------------------------------------------------------------------------
# Helpers: Token estimation, similarity, Python snippet verification
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    # Conservative heuristic that handles both ASCII and CJK reasonably well.
    ascii_chars = len(text.encode("ascii", "ignore"))
    non_ascii = len(text) - ascii_chars
    return max(1, (ascii_chars + 3) // 4 + non_ascii)


def normalize_for_similarity(text: str) -> str:
    return " ".join(text.split())


def text_similarity(a: str, b: str) -> float:
    na = normalize_for_similarity(a)
    nb = normalize_for_similarity(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


_PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)


def extract_python_blocks(text: str) -> List[str]:
    return [m.group(1).strip() for m in _PYTHON_BLOCK_RE.finditer(text) if m.group(1).strip()]


def run_python_verification(
    candidate_id: str,
    text: str,
    timeout_sec: float = 5.0,
    max_blocks: int = 3,
) -> List[CodeCheckResult]:
    timeout_sec = max(0.1, float(timeout_sec)) if math.isfinite(timeout_sec) else 5.0
    blocks = extract_python_blocks(text)[:max_blocks]
    results: List[CodeCheckResult] = []
    for idx, code in enumerate(blocks):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".py",
                encoding="utf-8",
                delete=False,
            ) as tf:
                tf.write(code + "\n")
                tmp_path = tf.name
            proc = subprocess.run(
                [sys.executable, "-I", tmp_path],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            results.append(
                CodeCheckResult(
                    candidate_id=candidate_id,
                    block_index=idx,
                    passed=(proc.returncode == 0),
                    returncode=proc.returncode,
                    stdout=proc.stdout[:1000],
                    stderr=proc.stderr[:1000],
                    timed_out=False,
                )
            )
        except subprocess.TimeoutExpired as exc:
            stdout_s = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
            stderr_s = (exc.stderr or "") if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
            results.append(
                CodeCheckResult(
                    candidate_id=candidate_id,
                    block_index=idx,
                    passed=False,
                    returncode=-1,
                    stdout=stdout_s[:1000],
                    stderr=(stderr_s or f"Timeout after {timeout_sec:.1f}s")[:1000],
                    timed_out=True,
                )
            )
        except Exception as exc:  # pragma: no cover
            results.append(
                CodeCheckResult(
                    candidate_id=candidate_id,
                    block_index=idx,
                    passed=False,
                    returncode=-1,
                    stdout="",
                    stderr=f"{type(exc).__name__}: {exc}",
                    timed_out=False,
                )
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
    return results


def format_code_checks(checks: List[CodeCheckResult]) -> str:
    if not checks:
        return "None (no Python code blocks executed)."
    lines: List[str] = []
    for c in checks:
        status = "PASS" if c.passed else ("TIMEOUT" if c.timed_out else f"FAIL(rc={c.returncode})")
        detail = c.stdout.strip() if c.passed else (c.stderr.strip() or c.stdout.strip())
        detail_short = detail.replace("\n", " | ")[:240] if detail else "(no output)"
        lines.append(f"- [{c.candidate_id} block #{c.block_index}] {status}: {detail_short}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Chat Completions Client (OpenAI-compatible / `strata serve`)
# ---------------------------------------------------------------------------

TransportFn = Callable[[Dict[str, Any]], Dict[str, Any]]


class OpenAICompatClient:
    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: Optional[str] = None,
        timeout_sec: float = 180.0,
        enable_thinking: Optional[bool] = None,
        cvec_enabled: Optional[bool] = None,
        transport: Optional[TransportFn] = None,
    ) -> None:
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout_sec = max(0.1, float(timeout_sec)) if math.isfinite(timeout_sec) else 180.0
        self.enable_thinking = enable_thinking
        self.cvec_enabled = cvec_enabled
        self._transport = transport

    def _http_post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if urllib.parse.urlparse(self.endpoint).scheme not in ("http", "https"):
            raise ValueError(f"Unsupported endpoint URL scheme: {self.endpoint!r}")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, allow_nan=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            finally:
                exc.close()
            raise RuntimeError(f"HTTP {exc.code} from {self.endpoint}: {body[:500]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to connect to {self.endpoint}: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON response from {self.endpoint}: {exc}") from exc

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float = 0.6,
        seed: Optional[int] = None,
        stage: str = "generate",
    ) -> Tuple[str, int, int]:
        safe_temp = float(temperature) if math.isfinite(temperature) else 0.6
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": safe_temp,
            "max_tokens": max(1, int(max_tokens)),
            "stream": False,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(self.enable_thinking)}
        if self.cvec_enabled is not None:
            payload["control_vector"] = bool(self.cvec_enabled)
        if self._transport is not None:
            # Pass stage hint only for local mock transport testing; never sent over HTTP.
            payload["_ttrsi_stage"] = stage
            data = self._transport(payload)
        else:
            data = self._http_post(payload)

        if not isinstance(data, dict):
            raise RuntimeError(f"Expected JSON object in API response, got {type(data).__name__}")
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices in API response: {data}")
        msg = choices[0].get("message") or {}
        content = (msg.get("content") or "").strip()

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        p_raw = usage.get("prompt_tokens")
        c_raw = usage.get("completion_tokens")
        prompt_tok = (
            int(p_raw)
            if isinstance(p_raw, (int, float)) and not isinstance(p_raw, bool) and math.isfinite(p_raw) and p_raw >= 0
            else sum(estimate_tokens(m.get("content", "")) for m in messages)
        )
        comp_tok = (
            int(c_raw)
            if isinstance(c_raw, (int, float)) and not isinstance(c_raw, bool) and math.isfinite(c_raw) and c_raw >= 0
            else estimate_tokens(content)
        )
        return content, prompt_tok, comp_tok


# ---------------------------------------------------------------------------
# TT-RSI Engine
# ---------------------------------------------------------------------------

DEFAULT_LENSES: Tuple[str, ...] = (
    "Direct first-principles derivation",
    "Edge-case and counterexample audit",
    "Alternative method and independent cross-check",
    "Concise formal verification",
)


_CONTRADICTIONS_RE = re.compile(r"CONTRADICTIONS\s*:\s*(YES|NO)")
_CONVERGED_RE = re.compile(r"CONVERGED\s*:\s*(YES|NO)")


def parse_critique_signals(critique_text: str) -> Tuple[bool, bool]:
    """
    Parse structured signals from critique text:
      CONTRADICTIONS: YES | NO
      CONVERGED: YES | NO
    Falls back to keyword heuristics if tags are omitted.
    """
    upper = critique_text.upper()
    m_contra = _CONTRADICTIONS_RE.search(upper)
    m_conv = _CONVERGED_RE.search(upper)

    if m_contra:
        contradictions = m_contra.group(1) == "YES"
    else:
        contradictions = any(
            kw in upper for kw in ("CONTRADICTION", "INCONSISTEN", "BUG", "ERROR", "FAIL", "矛盾", "誤り")
        )

    if m_conv:
        critic_converged = m_conv.group(1) == "YES"
    else:
        critic_converged = not contradictions

    return contradictions, critic_converged


class TTRSIOrchestrator:
    def __init__(
        self,
        client: OpenAICompatClient,
        n_candidates: int = 3,
        max_rounds: int = 3,
        budget: Optional[TokenBudget] = None,
        convergence_threshold: float = 0.92,
        initial_temperature: float = 0.65,
        critique_temperature: float = 0.1,
        synthesis_temperature: float = 0.25,
        verify_python: bool = False,
        python_timeout_sec: float = 5.0,
        concurrency: int = 3,
        system_prompt: Optional[str] = None,
        base_seed: int = 100,
    ) -> None:
        self.client = client
        self.n_candidates = max(1, int(n_candidates))
        self.max_rounds = max(0, int(max_rounds))
        self.budget = budget or TokenBudget()
        self.convergence_threshold = float(convergence_threshold) if math.isfinite(convergence_threshold) else 0.92
        self.initial_temperature = float(initial_temperature) if math.isfinite(initial_temperature) else 0.65
        self.critique_temperature = float(critique_temperature) if math.isfinite(critique_temperature) else 0.1
        self.synthesis_temperature = float(synthesis_temperature) if math.isfinite(synthesis_temperature) else 0.25
        self.verify_python = bool(verify_python)
        self.python_timeout_sec = max(0.1, float(python_timeout_sec)) if math.isfinite(python_timeout_sec) else 5.0
        self.concurrency = max(1, int(concurrency))
        self.system_prompt = system_prompt or (
            "You are a rigorous reasoning assistant. Be concise, verify edge cases once, "
            "and avoid repetitive self-doubt loops."
        )
        self.base_seed = int(base_seed)

    def _generate_single_initial(self, idx: int, prompt: str, alloc_tokens: int) -> Tuple[Candidate, int, int]:
        lens = DEFAULT_LENSES[idx % len(DEFAULT_LENSES)]
        seed = self.base_seed + idx
        temp = max(0.0, min(1.2, self.initial_temperature + (idx - 1) * 0.1))
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Approach lens: {lens}\n\n"
                    f"Task:\n{prompt}\n\n"
                    "Provide a clear, complete solution using the specified approach lens."
                ),
            },
        ]
        content, ptok, ctok = self.client.chat(
            messages=messages,
            max_tokens=alloc_tokens,
            temperature=temp,
            seed=seed,
            stage=f"initial_{idx}",
        )
        cand = Candidate(
            candidate_id=f"C{idx + 1}",
            lens=lens,
            content=content,
            seed=seed,
            temperature=round(temp, 3),
        )
        if self.verify_python:
            cand.code_checks = run_python_verification(
                cand.candidate_id, cand.content, timeout_sec=self.python_timeout_sec
            )
        return cand, ptok, ctok

    def _build_candidate_parts(
        self,
        prompt: str,
        candidates: List[Candidate],
        prev_synthesis: Optional[str],
        prev_label: str,
        *,
        include_lens: bool,
    ) -> List[str]:
        parts = [f"Task:\n{prompt}\n"]
        if prev_synthesis is not None:
            parts.append(f"{prev_label}:\n{prev_synthesis}\n")
        for c in candidates:
            header = f"=== Candidate {c.candidate_id} ({c.lens}) ===" if include_lens else f"=== Candidate {c.candidate_id} ==="
            parts.append(f"{header}\n{c.content}\n")
            if self.verify_python and c.code_checks:
                label = f"Python verification for {c.candidate_id}" if include_lens else "Python verification"
                parts.append(f"{label}:\n{format_code_checks(c.code_checks)}\n")
        return parts

    def _run_critique(
        self,
        round_idx: int,
        prompt: str,
        candidates: List[Candidate],
        prev_synthesis: Optional[str],
    ) -> Tuple[str, bool, bool]:
        alloc = self.budget.allocate_for_call()
        if alloc <= 0:
            return "", False, False

        parts = self._build_candidate_parts(
            prompt, candidates, prev_synthesis, f"Previous Synthesized Answer (Round {round_idx - 1})", include_lens=True
        )
        parts.append(
            "Critically compare all candidates above:\n"
            "1. List any factual, mathematical, logical, or code contradictions between candidates.\n"
            "2. Note any failed Python verification checks or missed edge cases.\n"
            "3. End with two exact status lines:\n"
            "CONTRADICTIONS: YES or NO\n"
            "CONVERGED: YES or NO"
        )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "\n".join(parts)},
        ]
        critique_text, ptok, ctok = self.client.chat(
            messages=messages,
            max_tokens=alloc,
            temperature=self.critique_temperature,
            seed=self.base_seed + 1000 + round_idx,
            stage=f"critique_r{round_idx}",
        )
        self.budget.record(ptok, ctok)
        contradictions, critic_converged = parse_critique_signals(critique_text)
        return critique_text, contradictions, critic_converged

    def _run_synthesis(
        self,
        round_idx: int,
        prompt: str,
        candidates: List[Candidate],
        critique: str,
        prev_synthesis: Optional[str],
    ) -> str:
        alloc = self.budget.allocate_for_call()
        if alloc <= 0:
            return prev_synthesis or (candidates[0].content if candidates else "")

        parts = self._build_candidate_parts(
            prompt, candidates, prev_synthesis, "Previous Synthesized Answer", include_lens=False
        )
        parts.append(f"=== Cross-Critique (Round {round_idx}) ===\n{critique}\n")
        parts.append(
            "Synthesize a single, unified, corrected final answer that resolves every contradiction "
            "and verification issue identified in the critique. Output only the improved answer."
        )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "\n".join(parts)},
        ]
        synth_text, ptok, ctok = self.client.chat(
            messages=messages,
            max_tokens=alloc,
            temperature=self.synthesis_temperature,
            seed=self.base_seed + 2000 + round_idx,
            stage=f"synthesis_r{round_idx}",
        )
        self.budget.record(ptok, ctok)
        return synth_text

    def run(self, prompt: str) -> TTRSIResult:
        t0 = time.monotonic()

        # Phase 1: Initial N-candidate generation
        initial_candidates: List[Candidate] = []
        per_cand_alloc = self.budget.allocate_for_call()
        if per_cand_alloc > 0:
            workers = min(self.concurrency, self.n_candidates)
            if workers <= 1:
                for i in range(self.n_candidates):
                    alloc = self.budget.allocate_for_call()
                    if alloc <= 0:
                        break
                    cand, ptok, ctok = self._generate_single_initial(i, prompt, alloc)
                    self.budget.record(ptok, ctok)
                    initial_candidates.append(cand)
            else:
                # Divide available budget safely across parallel initial workers.
                split_alloc = max(1, min(self.budget.max_tokens_per_call, self.budget.remaining // self.n_candidates))
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = [
                        ex.submit(self._generate_single_initial, i, prompt, split_alloc)
                        for i in range(self.n_candidates)
                    ]
                    for fut in futs:
                        cand, ptok, ctok = fut.result()
                        self.budget.record(ptok, ctok)
                        initial_candidates.append(cand)

        if not initial_candidates:
            return TTRSIResult(
                final_answer="",
                stop_reason="token_budget_exhausted",
                rounds_completed=0,
                initial_candidates=[],
                rounds=[],
                budget=self.budget,
                elapsed_sec=time.monotonic() - t0,
            )

        # Pick best initial baseline (preferring passing python checks if enabled).
        def _cand_rank(c: Candidate) -> Tuple[int, int]:
            if not c.code_checks:
                return (0, len(c.content))
            passed = sum(1 for x in c.code_checks if x.passed)
            failed = sum(1 for x in c.code_checks if not x.passed)
            return (passed - 2 * failed, len(c.content))

        best_answer = max(initial_candidates, key=_cand_rank).content
        active_candidates = list(initial_candidates)
        prev_synthesis: Optional[str] = None
        rounds: List[RoundTrace] = []
        stop_reason = "max_rounds"

        if self.max_rounds == 0:
            stop_reason = "no_refinement_rounds"
        elif self.budget.exhausted():
            stop_reason = "token_budget_exhausted"
        else:
            for r in range(1, self.max_rounds + 1):
                if self.budget.exhausted():
                    stop_reason = "token_budget_exhausted"
                    break

                critique, contradictions, critic_converged = self._run_critique(
                    r, prompt, active_candidates, prev_synthesis
                )
                if self.budget.exhausted():
                    rounds.append(
                        RoundTrace(
                            round_index=r,
                            critique=critique,
                            contradictions_found=contradictions,
                            critic_converged=critic_converged,
                            synthesized=best_answer,
                            similarity_to_prev=1.0,
                            code_checks=[],
                            converged=False,
                            tokens_after_round=self.budget.total_used,
                        )
                    )
                    stop_reason = "token_budget_exhausted"
                    break

                synthesized = self._run_synthesis(r, prompt, active_candidates, critique, prev_synthesis)
                synth_checks: List[CodeCheckResult] = []
                if self.verify_python:
                    synth_checks = run_python_verification(
                        f"S{r}", synthesized, timeout_sec=self.python_timeout_sec
                    )
                any_code_failed = any(not chk.passed for chk in synth_checks)

                compare_base = prev_synthesis if prev_synthesis is not None else best_answer
                sim = text_similarity(compare_base, synthesized)
                converged = (
                    (not contradictions)
                    and (not any_code_failed)
                    and (critic_converged or sim >= self.convergence_threshold)
                )

                rounds.append(
                    RoundTrace(
                        round_index=r,
                        critique=critique,
                        contradictions_found=contradictions,
                        critic_converged=critic_converged,
                        synthesized=synthesized,
                        similarity_to_prev=sim,
                        code_checks=synth_checks,
                        converged=converged,
                        tokens_after_round=self.budget.total_used,
                    )
                )

                best_answer = synthesized
                prev_synthesis = synthesized
                # Feed the synthesized candidate into the next round alongside the strongest anchor.
                active_candidates = [
                    Candidate(
                        candidate_id=f"S{r}",
                        lens=f"Round {r} synthesis",
                        content=synthesized,
                        seed=self.base_seed + 2000 + r,
                        temperature=self.synthesis_temperature,
                        code_checks=synth_checks,
                    ),
                    active_candidates[0],
                ]

                if converged:
                    stop_reason = "converged"
                    break

        return TTRSIResult(
            final_answer=best_answer,
            stop_reason=stop_reason,
            rounds_completed=len(rounds),
            initial_candidates=initial_candidates,
            rounds=rounds,
            budget=self.budget,
            elapsed_sec=time.monotonic() - t0,
        )


# ---------------------------------------------------------------------------
# Self-Test Suite (offline mock transport)
# ---------------------------------------------------------------------------

def _make_mock_transport() -> TransportFn:
    def _resp(text: str, ptok: int = 80, ctok: int = 60) -> Dict[str, Any]:
        return {
            "id": "mock-ttrsi",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": ptok, "completion_tokens": ctok, "total_tokens": ptok + ctok},
        }

    def transport(payload: Dict[str, Any]) -> Dict[str, Any]:
        stage = payload.get("_ttrsi_stage", "")
        if stage == "initial_0":
            # Deliberately flawed code (off-by-one bug) to test contradiction + Python verifier.
            return _resp(
                "Candidate 1 says sum of squares 1..5 is 30.\n"
                "```python\n"
                "vals = [i*i for i in range(1, 5)]\n"
                "assert sum(vals) == 55, f'got {sum(vals)}'\n"
                "print(sum(vals))\n"
                "```",
                ptok=90,
                ctok=70,
            )
        if stage == "initial_1":
            return _resp(
                "Candidate 2 computes 1^2 + 2^2 + 3^2 + 4^2 + 5^2 = 1 + 4 + 9 + 16 + 25 = 55.\n"
                "```python\n"
                "res = sum(i*i for i in range(1, 6))\n"
                "assert res == 55\n"
                "print(res)\n"
                "```",
                ptok=90,
                ctok=65,
            )
        if stage == "initial_2":
            return _resp(
                "Using formula n(n+1)(2n+1)/6 for n=5 gives 5*6*11/6 = 55.",
                ptok=90,
                ctok=40,
            )
        if stage == "critique_r1":
            return _resp(
                "Contradiction detected: C1 used range(1, 5) producing 30 and failed Python assertion; "
                "C2 and C3 agree on 55.\n"
                "CONTRADICTIONS: YES\n"
                "CONVERGED: NO",
                ptok=120,
                ctok=45,
            )
        if stage == "synthesis_r1":
            return _resp(
                "The sum of squares from 1 to 5 is 55 (1 + 4 + 9 + 16 + 25 = 55, matching n(n+1)(2n+1)/6).\n"
                "```python\n"
                "res = sum(i*i for i in range(1, 6))\n"
                "assert res == 55\n"
                "print(res)\n"
                "```",
                ptok=140,
                ctok=60,
            )
        if stage == "critique_r2":
            return _resp(
                "All arithmetic and Python verification checks pass cleanly with no contradictions.\n"
                "CONTRADICTIONS: NO\n"
                "CONVERGED: YES",
                ptok=110,
                ctok=35,
            )
        if stage == "synthesis_r2":
            return _resp(
                "The sum of squares from 1 to 5 is 55 (1 + 4 + 9 + 16 + 25 = 55, matching n(n+1)(2n+1)/6).\n"
                "```python\n"
                "res = sum(i*i for i in range(1, 6))\n"
                "assert res == 55\n"
                "print(res)\n"
                "```",
                ptok=110,
                ctok=60,
            )
        return _resp("Fallback mock response.", ptok=30, ctok=20)

    return transport


def run_self_test() -> int:
    print("[tts_ttrsi --self-test] Running TT-RSI pipeline verification...")
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if cond:
            print(f"  [PASS] {msg}")
        else:
            print(f"  [FAIL] {msg}")
            failures.append(msg)

    # Test 1: Full pipeline (N=3 -> critique -> synthesis -> early convergence at round 2) + Python verification
    client = OpenAICompatClient(
        endpoint="http://127.0.0.1:8080/v1/chat/completions",
        model="mock-qwen4",
        transport=_make_mock_transport(),
    )
    orch = TTRSIOrchestrator(
        client=client,
        n_candidates=3,
        max_rounds=4,
        budget=TokenBudget(max_total_tokens=4000, max_tokens_per_call=512),
        convergence_threshold=0.92,
        verify_python=True,
        python_timeout_sec=5.0,
        concurrency=3,
    )
    res = orch.run("Compute the sum of squares from 1 to 5 and verify with Python.")

    check(len(res.initial_candidates) == 3, "Initial N=3 candidates generated")
    c1_checks = res.initial_candidates[0].code_checks
    c2_checks = res.initial_candidates[1].code_checks
    check(len(c1_checks) == 1 and not c1_checks[0].passed, "Python verifier caught off-by-one bug in C1")
    check(len(c2_checks) == 1 and c2_checks[0].passed and "55" in c2_checks[0].stdout, "Python verifier passed C2 (stdout=55)")
    check(res.rounds_completed == 2, f"Early convergence stopped at round 2 of max_rounds=4 (got {res.rounds_completed})")
    check(res.stop_reason == "converged", f"stop_reason == 'converged' (got {res.stop_reason})")
    check(res.rounds[0].contradictions_found is True, "Round 1 critique detected contradiction")
    check(res.rounds[1].contradictions_found is False and res.rounds[1].converged is True, "Round 2 converged with zero contradictions")
    check(res.rounds[1].similarity_to_prev >= 0.99, f"Round 2 similarity to Round 1 >= 0.99 (got {res.rounds[1].similarity_to_prev:.4f})")
    check("55" in res.final_answer, "Final synthesized answer contains verified result '55'")
    check(len(res.rounds[1].code_checks) == 1 and res.rounds[1].code_checks[0].passed, "Final synthesized Python block passed")
    check(0 < res.budget.total_used <= res.budget.max_total_tokens, f"Token budget tracked ({res.budget.total_used}/{res.budget.max_total_tokens})")

    # Test 2: Token budget exhaustion stops cleanly before max_rounds
    tight_budget = TokenBudget(max_total_tokens=450, max_tokens_per_call=200)
    orch_tight = TTRSIOrchestrator(
        client=client,
        n_candidates=3,
        max_rounds=4,
        budget=tight_budget,
        verify_python=False,
        concurrency=1,
    )
    res_tight = orch_tight.run("Compute the sum of squares from 1 to 5.")
    check(res_tight.stop_reason == "token_budget_exhausted", f"Tight budget stopped cleanly (got {res_tight.stop_reason})")
    check(res_tight.rounds_completed < 4, f"Tight budget did not run all 4 rounds (got {res_tight.rounds_completed})")
    check(bool(res_tight.final_answer), "Tight budget still returned a usable best candidate")

    # Test 3: Python timeout guard
    timeout_checks = run_python_verification(
        "T0",
        "```python\nimport time\ntime.sleep(3)\n```",
        timeout_sec=0.3,
    )
    check(len(timeout_checks) == 1 and timeout_checks[0].timed_out and not timeout_checks[0].passed, "Python verifier enforces timeout guard")

    if failures:
        print(f"[tts_ttrsi --self-test] FAILED ({len(failures)} failures)")
        return 1
    print("[tts_ttrsi --self-test] ALL CHECKS PASSED")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Test-Time Recursive Self-Improvement (TT-RSI) client for `strata serve` (/v1/chat/completions)."
    )
    ap.add_argument("--self-test", action="store_true", help="Run offline end-to-end mock pipeline self-test and exit.")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions", help="OpenAI-compatible chat completions URL.")
    ap.add_argument("--model", default="qwen4", help="Model name sent to the API.")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY"), help="Optional Bearer API key.")
    ap.add_argument("--prompt", default=None, help="User prompt text.")
    ap.add_argument("--prompt-file", default=None, help="Path to a UTF-8 file containing the user prompt.")
    ap.add_argument("--system-prompt", default=None, help="Optional custom system prompt.")
    ap.add_argument("--n-candidates", type=int, default=3, help="Number of initial diverse candidates (N).")
    ap.add_argument("--max-rounds", type=int, default=3, help="Maximum critique-synthesis refinement rounds (R).")
    ap.add_argument("--max-total-tokens", type=int, default=8192, help="Hard upper bound on cumulative prompt+completion tokens.")
    ap.add_argument("--max-tokens-per-call", type=int, default=1024, help="Per-request max_tokens cap.")
    ap.add_argument("--convergence-threshold", type=float, default=0.92, help="Similarity ratio threshold for early convergence.")
    ap.add_argument("--temperature", type=float, default=0.65, help="Base temperature for initial candidate generation.")
    ap.add_argument("--concurrency", type=int, default=3, help="Parallel worker count for initial candidate generation.")
    ap.add_argument("--timeout", type=float, default=180.0, help="HTTP request timeout in seconds.")
    ap.add_argument("--verify-python", action="store_true", help="Execute fenced ```python blocks in isolated subprocesses for verification.")
    ap.add_argument("--python-timeout", type=float, default=5.0, help="Timeout per Python verification block in seconds.")
    ap.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=None, help="Explicitly set chat_template_kwargs.enable_thinking=true.")
    ap.add_argument("--no-thinking", dest="enable_thinking", action="store_false", help="Explicitly set chat_template_kwargs.enable_thinking=false.")
    ap.add_argument("--cvec-on", dest="cvec_enabled", action="store_true", default=None, help="Explicitly enable loaded control vector per request.")
    ap.add_argument("--cvec-off", dest="cvec_enabled", action="store_false", help="Explicitly disable loaded control vector per request.")
    ap.add_argument("--seed", type=int, default=100, help="Base RNG seed.")
    ap.add_argument("--json", action="store_true", help="Emit full JSON trace to stdout instead of plain final answer.")
    ap.add_argument("--out", default=None, help="Optional file path to save full JSON trace.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            prompt = f.read()
    if not prompt or not prompt.strip():
        ap.error("Either --prompt, --prompt-file, or --self-test is required.")

    client = OpenAICompatClient(
        endpoint=args.endpoint,
        model=args.model,
        api_key=args.api_key,
        timeout_sec=args.timeout,
        enable_thinking=args.enable_thinking,
        cvec_enabled=args.cvec_enabled,
    )
    budget = TokenBudget(
        max_total_tokens=args.max_total_tokens,
        max_tokens_per_call=args.max_tokens_per_call,
    )
    orch = TTRSIOrchestrator(
        client=client,
        n_candidates=args.n_candidates,
        max_rounds=args.max_rounds,
        budget=budget,
        convergence_threshold=args.convergence_threshold,
        initial_temperature=args.temperature,
        verify_python=args.verify_python,
        python_timeout_sec=args.python_timeout,
        concurrency=args.concurrency,
        system_prompt=args.system_prompt,
        base_seed=args.seed,
    )
    result = orch.run(prompt)

    json_text = (
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
        if (args.out or args.json)
        else ""
    )
    if args.out:
        out_parent = os.path.dirname(os.path.abspath(args.out))
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)
        fd, tmp_out = tempfile.mkstemp(dir=out_parent or ".", prefix=".tmp_ttrsi_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(json_text + "\n")
                f.flush()
            os.replace(tmp_out, args.out)
        except BaseException:
            try:
                os.unlink(tmp_out)
            except OSError:
                pass
            raise

    if args.json:
        print(json_text)
    else:
        print(result.final_answer)
        print(
            f"\n[tt-rsi] stop_reason={result.stop_reason} rounds={result.rounds_completed} "
            f"tokens={result.budget.total_used}/{result.budget.max_total_tokens} "
            f"elapsed={result.elapsed_sec:.2f}s",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
