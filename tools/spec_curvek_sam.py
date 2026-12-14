#!/usr/bin/env python3
"""Reference implementation of the RX 7800 XT speculative decoding core:
  - e45bb952 MTP priors & orchestrator
  - FR-Spec 48K (49,152 IDs, ~56.6 MiB < 64 MiB MALL) builder & coverage verifier
  - CurveK/EVICT phase-aware Huber-EMA verify_lut_ms[4][7] (±25% clip, 7-elem PAV)
    and online optimal draft length k* in {0..5} (T = k + 1 in {1..6})
  - Auto-SAM: <= 16 MiB RAM (4 MiB dynamic SAM + 12 MiB 200K ring buffer)
    zero-cost MTP override (l_sam >= 4 Code/JSON, >= 3 JA)
  - 8-step degenerate-input circuit breaker (pos-1 accept < 0.25 -> k*=0, 16..64 tok backoff)

Python standard library only.
"""
from __future__ import annotations

import argparse
from array import array
from collections import deque
from dataclasses import dataclass
from enum import Enum
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Hardware & Model Constants (RX 7800 XT / Qwen4-35B-A3B / e45bb952 MTP)
# ---------------------------------------------------------------------------

QWEN4_VOCAB_SIZE = 248_320
FR_SPEC_VOCAB_SIZE = 49_152  # 48K IDs
UPSTREAM_DRAFT_VOCAB_SIZE = 106_299
RX7800XT_MALL_BYTES = 64 * 1024 * 1024  # 64 MiB Infinity Cache (MALL)
Q4_K_DRAFT_ROW_BYTES = 1208  # Effective Q4_K bytes/row (~56.6 MiB at 49,152 IDs)

AUTO_SAM_TOTAL_BUDGET_BYTES = 16 * 1024 * 1024  # 16 MiB hard RAM ceiling
AUTO_SAM_DYNAMIC_BUDGET_BYTES = 4 * 1024 * 1024  # 4 MiB dynamic SAM
AUTO_SAM_RING_BUDGET_BYTES = 12 * 1024 * 1024  # 12 MiB 200K ring + index
AUTO_SAM_RING_CAPACITY = 200_000

CURVEK_CTX_BUCKETS = 4
CURVEK_LUT_WIDTH = 7  # T in {0..6}, active verify widths T = k + 1 in {1..6}
CURVEK_MAX_K = 5
WARM_STATE_LUT_BYTES = CURVEK_CTX_BUCKETS * CURVEK_LUT_WIDTH * 16  # 448 B

BREAKER_WINDOW_STEPS = 8
BREAKER_MIN_POS1_ACCEPT = 0.25
BREAKER_INITIAL_BACKOFF = 16
BREAKER_MAX_BACKOFF = 64

FR_SPEC_MIN_COV_JA = 0.975
FR_SPEC_MIN_COV_CODE = 0.990

MTP_CANONICAL_ID = "e45bb952"


class DecodePhase(str, Enum):
    """Execution phase governing CurveK priors and Auto-SAM override thresholds."""

    JA_THINK = "JA_THINK"
    JA_ANSWER = "JA_ANSWER"
    CODE_THINK = "CODE_THINK"
    CODE_ANSWER = "CODE_ANSWER"
    JSON_TOOL = "JSON_TOOL"


# Calibrated e45bb952 MTP conditional per-position acceptance priors (pos 1..5)
DEFAULT_PHASE_ACCEPT_PRIORS: dict[DecodePhase, tuple[float, ...]] = {
    DecodePhase.JA_THINK: (0.76, 0.52, 0.22, 0.14, 0.10),
    DecodePhase.JA_ANSWER: (0.85, 0.80, 0.79, 0.24, 0.16),
    DecodePhase.CODE_THINK: (0.84, 0.79, 0.76, 0.26, 0.18),
    DecodePhase.CODE_ANSWER: (0.91, 0.89, 0.86, 0.80, 0.22),
    DecodePhase.JSON_TOOL: (0.96, 0.95, 0.94, 0.93, 0.92),
}

# Context length bucket boundaries in tokens: [0..4K), [4K..16K), [16K..64K), [64K+)
CTX_BUCKET_THRESHOLDS: tuple[int, int, int] = (4_096, 16_384, 65_536)

# Default RX 7800 XT verify latency LUT [4][7] in milliseconds (T=0..6)
# T=1..6 correspond to verify widths 1..6 (k=0..5). T=0 holds 0.0 sentinel.
DEFAULT_VERIFY_LUT_MS: tuple[tuple[float, ...], ...] = (
    (0.0, 5.10, 5.45, 5.85, 6.40, 7.20, 7.95),  # ctx < 4K
    (0.0, 5.40, 5.78, 6.22, 6.82, 7.68, 8.48),  # 4K <= ctx < 16K
    (0.0, 6.10, 6.55, 7.08, 7.80, 8.80, 9.72),  # 16K <= ctx < 64K
    (0.0, 7.40, 7.98, 8.65, 9.55, 10.80, 11.95),  # ctx >= 64K
)


def context_length_to_bucket(context_len: int) -> int:
    """Map current KV context length to bucket index in {0, 1, 2, 3}."""
    if context_len < CTX_BUCKET_THRESHOLDS[0]:
        return 0
    if context_len < CTX_BUCKET_THRESHOLDS[1]:
        return 1
    return 2 if context_len < CTX_BUCKET_THRESHOLDS[2] else 3


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def pav_isotonic_nondecreasing(values: Sequence[float]) -> list[float]:
    """Pool Adjacent Violators (PAV) isotonic regression for non-decreasing order.

    Runs in O(n) time (for 7-element LUT rows, < 0.2 us in native C++).
    """
    blocks: list[list[float]] = []  # [sum_val, count]
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"pav_isotonic_nondecreasing requires finite values, got {v}")
        blocks.append([fv, 1.0])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            blocks[-2][0] += blocks[-1][0]
            blocks[-2][1] += blocks[-1][1]
            blocks.pop()
    out: list[float] = []
    for total, count in blocks:
        out.extend([total / count] * int(count))
    return out


# ---------------------------------------------------------------------------
# 1. CurveK/EVICT Dynamic Draft Length Optimizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CurveKDecision:
    """Result of CurveK/EVICT online draft-length selection."""

    phase: DecodePhase
    ctx_bucket: int
    k_opt: int
    verify_width: int
    expected_accepted: float
    estimated_step_ms: float
    tokens_per_ms: float
    candidates: tuple[tuple[int, float, float, float], ...]


class CurveKEvictController:
    """Phase-aware CurveK/EVICT controller with Huber-EMA verify_lut_ms[4][7]."""

    def __init__(
        self,
        *,
        initial_lut_ms: Sequence[Sequence[float]] | None = None,
        draft_step_ms: float = 0.14,  # FR-Spec 48K MALL-resident (~0.33-0.44 ms / 3 steps)
        ema_alpha: float = 0.15,
        clip_fraction: float = 0.25,
        huber_delta_fraction: float = 0.10,
        accept_ema_alpha: float = 0.12,
    ) -> None:
        if not (math.isfinite(ema_alpha) and 0.0 < ema_alpha <= 1.0):
            raise ValueError("ema_alpha must be finite in (0, 1]")
        if not (math.isfinite(clip_fraction) and 0.0 < clip_fraction <= 1.0):
            raise ValueError("clip_fraction must be finite in (0, 1]")
        if not (math.isfinite(huber_delta_fraction) and huber_delta_fraction > 0.0):
            raise ValueError("huber_delta_fraction must be finite > 0")
        if not (math.isfinite(draft_step_ms) and draft_step_ms >= 0.0):
            raise ValueError("draft_step_ms must be finite >= 0")
        if not (math.isfinite(accept_ema_alpha) and 0.0 < accept_ema_alpha <= 1.0):
            raise ValueError("accept_ema_alpha must be finite in (0, 1]")

        src = initial_lut_ms if initial_lut_ms is not None else DEFAULT_VERIFY_LUT_MS
        if len(src) != CURVEK_CTX_BUCKETS or any(len(r) != CURVEK_LUT_WIDTH for r in src):
            raise ValueError(
                f"verify_lut_ms must have shape [{CURVEK_CTX_BUCKETS}][{CURVEK_LUT_WIDTH}]"
            )

        lut: list[list[float]] = []
        for row in src:
            parsed_row = [float(x) for x in row]
            if any(not math.isfinite(v) or v < 0.0 for v in parsed_row):
                raise ValueError("initial_lut_ms entries must be finite and >= 0.0")
            lut.append(parsed_row)
        self.verify_lut_ms: list[list[float]] = lut
        self.lut_samples: list[list[float]] = [
            [0.0] * CURVEK_LUT_WIDTH for _ in range(CURVEK_CTX_BUCKETS)
        ]
        self.draft_step_ms = float(draft_step_ms)
        self.ema_alpha = float(ema_alpha)
        self.clip_fraction = float(clip_fraction)
        self.huber_delta_fraction = float(huber_delta_fraction)
        self.accept_ema_alpha = float(accept_ema_alpha)

        self.phase_accept_probs: dict[DecodePhase, list[float]] = {
            phase: list(probs) for phase, probs in DEFAULT_PHASE_ACCEPT_PRIORS.items()
        }

    def update_verify_lut(
        self, ctx_bucket: int, verify_width: int, measured_ms: float
    ) -> float:
        """Update verify_lut_ms[ctx_bucket][verify_width] with ±25% clipped Huber-EMA + PAV."""
        if not (0 <= ctx_bucket < CURVEK_CTX_BUCKETS):
            raise ValueError(f"ctx_bucket out of range: {ctx_bucket}")
        if not (1 <= verify_width < CURVEK_LUT_WIDTH):
            raise ValueError(f"verify_width must be in 1..{CURVEK_LUT_WIDTH - 1}")
        if not math.isfinite(measured_ms) or measured_ms <= 0.0:
            raise ValueError(f"measured_ms must be positive finite, got {measured_ms}")

        cur = self.verify_lut_ms[ctx_bucket][verify_width]
        clipped = min(max(float(measured_ms), cur * (1.0 - self.clip_fraction)), cur * (1.0 + self.clip_fraction))

        residual = clipped - cur
        delta = max(1e-6, cur * self.huber_delta_fraction)
        huber_step = residual if abs(residual) <= delta else math.copysign(delta, residual)

        row = list(self.verify_lut_ms[ctx_bucket])
        row[verify_width] = cur + self.ema_alpha * huber_step
        # Enforce monotonicity across T=1..6 via PAV while keeping T=0 sentinel at 0.0
        self.verify_lut_ms[ctx_bucket] = [0.0, *pav_isotonic_nondecreasing(row[1:])]
        self.lut_samples[ctx_bucket][verify_width] += 1.0
        return self.verify_lut_ms[ctx_bucket][verify_width]

    def update_acceptance(
        self, phase: DecodePhase, drafted_k: int, accepted_draft_tokens: int
    ) -> None:
        """Update per-position conditional acceptance probabilities for `phase`."""
        if drafted_k <= 0:
            return
        accepted = max(0, min(int(accepted_draft_tokens), int(drafted_k)))
        probs = self.phase_accept_probs[phase]
        alpha = self.accept_ema_alpha
        one_minus_alpha = 1.0 - alpha

        # Every position i < accepted succeeded (1.0); first rejected position failed (0.0).
        limit = min(drafted_k, CURVEK_MAX_K, accepted + 1)
        for pos in range(limit):
            obs = 1.0 if pos < accepted else 0.0
            probs[pos] = min(max(one_minus_alpha * probs[pos] + alpha * obs, 0.01), 0.995)

    def expected_accepted_length(
        self,
        phase: DecodePhase,
        k: int,
        *,
        override_accept_probs: Sequence[float] | None = None,
    ) -> float:
        """Compute E[L(k)] = 1 + sum_{i=1..k} prod_{j=1..i} p_j."""
        if k <= 0:
            return 1.0
        probs = override_accept_probs if override_accept_probs is not None else self.phase_accept_probs[phase]
        exp_len = 1.0
        surv = 1.0
        for idx in range(min(k, len(probs))):
            raw_p = float(probs[idx])
            surv *= min(max(raw_p, 0.0), 1.0) if math.isfinite(raw_p) else 0.0
            exp_len += surv
        return exp_len

    def select_optimal_k(
        self,
        phase: DecodePhase,
        context_len: int,
        *,
        max_k: int = CURVEK_MAX_K,
        draft_step_ms_override: float | None = None,
        override_accept_probs: Sequence[float] | None = None,
    ) -> CurveKDecision:
        """Select k* in {0..max_k} maximizing E[accepted_len(k)] / step_ms(k)."""
        ctx_bucket = context_length_to_bucket(context_len)
        k_cap = max(0, min(int(max_k), CURVEK_MAX_K))
        d_ms = self.draft_step_ms if draft_step_ms_override is None else float(draft_step_ms_override)
        if not math.isfinite(d_ms) or d_ms < 0.0:
            raise ValueError(f"draft_step_ms must be finite >= 0, got {d_ms}")

        probs = override_accept_probs if override_accept_probs is not None else self.phase_accept_probs[phase]
        n_probs = len(probs)
        lut_row = self.verify_lut_ms[ctx_bucket]

        best_k = 0
        best_ratio = -1.0
        best_exp = 1.0
        best_ms = lut_row[1]
        candidates: list[tuple[int, float, float, float]] = []

        exp_len = 1.0
        surv = 1.0
        for k in range(k_cap + 1):
            if k > 0 and k - 1 < n_probs:
                raw_p = float(probs[k - 1])
                surv *= min(max(raw_p, 0.0), 1.0) if math.isfinite(raw_p) else 0.0
                exp_len += surv
            step_ms = k * d_ms + lut_row[k + 1]
            ratio = exp_len / step_ms if step_ms > 0.0 else 0.0
            candidates.append((k, exp_len, step_ms, ratio))
            if ratio > best_ratio + 1e-12:
                best_ratio = ratio
                best_k = k
                best_exp = exp_len
                best_ms = step_ms

        return CurveKDecision(
            phase=phase,
            ctx_bucket=ctx_bucket,
            k_opt=best_k,
            verify_width=best_k + 1,
            expected_accepted=best_exp,
            estimated_step_ms=best_ms,
            tokens_per_ms=best_ratio,
            candidates=tuple(candidates),
        )

    def to_warm_state_bytes(self) -> bytes:
        """Serialize verify_lut_ms[4][7] + lut_samples[4][7] into exact 448 B blob."""
        flat_lut = [v for row in self.verify_lut_ms for v in row]
        flat_cnt = [c for row in self.lut_samples for c in row]
        blob = struct.pack("<28d28d", *flat_lut, *flat_cnt)
        assert len(blob) == WARM_STATE_LUT_BYTES
        return blob

    def load_warm_state_bytes(self, blob: bytes) -> None:
        """Restore verify_lut_ms[4][7] + lut_samples[4][7] from 448 B blob."""
        if len(blob) != WARM_STATE_LUT_BYTES:
            raise ValueError(f"Expected {WARM_STATE_LUT_BYTES} bytes, got {len(blob)}")
        vals = struct.unpack("<28d28d", blob)
        if any(not math.isfinite(v) or v < 0.0 for v in vals):
            raise ValueError("Warm state blob contains non-finite or negative values")
        self.verify_lut_ms = [
            list(vals[i * CURVEK_LUT_WIDTH : (i + 1) * CURVEK_LUT_WIDTH])
            for i in range(CURVEK_CTX_BUCKETS)
        ]
        self.lut_samples = [
            list(vals[28 + i * CURVEK_LUT_WIDTH : 28 + (i + 1) * CURVEK_LUT_WIDTH])
            for i in range(CURVEK_CTX_BUCKETS)
        ]


# ---------------------------------------------------------------------------
# 2. 8-Step Degenerate-Input Circuit Breaker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BreakerStatus:
    tripped: bool
    backoff_remaining: int
    current_backoff_len: int
    pos1_accept_rate: float
    window_fill: int


class DegenerateCircuitBreaker:
    """8-step circuit breaker: trips to k*=0 when pos-1 accept rate < 0.25.

    Backoff grows exponentially from 16 to 64 tokens on consecutive trips
    and resets once pos-1 acceptance recovers to >= 0.25.
    """

    def __init__(
        self,
        *,
        window_steps: int = BREAKER_WINDOW_STEPS,
        min_pos1_accept: float = BREAKER_MIN_POS1_ACCEPT,
        initial_backoff: int = BREAKER_INITIAL_BACKOFF,
        max_backoff: int = BREAKER_MAX_BACKOFF,
    ) -> None:
        if window_steps <= 0:
            raise ValueError("window_steps must be > 0")
        if not (math.isfinite(min_pos1_accept) and 0.0 <= min_pos1_accept <= 1.0):
            raise ValueError("min_pos1_accept must be finite in [0, 1]")
        if initial_backoff < 1 or max_backoff < initial_backoff:
            raise ValueError("initial_backoff >= 1 and max_backoff >= initial_backoff required")
        self.window_steps = int(window_steps)
        self.min_pos1_accept = float(min_pos1_accept)
        self.initial_backoff = int(initial_backoff)
        self.max_backoff = int(max_backoff)

        self._pos1_history: deque[int] = deque(maxlen=self.window_steps)
        self._backoff_remaining: int = 0
        self._next_backoff_len: int = self.initial_backoff
        self._trip_count: int = 0

    @property
    def is_tripped(self) -> bool:
        return self._backoff_remaining > 0

    @property
    def trip_count(self) -> int:
        return self._trip_count

    def pos1_accept_rate(self) -> float:
        return sum(self._pos1_history) / len(self._pos1_history) if self._pos1_history else 1.0

    def status(self) -> BreakerStatus:
        return BreakerStatus(
            tripped=self.is_tripped,
            backoff_remaining=self._backoff_remaining,
            current_backoff_len=self._next_backoff_len,
            pos1_accept_rate=self.pos1_accept_rate(),
            window_fill=len(self._pos1_history),
        )

    def should_force_ar(self) -> bool:
        """Return True if the breaker currently forces k*=0 (pure AR decode)."""
        return self._backoff_remaining > 0

    def record_step(self, *, drafted_k: int, pos1_accepted: bool, emitted_tokens: int = 1) -> BreakerStatus:
        """Record a decode step outcome and update breaker/backoff state."""
        if self._backoff_remaining > 0:
            self._backoff_remaining = max(0, self._backoff_remaining - max(1, int(emitted_tokens)))
            return self.status()

        if drafted_k <= 0:
            return self.status()

        self._pos1_history.append(1 if pos1_accepted else 0)
        if len(self._pos1_history) >= self.window_steps:
            if self.pos1_accept_rate() < self.min_pos1_accept:
                self._backoff_remaining = self._next_backoff_len
                self._next_backoff_len = min(self.max_backoff, self._next_backoff_len * 2)
                self._trip_count += 1
                self._pos1_history.clear()
            else:
                self._next_backoff_len = self.initial_backoff

        return self.status()


# ---------------------------------------------------------------------------
# 3. Auto-SAM: <= 16 MiB RAM Ring-Buffer Suffix Automaton + N-gram Matcher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SAMDraft:
    override_mtp: bool
    match_len: int
    draft_tokens: tuple[int, ...]
    source: str  # "dynamic_sam", "ring_buffer", or "none"
    draft_cost_ms: float = 0.0


class _SAMState:
    __slots__ = ("length", "link", "end_pos", "next")

    def __init__(self, length: int = 0, link: int = -1, end_pos: int = -1) -> None:
        self.length: int = length
        self.link: int = link
        self.end_pos: int = end_pos
        self.next: dict[int, int] = {}


class AutoSAM:
    """Strict <= 16 MiB RAM Suffix Automaton (4 MiB) + 200K Ring Buffer (12 MiB).

    Overrides MTP at zero draft cost when longest suffix match satisfies:
      - Code / JSON_TOOL phases: l_sam >= 4
      - Japanese phases (JA_THINK, JA_ANSWER): l_sam >= 3
    """

    # Conservative per-entry memory accounting (bytes) for hard budget enforcement
    _BYTES_PER_SAM_STATE = 96
    _BYTES_PER_SAM_EDGE = 40
    _BYTES_PER_RING_NGRAM_ENTRY = 96
    _RING_NGRAM_ORDER = 3

    def __init__(
        self,
        *,
        total_budget_bytes: int = AUTO_SAM_TOTAL_BUDGET_BYTES,
        dynamic_budget_bytes: int = AUTO_SAM_DYNAMIC_BUDGET_BYTES,
        ring_budget_bytes: int = AUTO_SAM_RING_BUDGET_BYTES,
        ring_capacity: int = AUTO_SAM_RING_CAPACITY,
        code_min_match: int = 4,
        ja_min_match: int = 3,
    ) -> None:
        if dynamic_budget_bytes + ring_budget_bytes > total_budget_bytes:
            raise ValueError("dynamic_budget_bytes + ring_budget_bytes exceeds total_budget_bytes")
        if total_budget_bytes > AUTO_SAM_TOTAL_BUDGET_BYTES:
            raise ValueError(
                f"total_budget_bytes ({total_budget_bytes}) exceeds 16 MiB hard limit"
            )

        self.total_budget_bytes = int(total_budget_bytes)
        self.dynamic_budget_bytes = int(dynamic_budget_bytes)
        self.ring_budget_bytes = int(ring_budget_bytes)
        self.ring_capacity = int(ring_capacity)
        self.code_min_match = int(code_min_match)
        self.ja_min_match = int(ja_min_match)

        # Dynamic SAM (4 MiB budget)
        self._dyn_tokens: array = array("I")
        self._states: list[_SAMState] = [_SAMState(0, -1, -1)]
        self._last_state: int = 0
        self._edge_count: int = 0
        self._max_dyn_tokens: int = max(
            256,
            self.dynamic_budget_bytes // (4 + 2 * self._BYTES_PER_SAM_STATE + 3 * self._BYTES_PER_SAM_EDGE),
        )
        self._dyn_compact_threshold: int = self.dynamic_budget_bytes - (
            4 * self._BYTES_PER_SAM_STATE + 8 * self._BYTES_PER_SAM_EDGE
        )

        # Ring buffer (12 MiB budget, up to 200K uint32 tokens + bounded 3-gram index)
        ring_array_bytes = self.ring_capacity * 4
        if ring_array_bytes >= self.ring_budget_bytes:
            raise ValueError("ring_capacity * 4 exceeds ring_budget_bytes")
        self._ring: array = array("I", [0]) * self.ring_capacity
        self._ring_total_written: int = 0
        self._max_ring_index_entries: int = max(
            256, (self.ring_budget_bytes - ring_array_bytes) // self._BYTES_PER_RING_NGRAM_ENTRY
        )
        self._ring_index: dict[tuple[int, int, int], int] = {}

    def dynamic_memory_bytes(self) -> int:
        return (
            len(self._dyn_tokens) * 4
            + len(self._states) * self._BYTES_PER_SAM_STATE
            + self._edge_count * self._BYTES_PER_SAM_EDGE
        )

    def ring_memory_bytes(self) -> int:
        return self.ring_capacity * 4 + len(self._ring_index) * self._BYTES_PER_RING_NGRAM_ENTRY

    def total_memory_bytes(self) -> int:
        return self.dynamic_memory_bytes() + self.ring_memory_bytes()

    def min_match_for_phase(self, phase: DecodePhase) -> int:
        return self.ja_min_match if phase in (DecodePhase.JA_THINK, DecodePhase.JA_ANSWER) else self.code_min_match

    def _sam_extend(self, token: int, pos: int) -> None:
        states = self._states
        cur = len(states)
        p = self._last_state
        states.append(_SAMState(states[p].length + 1, 0, pos))
        edges_added = 0

        while p != -1 and token not in states[p].next:
            states[p].next[token] = cur
            edges_added += 1
            p = states[p].link

        if p == -1:
            states[cur].link = 0
        else:
            q = states[p].next[token]
            if states[p].length + 1 == states[q].length:
                states[cur].link = q
            else:
                clone = len(states)
                q_state = states[q]
                clone_state = _SAMState(states[p].length + 1, q_state.link, q_state.end_pos)
                clone_state.next = dict(q_state.next)
                edges_added += len(clone_state.next)
                states.append(clone_state)
                while p != -1 and states[p].next.get(token) == q:
                    states[p].next[token] = clone
                    p = states[p].link
                q_state.link = clone
                states[cur].link = clone
        self._edge_count += edges_added
        self._last_state = cur

    def _compact_dynamic_sam(self) -> None:
        """Keep the most recent half of the dynamic window so RAM stays <= 4 MiB."""
        keep = max(128, self._max_dyn_tokens // 2)
        tail = list(self._dyn_tokens[-keep:])
        self._dyn_tokens = array("I")
        self._states = [_SAMState(0, -1, -1)]
        self._last_state = 0
        self._edge_count = 0
        for pos, tok in enumerate(tail):
            self._dyn_tokens.append(tok)
            self._sam_extend(tok, pos)

    def _ring_push(self, token: int) -> None:
        cap = self.ring_capacity
        ring = self._ring
        abs_pos = self._ring_total_written
        ring[abs_pos % cap] = token
        self._ring_total_written = abs_pos + 1

        if self._ring_total_written >= self._RING_NGRAM_ORDER:
            key = (ring[(abs_pos - 2) % cap], ring[(abs_pos - 1) % cap], token)
            idx = self._ring_index
            if key in idx:
                del idx[key]
            elif len(idx) >= self._max_ring_index_entries:
                del idx[next(iter(idx))]
            idx[key] = abs_pos

    def feed(self, tokens: Iterable[int]) -> None:
        """Ingest prompt or newly accepted tokens into both dynamic SAM and ring buffer."""
        max_dyn = self._max_dyn_tokens
        compact_thresh = self._dyn_compact_threshold
        for raw_tok in tokens:
            tok = int(raw_tok) & 0xFFFFFFFF
            if len(self._dyn_tokens) >= max_dyn or self.dynamic_memory_bytes() >= compact_thresh:
                self._compact_dynamic_sam()
            pos = len(self._dyn_tokens)
            self._dyn_tokens.append(tok)
            self._sam_extend(tok, pos)
            self._ring_push(tok)

    def _query_dynamic_sam(
        self, context_tail: Sequence[int], max_draft_len: int
    ) -> tuple[int, tuple[int, ...]]:
        n_dyn = len(self._dyn_tokens)
        if not context_tail or n_dyn < 2:
            return 0, ()

        states = self._states
        state = 0
        match_len = 0
        for raw_tok in context_tail[-64:]:
            tok = int(raw_tok) & 0xFFFFFFFF
            while state != 0 and tok not in states[state].next:
                state = states[state].link
                match_len = states[state].length
            nxt = states[state].next.get(tok)
            if nxt is not None:
                state = nxt
                match_len += 1
            else:
                state = 0
                match_len = 0

        if match_len == 0:
            return 0, ()

        cand_state = state
        cand_len = match_len
        dyn_tokens = self._dyn_tokens
        while cand_state > 0:
            end_pos = states[cand_state].end_pos
            if 0 <= end_pos < n_dyn - 1:
                start = end_pos + 1
                end = min(n_dyn, start + max_draft_len)
                draft = tuple(int(dyn_tokens[i]) for i in range(start, end))
                if draft:
                    return cand_len, draft
            cand_state = states[cand_state].link
            cand_len = states[cand_state].length if cand_state > 0 else 0

        return 0, ()

    def _query_ring_buffer(
        self, context_tail: Sequence[int], max_draft_len: int
    ) -> tuple[int, tuple[int, ...]]:
        if len(context_tail) < self._RING_NGRAM_ORDER or self._ring_total_written < self._RING_NGRAM_ORDER + 1:
            return 0, ()

        key = (
            int(context_tail[-3]) & 0xFFFFFFFF,
            int(context_tail[-2]) & 0xFFFFFFFF,
            int(context_tail[-1]) & 0xFFFFFFFF,
        )
        abs_end = self._ring_index.get(key)
        if abs_end is None:
            return 0, ()

        cap = self.ring_capacity
        oldest_valid = max(0, self._ring_total_written - cap)
        if abs_end < oldest_valid + 2 or abs_end >= self._ring_total_written - 1:
            return 0, ()

        ring = self._ring
        max_back = min(len(context_tail), abs_end - oldest_valid + 1, 64)
        match_len = 0
        for offset in range(max_back):
            if ring[(abs_end - offset) % cap] == (int(context_tail[-1 - offset]) & 0xFFFFFFFF):
                match_len += 1
            else:
                break

        avail = min(max_draft_len, self._ring_total_written - 1 - abs_end)
        if match_len == 0 or avail <= 0:
            return 0, ()

        draft = tuple(int(ring[(abs_end + 1 + i) % cap]) for i in range(avail))
        return match_len, draft

    def propose_draft(
        self,
        context_tail: Sequence[int],
        phase: DecodePhase,
        *,
        max_draft_len: int = CURVEK_MAX_K,
    ) -> SAMDraft:
        """Query dynamic SAM + ring buffer and return zero-cost override when threshold met."""
        threshold = self.min_match_for_phase(phase)
        dyn_len, dyn_draft = self._query_dynamic_sam(context_tail, max_draft_len)
        ring_len, ring_draft = self._query_ring_buffer(context_tail, max_draft_len)

        if dyn_len >= ring_len and dyn_draft:
            best_len, best_draft, src = dyn_len, dyn_draft, "dynamic_sam"
        elif ring_draft:
            best_len, best_draft, src = ring_len, ring_draft, "ring_buffer"
        else:
            return SAMDraft(False, 0, (), "none", 0.0)

        override = best_len >= threshold
        return SAMDraft(
            override_mtp=override,
            match_len=best_len,
            draft_tokens=best_draft if override else (),
            source=src if override else "none",
            draft_cost_ms=0.0,
        )


# ---------------------------------------------------------------------------
# 4. FR-Spec 48K (49,152 IDs, ~56.6 MiB < 64 MiB MALL) Builder & Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FRSpecReport:
    vocab_size: int
    draft_vocab_size: int
    draft_head_bytes: int
    draft_head_mib: float
    mall_budget_mib: float
    mall_resident: bool
    dram_traffic_reduction_pct: float
    vram_saved_mib: float
    cov_ja: float
    cov_code: float
    cov_ja_pass: bool
    cov_code_pass: bool
    passed: bool


def estimate_q4k_draft_head_bytes(
    draft_vocab_size: int, *, bytes_per_row: int = Q4_K_DRAFT_ROW_BYTES
) -> int:
    """Estimate Q4_K draft LM-head size in bytes (~56.6 MiB at 49,152 IDs)."""
    if draft_vocab_size < 0 or bytes_per_row <= 0:
        raise ValueError("draft_vocab_size >= 0 and bytes_per_row > 0 required")
    return int(draft_vocab_size) * int(bytes_per_row)


def default_qwen4_mandatory_ids(vocab_size: int = QWEN4_VOCAB_SIZE) -> list[int]:
    """Byte-fallback IDs (0..255) + Qwen4 special control tokens."""
    ids = list(range(min(256, vocab_size)))
    ids.extend(range(151_640, min(151_680, vocab_size)))
    ids.extend(range(248_040, min(248_320, vocab_size)))
    return ids


class FRSpec48KBuilder:
    """Passive FR-Spec 48K builder from assistant_tok_hist.bin (0.947 MiB)."""

    def __init__(
        self,
        *,
        vocab_size: int = QWEN4_VOCAB_SIZE,
        target_size: int = FR_SPEC_VOCAB_SIZE,
        mall_budget_bytes: int = RX7800XT_MALL_BYTES,
        bytes_per_row: int = Q4_K_DRAFT_ROW_BYTES,
    ) -> None:
        if target_size <= 0 or target_size > vocab_size:
            raise ValueError("target_size must be in (0, vocab_size]")
        self.vocab_size = int(vocab_size)
        self.target_size = int(target_size)
        self.mall_budget_bytes = int(mall_budget_bytes)
        self.bytes_per_row = int(bytes_per_row)

    def write_histogram_bin(self, path: Path, counts: Sequence[int]) -> int:
        """Write assistant_tok_hist.bin (vocab_size * uint32 = ~0.947 MiB for Qwen4)."""
        if len(counts) != self.vocab_size:
            raise ValueError(f"Expected {self.vocab_size} histogram entries, got {len(counts)}")
        blob = array("I", (max(0, int(c)) & 0xFFFFFFFF for c in counts)).tobytes()
        _atomic_write_bytes(path, blob)
        return len(blob)

    def read_histogram_bin(self, path: Path) -> array:
        """Read assistant_tok_hist.bin into a uint32 array."""
        raw = path.read_bytes()
        expected = self.vocab_size * 4
        if len(raw) != expected:
            raise ValueError(f"Invalid histogram size: expected {expected} B, got {len(raw)} B")
        arr = array("I")
        arr.frombytes(raw)
        return arr

    def build_vocab_ids(
        self,
        histogram: Sequence[int] | Mapping[int, int],
        *,
        mandatory_ids: Iterable[int] | None = None,
    ) -> list[int]:
        """Select exactly `target_size` unique ascending token IDs by frequency rank."""
        if isinstance(histogram, Mapping):
            freq_pairs = [
                (int(tid), int(cnt))
                for tid, cnt in histogram.items()
                if 0 <= int(tid) < self.vocab_size and int(cnt) > 0
            ]
        else:
            if len(histogram) != self.vocab_size:
                raise ValueError(
                    f"Histogram length {len(histogram)} != vocab_size {self.vocab_size}"
                )
            freq_pairs = [(tid, int(cnt)) for tid, cnt in enumerate(histogram) if int(cnt) > 0]

        mand = (
            default_qwen4_mandatory_ids(self.vocab_size)
            if mandatory_ids is None
            else [int(t) for t in mandatory_ids if 0 <= int(t) < self.vocab_size]
        )

        selected: set[int] = set()
        for tid in mand:
            if len(selected) >= self.target_size:
                break
            selected.add(tid)

        freq_pairs.sort(key=lambda pair: (-pair[1], pair[0]))
        for tid, _ in freq_pairs:
            if len(selected) >= self.target_size:
                break
            selected.add(tid)

        if len(selected) < self.target_size:
            for tid in range(self.vocab_size):
                if tid not in selected:
                    selected.add(tid)
                    if len(selected) >= self.target_size:
                        break

        return sorted(selected)

    def write_draft_vocab_bin(self, path: Path, token_ids: Sequence[int]) -> int:
        """Write headerless little-endian uint32_t[] draft_vocab.bin (PR #8282 format)."""
        ids = sorted({int(t) for t in token_ids})
        if not ids:
            raise ValueError("token_ids must not be empty")
        if ids[0] < 0 or ids[-1] >= self.vocab_size:
            raise ValueError(f"Token IDs must be in [0, {self.vocab_size})")
        blob = struct.pack(f"<{len(ids)}I", *ids)
        _atomic_write_bytes(path, blob)
        return len(blob)

    @staticmethod
    def compute_coverage(
        draft_vocab_set: set[int],
        eval_counts: Mapping[int, int] | Sequence[int],
    ) -> float:
        """Compute token-weighted coverage of `draft_vocab_set` on an eval distribution."""
        covered = 0
        total = 0
        if isinstance(eval_counts, Mapping):
            for tid, cnt in eval_counts.items():
                c = max(0, int(cnt))
                total += c
                if int(tid) in draft_vocab_set:
                    covered += c
        else:
            total = len(eval_counts)
            covered = sum(1 for tid in eval_counts if int(tid) in draft_vocab_set)
        return covered / total if total > 0 else 0.0

    def verify_vocab(
        self,
        token_ids: Sequence[int],
        *,
        ja_eval: Mapping[int, int] | Sequence[int],
        code_eval: Mapping[int, int] | Sequence[int],
        min_cov_ja: float = FR_SPEC_MIN_COV_JA,
        min_cov_code: float = FR_SPEC_MIN_COV_CODE,
    ) -> FRSpecReport:
        """Validate MALL residency (<64 MiB) and JA >= 97.5% / Code >= 99.0% coverage."""
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        if not (math.isfinite(min_cov_ja) and math.isfinite(min_cov_code)):
            raise ValueError("min_cov_ja and min_cov_code must be finite")
        prev = -1
        for tid in token_ids:
            if not (0 <= tid < self.vocab_size):
                raise ValueError(f"Token ID out of range: {tid}")
            if tid <= prev:
                raise ValueError("token_ids must be strictly ascending and unique")
            prev = tid

        draft_set = set(token_ids)
        draft_bytes = estimate_q4k_draft_head_bytes(len(token_ids), bytes_per_row=self.bytes_per_row)
        upstream_bytes = estimate_q4k_draft_head_bytes(UPSTREAM_DRAFT_VOCAB_SIZE, bytes_per_row=self.bytes_per_row)
        mib = 1024 * 1024
        mall_resident = draft_bytes < self.mall_budget_bytes
        dram_reduction_pct = (1.0 - (draft_bytes / upstream_bytes)) * 100.0 if upstream_bytes > 0 else 0.0

        cov_ja = self.compute_coverage(draft_set, ja_eval)
        cov_code = self.compute_coverage(draft_set, code_eval)
        cov_ja_pass = cov_ja >= min_cov_ja
        cov_code_pass = cov_code >= min_cov_code

        return FRSpecReport(
            vocab_size=self.vocab_size,
            draft_vocab_size=len(token_ids),
            draft_head_bytes=draft_bytes,
            draft_head_mib=draft_bytes / mib,
            mall_budget_mib=self.mall_budget_bytes / mib,
            mall_resident=mall_resident,
            dram_traffic_reduction_pct=dram_reduction_pct,
            vram_saved_mib=(upstream_bytes - draft_bytes) / mib,
            cov_ja=cov_ja,
            cov_code=cov_code,
            cov_ja_pass=cov_ja_pass,
            cov_code_pass=cov_code_pass,
            passed=(mall_resident and cov_ja_pass and cov_code_pass),
        )


# ---------------------------------------------------------------------------
# 5. Unified Speculative Decoding Orchestrator (MTP + FR-Spec + CurveK + SAM + Breaker)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpecPlan:
    phase: DecodePhase
    k_draft: int
    verify_width: int
    source: str  # "circuit_breaker", "auto_sam", or "mtp_frspec"
    sam_draft: SAMDraft
    curvek: CurveKDecision | None
    breaker: BreakerStatus


class SpecCurveKSamEngine:
    """Integrated speculative decoding controller combining CurveK/EVICT, Auto-SAM, and Breaker."""

    def __init__(
        self,
        *,
        curvek: CurveKEvictController | None = None,
        auto_sam: AutoSAM | None = None,
        breaker: DegenerateCircuitBreaker | None = None,
        draft_vocab_ids: Sequence[int] | None = None,
    ) -> None:
        self.curvek = curvek if curvek is not None else CurveKEvictController()
        self.auto_sam = auto_sam if auto_sam is not None else AutoSAM()
        self.breaker = breaker if breaker is not None else DegenerateCircuitBreaker()
        self.draft_vocab_set: set[int] | None = (
            set(draft_vocab_ids) if draft_vocab_ids is not None else None
        )

    def ingest_prompt(self, prompt_tokens: Sequence[int]) -> None:
        """Warm Auto-SAM with prompt tokens before decode begins."""
        self.auto_sam.feed(prompt_tokens)

    def plan_step(
        self,
        context_tail: Sequence[int],
        phase: DecodePhase,
        context_len: int,
    ) -> SpecPlan:
        """Decide draft source and optimal k* in {0..5} for the next decode step."""
        b_status = self.breaker.status()
        if b_status.tripped:
            return SpecPlan(
                phase=phase,
                k_draft=0,
                verify_width=1,
                source="circuit_breaker",
                sam_draft=SAMDraft(False, 0, (), "none", 0.0),
                curvek=None,
                breaker=b_status,
            )

        sam = self.auto_sam.propose_draft(context_tail, phase, max_draft_len=CURVEK_MAX_K)
        if sam.override_mtp and sam.draft_tokens:
            n_sam = len(sam.draft_tokens)
            ck = self.curvek.select_optimal_k(
                phase,
                context_len,
                max_k=n_sam,
                draft_step_ms_override=0.0,
                override_accept_probs=(0.95,) * n_sam,
            )
            k_use = max(1, min(ck.k_opt, n_sam))
            trimmed_sam = SAMDraft(
                override_mtp=True,
                match_len=sam.match_len,
                draft_tokens=sam.draft_tokens[:k_use],
                source=sam.source,
                draft_cost_ms=0.0,
            )
            return SpecPlan(
                phase=phase,
                k_draft=k_use,
                verify_width=k_use + 1,
                source="auto_sam",
                sam_draft=trimmed_sam,
                curvek=ck,
                breaker=b_status,
            )

        ck = self.curvek.select_optimal_k(phase, context_len)
        return SpecPlan(
            phase=phase,
            k_draft=ck.k_opt,
            verify_width=ck.verify_width,
            source="mtp_frspec",
            sam_draft=sam,
            curvek=ck,
            breaker=b_status,
        )

    def observe_step(
        self,
        plan: SpecPlan,
        *,
        context_len: int,
        verify_ms: float,
        accepted_draft_tokens: int,
        emitted_tokens: Sequence[int],
    ) -> BreakerStatus:
        """Update Huber-EMA verify LUT, phase acceptance, circuit breaker, and Auto-SAM."""
        self.curvek.update_verify_lut(context_length_to_bucket(context_len), plan.verify_width, verify_ms)

        if plan.source == "mtp_frspec" and plan.k_draft > 0:
            self.curvek.update_acceptance(plan.phase, plan.k_draft, accepted_draft_tokens)

        pos1_ok = accepted_draft_tokens >= 1 if plan.k_draft > 0 else True
        b_status = self.breaker.record_step(
            drafted_k=plan.k_draft,
            pos1_accepted=pos1_ok,
            emitted_tokens=max(1, len(emitted_tokens)),
        )

        if emitted_tokens:
            self.auto_sam.feed(emitted_tokens)
        return b_status


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="spec_curvek_sam.py",
        description="Self-diagnostic for CurveK/EVICT + Auto-SAM + FR-Spec 48K reference core.",
    )
    parser.add_argument("--context-len", type=int, default=4096)
    args = parser.parse_args(argv)

    ck = CurveKEvictController()
    decisions = {}
    for phase in DecodePhase:
        d = ck.select_optimal_k(phase, args.context_len)
        decisions[phase.value] = {
            "k_opt": d.k_opt,
            "verify_width": d.verify_width,
            "expected_accepted": round(d.expected_accepted, 3),
            "estimated_step_ms": round(d.estimated_step_ms, 3),
            "tokens_per_s": round(d.tokens_per_ms * 1000.0, 2),
        }

    sam = AutoSAM()
    summary: dict[str, Any] = {
        "mtp_ref": MTP_CANONICAL_ID,
        "fr_spec_48k_mib": round(
            estimate_q4k_draft_head_bytes(FR_SPEC_VOCAB_SIZE) / (1024 * 1024), 2
        ),
        "mall_budget_mib": RX7800XT_MALL_BYTES // (1024 * 1024),
        "warm_state_lut_bytes": len(ck.to_warm_state_bytes()),
        "auto_sam_budget_mib": AUTO_SAM_TOTAL_BUDGET_BYTES // (1024 * 1024),
        "auto_sam_initial_bytes": sam.total_memory_bytes(),
        "phase_decisions": decisions,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
