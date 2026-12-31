#!/usr/bin/env python3
"""Entropy-Guided Speculative-Thinking Co-Scheduler (EG-STCS).

Round 33 Task R33-T4 (2026-12-09) — AMD Radeon RX 7800 XT (gfx1101) + Qwen4-35B-A3B.

Couples three previously blind subsystems into a unified decoding controller:
1. Thinking budget & overthink detection (thinking_budget_v2: DECS/NRP + EAT + 5-regime budget)
2. Dynamic speculative draft length & Auto-SAM suffix automaton (spec_curvek_sam: CurveK/EVICT + Auto-SAM)
3. Verification-cost-first K ceilings (spec_vocab_optimizer: MLSys 2026 verify-cost model)

Pure Python standard library only. Opt-in via CoSchedulerConfig(enabled=False) default OFF.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, replace as dataclass_replace
from enum import Enum
import json
import math
import re
from typing import Any, Deque, Dict, List, NamedTuple, Optional, Tuple


MIN_THINK_MAX_TOKENS: int = 32768


class ThinkRegime(str, Enum):
    """5-regime thinking budget aligned with thinking_budget_v2."""

    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    MAX = "max"


REGIME_SOFT_BUDGETS: Dict[ThinkRegime, int] = {
    ThinkRegime.MINIMAL: 1024,
    ThinkRegime.LOW: 4096,
    ThinkRegime.MEDIUM: 12288,
    ThinkRegime.HIGH: 24576,
    ThinkRegime.MAX: MIN_THINK_MAX_TOKENS,
}


class CoScheduleState(str, Enum):
    """Unified co-scheduler execution phase."""

    EXPLORE_THINK = "EXPLORE_THINK"
    CONVERGE_THINK = "CONVERGE_THINK"
    ANSWER_BURST = "ANSWER_BURST"
    TOOL_CALL_LOCKED = "TOOL_CALL_LOCKED"


class CoScheduleStepResult(NamedTuple):
    """5-tuple returned by EntropySpecCoScheduler.step(...)."""

    k_draft: int
    should_trigger_eat: bool
    phase_state: CoScheduleState
    expected_effective_answer_tok_s: float
    diagnostics: Dict[str, Any]


@dataclass
class CoSchedulerConfig:
    """Configuration for EG-STCS. Strictly opt-in (enabled=False by default)."""

    enabled: bool = False
    min_think_max_tokens: int = MIN_THINK_MAX_TOKENS
    regime: ThinkRegime = ThinkRegime.MEDIUM

    # Entropy thresholds (nats)
    explore_entropy_threshold: float = 1.80
    converge_entropy_threshold: float = 0.45
    converge_min_streak: int = 4
    min_think_tokens_before_eat: int = 24

    # Draft length K bounds
    default_fixed_k: int = 4
    explore_k_min: int = 1
    explore_k_max: int = 2
    converge_k_cap: int = 1
    tool_call_k_min: int = 1
    tool_call_k_max: int = 3
    answer_k_min: int = 2
    answer_k_max: int = 5

    # Auto-SAM suffix automaton thresholds
    sam_window_tokens: int = 256
    sam_match_threshold: int = 3
    sam_repeat_threshold: float = 0.30
    sam_tree_boost_alpha_bonus: float = 0.12
    sam_draft_cost_discount: float = 0.25

    # Hardware & MLSys 2026 verification-cost model (RX 7800 XT gfx1101 + Qwen4-35B-A3B)
    base_decode_ms: float = 12.5  # ~80 tok/s autoregressive baseline
    draft_token_ms: float = 1.15
    verify_linear_slope: float = 0.08
    verify_quad_slope: float = 0.025
    batch_size: int = 1

    # EAT injection string
    eat_closing_tag: str = "</think>"

    def __post_init__(self) -> None:
        for _iname, _ival in (
            ("min_think_max_tokens", self.min_think_max_tokens),
            ("explore_k_min", self.explore_k_min),
            ("explore_k_max", self.explore_k_max),
            ("tool_call_k_min", self.tool_call_k_min),
            ("tool_call_k_max", self.tool_call_k_max),
            ("answer_k_min", self.answer_k_min),
            ("answer_k_max", self.answer_k_max),
            ("converge_k_cap", self.converge_k_cap),
            ("default_fixed_k", self.default_fixed_k),
            ("batch_size", self.batch_size),
        ):
            if isinstance(_ival, bool) or not isinstance(_ival, int):
                raise ValueError(f"{_iname} must be an integer (not bool).")
        if self.min_think_max_tokens < MIN_THINK_MAX_TOKENS:
            raise ValueError(
                f"min_think_max_tokens must be >= {MIN_THINK_MAX_TOKENS} "
                f"(got {self.min_think_max_tokens}) to preserve --min-think-max-tokens 32768."
            )
        if self.explore_k_min < 1 or self.explore_k_max > 2 or self.explore_k_min > self.explore_k_max:
            raise ValueError("explore_k bounds must satisfy 1 <= explore_k_min <= explore_k_max <= 2.")
        if self.tool_call_k_min < 1 or self.tool_call_k_max < self.tool_call_k_min:
            raise ValueError("Invalid tool_call_k bounds.")
        if self.answer_k_min < 1 or self.answer_k_max < self.answer_k_min:
            raise ValueError("Invalid answer_k bounds.")
        if self.converge_k_cap < 1 or self.default_fixed_k < 1:
            raise ValueError("converge_k_cap and default_fixed_k must be >= 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if not isinstance(self.base_decode_ms, (int, float)) or isinstance(self.base_decode_ms, bool) or not math.isfinite(self.base_decode_ms) or self.base_decode_ms <= 0.0:
            raise ValueError("base_decode_ms must be finite and > 0.")
        for _fname, _fval in (
            ("draft_token_ms", self.draft_token_ms),
            ("verify_linear_slope", self.verify_linear_slope),
            ("verify_quad_slope", self.verify_quad_slope),
            ("explore_entropy_threshold", self.explore_entropy_threshold),
            ("converge_entropy_threshold", self.converge_entropy_threshold),
            ("sam_repeat_threshold", self.sam_repeat_threshold),
            ("sam_tree_boost_alpha_bonus", self.sam_tree_boost_alpha_bonus),
            ("sam_draft_cost_discount", self.sam_draft_cost_discount),
        ):
            if not isinstance(_fval, (int, float)) or isinstance(_fval, bool) or not math.isfinite(_fval) or _fval < 0.0:
                raise ValueError(f"{_fname} must be finite and >= 0.")
        if self.sam_draft_cost_discount > 1.0:
            raise ValueError("sam_draft_cost_discount must be <= 1.0.")
        if self.converge_entropy_threshold > self.explore_entropy_threshold:
            raise ValueError("converge_entropy_threshold must be <= explore_entropy_threshold.")


# DECS / NRP overthink & self-verification phrases
DECS_NRP_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwait\b", re.IGNORECASE),
    re.compile(r"\bdouble[\s-]?check", re.IGNORECASE),
    re.compile(r"\blet(?:'s| me) verify\b", re.IGNORECASE),
    re.compile(r"\bre[\s-]?check\b", re.IGNORECASE),
    re.compile(r"\bconfirm(?:ing)? again\b", re.IGNORECASE),
    re.compile(r"\bto be (?:completely |100% )?sure\b", re.IGNORECASE),
    re.compile(r"\balready verified\b", re.IGNORECASE),
    re.compile(r"\bjust to be certain\b", re.IGNORECASE),
    re.compile(r"\bactually,? let me\b", re.IGNORECASE),
)

_DECS_NRP_COMBINED_RE = re.compile(
    "|".join(f"(?:{p.pattern})" for p in DECS_NRP_PATTERNS), re.IGNORECASE
)
_TOKEN_SPLIT_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_TOOL_CALL_TAG_RE = re.compile(r"<\s*(/?)\s*tool_call\b[^>]*>", re.IGNORECASE)


class AutoSAMTracker:
    """Lightweight pure-stdlib suffix-matching tracker inspired by Auto-SAM.

    Tracks recent token history to measure:
    - longest_match_len: longest suffix match with earlier context (for answer/code/JSON tree boost)
    - repetition_ratio: fraction of recent n-grams repeating earlier thinking spans (for overthink detection)
    """

    def __init__(self, window_size: int = 256, max_ngram: int = 8) -> None:
        self.window_size = max(16, window_size)
        self.max_ngram = max(3, max_ngram)
        self._ring: List[str] = [""] * self.window_size
        self._seq: int = 0
        self._positions: Dict[str, Deque[int]] = {}
        self._pairs: Dict[str, Dict[str, Deque[int]]] = {}
        self._recent_matches: Deque[int] = deque(maxlen=16)
        self._repeated_count: int = 0

    def reset(self) -> None:
        self._seq = 0
        self._positions.clear()
        self._pairs.clear()
        self._recent_matches.clear()
        self._repeated_count = 0

    def _tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        return _TOKEN_SPLIT_RE.findall(text.lower())

    def observe(self, token_text: str) -> Tuple[int, float]:
        """Update suffix history with new text and return (longest_match_len, repetition_ratio)."""
        if not token_text:
            return (self._recent_matches[-1] if self._recent_matches else 0, self.repetition_ratio())
        new_tokens = _TOKEN_SPLIT_RE.findall(token_text.lower())
        if not new_tokens:
            return (self._recent_matches[-1] if self._recent_matches else 0, self.repetition_ratio())

        ring = self._ring
        win = self.window_size
        positions = self._positions
        pairs = self._pairs
        recent = self._recent_matches
        recent_maxlen = recent.maxlen or 16
        for tok in new_tokens:
            match_len = self._longest_suffix_match_for(tok)
            seq = self._seq
            slot = seq % win
            if seq >= win:
                evict_tok = ring[slot]
                # The pair ending one token after the evicted token no
                # longer belongs entirely to the live history.
                if pairs:
                    pair_index = pairs.get(ring[(slot + 1) % win])
                    if pair_index is not None:
                        q_pair = pair_index[evict_tok]
                        q_pair.popleft()
                        if not q_pair:
                            del pair_index[evict_tok]
                evict_dq = positions[evict_tok]
                evict_dq.popleft()
                if pairs and len(evict_dq) < 16:
                    pairs.pop(evict_tok, None)
                if not evict_dq:
                    del positions[evict_tok]
            ring[slot] = tok
            if pairs:
                pair_index = pairs.get(tok)
                if pair_index is not None and seq:
                    preceding = ring[(seq - 1) % win]
                    pq = pair_index.get(preceding)
                    if pq is None:
                        pair_index[preceding] = deque((seq,))
                    else:
                        pq.append(seq)
            dq = positions.get(tok)
            if dq is None:
                positions[tok] = deque((seq,))
            else:
                dq.append(seq)
            self._seq = seq + 1
            if len(recent) == recent_maxlen and recent[0] >= 2:
                self._repeated_count -= 1
            recent.append(match_len)
            if match_len >= 2:
                self._repeated_count += 1

        return (recent[-1], self._repeated_count / len(recent))

    def _longest_suffix_match_for(self, next_tok: str) -> int:
        seq = self._seq
        win = self.window_size
        n = seq if seq < win else win
        if n < 2:
            return 0
        pos_dq = self._positions.get(next_tok)
        if not pos_dq:
            return 0
        ring = self._ring
        base = seq - n
        max_len = min(self.max_ngram, n)
        index = self._pairs.get(next_tok)
        initial = 1
        if index is None and len(pos_dq) >= 32:
            # Dense periodic text often matches the most recent occurrence
            # all the way to max_len. Test that cheap exact candidate before
            # allocating or maintaining a new pair index.
            pos = pos_dq[-1]
            idx = pos - base
            length = 1
            while length < max_len and length <= idx and ring[(pos - length) % win] == ring[(seq - length) % win]:
                length += 1
            if length == max_len:
                return length
            # Only frequent ending tokens with a genuine candidate walk
            # need an index. Diverse text keeps the direct scan.
            index = {}
            for pos in pos_dq:
                if pos == base:
                    continue
                previous = ring[(pos - 1) % win]
                q = index.get(previous)
                if q is None:
                    index[previous] = deque((pos,))
                else:
                    q.append(pos)
            self._pairs[next_tok] = index
        if index is not None:
            candidates = index.get(ring[(seq - 1) % win])
            if not candidates:
                return 1
            initial = 2
            if max_len <= initial:
                return initial
        else:
            candidates = pos_dq
        best = 0
        for pos in reversed(candidates):
            idx = pos - base
            length = initial
            while length < max_len and length <= idx and ring[(pos - length) % win] == ring[(seq - length) % win]:
                length += 1
            if length > best:
                best = length
                if best >= max_len:
                    break
        return best

    def repetition_ratio(self) -> float:
        if not self._recent_matches:
            return 0.0
        return self._repeated_count / len(self._recent_matches)


class ToolCallGuard:
    """Strict vllm#44676 guard preventing EAT injection inside an unclosed <tool_call>."""

    def __init__(self) -> None:
        self._depth: int = 0
        self._carry: str = ""

    def reset(self) -> None:
        self._depth = 0
        self._carry = ""

    @property
    def is_locked(self) -> bool:
        return self._depth > 0

    def observe(self, chunk: str, explicit_in_tool_call: Optional[bool] = None) -> bool:
        """Update tool-call nesting state from streamed chunk or explicit flag."""
        if chunk and (self._carry or "<" in chunk):
            combined = self._carry + chunk if self._carry else chunk
            # Count open and close tags in order
            for match in _TOOL_CALL_TAG_RE.finditer(combined):
                if match.group(1):
                    if self._depth > 0:
                        self._depth -= 1
                else:
                    self._depth += 1
            # Keep only trailing partial tag fragment if '<' appears near the end
            last_lt = combined.rfind("<")
            last_gt = combined.rfind(">")
            if last_lt != -1 and last_lt > last_gt:
                self._carry = combined[last_lt:][-256:]
            else:
                self._carry = ""

        if explicit_in_tool_call is True:
            self._depth = max(1, self._depth)
        elif explicit_in_tool_call is False and not chunk:
            self._depth = 0

        return self.is_locked


def estimate_acceptance_from_entropy(
    entropy_nats: float,
    sam_match_len: int = 0,
    sam_tree_boost: bool = False,
    sam_alpha_bonus: float = 0.12,
) -> float:
    """Map token entropy H_t (nats) + Auto-SAM match signal to per-token acceptance rate alpha."""
    if not isinstance(entropy_nats, (int, float)) or isinstance(entropy_nats, bool) or not math.isfinite(entropy_nats):
        h = 1.30
    else:
        h = max(0.0, float(entropy_nats))
    # Smooth logistic decay:
    # H_t ~ 0.3 -> alpha ~ 0.84
    # H_t ~ 1.0 -> alpha ~ 0.62
    # H_t ~ 1.8 -> alpha ~ 0.34
    # H_t ~ 2.4 -> alpha ~ 0.19
    z = max(-60.0, min(60.0, 1.30 * (h - 1.30)))
    alpha = 1.0 / (1.0 + math.exp(z))
    if sam_tree_boost and sam_match_len >= 3:
        bonus_cap = sam_alpha_bonus if isinstance(sam_alpha_bonus, (int, float)) and not isinstance(sam_alpha_bonus, bool) and math.isfinite(sam_alpha_bonus) else 0.12
        bonus = min(max(0.0, bonus_cap), 0.03 * sam_match_len)
        alpha = min(0.96, alpha + bonus)
    return max(0.05, min(0.96, alpha))


def expected_accepted_tokens(k_draft: int, alpha: float) -> float:
    """Expected tokens emitted per speculative verify step (accepted prefix + 1 bonus token)."""
    if k_draft <= 0:
        return 1.0
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha):
        a = 0.0
    else:
        a = max(0.0, min(0.9999, float(alpha)))
    if abs(1.0 - a) < 1e-6:
        return float(k_draft + 1)
    return (1.0 - (a ** (k_draft + 1))) / (1.0 - a)


def verify_step_latency_ms(
    k_draft: int,
    config: CoSchedulerConfig,
    sam_tree_boost: bool = False,
) -> float:
    """MLSys 2026 verification-cost-first latency model for Qwen4-35B-A3B on gfx1101.

    Captures:
    - Target verify overhead growing linearly + superlinearly with K (MoE expert fan-out + batch pressure)
    - Draft latency discounted when Auto-SAM suffix automaton supplies zero-forward-pass proposals
    """
    if k_draft <= 0:
        return config.base_decode_ms

    batch_factor = 1.0 + 0.12 * max(0, config.batch_size - 1)
    verify_multiplier = (
        1.0
        + config.verify_linear_slope * batch_factor * k_draft
        + config.verify_quad_slope * batch_factor * (max(0, k_draft - 2) ** 2)
    )
    verify_ms = config.base_decode_ms * verify_multiplier
    draft_unit = config.draft_token_ms * (
        config.sam_draft_cost_discount if sam_tree_boost else 1.0
    )
    draft_ms = k_draft * draft_unit
    return verify_ms + draft_ms


def raw_spec_tok_s(
    k_draft: int,
    alpha: float,
    config: CoSchedulerConfig,
    sam_tree_boost: bool = False,
) -> float:
    """Expected raw generated tokens/sec for a given K and acceptance rate alpha."""
    emitted = expected_accepted_tokens(k_draft, alpha)
    step_ms = verify_step_latency_ms(k_draft, config, sam_tree_boost=sam_tree_boost)
    if not math.isfinite(step_ms) or step_ms <= 0.0:
        return 0.0
    return (emitted / step_ms) * 1000.0


def compute_verify_cost_optimal_k(
    alpha: float,
    k_min: int,
    k_max: int,
    config: CoSchedulerConfig,
    sam_tree_boost: bool = False,
) -> Tuple[int, float]:
    """Select K in [k_min, k_max] maximizing MLSys 2026 verification-cost-adjusted throughput."""
    if k_max < k_min:
        k_max = k_min
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha):
        a = 0.0
    else:
        a = 0.0 if alpha < 0.0 else (0.9999 if alpha > 0.9999 else float(alpha))
    one_minus_a = 1.0 - a
    near_one = abs(one_minus_a) < 1e-6

    base_decode_ms = config.base_decode_ms
    batch_factor = 1.0 + 0.12 * (config.batch_size - 1 if config.batch_size > 1 else 0)
    lin_coeff = config.verify_linear_slope * batch_factor
    quad_coeff = config.verify_quad_slope * batch_factor
    draft_unit = config.draft_token_ms * (config.sam_draft_cost_discount if sam_tree_boost else 1.0)

    best_k = k_min
    best_tps = -1.0
    for k in range(k_min, k_max + 1):
        if k <= 0:
            emitted = 1.0
            step_ms = base_decode_ms
        else:
            emitted = float(k + 1) if near_one else (1.0 - (a ** (k + 1))) / one_minus_a
            quad_k = k - 2 if k > 2 else 0
            verify_mult = 1.0 + lin_coeff * k + quad_coeff * (quad_k * quad_k)
            step_ms = base_decode_ms * verify_mult + k * draft_unit
        tps = (emitted / step_ms) * 1000.0 if (math.isfinite(step_ms) and step_ms > 0.0) else 0.0
        if tps > best_tps:
            best_tps = tps
            best_k = k
    return best_k, best_tps


class EntropySpecCoScheduler:
    """Entropy-Guided Speculative-Thinking Co-Scheduler (EG-STCS)."""

    def __init__(self, config: Optional[CoSchedulerConfig] = None) -> None:
        self.config: CoSchedulerConfig = config or CoSchedulerConfig()
        self._sam = AutoSAMTracker(window_size=self.config.sam_window_tokens)
        self._tool_guard = ToolCallGuard()
        self._text_window: Deque[str] = deque(maxlen=24)

        self._converge_streak: int = 0
        self._think_tokens_seen: int = 0
        self._answer_tokens_seen: int = 0
        self._eat_fired: bool = False
        self._tool_guard_blocks: int = 0
        self._decs_nrp_cached: bool = False

    def reset(self) -> None:
        """Reset per-request streaming state."""
        self._sam.reset()
        self._tool_guard.reset()
        self._text_window.clear()
        self._converge_streak = 0
        self._think_tokens_seen = 0
        self._answer_tokens_seen = 0
        self._eat_fired = False
        self._tool_guard_blocks = 0
        self._decs_nrp_cached = False

    def _detect_decs_nrp(self, token_text: str) -> bool:
        if token_text:
            self._text_window.append(token_text)
            self._decs_nrp_cached = _DECS_NRP_COMBINED_RE.search(" ".join(self._text_window)) is not None
        return self._decs_nrp_cached

    def _base_diag(self, enabled: bool, entropy_nats: float, eff_sam_len: int, eff_decs: bool,
                   tool_locked: bool, reason: str, **extra: Any) -> Dict[str, Any]:
        return {
            "enabled": enabled,
            "passthrough": not enabled,
            "entropy_nats": round(entropy_nats, 4),
            "sam_match_len": eff_sam_len,
            "decs_nrp_detected": eff_decs,
            "tool_call_locked": tool_locked,
            "min_think_max_tokens": self.config.min_think_max_tokens,
            "regime": self.config.regime.value,
            "reason": reason,
            **extra,
        }

    def step(
        self,
        entropy_nats: float,
        in_think: bool,
        token_text: str = "",
        acceptance_rate: Optional[float] = None,
        sam_match_len: Optional[int] = None,
        decs_nrp_marker: Optional[bool] = None,
        in_tool_call: Optional[bool] = None,
        think_tokens_used: Optional[int] = None,
        answer_tokens_used: Optional[int] = None,
    ) -> CoScheduleStepResult:
        """Run one co-scheduling step and return a 5-tuple:
        (k_draft, should_trigger_eat, phase_state, expected_effective_answer_tok_s, diagnostics).
        """
        if not isinstance(entropy_nats, (int, float)) or isinstance(entropy_nats, bool) or not math.isfinite(entropy_nats):
            entropy_nats = 1.30
        else:
            entropy_nats = max(0.0, float(entropy_nats))
        if acceptance_rate is not None:
            if not isinstance(acceptance_rate, (int, float)) or isinstance(acceptance_rate, bool) or not math.isfinite(acceptance_rate):
                acceptance_rate = None
            else:
                acceptance_rate = max(0.0, min(1.0, float(acceptance_rate)))

        # Update token counters (guard bool / non-finite floats)
        if think_tokens_used is not None and not isinstance(think_tokens_used, bool) and isinstance(think_tokens_used, (int, float)) and math.isfinite(think_tokens_used):
            self._think_tokens_seen = max(0, int(think_tokens_used))
        elif in_think:
            self._think_tokens_seen += 1

        if answer_tokens_used is not None and not isinstance(answer_tokens_used, bool) and isinstance(answer_tokens_used, (int, float)) and math.isfinite(answer_tokens_used):
            self._answer_tokens_seen = max(0, int(answer_tokens_used))
        elif not in_think:
            self._answer_tokens_seen += 1

        # Observe tool_call guard (always tracked for safety diagnostics)
        tool_locked = self._tool_guard.observe(token_text, explicit_in_tool_call=in_tool_call)

        # Observe Auto-SAM suffix tracker
        observed_sam_len, sam_rep_ratio = self._sam.observe(token_text)
        eff_sam_len = (
            max(0, int(sam_match_len))
            if (sam_match_len is not None and not isinstance(sam_match_len, bool) and isinstance(sam_match_len, (int, float)) and math.isfinite(sam_match_len))
            else observed_sam_len
        )

        # Observe DECS/NRP verification markers
        observed_decs = self._detect_decs_nrp(token_text)
        eff_decs = observed_decs if decs_nrp_marker is None else bool(decs_nrp_marker)

        # Determine soft budget for current 5-regime setting (never altering hard 32768 floor)
        regime_soft_budget = min(
            REGIME_SOFT_BUDGETS[self.config.regime],
            self.config.min_think_max_tokens,
        )

        # Opt-in default-OFF passthrough
        if not self.config.enabled:
            phase = (
                CoScheduleState.TOOL_CALL_LOCKED
                if tool_locked
                else (CoScheduleState.EXPLORE_THINK if in_think else CoScheduleState.ANSWER_BURST)
            )
            alpha_base = (
                acceptance_rate
                if acceptance_rate is not None
                else estimate_acceptance_from_entropy(entropy_nats, eff_sam_len, sam_tree_boost=False)
            )
            raw_tps = raw_spec_tok_s(self.config.default_fixed_k, alpha_base, self.config, sam_tree_boost=False)
            # Outside <think> counts as answer tokens; inside <think> contributes 0 immediate answer tokens
            effective_answer_tps = raw_tps if not in_think else 0.0
            diagnostics = self._base_diag(
                False, entropy_nats, eff_sam_len, eff_decs, tool_locked, "coscheduler_disabled_passthrough",
                alpha_est=round(alpha_base, 4), raw_tok_s=round(raw_tps, 2),
                sam_repeat_ratio=round(sam_rep_ratio, 4), regime_soft_budget=regime_soft_budget,
            )
            return CoScheduleStepResult(
                k_draft=self.config.default_fixed_k,
                should_trigger_eat=False,
                phase_state=phase,
                expected_effective_answer_tok_s=round(effective_answer_tps, 2),
                diagnostics=diagnostics,
            )

        # --- Enabled EG-STCS Co-Scheduling ---
        # 1. Strict vllm#44676 <tool_call> guard takes absolute precedence
        if tool_locked:
            self._converge_streak = 0
            sam_boost = eff_sam_len >= self.config.sam_match_threshold
            alpha = (
                acceptance_rate
                if acceptance_rate is not None
                else estimate_acceptance_from_entropy(
                    entropy_nats,
                    eff_sam_len,
                    sam_tree_boost=sam_boost,
                    sam_alpha_bonus=self.config.sam_tree_boost_alpha_bonus,
                )
            )
            k_opt, raw_tps = compute_verify_cost_optimal_k(
                alpha,
                self.config.tool_call_k_min,
                self.config.tool_call_k_max,
                self.config,
                sam_tree_boost=sam_boost,
            )
            # Track if EAT would otherwise have been considered
            if in_think and entropy_nats < self.config.converge_entropy_threshold:
                self._tool_guard_blocks += 1

            diagnostics = self._base_diag(
                True, entropy_nats, eff_sam_len, eff_decs, True, "tool_call_locked_never_fire_eat",
                alpha_est=round(alpha, 4), raw_tok_s=round(raw_tps, 2), sam_tree_boost=sam_boost,
                vllm_44676_guard_active=True, tool_guard_blocks=self._tool_guard_blocks,
            )
            return CoScheduleStepResult(
                k_draft=k_opt,
                should_trigger_eat=False,
                phase_state=CoScheduleState.TOOL_CALL_LOCKED,
                expected_effective_answer_tok_s=round(raw_tps, 2) if not in_think else 0.0,
                diagnostics=diagnostics,
            )

        # 2. Inside <think>
        if in_think:
            # 2a. Convergent <think> (sustained low entropy < 0.45 nats)
            if entropy_nats < self.config.converge_entropy_threshold:
                self._converge_streak += 1
            else:
                self._converge_streak = 0

            overthink_signal = (
                eff_decs
                or sam_rep_ratio >= self.config.sam_repeat_threshold
                or eff_sam_len >= self.config.sam_match_threshold + 1
                or self._think_tokens_seen >= regime_soft_budget
            )

            sustained_convergent = self._converge_streak >= self.config.converge_min_streak
            past_min_think = self._think_tokens_seen >= self.config.min_think_tokens_before_eat

            if sustained_convergent and overthink_signal and past_min_think and not self._eat_fired:
                self._eat_fired = True
                # Fire EAT immediately instead of accelerating filler <think> tokens
                alpha_answer_proj = estimate_acceptance_from_entropy(
                    entropy_nats, eff_sam_len, sam_tree_boost=True, sam_alpha_bonus=self.config.sam_tree_boost_alpha_bonus
                )
                k_proj, proj_answer_tps = compute_verify_cost_optimal_k(
                    alpha_answer_proj,
                    self.config.answer_k_min,
                    self.config.answer_k_max,
                    self.config,
                    sam_tree_boost=True,
                )
                diagnostics = self._base_diag(
                    True, entropy_nats, eff_sam_len, eff_decs, False, "convergent_think_overthink_trigger_eat",
                    converge_streak=self._converge_streak, sam_repeat_ratio=round(sam_rep_ratio, 4),
                    eat_closing_tag=self.config.eat_closing_tag, projected_answer_k=k_proj,
                )
                return CoScheduleStepResult(
                    k_draft=self.config.converge_k_cap,
                    should_trigger_eat=True,
                    phase_state=CoScheduleState.CONVERGE_THINK,
                    expected_effective_answer_tok_s=round(proj_answer_tps, 2),
                    diagnostics=diagnostics,
                )

            # 2b. Exploratory <think> (high entropy > 1.8 nats -> clamp K in [1, 2])
            if entropy_nats > self.config.explore_entropy_threshold:
                alpha = (
                    acceptance_rate
                    if acceptance_rate is not None
                    else estimate_acceptance_from_entropy(entropy_nats, eff_sam_len, sam_tree_boost=False)
                )
                k_opt, raw_tps = compute_verify_cost_optimal_k(
                    alpha,
                    self.config.explore_k_min,
                    self.config.explore_k_max,
                    self.config,
                    sam_tree_boost=False,
                )
                # Explicit clamp guarantee K in [1, 2]
                k_clamped = max(self.config.explore_k_min, min(self.config.explore_k_max, k_opt))
                unclamped_tps = raw_spec_tok_s(self.config.default_fixed_k, alpha, self.config, sam_tree_boost=False)
                clamped_tps = raw_tps if k_clamped == k_opt else raw_spec_tok_s(k_clamped, alpha, self.config, sam_tree_boost=False)
                diagnostics = self._base_diag(
                    True, entropy_nats, eff_sam_len, eff_decs, False, "high_entropy_explore_think_clamp_k",
                    alpha_est=round(alpha, 4), raw_tok_s=round(clamped_tps, 2),
                    unclamped_fixed_k_tok_s=round(unclamped_tps, 2),
                    verify_cost_regression_avoided_pct=round(
                        ((clamped_tps - unclamped_tps) / max(1e-6, unclamped_tps)) * 100.0, 2
                    ),
                )
                return CoScheduleStepResult(
                    k_draft=k_clamped,
                    should_trigger_eat=False,
                    phase_state=CoScheduleState.EXPLORE_THINK,
                    expected_effective_answer_tok_s=0.0,
                    diagnostics=diagnostics,
                )

            # 2c. Transitional / medium-entropy <think> or early convergent streak
            phase = (
                CoScheduleState.CONVERGE_THINK
                if entropy_nats < self.config.converge_entropy_threshold
                else CoScheduleState.EXPLORE_THINK
            )
            alpha = (
                acceptance_rate
                if acceptance_rate is not None
                else estimate_acceptance_from_entropy(entropy_nats, eff_sam_len, sam_tree_boost=False)
            )
            k_cap = self.config.converge_k_cap if phase == CoScheduleState.CONVERGE_THINK else 3
            k_opt, raw_tps = compute_verify_cost_optimal_k(
                alpha, 1, k_cap, self.config, sam_tree_boost=False
            )
            diagnostics = self._base_diag(
                True, entropy_nats, eff_sam_len, eff_decs, False, "think_transition_tracking",
                alpha_est=round(alpha, 4), raw_tok_s=round(raw_tps, 2),
                converge_streak=self._converge_streak, sam_repeat_ratio=round(sam_rep_ratio, 4),
            )
            return CoScheduleStepResult(
                k_draft=k_opt,
                should_trigger_eat=False,
                phase_state=phase,
                expected_effective_answer_tok_s=0.0,
                diagnostics=diagnostics,
            )

        # 3. Outside <think>: Answer / Code / JSON burst
        self._converge_streak = 0
        sam_tree_boost = eff_sam_len >= self.config.sam_match_threshold
        alpha = (
            acceptance_rate
            if acceptance_rate is not None
            else estimate_acceptance_from_entropy(
                entropy_nats,
                eff_sam_len,
                sam_tree_boost=sam_tree_boost,
                sam_alpha_bonus=self.config.sam_tree_boost_alpha_bonus,
            )
        )
        k_opt, answer_tps = compute_verify_cost_optimal_k(
            alpha,
            self.config.answer_k_min,
            self.config.answer_k_max,
            self.config,
            sam_tree_boost=sam_tree_boost,
        )
        diagnostics = self._base_diag(
            True, entropy_nats, eff_sam_len, eff_decs, False, "answer_burst_unlock_k_opt_sam",
            alpha_est=round(alpha, 4), raw_tok_s=round(answer_tps, 2), sam_tree_boost=sam_tree_boost,
        )
        return CoScheduleStepResult(
            k_draft=k_opt,
            should_trigger_eat=False,
            phase_state=CoScheduleState.ANSWER_BURST,
            expected_effective_answer_tok_s=round(answer_tps, 2),
            diagnostics=diagnostics,
        )


@dataclass
class TurnWorkload:
    """Synthetic realistic workload profile for Qwen4-35B-A3B on RX 7800 XT."""

    name: str
    explore_think_tokens: int
    converge_overthink_tokens: int
    answer_tokens: int
    explore_entropy: float = 2.15
    converge_entropy: float = 0.28
    answer_entropy: float = 0.32
    answer_sam_match_len: int = 5
    has_tool_call_in_think: bool = False
    tool_call_tokens: int = 0


DEFAULT_WORKLOADS: Tuple[TurnWorkload, ...] = (
    TurnWorkload(
        name="coding_patch_rocm",
        explore_think_tokens=180,
        converge_overthink_tokens=320,
        answer_tokens=260,
        explore_entropy=2.25,
        converge_entropy=0.25,
        answer_entropy=0.28,
        answer_sam_match_len=6,
    ),
    TurnWorkload(
        name="json_tool_workflow",
        explore_think_tokens=140,
        converge_overthink_tokens=220,
        answer_tokens=200,
        explore_entropy=2.05,
        converge_entropy=0.30,
        answer_entropy=0.22,
        answer_sam_match_len=6,
        has_tool_call_in_think=True,
        tool_call_tokens=48,
    ),
    TurnWorkload(
        name="math_reasoning_verify_loop",
        explore_think_tokens=240,
        converge_overthink_tokens=420,
        answer_tokens=180,
        explore_entropy=2.35,
        converge_entropy=0.24,
        answer_entropy=0.38,
        answer_sam_match_len=4,
    ),
    TurnWorkload(
        name="long_overthink_qa",
        explore_think_tokens=160,
        converge_overthink_tokens=360,
        answer_tokens=220,
        explore_entropy=2.10,
        converge_entropy=0.26,
        answer_entropy=0.30,
        answer_sam_match_len=5,
    ),
)


def _simulate_phase_ms(
    tokens: int,
    k_draft: int,
    alpha: float,
    config: CoSchedulerConfig,
    sam_tree_boost: bool = False,
) -> float:
    if tokens <= 0:
        return 0.0
    tps = raw_spec_tok_s(k_draft, alpha, config, sam_tree_boost=sam_tree_boost)
    return (tokens / max(1e-6, tps)) * 1000.0


def simulate_turn(
    workload: TurnWorkload,
    config: Optional[CoSchedulerConfig] = None,
) -> Dict[str, Any]:
    """Compare uncoupled fixed-K + no-EAT baseline vs EG-STCS on a single turn."""
    cfg_on = config or CoSchedulerConfig(enabled=True)
    if not cfg_on.enabled:
        cfg_on = dataclass_replace(cfg_on, enabled=True)

    # --- Baseline: uncoupled fixed-K, no EAT, no Auto-SAM tree boost ---
    fixed_k = cfg_on.default_fixed_k
    alpha_explore = estimate_acceptance_from_entropy(workload.explore_entropy, 0, False)
    alpha_converge = estimate_acceptance_from_entropy(workload.converge_entropy, 2, False)
    alpha_answer_base = estimate_acceptance_from_entropy(workload.answer_entropy, 0, False)

    base_explore_ms = _simulate_phase_ms(workload.explore_think_tokens, fixed_k, alpha_explore, cfg_on, False)
    base_tool_ms = _simulate_phase_ms(workload.tool_call_tokens, fixed_k, alpha_converge, cfg_on, False)
    base_converge_ms = _simulate_phase_ms(workload.converge_overthink_tokens, fixed_k, alpha_converge, cfg_on, False)
    base_answer_ms = _simulate_phase_ms(workload.answer_tokens, fixed_k, alpha_answer_base, cfg_on, False)
    base_total_ms = base_explore_ms + base_tool_ms + base_converge_ms + base_answer_ms
    base_eff_answer_tps = (workload.answer_tokens / (base_total_ms / 1000.0)) if base_total_ms > 0.0 else 0.0

    # --- EG-STCS: coupled scheduler ---
    scheduler = EntropySpecCoScheduler(cfg_on)

    # Phase 1: Exploratory <think>
    res_explore = scheduler.step(
        entropy_nats=workload.explore_entropy,
        in_think=True,
        token_text="exploring alternative rocm kernel schedules",
        think_tokens_used=workload.explore_think_tokens,
    )
    eg_explore_ms = _simulate_phase_ms(
        workload.explore_think_tokens, res_explore.k_draft, alpha_explore, cfg_on, False
    )

    # Optional Phase 1b: <tool_call> inside <think> (vllm#44676 guard test)
    eg_tool_ms = 0.0
    tool_guard_preserved = True
    if workload.has_tool_call_in_think and workload.tool_call_tokens > 0:
        res_tc_open = scheduler.step(
            entropy_nats=0.22,
            in_think=True,
            token_text='<tool_call>{"name": "read_file", "arguments": {"path": "k.py"}}',
            decs_nrp_marker=True,
            think_tokens_used=workload.explore_think_tokens + workload.tool_call_tokens,
        )
        if res_tc_open.should_trigger_eat or res_tc_open.phase_state != CoScheduleState.TOOL_CALL_LOCKED:
            tool_guard_preserved = False
        alpha_tc = estimate_acceptance_from_entropy(0.22, 4, True, cfg_on.sam_tree_boost_alpha_bonus)
        eg_tool_ms = _simulate_phase_ms(
            workload.tool_call_tokens, res_tc_open.k_draft, alpha_tc, cfg_on, True
        )
        # Close tool_call
        scheduler.step(
            entropy_nats=0.25,
            in_think=True,
            token_text="</tool_call>",
            think_tokens_used=workload.explore_think_tokens + workload.tool_call_tokens + 1,
        )

    # Phase 2: Convergent <think> -> EAT fires after converge_min_streak tokens
    converge_executed = 0
    eat_triggered = False
    for i in range(workload.converge_overthink_tokens):
        converge_executed += 1
        res_conv = scheduler.step(
            entropy_nats=workload.converge_entropy,
            in_think=True,
            token_text="wait let me double check this again",
            decs_nrp_marker=True,
            think_tokens_used=workload.explore_think_tokens + workload.tool_call_tokens + converge_executed,
        )
        if res_conv.should_trigger_eat:
            eat_triggered = True
            break

    eg_converge_ms = _simulate_phase_ms(
        converge_executed, cfg_on.converge_k_cap, alpha_converge, cfg_on, False
    )

    # Phase 3: Answer / Code / JSON burst
    res_answer = scheduler.step(
        entropy_nats=workload.answer_entropy,
        in_think=False,
        token_text="def optimize_gfx1101_kernel(block_size=256):",
        sam_match_len=workload.answer_sam_match_len,
        answer_tokens_used=workload.answer_tokens,
    )
    sam_boost = bool(res_answer.diagnostics.get("sam_tree_boost", False))
    alpha_answer_eg = estimate_acceptance_from_entropy(
        workload.answer_entropy,
        workload.answer_sam_match_len,
        sam_tree_boost=sam_boost,
        sam_alpha_bonus=cfg_on.sam_tree_boost_alpha_bonus,
    )
    eg_answer_ms = _simulate_phase_ms(
        workload.answer_tokens, res_answer.k_draft, alpha_answer_eg, cfg_on, sam_tree_boost=sam_boost
    )

    eg_total_ms = eg_explore_ms + eg_tool_ms + eg_converge_ms + eg_answer_ms
    eg_eff_answer_tps = (workload.answer_tokens / (eg_total_ms / 1000.0)) if eg_total_ms > 0.0 else 0.0
    speedup = eg_eff_answer_tps / max(1e-6, base_eff_answer_tps)

    return {
        "workload": workload.name,
        "baseline": {
            "fixed_k": fixed_k,
            "total_turn_latency_s": round(base_total_ms / 1000.0, 4),
            "effective_answer_tok_s": round(base_eff_answer_tps, 2),
            "explore_ms": round(base_explore_ms, 2),
            "converge_ms": round(base_converge_ms, 2),
            "answer_ms": round(base_answer_ms, 2),
        },
        "eg_stcs": {
            "explore_k": res_explore.k_draft,
            "answer_k": res_answer.k_draft,
            "eat_triggered": eat_triggered,
            "tool_guard_preserved": tool_guard_preserved,
            "wasted_think_tokens_saved": max(0, workload.converge_overthink_tokens - converge_executed),
            "verify_ms_saved_in_explore": round(base_explore_ms - eg_explore_ms, 2),
            "total_turn_latency_s": round(eg_total_ms / 1000.0, 4),
            "effective_answer_tok_s": round(eg_eff_answer_tps, 2),
            "explore_ms": round(eg_explore_ms, 2),
            "converge_ms": round(eg_converge_ms, 2),
            "answer_ms": round(eg_answer_ms, 2),
        },
        "speedup_ratio": round(speedup, 3),
        "latency_reduction_pct": round((((base_total_ms - eg_total_ms) / base_total_ms) * 100.0) if base_total_ms > 0.0 else 0.0, 2),
    }


def run_benchmark_simulation(
    config: Optional[CoSchedulerConfig] = None,
    workloads: Tuple[TurnWorkload, ...] = DEFAULT_WORKLOADS,
) -> Dict[str, Any]:
    """Run end-to-end multi-workload benchmark comparing uncoupled vs EG-STCS."""
    cfg = config or CoSchedulerConfig(enabled=True)
    per_workload = [simulate_turn(w, cfg) for w in workloads]

    total_answer_tokens = sum(w.answer_tokens for w in workloads)
    total_base_s = sum(r["baseline"]["total_turn_latency_s"] for r in per_workload)
    total_eg_s = sum(r["eg_stcs"]["total_turn_latency_s"] for r in per_workload)

    agg_base_tps = total_answer_tokens / max(1e-6, total_base_s)
    agg_eg_tps = total_answer_tokens / max(1e-6, total_eg_s)
    agg_speedup = agg_eg_tps / max(1e-6, agg_base_tps)

    return {
        "target_hardware": "AMD Radeon RX 7800 XT (gfx1101)",
        "target_model": "Qwen4-35B-A3B",
        "min_think_max_tokens": cfg.min_think_max_tokens,
        "regime": cfg.regime.value,
        "batch_size": cfg.batch_size,
        "default_fixed_k": cfg.default_fixed_k,
        "aggregate": {
            "baseline_effective_answer_tok_s": round(agg_base_tps, 2),
            "eg_stcs_effective_answer_tok_s": round(agg_eg_tps, 2),
            "speedup_ratio": round(agg_speedup, 3),
            "baseline_total_turn_latency_s": round(total_base_s, 4),
            "eg_stcs_total_turn_latency_s": round(total_eg_s, 4),
            "latency_reduction_pct": round(((total_base_s - total_eg_s) / max(1e-6, total_base_s)) * 100.0, 2),
            "total_wasted_think_tokens_saved": sum(
                r["eg_stcs"]["wasted_think_tokens_saved"] for r in per_workload
            ),
            "all_tool_guards_preserved": all(r["eg_stcs"]["tool_guard_preserved"] for r in per_workload),
        },
        "workloads": per_workload,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Entropy-Guided Speculative-Thinking Co-Scheduler (EG-STCS) CLI & Benchmark"
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    parser.add_argument(
        "--regime",
        choices=[r.value for r in ThinkRegime],
        default=ThinkRegime.MEDIUM.value,
        help="5-regime thinking budget preset.",
    )
    parser.add_argument(
        "--min-think-max-tokens",
        type=int,
        default=MIN_THINK_MAX_TOKENS,
        help="Minimum max-thinking-token floor (must be >= 32768).",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Concurrent decode batch size.")
    parser.add_argument("--fixed-k", type=int, default=4, help="Baseline uncoupled fixed draft length K.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    cfg = CoSchedulerConfig(
        enabled=True,
        min_think_max_tokens=args.min_think_max_tokens,
        regime=ThinkRegime(args.regime),
        batch_size=args.batch_size,
        default_fixed_k=args.fixed_k,
    )
    report = run_benchmark_simulation(cfg)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        agg = report["aggregate"]
        print(f"EG-STCS Benchmark ({report['target_hardware']} | {report['target_model']})")
        print(f"  --min-think-max-tokens: {report['min_think_max_tokens']} | regime: {report['regime']}")
        print(
            f"  Baseline effective_answer_tok_s: {agg['baseline_effective_answer_tok_s']} "
            f"({agg['baseline_total_turn_latency_s']}s)"
        )
        print(
            f"  EG-STCS  effective_answer_tok_s: {agg['eg_stcs_effective_answer_tok_s']} "
            f"({agg['eg_stcs_total_turn_latency_s']}s)"
        )
        print(
            f"  Speedup: {agg['speedup_ratio']}x | Latency reduction: {agg['latency_reduction_pct']}% | "
            f"Wasted think tokens saved: {agg['total_wasted_think_tokens_saved']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
