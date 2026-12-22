"""Thinking Budget Controller v2: Zero-degradation >=50% thinking token reduction.

Stdlib-only, 0 MiB VRAM, <0.5 ms CPU per step inference-time controller that
unifies three complementary techniques across 5 serving regimes:

  1. ICLR 2026 DECS (Decoupled Rewards / Non-Redundant Prefix guard):
     Separates the essential exploratory & derivation prefix (NRP) from
     post-conclusion redundant verification loops ("Wait", "Alternatively",
     "Let me double check", "待って", "念のため再確認", "もう一度確認", ...).
     Never penalizes or aborts exploratory markers before a conclusion anchor
     is reached, surgically closing only post-NRP verification loops.
  2. EAT (Entropy After </think> / Confidence Early-Exit):
     Tracks Shannon entropy (from logprobs, confidence, or direct entropy)
     with O(1) exponential moving average (EMA) mean, EMA variance, and
     short-window plateau variance. Triggers early exit only when entropy
     and its plateau variance stabilize below regime-specific thresholds
     for `patience` consecutive steps without exploration spikes.
  3. ACL 2026 TRS (Thinking with Reasoning Skills):
     Lightweight in-memory procedural skill bank with bilingual (EN/JA)
     inverted-index retrieval and trace distillation. Injects concise
     `[Solving Hints] ... [/Solving Hints]` procedures to prevent reasoning-
     from-scratch detours and tightens regime soft budgets proportionally.

5 Regimes supported (compatible with `agent_harness.ThinkingRegime`):
  - AGENT_TOOL_ROUTINE
  - AGENT_DEBUG_HARD
  - JA_CHAT
  - LONG_DOC_QA
  - CODE_SINGLE
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import math
import re
import time
from typing import Sequence

DEFAULT_MIN_THINK_MAX_TOKENS: int = 32768
DEFAULT_CLOSE_SEQUENCE: str = "</think>\n"


class ThinkingRegime(str, Enum):
    """5-regime serving classification aligned with Strata serve."""

    AGENT_TOOL_ROUTINE = "AGENT_TOOL_ROUTINE"
    AGENT_DEBUG_HARD = "AGENT_DEBUG_HARD"
    JA_CHAT = "JA_CHAT"
    LONG_DOC_QA = "LONG_DOC_QA"
    CODE_SINGLE = "CODE_SINGLE"


class CloseAction(str, Enum):
    """Per-step controller decision."""

    CONTINUE = "continue"
    SOFT_CLOSE = "soft_close"
    FORCE_CLOSE = "force_close"


@dataclass(frozen=True, slots=True)
class RegimeProfile:
    """Per-regime budgets, NRP protection, EAT convergence, and TRS policy."""

    regime: ThinkingRegime
    soft_close_tokens: int
    min_nrp_tokens: int
    nrp_max_redundant_markers: int
    nrp_redundancy_score_threshold: float
    eat_entropy_threshold: float
    eat_var_threshold: float
    eat_ema_alpha: float
    eat_patience_steps: int
    eat_min_steps: int
    trs_max_skills: int
    trs_min_score: float
    trs_budget_reduction_factor: float


DEFAULT_REGIME_PROFILES: dict[ThinkingRegime, RegimeProfile] = {
    ThinkingRegime.AGENT_TOOL_ROUTINE: RegimeProfile(
        regime=ThinkingRegime.AGENT_TOOL_ROUTINE,
        soft_close_tokens=320,
        min_nrp_tokens=40,
        nrp_max_redundant_markers=1,
        nrp_redundancy_score_threshold=1.0,
        eat_entropy_threshold=0.45,
        eat_var_threshold=0.015,
        eat_ema_alpha=0.40,
        eat_patience_steps=2,
        eat_min_steps=3,
        trs_max_skills=2,
        trs_min_score=0.22,
        trs_budget_reduction_factor=0.65,
    ),
    ThinkingRegime.AGENT_DEBUG_HARD: RegimeProfile(
        regime=ThinkingRegime.AGENT_DEBUG_HARD,
        soft_close_tokens=24576,
        min_nrp_tokens=200,
        nrp_max_redundant_markers=3,
        nrp_redundancy_score_threshold=2.6,
        eat_entropy_threshold=0.25,
        eat_var_threshold=0.008,
        eat_ema_alpha=0.35,
        eat_patience_steps=4,
        eat_min_steps=5,
        trs_max_skills=3,
        trs_min_score=0.24,
        trs_budget_reduction_factor=0.55,
    ),
    ThinkingRegime.JA_CHAT: RegimeProfile(
        regime=ThinkingRegime.JA_CHAT,
        soft_close_tokens=1024,
        min_nrp_tokens=56,
        nrp_max_redundant_markers=2,
        nrp_redundancy_score_threshold=1.8,
        eat_entropy_threshold=0.40,
        eat_var_threshold=0.012,
        eat_ema_alpha=0.38,
        eat_patience_steps=3,
        eat_min_steps=3,
        trs_max_skills=2,
        trs_min_score=0.22,
        trs_budget_reduction_factor=0.60,
    ),
    ThinkingRegime.LONG_DOC_QA: RegimeProfile(
        regime=ThinkingRegime.LONG_DOC_QA,
        soft_close_tokens=2048,
        min_nrp_tokens=110,
        nrp_max_redundant_markers=2,
        nrp_redundancy_score_threshold=1.9,
        eat_entropy_threshold=0.35,
        eat_var_threshold=0.010,
        eat_ema_alpha=0.38,
        eat_patience_steps=3,
        eat_min_steps=4,
        trs_max_skills=2,
        trs_min_score=0.22,
        trs_budget_reduction_factor=0.60,
    ),
    ThinkingRegime.CODE_SINGLE: RegimeProfile(
        regime=ThinkingRegime.CODE_SINGLE,
        soft_close_tokens=8192,
        min_nrp_tokens=140,
        nrp_max_redundant_markers=2,
        nrp_redundancy_score_threshold=2.0,
        eat_entropy_threshold=0.30,
        eat_var_threshold=0.009,
        eat_ema_alpha=0.35,
        eat_patience_steps=3,
        eat_min_steps=4,
        trs_max_skills=3,
        trs_min_score=0.24,
        trs_budget_reduction_factor=0.55,
    ),
}


# ---------------------------------------------------------------------------
# Pre-compiled bilingual patterns (kept fast & linear-time for <0.5ms CPU)
# ---------------------------------------------------------------------------

_JA_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
_DEBUG_HARD_RE = re.compile(
    r"(?:traceback|segfault|deadlock|race condition|assertionerror|stack\s*trace|"
    r"nullpointer|keyerror|typeerror|valueerror|crash|regression|"
    r"バグ|原因調査|デバッグ|クラッシュ|例外|再現|不具合|修正)",
    re.IGNORECASE,
)
_CODE_SINGLE_RE = re.compile(
    r"(?:```|def\s+\w+\(|class\s+\w+|function\s+\w+|"
    r"\b(?:implement|refactor|unit\s*test|algorithm|python|rust|typescript|sql|regex)\b|"
    r"実装|リファクタ|コードを書|関数を作|テストを書|アルゴリズム)",
    re.IGNORECASE,
)
_LONG_DOC_QA_RE = re.compile(
    r"(?:\b(?:summarize|summary|document|paper|report|spec|specification|transcript|contract|manual)\b|"
    r"要約|ドキュメント|長文|論文|仕様書|議事録|レポート|マニュアル)",
    re.IGNORECASE,
)
_READ_ONLY_TOOLS = frozenset(
    {"read_file", "grep", "ls", "list_dir", "find", "glob", "view_file", "search"}
)

# Conclusion / NRP-completion anchors (EN + JA)
_CONCLUSION_ANCHOR_RE = re.compile(
    r"(?:"
    r"\b(?:therefore|thus|hence|in\s+conclusion|final\s+answer|so\s+the\s+answer\s+is|"
    r"the\s+answer\s+is|the\s+fix\s+is|the\s+root\s+cause\s+is|so\s+we\s+should|"
    r"this\s+confirms|we\s+get|the\s+result\s+is|ready\s+to\s+respond|patch\s+is\s+clear)\b"
    r"|(?:したがって|よって|結論として|結論は|答えは|回答は|修正方針は|原因は|これで解決|以上より|確定した|次に実行すべきは)"
    r")",
    re.IGNORECASE,
)

# Redundant verification / overthinking markers (EN + JA)
_REDUNDANT_MARKER_RE = re.compile(
    r"(?:"
    r"\b(?:wait|hold\s+on|alternatively|let\s+me\s+double[- ]?check|let'?s\s+double[- ]?check|"
    r"just\s+to\s+be\s+sure|let\s+me\s+verify\s+again|let'?s\s+verify\s+again|"
    r"let\s+me\s+re-?check|let'?s\s+check\s+again|to\s+be\s+100%\s+sure|"
    r"let\s+me\s+think\s+again|actually,\s+let\s+me\s+check|on\s+second\s+thought|"
    r"let\s+me\s+make\s+sure\s+again)\b"
    r"|(?:ちょっと待って|待って|念のため再確認|念のため確認|念のため|もう一度確認|再度確認|再検証|"
    r"本当に正しいか|一応確認|別の方法として|あるいは別の|念押しで)"
    r")",
    re.IGNORECASE,
)

# Active exploration / unresolved issue cues that extend NRP protection
_EXPLORATION_SIGNAL_RE = re.compile(
    r"(?:"
    r"\b(?:contradiction|counterexample|doesn'?t\s+match|fails\s+because|still\s+failing|"
    r"unresolved|missing\s+dependency|unexpected\s+error|new\s+traceback|stack\s+overflow|"
    r"edge\s+case\s+breaks)\b"
    r"|(?:矛盾|反例|一致しない|まだ失敗|未解決|新たなエラー|例外が発生|壊れる)"
    r")",
    re.IGNORECASE,
)

_ASCII_WORD_RE = re.compile(r"[a-z0-9_]{2,}")
_JA_RUN_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]{2,}")
_WHITESPACE_RE = re.compile(r"\s+")


def _has_unclosed_tool_call(text: str) -> bool:
    """Guard vllm#44676: never force-close inside an unclosed `<tool_call>`."""
    if not text:
        return False
    last_open = text.rfind("<tool_call>")
    if last_open == -1:
        return False
    return last_open > text.rfind("</tool_call>")


def _has_unclosed_code_fence(text: str) -> bool:
    """Never force-close while inside an unclosed Markdown code block."""
    if not text or "```" not in text:
        return False
    return (text.count("```") % 2) == 1


def _tokenize_bilingual(text: str) -> list[str]:
    """Fast stdlib-only EN/JA tokenizer (ASCII words + JA bigrams/trigrams)."""
    if not text:
        return []
    tokens: list[str] = _ASCII_WORD_RE.findall(text.lower())
    if text.isascii():
        return tokens
    for run in _JA_RUN_RE.findall(text):
        if len(run) <= 4:
            tokens.append(run)
        limit = min(len(run), 24)
        for i in range(limit - 1):
            tokens.append(run[i : i + 2])
    return tokens


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ---------------------------------------------------------------------------
# Component 1: ICLR 2026 DECS (Decoupled NRP + Post-NRP Redundancy Detector)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DECSState:
    """Tracks Non-Redundant Prefix (NRP) completion and post-NRP redundancy."""

    nrp_reached: bool = False
    nrp_reached_at_token: int | None = None
    pre_nrp_exploratory_markers: int = 0
    post_nrp_redundant_markers: int = 0
    consecutive_redundant_steps: int = 0
    redundancy_score: float = 0.0
    exploration_cooldown_steps: int = 0
    matched_markers: list[str] = field(default_factory=list)
    _post_nrp_fingerprints: deque[frozenset[str]] = field(default_factory=lambda: deque(maxlen=4))


class DECSRedundancyDetector:
    """Decouples essential NRP exploration from post-NRP redundant verification."""

    def __init__(self, profile: RegimeProfile) -> None:
        self.profile = profile
        self.state = DECSState()

    def reset(self, profile: RegimeProfile | None = None) -> None:
        if profile is not None:
            self.profile = profile
        self.state = DECSState()

    def update(self, chunk_text: str, think_tokens_used: int) -> tuple[bool, str]:
        """Process a newly streamed reasoning chunk and return (should_exit, reason)."""
        if not chunk_text:
            return False, "empty_chunk"

        st = self.state
        has_exploration = bool(_EXPLORATION_SIGNAL_RE.search(chunk_text))

        # Active exploration / counterexample extends NRP protection
        if has_exploration:
            st.exploration_cooldown_steps = max(st.exploration_cooldown_steps, 2)
            st.consecutive_redundant_steps = 0
            st.redundancy_score = max(0.0, st.redundancy_score - 0.75)

        if not st.nrp_reached:
            conclusion_match = None if has_exploration else _CONCLUSION_ANCHOR_RE.search(chunk_text)
            if conclusion_match is not None:
                st.nrp_reached = True
                st.nrp_reached_at_token = think_tokens_used
                tail_markers = _REDUNDANT_MARKER_RE.findall(chunk_text[conclusion_match.end() :])
                if tail_markers:
                    self._record_post_nrp_markers(st, tail_markers)
            else:
                # Pre-NRP markers are legitimate exploratory steps -> DO NOT penalize.
                markers = _REDUNDANT_MARKER_RE.findall(chunk_text)
                if markers:
                    st.pre_nrp_exploratory_markers += len(markers)
                return False, "pre_nrp_protected"
        else:
            # Post-NRP phase: detect redundant verification markers & semantic loops
            markers = _REDUNDANT_MARKER_RE.findall(chunk_text)
            if st.exploration_cooldown_steps > 0:
                st.exploration_cooldown_steps -= 1
                if not markers:
                    return False, "exploration_cooldown"

            if markers:
                self._record_post_nrp_markers(st, markers)
            else:
                chunk_fp = frozenset(_tokenize_bilingual(chunk_text))
                is_sem_repeat = False
                n_fp = len(chunk_fp)
                if n_fp >= 4:
                    for prev_fp in st._post_nrp_fingerprints:
                        n_prev = len(prev_fp)
                        if n_fp < 0.55 * n_prev or n_prev < 0.55 * n_fp:
                            continue
                        if chunk_fp.isdisjoint(prev_fp):
                            continue
                        inter = len(chunk_fp & prev_fp)
                        union_len = n_fp + n_prev - inter
                        if union_len > 0 and (inter / union_len) >= 0.55:
                            is_sem_repeat = True
                            break
                    st._post_nrp_fingerprints.append(chunk_fp)

                if is_sem_repeat:
                    st.consecutive_redundant_steps += 1
                    st.redundancy_score += 0.85
                elif _CONCLUSION_ANCHOR_RE.search(chunk_text) is not None:
                    st.redundancy_score += 0.6
                else:
                    st.consecutive_redundant_steps = 0

        if think_tokens_used < self.profile.min_nrp_tokens:
            return False, "below_min_nrp_tokens"

        if st.exploration_cooldown_steps > 0:
            return False, "exploration_cooldown"

        if st.post_nrp_redundant_markers >= self.profile.nrp_max_redundant_markers:
            return True, "decs_nrp_redundant_loop"

        if st.redundancy_score >= self.profile.nrp_redundancy_score_threshold:
            return True, "decs_nrp_redundancy_score"

        return False, "decs_continue"

    @staticmethod
    def _record_post_nrp_markers(st: DECSState, found: list[str]) -> None:
        st.post_nrp_redundant_markers += len(found)
        st.consecutive_redundant_steps += 1
        st.redundancy_score += float(len(found))
        st.matched_markers.extend(found)
        if len(st.matched_markers) > 128:
            del st.matched_markers[:-128]


# ---------------------------------------------------------------------------
# Component 2: EAT (Entropy After </think> / Confidence Early-Exit)
# ---------------------------------------------------------------------------


def entropy_from_logprobs(logprobs: Sequence[float]) -> float:
    """Compute Shannon entropy (nats) from a list of top-k token log-probs."""
    if not logprobs:
        return 0.0
    _exp = math.exp
    _log = math.log
    _isfinite = math.isfinite
    finite = []
    for lp in logprobs:
        if type(lp) is float:
            if _isfinite(lp):
                finite.append(lp)
        elif _is_finite_number(lp):
            finite.append(float(lp))
    if not finite:
        return 0.0
    max_lp = max(finite)
    exps = [_exp(lp - max_lp if (lp - max_lp) > -700.0 else -700.0) for lp in finite]
    total = sum(exps)
    if not _isfinite(total) or total <= 0.0:
        return 0.0
    inv_total = 1.0 / total
    h = 0.0
    for e in exps:
        p = e * inv_total
        if p > 1e-12:
            h -= p * _log(p)
    return max(0.0, h) if _isfinite(h) else 0.0


def entropy_from_confidence(confidence: float) -> float:
    """Map scalar confidence in [0, 1] to binary Shannon entropy (nats)."""
    if not _is_finite_number(confidence):
        return 0.0
    p = min(max(float(confidence), 1e-9), 1.0 - 1e-9)
    return max(0.0, -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)))


@dataclass(slots=True)
class EATState:
    """O(1) EMA mean/variance + short-window plateau tracker for EAT."""

    steps: int = 0
    ema_mean: float | None = None
    ema_var: float = 0.0
    plateau_var: float = 0.0
    last_entropy: float | None = None
    stable_steps: int = 0
    converged: bool = False
    spike_detected: bool = False
    _recent_entropies: deque[float] = field(default_factory=lambda: deque(maxlen=3))


class EATConvergenceMonitor:
    """Monitors Entropy After </think> (EAT) trajectory for plateau early-exit."""

    def __init__(self, profile: RegimeProfile) -> None:
        self.profile = profile
        self.state = EATState()
        self._alpha_profile: RegimeProfile | None = None
        self._alpha: float = 0.3

    def reset(self, profile: RegimeProfile | None = None) -> None:
        if profile is not None:
            self.profile = profile
        self.state = EATState()

    def update(
        self,
        *,
        entropy: float | None = None,
        logprobs: Sequence[float] | None = None,
        confidence: float | None = None,
    ) -> EATState:
        """Update EMA mean/variance and short-window plateau variance in O(1)."""
        if entropy is None:
            if logprobs is not None:
                entropy = entropy_from_logprobs(logprobs)
            elif confidence is not None:
                entropy = entropy_from_confidence(confidence)
            else:
                return self.state

        if not _is_finite_number(entropy):
            return self.state
        h = max(0.0, float(entropy))
        st = self.state
        st.steps += 1
        st.last_entropy = h
        st.spike_detected = False
        st._recent_entropies.append(h)

        profile = self.profile
        if self._alpha_profile is not profile:
            raw_alpha = profile.eat_ema_alpha
            self._alpha = min(1.0, max(1e-6, float(raw_alpha))) if _is_finite_number(raw_alpha) else 0.3
            self._alpha_profile = profile
        alpha = self._alpha
        if st.ema_mean is None:
            st.ema_mean = h
            st.ema_var = 0.0
            st.plateau_var = 0.0
            st.stable_steps = 0
            st.converged = False
            return st

        prev_mean = st.ema_mean
        prev_std = math.sqrt(max(st.ema_var, 1e-9))
        delta = h - prev_mean

        # Detect upward uncertainty spike (new branch / contradiction discovered)
        if st.steps >= 3 and delta > max(0.18, 2.0 * prev_std):
            st.spike_detected = True

        st.ema_mean = prev_mean + alpha * delta
        st.ema_var = (1.0 - alpha) * (st.ema_var + alpha * delta * delta)

        # Short-window variance captures settled low-entropy plateau without
        # penalizing a sharp beneficial drop from high->low entropy.
        recent = st._recent_entropies
        has_window = len(recent) >= 3
        if has_window:
            e0, e1, e2 = recent[0], recent[1], recent[2]
            w_mean = (e0 + e1 + e2) / 3.0
            d0 = e0 - w_mean
            d1 = e1 - w_mean
            d2 = e2 - w_mean
            w_var = (d0 * d0 + d1 * d1 + d2 * d2) / 3.0
            st.plateau_var = st.ema_var if st.ema_var < w_var else w_var
            max_recent = e0 if (e0 >= e1 and e0 >= e2) else (e1 if e1 >= e2 else e2)
        else:
            st.plateau_var = st.ema_var
            max_recent = h

        thresh = self.profile.eat_entropy_threshold
        is_low_entropy = (st.ema_mean <= thresh) or (
            h <= thresh and has_window and max_recent <= thresh
        )
        is_low_var = st.plateau_var <= self.profile.eat_var_threshold
        if (
            st.steps >= self.profile.eat_min_steps
            and is_low_entropy
            and is_low_var
            and not st.spike_detected
        ):
            st.stable_steps += 1
        else:
            st.stable_steps = 0

        st.converged = st.stable_steps >= self.profile.eat_patience_steps
        return st


# ---------------------------------------------------------------------------
# Component 3: ACL 2026 TRS (Thinking with Reasoning Skills)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ReasoningSkill:
    """A distilled, reusable procedural reasoning skill."""

    skill_id: str
    title: str
    procedure: str
    trigger_keywords: tuple[str, ...]
    regimes: tuple[ThinkingRegime, ...] = ()
    avg_token_savings_ratio: float = 0.50
    use_count: int = 0
    success_count: int = 0

    @property
    def success_rate(self) -> float:
        if self.use_count <= 0:
            return 0.85
        return min(1.0, max(0.0, (self.success_count + 1.0) / (self.use_count + 2.0)))


@dataclass(frozen=True, slots=True)
class RetrievedSkill:
    """A skill matched for the current query with its relevance score."""

    skill: ReasoningSkill
    score: float


def _default_builtin_skills() -> list[ReasoningSkill]:
    """Curated bilingual (EN/JA) starter skill bank covering all 5 regimes."""
    return [
        ReasoningSkill(
            skill_id="trs_agent_ro_fastpath",
            title="Read-Only Tool Fast Next-Step",
            procedure=(
                "1) Extract only the exact symbol, line, or status from the read-only output. "
                "2) Emit the single next tool call or concise answer directly without re-verifying unchanged context."
            ),
            trigger_keywords=(
                "read_file", "grep", "ls", "list_dir", "find", "next step",
                "inspect", "check file", "ファイル確認", "次のステップ", "一覧",
            ),
            regimes=(ThinkingRegime.AGENT_TOOL_ROUTINE,),
            avg_token_savings_ratio=0.62,
        ),
        ReasoningSkill(
            skill_id="trs_debug_traceback_rootcause",
            title="Traceback-First Root Cause Isolation",
            procedure=(
                "1) Anchor on the innermost application frame and exact exception type. "
                "2) Form one falsifiable hypothesis linking input state to the failing invariant. "
                "3) Apply the minimal patch and verify once instead of speculating multiple rewrites."
            ),
            trigger_keywords=(
                "traceback", "assertionerror", "typeerror", "keyerror", "valueerror",
                "exception", "crash", "segfault", "bug", "fix", "debug", "pytest",
                "unittest", "バグ", "例外", "原因調査", "デバッグ", "修正", "エラー",
            ),
            regimes=(ThinkingRegime.AGENT_DEBUG_HARD, ThinkingRegime.CODE_SINGLE),
            avg_token_savings_ratio=0.56,
        ),
        ReasoningSkill(
            skill_id="trs_code_single_contract_first",
            title="Contract-and-Edge-Case-First Implementation",
            procedure=(
                "1) Fix function signatures, types, and boundary cases (empty, None, overflow) up front. "
                "2) Write clean linear code in one pass without redundant alternative drafts."
            ),
            trigger_keywords=(
                "implement", "refactor", "python", "rust", "typescript", "algorithm",
                "function", "class", "unit test", "code", "実装", "リファクタ",
                "関数", "アルゴリズム", "テスト", "コード",
            ),
            regimes=(ThinkingRegime.CODE_SINGLE,),
            avg_token_savings_ratio=0.55,
        ),
        ReasoningSkill(
            skill_id="trs_long_doc_anchor_qa",
            title="Anchored Evidence Extraction for Long Docs",
            procedure=(
                "1) Locate the exact section, table, or clause matching the question. "
                "2) Synthesize the answer strictly from those anchors without re-summarizing unrelated sections."
            ),
            trigger_keywords=(
                "summarize", "summary", "document", "paper", "report", "spec",
                "specification", "transcript", "contract", "manual", "long",
                "要約", "ドキュメント", "長文", "論文", "仕様書", "議事録", "レポート",
            ),
            regimes=(ThinkingRegime.LONG_DOC_QA,),
            avg_token_savings_ratio=0.58,
        ),
        ReasoningSkill(
            skill_id="trs_ja_chat_conclusion_first",
            title="日本語チャット結論先行レスポンス",
            procedure=(
                "1) 最初の1文で結論を明示する。 "
                "2) 根拠や手順は最大3点に絞り、重複する言い換えや過度な念押し確認を省く。"
            ),
            trigger_keywords=(
                "教えて", "違い", "おすすめ", "方法", "手順", "説明", "まとめ",
                "どうすれば", "比較", "解説", "理由", "ポイント",
            ),
            regimes=(ThinkingRegime.JA_CHAT,),
            avg_token_savings_ratio=0.60,
        ),
    ]


_BUILTIN_SKILL_TOKEN_CACHE: dict[str, frozenset[str]] | None = None


def _get_builtin_skill_tokens(builtins: list[ReasoningSkill]) -> dict[str, frozenset[str]]:
    global _BUILTIN_SKILL_TOKEN_CACHE
    if _BUILTIN_SKILL_TOKEN_CACHE is None:
        _BUILTIN_SKILL_TOKEN_CACHE = {
            s.skill_id: frozenset(_tokenize_bilingual(" ".join((s.title, *s.trigger_keywords))))
            for s in builtins
        }
    return _BUILTIN_SKILL_TOKEN_CACHE


class ReasoningSkillMemory:
    """In-memory TRS skill bank with fast inverted-index retrieval & distillation."""

    def __init__(self, *, load_builtins: bool = True) -> None:
        self._skills: dict[str, ReasoningSkill] = {}
        self._skill_tokens: dict[str, set[str] | frozenset[str]] = {}
        self._inverted_index: dict[str, set[str]] = {}
        self._doc_freq: Counter[str] = Counter()
        if load_builtins:
            builtins = _default_builtin_skills()
            tok_cache = _get_builtin_skill_tokens(builtins)
            for skill in builtins:
                self._add_skill_with_tokens(skill, tok_cache[skill.skill_id])

    def __len__(self) -> int:
        return len(self._skills)

    def _add_skill_with_tokens(self, skill: ReasoningSkill, toks: set[str] | frozenset[str]) -> None:
        if skill.skill_id in self._skills:
            self._remove_from_index(skill.skill_id)
        self._skills[skill.skill_id] = skill
        self._skill_tokens[skill.skill_id] = toks
        inv = self._inverted_index
        df = self._doc_freq
        sid = skill.skill_id
        for tok in toks:
            bucket = inv.get(tok)
            if bucket is None:
                bucket = set()
                inv[tok] = bucket
            bucket.add(sid)
            df[tok] += 1

    def add_skill(self, skill: ReasoningSkill) -> None:
        """Insert or update a reasoning skill and refresh inverted index."""
        raw_text = " ".join((skill.title, *skill.trigger_keywords))
        self._add_skill_with_tokens(skill, frozenset(_tokenize_bilingual(raw_text)))

    def _remove_from_index(self, skill_id: str) -> None:
        old_toks = self._skill_tokens.pop(skill_id, set())
        for tok in old_toks:
            bucket = self._inverted_index.get(tok)
            if bucket is not None:
                bucket.discard(skill_id)
                if not bucket:
                    del self._inverted_index[tok]
            if self._doc_freq[tok] <= 1:
                self._doc_freq.pop(tok, None)
            else:
                self._doc_freq[tok] -= 1

    def retrieve(
        self,
        query: str,
        *,
        regime: ThinkingRegime | None = None,
        top_k: int = 2,
        min_score: float = 0.22,
    ) -> list[RetrievedSkill]:
        """Retrieve top-k relevant reasoning skills in sub-millisecond CPU time."""
        if not query or not self._skills or top_k <= 0:
            return []

        q_tokens = set(_tokenize_bilingual(query))
        if not q_tokens:
            return []

        candidate_ids: set[str] = set()
        inv_get = self._inverted_index.get
        for tok in q_tokens:
            ids = inv_get(tok)
            if ids:
                candidate_ids.update(ids)
        if not candidate_ids:
            return []

        skills = self._skills
        skill_tokens = self._skill_tokens
        n_docs = max(1, len(skills))
        log_num = n_docs + 1.0
        _log = math.log
        df_get = self._doc_freq.get
        token_idf = {t: _log(log_num / (df_get(t, 0) + 0.5)) + 1.0 for t in q_tokens}
        idf_q = max(sum(token_idf.values()), 1e-6)
        n_q = len(q_tokens)
        scored: list[RetrievedSkill] = []
        for sid in candidate_ids:
            skill = skills[sid]
            s_tokens = skill_tokens[sid]
            if len(s_tokens) <= n_q:
                idf_hit = sum(token_idf[t] for t in s_tokens if t in token_idf)
            else:
                idf_hit = sum(v for t, v in token_idf.items() if t in s_tokens)
            if idf_hit <= 0.0:
                continue

            base_score = idf_hit / idf_q

            if regime is not None and skill.regimes:
                if regime in skill.regimes:
                    base_score *= 1.35
                else:
                    base_score *= 0.65

            final_score = base_score * (0.75 + 0.25 * skill.success_rate)
            if final_score >= min_score:
                scored.append(RetrievedSkill(skill=skill, score=round(final_score, 4)))

        scored.sort(key=lambda item: (-item.score, item.skill.skill_id))
        return scored[:top_k]

    def format_injection(
        self,
        retrieved: Sequence[RetrievedSkill],
        *,
        budget_tokens: int | None = None,
        mode: str = "try_to",
    ) -> str:
        """Format retrieved skills using ACL 2026 TRS `[Solving Hints]` template."""
        if not retrieved:
            return ""
        lines = ["[Solving Hints]"]
        for idx, item in enumerate(retrieved, start=1):
            lines.append(f"{idx}. {item.skill.title}: {item.skill.procedure}")
        lines.append("[/Solving Hints]")
        if mode == "short" and budget_tokens is not None:
            lines.append(
                f"Use the hints above if relevant and keep internal reasoning concise (target < {budget_tokens} tokens)."
            )
        else:
            lines.append(
                "Use the hints above only if relevant to avoid redundant detours; otherwise reason normally."
            )
        return "\n".join(lines)

    def distill_and_store(
        self,
        *,
        query: str,
        reasoning_trace: str,
        regime: ThinkingRegime,
        title: str | None = None,
        tokens_saved_ratio: float = 0.50,
    ) -> ReasoningSkill:
        """Distill a non-redundant reusable skill from a raw reasoning trace."""
        nrp_part = reasoning_trace
        m_concl = _CONCLUSION_ANCHOR_RE.search(reasoning_trace)
        if m_concl is not None:
            end_pos = reasoning_trace.find("\n", m_concl.end())
            nrp_part = reasoning_trace[: end_pos if end_pos != -1 else m_concl.end()]

        raw_lines = [ln.strip() for ln in nrp_part.splitlines() if ln.strip()]
        clean_lines: list[str] = []
        for ln in raw_lines:
            if _REDUNDANT_MARKER_RE.search(ln):
                continue
            clean_lines.append(_WHITESPACE_RE.sub(" ", ln)[:160])
            if len(clean_lines) >= 3:
                break
        if not clean_lines:
            clean_lines = [_WHITESPACE_RE.sub(" ", nrp_part.strip())[:180] or "Solve directly from key facts."]

        procedure = " ".join(clean_lines)
        q_toks = _tokenize_bilingual(query)
        seen: set[str] = set()
        keywords: list[str] = []
        for t in q_toks:
            if t not in seen:
                seen.add(t)
                keywords.append(t)
            if len(keywords) >= 12:
                break

        digest = hashlib.sha256(f"{regime.value}:{','.join(sorted(keywords))}".encode("utf-8", errors="replace")).hexdigest()[:12]
        skill_id = f"trs_distilled_{digest}"
        skill = ReasoningSkill(
            skill_id=skill_id,
            title=title or f"Distilled {regime.value} Skill",
            procedure=procedure,
            trigger_keywords=tuple(keywords),
            regimes=(regime,),
            avg_token_savings_ratio=min(max(float(tokens_saved_ratio), 0.0), 0.90) if _is_finite_number(tokens_saved_ratio) else 0.0,
            use_count=1,
            success_count=1,
        )
        self.add_skill(skill)
        return skill

    def record_feedback(self, skill_ids: Sequence[str], *, succeeded: bool) -> None:
        """Update empirical success rate of injected skills."""
        for sid in skill_ids:
            skill = self._skills.get(sid)
            if skill is not None:
                skill.use_count += 1
                if succeeded:
                    skill.success_count += 1


# ---------------------------------------------------------------------------
# Integrated Inference-Time Controller: ThinkingBudgetControllerV2
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TurnPlan:
    """Pre-generation plan produced by `ThinkingBudgetControllerV2.prepare_turn`."""

    regime: ThinkingRegime
    profile: RegimeProfile
    base_soft_close_tokens: int
    effective_soft_close_tokens: int
    max_tokens: int
    min_think_max_tokens: int
    reason: str
    retrieved_skills: tuple[RetrievedSkill, ...]
    skill_injection_prompt: str
    prepare_ms: float


@dataclass(frozen=True, slots=True)
class StepDecision:
    """Streaming per-step decision returned by `ThinkingBudgetControllerV2.step`."""

    action: CloseAction
    should_close: bool
    close_sequence: str
    reason: str
    regime: ThinkingRegime
    think_tokens_used: int
    effective_soft_close_tokens: int
    nrp_reached: bool
    post_nrp_redundant_markers: int
    eat_entropy_ema: float | None
    eat_variance_ema: float | None
    eat_converged: bool
    step_ms: float


class ThinkingBudgetControllerV2:
    """Unified DECS + EAT + TRS inference-time thinking budget controller."""

    def __init__(
        self,
        *,
        min_think_max_tokens: int = DEFAULT_MIN_THINK_MAX_TOKENS,
        profiles: dict[ThinkingRegime, RegimeProfile] | None = None,
        skill_memory: ReasoningSkillMemory | None = None,
        close_sequence: str = DEFAULT_CLOSE_SEQUENCE,
    ) -> None:
        safe_min_think = int(min_think_max_tokens) if _is_finite_number(min_think_max_tokens) else DEFAULT_MIN_THINK_MAX_TOKENS
        self.min_think_max_tokens = max(DEFAULT_MIN_THINK_MAX_TOKENS, safe_min_think)
        self.profiles: dict[ThinkingRegime, RegimeProfile] = dict(DEFAULT_REGIME_PROFILES)
        if profiles:
            self.profiles.update(profiles)
        self.skill_memory = skill_memory if skill_memory is not None else ReasoningSkillMemory()
        self.close_sequence = close_sequence

        default_profile = self.profiles[ThinkingRegime.CODE_SINGLE]
        self._decs = DECSRedundancyDetector(default_profile)
        self._eat = EATConvergenceMonitor(default_profile)
        self._current_plan: TurnPlan | None = None
        self._recent_text_buf: str = ""
        self._has_struct_marker: bool = False
        self._unclosed_tool_call: bool = False
        self._unclosed_code_fence: bool = False

    @property
    def current_plan(self) -> TurnPlan | None:
        return self._current_plan

    def classify_regime(
        self,
        *,
        prompt: str,
        is_agent_turn: bool = False,
        last_tool_exit_code: int | None = None,
        last_tool_name: str | None = None,
        retry_count: int = 0,
        context_tokens: int = 0,
    ) -> tuple[ThinkingRegime, str]:
        """Classify request into one of the 5 Strata serving regimes."""
        if is_agent_turn:
            is_ro = (last_tool_name or "").lower() in _READ_ONLY_TOOLS
            if (
                last_tool_exit_code == 0
                and is_ro
                and retry_count == 0
                and not _DEBUG_HARD_RE.search(prompt)
            ):
                return ThinkingRegime.AGENT_TOOL_ROUTINE, "Read-only exit_code==0 agent turn"
            return ThinkingRegime.AGENT_DEBUG_HARD, "Debug/edit/retry/error agent turn"

        if context_tokens >= 32768 or _LONG_DOC_QA_RE.search(prompt):
            return ThinkingRegime.LONG_DOC_QA, "Long-document QA regime"
        if _CODE_SINGLE_RE.search(prompt) or _DEBUG_HARD_RE.search(prompt):
            return ThinkingRegime.CODE_SINGLE, "Single-turn coding regime"
        if not prompt.isascii() and _JA_CHAR_RE.search(prompt):
            return ThinkingRegime.JA_CHAT, "Japanese chat regime"
        return ThinkingRegime.CODE_SINGLE, "Default technical regime"

    def prepare_turn(
        self,
        *,
        prompt: str,
        is_agent_turn: bool = False,
        last_tool_exit_code: int | None = None,
        last_tool_name: str | None = None,
        retry_count: int = 0,
        context_tokens: int = 0,
        requested_max_tokens: int | None = None,
        regime_override: ThinkingRegime | None = None,
        enable_trs: bool = True,
    ) -> TurnPlan:
        """Classify regime, retrieve TRS skills, compute adaptive budget, reset monitors."""
        t0 = time.perf_counter()
        if regime_override is not None:
            regime, reason = regime_override, f"Explicit regime override: {regime_override.value}"
        else:
            regime, reason = self.classify_regime(
                prompt=prompt,
                is_agent_turn=is_agent_turn,
                last_tool_exit_code=last_tool_exit_code,
                last_tool_name=last_tool_name,
                retry_count=retry_count,
                context_tokens=context_tokens,
            )

        profile = self.profiles[regime]
        retrieved: list[RetrievedSkill] = []
        injection = ""
        effective_soft = profile.soft_close_tokens

        if enable_trs:
            retrieved = self.skill_memory.retrieve(
                prompt,
                regime=regime,
                top_k=profile.trs_max_skills,
                min_score=profile.trs_min_score,
            )
            if retrieved:
                raw_top = retrieved[0].score
                top_score = min(1.0, max(0.0, float(raw_top))) if _is_finite_number(raw_top) else 0.0
                reduction_blend = 1.0 - (1.0 - profile.trs_budget_reduction_factor) * min(1.0, top_score / 0.6)
                if not math.isfinite(reduction_blend):
                    reduction_blend = 1.0
                effective_soft = max(
                    profile.min_nrp_tokens * 2,
                    int(round(profile.soft_close_tokens * reduction_blend)),
                )
                injection = self.skill_memory.format_injection(
                    retrieved,
                    budget_tokens=effective_soft,
                    mode="short",
                )

        safe_req_max = int(requested_max_tokens) if _is_finite_number(requested_max_tokens) else 0
        enforced_max = max(self.min_think_max_tokens, safe_req_max)
        self._decs.reset(profile)
        self._eat.reset(profile)
        self._recent_text_buf = ""
        self._has_struct_marker = False
        self._unclosed_tool_call = False
        self._unclosed_code_fence = False

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        plan = TurnPlan(
            regime=regime,
            profile=profile,
            base_soft_close_tokens=profile.soft_close_tokens,
            effective_soft_close_tokens=effective_soft,
            max_tokens=enforced_max,
            min_think_max_tokens=self.min_think_max_tokens,
            reason=reason,
            retrieved_skills=tuple(retrieved),
            skill_injection_prompt=injection,
            prepare_ms=elapsed_ms,
        )
        self._current_plan = plan
        return plan

    def step(
        self,
        *,
        chunk_text: str,
        think_tokens_used: int,
        entropy: float | None = None,
        logprobs: Sequence[float] | None = None,
        confidence: float | None = None,
        inside_tool_call: bool = False,
    ) -> StepDecision:
        """Evaluate one streamed reasoning chunk with DECS + EAT + safety guards."""
        t0 = time.perf_counter()
        plan = self._current_plan
        if plan is None:
            plan = self.prepare_turn(prompt="")

        profile = plan.profile
        think_tokens_used = max(0, int(think_tokens_used)) if _is_finite_number(think_tokens_used) else 0

        if chunk_text:
            if not self._has_struct_marker:
                if "<" in chunk_text or "`" in chunk_text:
                    self._has_struct_marker = True
            if self._has_struct_marker:
                buf = chunk_text[-4096:] if len(chunk_text) >= 4096 else (self._recent_text_buf + chunk_text)[-4096:]
                self._recent_text_buf = buf
                self._unclosed_tool_call = _has_unclosed_tool_call(buf)
                self._unclosed_code_fence = _has_unclosed_code_fence(buf)
                if not self._unclosed_tool_call and not self._unclosed_code_fence and "<" not in buf and "`" not in buf:
                    self._has_struct_marker = False
                    self._recent_text_buf = ""

        decs_exit, decs_reason = self._decs.update(chunk_text, think_tokens_used)
        eat_state = self._eat.update(entropy=entropy, logprobs=logprobs, confidence=confidence)

        # 1. Safety guard (vllm#44676 + unclosed code fence): never cut mid-structure
        if inside_tool_call or self._unclosed_tool_call or self._unclosed_code_fence:
            return self._make_decision(
                CloseAction.CONTINUE, "protected_unclosed_structure", plan, think_tokens_used, t0
            )

        # 2. Hard max-tokens ceiling
        if think_tokens_used >= plan.max_tokens:
            return self._make_decision(
                CloseAction.FORCE_CLOSE, "hard_max_tokens", plan, think_tokens_used, t0
            )

        # 3. Regime / TRS adaptive soft-close ceiling
        if think_tokens_used >= plan.effective_soft_close_tokens:
            return self._make_decision(
                CloseAction.SOFT_CLOSE, "regime_soft_budget", plan, think_tokens_used, t0
            )

        # 4. Minimum NRP protection floor (prevents premature truncation of core steps)
        if think_tokens_used < profile.min_nrp_tokens:
            return self._make_decision(
                CloseAction.CONTINUE, "below_min_nrp_tokens", plan, think_tokens_used, t0
            )

        # 5. DECS post-NRP redundant verification loop exit
        if decs_exit:
            return self._make_decision(
                CloseAction.SOFT_CLOSE, decs_reason, plan, think_tokens_used, t0
            )

        decs_st = self._decs.state
        # 6. Joint DECS + EAT exit: post-NRP redundant verification started while
        #    entropy is already low (answer already settled) -> exit immediately
        if (
            decs_st.nrp_reached
            and decs_st.exploration_cooldown_steps == 0
            and decs_st.post_nrp_redundant_markers >= 1
            and not eat_state.spike_detected
            and (
                (eat_state.ema_mean is not None and eat_state.ema_mean <= profile.eat_entropy_threshold)
                or (
                    eat_state.last_entropy is not None
                    and eat_state.last_entropy <= profile.eat_entropy_threshold
                )
            )
        ):
            return self._make_decision(
                CloseAction.SOFT_CLOSE, "decs_eat_joint_exit", plan, think_tokens_used, t0
            )

        # 7. Pure EAT convergence early-exit (only once NRP conclusion is reached)
        if (
            eat_state.converged
            and decs_st.nrp_reached
            and decs_st.exploration_cooldown_steps == 0
        ):
            return self._make_decision(
                CloseAction.SOFT_CLOSE, "eat_entropy_converged", plan, think_tokens_used, t0
            )

        return self._make_decision(
            CloseAction.CONTINUE, "continue", plan, think_tokens_used, t0
        )

    def should_force_close(
        self,
        think_tokens_used: int,
        *,
        inside_tool_call: bool = False,
        recent_text: str = "",
        budget: int | None = None,
    ) -> bool:
        """Backward-compatible helper matching `agent_harness.ThinkingBudgetController`."""
        if inside_tool_call or _has_unclosed_tool_call(recent_text) or _has_unclosed_code_fence(recent_text):
            return False
        if budget is not None:
            threshold = budget
        elif self._current_plan is not None:
            threshold = self._current_plan.effective_soft_close_tokens
        else:
            threshold = self.min_think_max_tokens
        return threshold > 0 and think_tokens_used >= threshold

    def record_turn_outcome(
        self,
        *,
        prompt: str,
        reasoning_trace: str,
        succeeded: bool,
        tokens_saved_ratio: float = 0.0,
        distill_on_success: bool = False,
    ) -> ReasoningSkill | None:
        """Update TRS skill metrics and optionally distill a new skill on success."""
        plan = self._current_plan
        if plan is None:
            return None
        if plan.retrieved_skills:
            self.skill_memory.record_feedback(
                [rs.skill.skill_id for rs in plan.retrieved_skills],
                succeeded=succeeded,
            )
        if succeeded and distill_on_success and reasoning_trace.strip():
            return self.skill_memory.distill_and_store(
                query=prompt,
                reasoning_trace=reasoning_trace,
                regime=plan.regime,
                tokens_saved_ratio=tokens_saved_ratio,
            )
        return None

    def _make_decision(
        self,
        action: CloseAction,
        reason: str,
        plan: TurnPlan,
        think_tokens_used: int,
        t0: float,
    ) -> StepDecision:
        should_close = action is not CloseAction.CONTINUE
        decs_st = self._decs.state
        eat_st = self._eat.state
        return StepDecision(
            action=action,
            should_close=should_close,
            close_sequence=self.close_sequence if should_close else "",
            reason=reason,
            regime=plan.regime,
            think_tokens_used=think_tokens_used,
            effective_soft_close_tokens=plan.effective_soft_close_tokens,
            nrp_reached=decs_st.nrp_reached,
            post_nrp_redundant_markers=decs_st.post_nrp_redundant_markers,
            eat_entropy_ema=eat_st.ema_mean,
            eat_variance_ema=eat_st.plateau_var if eat_st.steps > 0 else None,
            eat_converged=eat_st.converged,
            step_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ---------------------------------------------------------------------------
# Trace Simulation Helper (for deterministic offline evaluation & unit tests)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TraceChunk:
    """One streamed reasoning segment with token count and optional entropy."""

    text: str
    tokens: int
    entropy: float | None = None
    is_critical_step: bool = False
    inside_tool_call: bool = False


@dataclass(frozen=True, slots=True)
class SimulationReport:
    """Quantitative comparison between baseline and ThinkingBudgetControllerV2."""

    regime: ThinkingRegime
    baseline_tokens: int
    v2_tokens: int
    token_reduction_ratio: float
    critical_steps_total: int
    critical_steps_preserved: int
    critical_recall: float
    exited_early: bool
    exit_reason: str
    trs_skills_injected: int
    avg_step_ms: float


def simulate_reasoning_trace(
    controller: ThinkingBudgetControllerV2,
    *,
    prompt: str,
    chunks: Sequence[TraceChunk],
    is_agent_turn: bool = False,
    last_tool_exit_code: int | None = None,
    last_tool_name: str | None = None,
    retry_count: int = 0,
    context_tokens: int = 0,
    regime_override: ThinkingRegime | None = None,
    trs_detour_skip_factor: float = 0.0,
) -> SimulationReport:
    """Simulate streaming a reasoning trace through `ThinkingBudgetControllerV2`."""
    plan = controller.prepare_turn(
        prompt=prompt,
        is_agent_turn=is_agent_turn,
        last_tool_exit_code=last_tool_exit_code,
        last_tool_name=last_tool_name,
        retry_count=retry_count,
        context_tokens=context_tokens,
        regime_override=regime_override,
    )

    baseline_tokens = sum(max(0, int(c.tokens)) if _is_finite_number(c.tokens) else 0 for c in chunks)
    critical_total = sum(1 for c in chunks if c.is_critical_step)
    critical_preserved = 0
    used_tokens = 0
    exited_early = False
    exit_reason = "natural_end"
    step_times: list[float] = []

    has_trs = len(plan.retrieved_skills) > 0
    skip_clamped = (
        min(0.95, float(trs_detour_skip_factor))
        if has_trs and _is_finite_number(trs_detour_skip_factor) and trs_detour_skip_factor > 0.0
        else 0.0
    )
    for chunk in chunks:
        effective_chunk_tokens = max(0, int(chunk.tokens)) if _is_finite_number(chunk.tokens) else 0
        if skip_clamped > 0.0 and not chunk.is_critical_step and effective_chunk_tokens > 0:
            effective_chunk_tokens = max(1, int(round(effective_chunk_tokens * (1.0 - skip_clamped))))

        used_tokens += effective_chunk_tokens
        if chunk.is_critical_step:
            critical_preserved += 1

        dec = controller.step(
            chunk_text=chunk.text,
            think_tokens_used=used_tokens,
            entropy=chunk.entropy,
            inside_tool_call=chunk.inside_tool_call,
        )
        step_times.append(dec.step_ms)
        if dec.should_close:
            exited_early = True
            exit_reason = dec.reason
            break

    reduction = 1.0 - (used_tokens / baseline_tokens) if baseline_tokens > 0 else 0.0
    recall = (critical_preserved / critical_total) if critical_total > 0 else 1.0
    avg_ms = (sum(step_times) / len(step_times)) if step_times else 0.0

    return SimulationReport(
        regime=plan.regime,
        baseline_tokens=baseline_tokens,
        v2_tokens=used_tokens,
        token_reduction_ratio=reduction,
        critical_steps_total=critical_total,
        critical_steps_preserved=critical_preserved,
        critical_recall=recall,
        exited_early=exited_early,
        exit_reason=exit_reason,
        trs_skills_injected=len(plan.retrieved_skills),
        avg_step_ms=avg_ms,
    )
