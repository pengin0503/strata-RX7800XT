#!/usr/bin/env python3
"""Frontier <200B Benchmark & Quality Gate.

Evaluates whether a target local LLM configuration (e.g., RX 7800 XT 16 GB VRAM /
32 GB RAM 0-SSD Qwen4-35B-A3B stack) maintains Pareto dominance against competing
models in the sub-200B class (30B-199B) across 6 axes, and enforces a strict
zero-regression gate when thinking tokens are cut by >= 50%.

Python standard library only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence

# Sub-200B class bounds (30B <= params < 200B)
MIN_CLASS_PARAMS_B: float = 30.0
MAX_CLASS_PARAMS_B_EXCLUSIVE: float = 200.0

# RX 7800 XT Win11 WDDM 0-SSD hardware envelope (16 GB VRAM / 32 GB RAM physical)
PHYSICAL_VRAM_GB: float = 16.0
PHYSICAL_RAM_GB: float = 32.0
WDDM_0SSD_VRAM_CAP_GIB: float = 14.50
WDDM_0SSD_RAM_CAP_GIB: float = 25.50

# Power & electricity constants (aligned with strata_gate.py)
SYSTEM_OVERHEAD_W: float = 35.0
PSU_EFFICIENCY: float = 0.90
DEFAULT_JPY_PER_KWH: float = 31.0

# 64K Agent Turn Cache-Hit constants
AGENT_CONTEXT_TOKENS: int = 65_536
TARGET_CACHE_HIT_RATE: float = 0.99999

# Base_W9 Gold KLD gate constants
KLD_GOLD_MEAN_MAX: float = 0.001
KLD_P999_MAX: float = 0.15
KLD_TOP1_MATCH_MIN: float = 0.995
KLD_ALLOWED_BASELINES: tuple[str, ...] = ("base_w9", "v000_golden_base_w9")

# Thinking-token halving regression gate defaults
DEFAULT_MIN_THINKING_REDUCTION: float = 0.50
PARETO_EPS: float = 1e-12

# JA leak detection patterns (aligned with strata_gate.py)
_RE_HANGUL = re.compile(r"[\u1100-\u11FF\u3130-\u318F\uA960-\uA97F\uAC00-\uD7AF\uD7B0-\uD7FF]")
_RE_BOPOMOFO = re.compile(r"[\u3100-\u312F\u31A0-\u31BF]")
_RE_CJK_IDEOGRAPH = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")
_RE_ZH_FUNC_WORDS = re.compile(
    r"(?:的是|不是|就是|还是|只是|都是|也是|没有|已经|应该|这个|那个|这些|那些|"
    r"我们|你们|他们|什么|怎么|为什么|哪里|这样|那样|非常|其实|当然|比如|例如|"
    r"可以|需要|因为|但是|而且|虽然|不过|或者|并且|因此|对于|关于|通过|进行|您好|谢谢|请问|"
    r"[\u4E00-\u9FFF](?:吗|呢|吧|啊)(?=[，。！？?!\s]|$))"
)
_RE_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)

# Direction specification for the 6 Pareto axes: True = higher is better, False = lower is better
SIX_AXIS_DIRECTIONS: dict[str, bool] = {
    "effective_intelligence_tok_s": True,
    "long_context_512k_retention": True,
    "agent_turn_64k_cache99999_s": False,
    "zero_ssd_compliance_score": True,
    "jpy_per_1m_effective_tok": False,
    "base_w9_kld_mean": False,
}


@lru_cache(maxsize=1)
def _get_jis_hanzi_set() -> frozenset[str]:
    jis: list[str] = []
    for start, end in ((0x3400, 0x4DC0), (0x4E00, 0xA000)):
        for cp in range(start, end):
            ch = chr(cp)
            try:
                ch.encode("cp932")
                jis.append(ch)
            except UnicodeEncodeError:
                pass
    return frozenset(jis)


def count_ja_leak_markers(text: str) -> int:
    """Count non-Japanese CJK/Hangul/Bopomofo/ZH function-word leak markers outside code fences."""
    cleaned = _RE_CODE_FENCE.sub("", text)
    jis = _get_jis_hanzi_set()
    non_jis_hanzi = sum(1 for ch in _RE_CJK_IDEOGRAPH.findall(cleaned) if ch not in jis)
    return (
        non_jis_hanzi
        + len(_RE_HANGUL.findall(cleaned))
        + len(_RE_BOPOMOFO.findall(cleaned))
        + len(_RE_ZH_FUNC_WORDS.findall(cleaned))
    )


def _require_finite(
    name: str,
    value: float,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    gt: float | None = None,
) -> float:
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if gt is not None and value <= gt:
        raise ValueError(f"{name} must be > {gt}, got {value}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def compute_effective_intelligence_throughput(
    accuracy: float,
    effective_answer_tok_s: float,
    thinking_token_multiplier: float,
) -> float:
    """Compute Effective Intelligence Throughput = accuracy * effective_answer_tok_s / thinking_token_multiplier."""
    _require_finite("accuracy", accuracy, min_value=0.0, max_value=1.0)
    _require_finite("effective_answer_tok_s", effective_answer_tok_s, gt=0.0)
    _require_finite("thinking_token_multiplier", thinking_token_multiplier, gt=0.0)
    return (accuracy * effective_answer_tok_s) / thinking_token_multiplier


def compute_long_context_512k_retention(
    ruler_512k_retention: float,
    nolima_512k_retention: float,
    *,
    ruler_weight: float = 0.5,
    nolima_weight: float = 0.5,
) -> float:
    """Compute combined 512K RULER/NoLiMa retention ratio in [0.0, 1.0]."""
    _require_finite("ruler_512k_retention", ruler_512k_retention, min_value=0.0, max_value=1.0)
    _require_finite("nolima_512k_retention", nolima_512k_retention, min_value=0.0, max_value=1.0)
    _require_finite("ruler_weight", ruler_weight, min_value=0.0)
    _require_finite("nolima_weight", nolima_weight, min_value=0.0)
    total_w = ruler_weight + nolima_weight
    if total_w <= 0.0:
        raise ValueError("Retention weights must be non-negative with positive sum")
    return (ruler_512k_retention * ruler_weight + nolima_512k_retention * nolima_weight) / total_w


def compute_agent_turn_64k_time_s(
    *,
    decode_tok_s: float,
    prefill_tok_s: float,
    output_tokens: int = 256,
    context_tokens: int = AGENT_CONTEXT_TOKENS,
    cache_hit_rate: float = TARGET_CACHE_HIT_RATE,
    cache_restore_ms: float = 12.0,
    tool_overhead_s: float = 0.05,
) -> float:
    """Estimate 64K agent turn latency (seconds) at 99.999% KV/prefix cache hit rate."""
    _require_finite("decode_tok_s", decode_tok_s, gt=0.0)
    _require_finite("prefill_tok_s", prefill_tok_s, gt=0.0)
    _require_finite("cache_hit_rate", cache_hit_rate, min_value=0.0, max_value=1.0)
    _require_finite("cache_restore_ms", cache_restore_ms, min_value=0.0)
    _require_finite("tool_overhead_s", tool_overhead_s, min_value=0.0)
    if output_tokens < 0 or context_tokens <= 0:
        raise ValueError("output_tokens must be >= 0 and context_tokens > 0")

    uncached_tokens = max(1.0, context_tokens * (1.0 - cache_hit_rate)) if cache_hit_rate < 1.0 else 0.0
    return (cache_restore_ms / 1000.0) + (uncached_tokens / prefill_tok_s) + (output_tokens / decode_tok_s) + tool_overhead_s


def compute_zero_ssd_compliance(
    vram_gib: float,
    ram_gib: float,
    ssd_spill_bytes: int = 0,
    *,
    vram_cap_gib: float = WDDM_0SSD_VRAM_CAP_GIB,
    ram_cap_gib: float = WDDM_0SSD_RAM_CAP_GIB,
) -> tuple[bool, float]:
    """Evaluate 16 GB VRAM / 32 GB RAM WDDM 0-SSD compliance and headroom score in [0.0, 1.0].

    Returns (compliant, score):
      - Non-compliant (SSD spill > 0 or exceeding VRAM/RAM caps) yields (False, 0.0).
      - Compliant yields (True, score in [0.5, 1.0]) where 0.5 is base compliance
        and up to 0.5 rewards safe VRAM/RAM headroom within the 0-SSD budget.
    """
    _require_finite("vram_gib", vram_gib, min_value=0.0)
    _require_finite("ram_gib", ram_gib, min_value=0.0)
    _require_finite("vram_cap_gib", vram_cap_gib, gt=0.0)
    _require_finite("ram_cap_gib", ram_cap_gib, gt=0.0)
    if ssd_spill_bytes < 0:
        raise ValueError("vram_gib, ram_gib, and ssd_spill_bytes must be >= 0")

    if ssd_spill_bytes != 0 or vram_gib > vram_cap_gib or ram_gib > ram_cap_gib:
        return False, 0.0

    vram_headroom = max(0.0, (vram_cap_gib - vram_gib) / vram_cap_gib)
    ram_headroom = max(0.0, (ram_cap_gib - ram_gib) / ram_cap_gib)
    return True, round(0.5 + 0.25 * (vram_headroom + ram_headroom), 6)


def compute_wall_power_w(
    gpu_w: float,
    cpu_w: float = 20.0,
    *,
    system_overhead_w: float = SYSTEM_OVERHEAD_W,
    psu_efficiency: float = PSU_EFFICIENCY,
) -> float:
    """Compute wall power draw in Watts from component telemetry."""
    _require_finite("gpu_w", gpu_w, min_value=0.0)
    _require_finite("cpu_w", cpu_w, min_value=0.0)
    _require_finite("system_overhead_w", system_overhead_w, min_value=0.0)
    _require_finite("psu_efficiency", psu_efficiency, gt=0.0, max_value=1.0)
    return (gpu_w + cpu_w + system_overhead_w) / psu_efficiency


def compute_jpy_per_1m_tokens(
    wall_power_w: float,
    tok_s: float,
    *,
    jpy_per_kwh: float = DEFAULT_JPY_PER_KWH,
) -> float:
    """Compute electricity cost in JPY per 1,000,000 tokens at the given JPY/kWh tariff."""
    _require_finite("wall_power_w", wall_power_w, min_value=0.0)
    _require_finite("tok_s", tok_s, gt=0.0)
    _require_finite("jpy_per_kwh", jpy_per_kwh, min_value=0.0)
    # Energy in kWh = (wall_power_w / 1000) * (1e6 / (tok_s * 3600)) = wall_power_w / (tok_s * 3.6)
    return (wall_power_w / (tok_s * 3.6)) * jpy_per_kwh


def validate_base_w9_gold_kld(
    kld_mean: float,
    *,
    baseline: str = "base_w9",
    kld_p999: float | None = None,
    top1_match: float | None = None,
) -> tuple[bool, list[str]]:
    """Validate Base_W9 Gold KLD gate (mean <= 0.001, optional p99.9 <= 0.15, top1 >= 0.995)."""
    _require_finite("kld_mean", kld_mean, min_value=0.0)
    reasons: list[str] = []
    if baseline not in KLD_ALLOWED_BASELINES:
        reasons.append(f"Invalid KLD baseline {baseline!r}; expected one of {KLD_ALLOWED_BASELINES}")
    if kld_mean > KLD_GOLD_MEAN_MAX:
        reasons.append(f"Base_W9 KLD mean {kld_mean:.6f} exceeds Gold limit {KLD_GOLD_MEAN_MAX:.6f}")
    if kld_p999 is not None:
        _require_finite("kld_p999", kld_p999, min_value=0.0)
        if kld_p999 > KLD_P999_MAX:
            reasons.append(f"KLD p99.9 {kld_p999:.6f} exceeds limit {KLD_P999_MAX:.6f}")
    if top1_match is not None:
        _require_finite("top1_match", top1_match, min_value=0.0, max_value=1.0)
        if top1_match < KLD_TOP1_MATCH_MIN:
            reasons.append(f"KLD top-1 match {top1_match:.6f} below limit {KLD_TOP1_MATCH_MIN:.6f}")
    return len(reasons) == 0, reasons


@dataclass(frozen=True)
class ModelBenchmarkProfile:
    """Raw input specification for a sub-200B class model evaluation."""

    name: str
    total_params_b: float
    active_params_b: float
    accuracy: float
    effective_answer_tok_s: float
    thinking_token_multiplier: float
    ruler_512k_retention: float
    nolima_512k_retention: float
    vram_gib: float
    ram_gib: float
    ssd_spill_bytes: int = 0
    gpu_power_w: float = 180.0
    cpu_power_w: float = 20.0
    wall_power_w: float | None = None
    jpy_per_kwh: float = DEFAULT_JPY_PER_KWH
    base_w9_kld_mean: float = 0.0
    kld_baseline: str = "base_w9"
    kld_p999: float | None = None
    kld_top1_match: float | None = None
    agent_turn_64k_cache99999_s: float | None = None
    prefill_tok_s: float = 3904.19
    agent_output_tokens: int = 256
    cache_hit_rate: float = TARGET_CACHE_HIT_RATE
    cache_restore_ms: float = 12.0
    tool_overhead_s: float = 0.05

    def is_in_sub200b_class(self) -> bool:
        return MIN_CLASS_PARAMS_B <= self.total_params_b < MAX_CLASS_PARAMS_B_EXCLUSIVE

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelBenchmarkProfile":
        def _opt_float(key: str) -> float | None:
            val = data.get(key)
            return None if val is None else float(val)

        return cls(
            name=str(data["name"]),
            total_params_b=float(data["total_params_b"]),
            active_params_b=float(data.get("active_params_b", data["total_params_b"])),
            accuracy=float(data["accuracy"]),
            effective_answer_tok_s=float(data["effective_answer_tok_s"]),
            thinking_token_multiplier=float(data["thinking_token_multiplier"]),
            ruler_512k_retention=float(data["ruler_512k_retention"]),
            nolima_512k_retention=float(data["nolima_512k_retention"]),
            vram_gib=float(data["vram_gib"]),
            ram_gib=float(data["ram_gib"]),
            ssd_spill_bytes=int(data.get("ssd_spill_bytes", 0)),
            gpu_power_w=float(data.get("gpu_power_w", 180.0)),
            cpu_power_w=float(data.get("cpu_power_w", 20.0)),
            wall_power_w=_opt_float("wall_power_w"),
            jpy_per_kwh=float(data.get("jpy_per_kwh", DEFAULT_JPY_PER_KWH)),
            base_w9_kld_mean=float(data.get("base_w9_kld_mean", 0.0)),
            kld_baseline=str(data.get("kld_baseline", "base_w9")),
            kld_p999=_opt_float("kld_p999"),
            kld_top1_match=_opt_float("kld_top1_match"),
            agent_turn_64k_cache99999_s=_opt_float("agent_turn_64k_cache99999_s"),
            prefill_tok_s=float(data.get("prefill_tok_s", 3904.19)),
            agent_output_tokens=int(data.get("agent_output_tokens", 256)),
            cache_hit_rate=float(data.get("cache_hit_rate", TARGET_CACHE_HIT_RATE)),
            cache_restore_ms=float(data.get("cache_restore_ms", 12.0)),
            tool_overhead_s=float(data.get("tool_overhead_s", 0.05)),
        )


@dataclass(frozen=True)
class EvaluatedModelScores:
    """Computed 6-axis evaluation metrics and hard gate flags for a model."""

    name: str
    total_params_b: float
    active_params_b: float
    in_sub200b_class: bool
    effective_intelligence_tok_s: float
    long_context_512k_retention: float
    agent_turn_64k_cache99999_s: float
    zero_ssd_compliant: bool
    zero_ssd_compliance_score: float
    wall_power_w: float
    jpy_per_kwh: float
    jpy_per_1m_effective_tok: float
    base_w9_kld_mean: float
    kld_gold_passed: bool
    kld_failure_reasons: tuple[str, ...] = field(default_factory=tuple)

    def six_axis_vector(self) -> dict[str, float]:
        return {
            "effective_intelligence_tok_s": self.effective_intelligence_tok_s,
            "long_context_512k_retention": self.long_context_512k_retention,
            "agent_turn_64k_cache99999_s": self.agent_turn_64k_cache99999_s,
            "zero_ssd_compliance_score": self.zero_ssd_compliance_score,
            "jpy_per_1m_effective_tok": self.jpy_per_1m_effective_tok,
            "base_w9_kld_mean": self.base_w9_kld_mean,
        }


def evaluate_model_profile(profile: ModelBenchmarkProfile) -> EvaluatedModelScores:
    """Compute all 6 benchmark axes and hard compliance flags for a model profile."""
    _require_finite("total_params_b", profile.total_params_b, gt=0.0)
    _require_finite("active_params_b", profile.active_params_b, gt=0.0)
    eit = compute_effective_intelligence_throughput(
        profile.accuracy,
        profile.effective_answer_tok_s,
        profile.thinking_token_multiplier,
    )
    retention = compute_long_context_512k_retention(
        profile.ruler_512k_retention,
        profile.nolima_512k_retention,
    )
    if profile.agent_turn_64k_cache99999_s is not None:
        turn_s = _require_finite("agent_turn_64k_cache99999_s", profile.agent_turn_64k_cache99999_s, gt=0.0)
    else:
        turn_s = compute_agent_turn_64k_time_s(
            decode_tok_s=profile.effective_answer_tok_s,
            prefill_tok_s=profile.prefill_tok_s,
            output_tokens=int(round(profile.agent_output_tokens * profile.thinking_token_multiplier)),
            cache_hit_rate=profile.cache_hit_rate,
            cache_restore_ms=profile.cache_restore_ms,
            tool_overhead_s=profile.tool_overhead_s,
        )

    zero_ssd_ok, zero_ssd_score = compute_zero_ssd_compliance(
        profile.vram_gib,
        profile.ram_gib,
        profile.ssd_spill_bytes,
    )
    wall_w = (
        profile.wall_power_w
        if profile.wall_power_w is not None
        else compute_wall_power_w(profile.gpu_power_w, profile.cpu_power_w)
    )
    jpy_1m_eff = compute_jpy_per_1m_tokens(wall_w, max(eit, 1e-9), jpy_per_kwh=profile.jpy_per_kwh)
    kld_ok, kld_reasons = validate_base_w9_gold_kld(
        profile.base_w9_kld_mean,
        baseline=profile.kld_baseline,
        kld_p999=profile.kld_p999,
        top1_match=profile.kld_top1_match,
    )
    return EvaluatedModelScores(
        name=profile.name,
        total_params_b=profile.total_params_b,
        active_params_b=profile.active_params_b,
        in_sub200b_class=profile.is_in_sub200b_class(),
        effective_intelligence_tok_s=round(eit, 6),
        long_context_512k_retention=round(retention, 6),
        agent_turn_64k_cache99999_s=round(turn_s, 6),
        zero_ssd_compliant=zero_ssd_ok,
        zero_ssd_compliance_score=round(zero_ssd_score, 6),
        wall_power_w=round(wall_w, 4),
        jpy_per_kwh=profile.jpy_per_kwh,
        jpy_per_1m_effective_tok=round(jpy_1m_eff, 6),
        base_w9_kld_mean=round(profile.base_w9_kld_mean, 8),
        kld_gold_passed=kld_ok,
        kld_failure_reasons=tuple(kld_reasons),
    )


def _dominates_vec(vec_a: Mapping[str, float], vec_b: Mapping[str, float], eps: float = PARETO_EPS) -> bool:
    strictly_better_any = False
    for axis, higher_is_better in SIX_AXIS_DIRECTIONS.items():
        va = _require_finite(f"a.{axis}", vec_a[axis])
        vb = _require_finite(f"b.{axis}", vec_b[axis])
        if higher_is_better:
            if va + eps < vb:
                return False
            if va > vb + eps:
                strictly_better_any = True
        else:
            if va > vb + eps:
                return False
            if va + eps < vb:
                strictly_better_any = True
    return strictly_better_any


def pareto_dominates(
    a: EvaluatedModelScores,
    b: EvaluatedModelScores,
    *,
    eps: float = PARETO_EPS,
) -> bool:
    """Return True iff model A Pareto-dominates model B across all 6 axes."""
    return _dominates_vec(a.six_axis_vector(), b.six_axis_vector(), eps=eps)


@dataclass(frozen=True)
class PairwiseComparison:
    competitor_name: str
    candidate_dominates: bool
    competitor_dominates: bool
    axis_wins: tuple[str, ...]
    axis_ties: tuple[str, ...]
    axis_losses: tuple[str, ...]


@dataclass(frozen=True)
class ParetoEvaluationResult:
    candidate_name: str
    passed: bool
    candidate_on_pareto_frontier: bool
    pareto_frontier: tuple[str, ...]
    dominated_by: tuple[str, ...]
    strictly_dominates: tuple[str, ...]
    excluded_out_of_class: tuple[str, ...]
    hard_gate_failures: tuple[str, ...]
    evaluated_models: tuple[EvaluatedModelScores, ...]
    pairwise_comparisons: tuple[PairwiseComparison, ...]


def evaluate_pareto_superiority(
    candidate: ModelBenchmarkProfile,
    competitors: Sequence[ModelBenchmarkProfile],
    *,
    require_dominate_all: bool = False,
) -> ParetoEvaluationResult:
    """Evaluate 6-axis Pareto superiority of candidate against sub-200B competitors."""
    cand_eval = evaluate_model_profile(candidate)
    hard_failures: list[str] = []

    if not cand_eval.in_sub200b_class:
        hard_failures.append(
            f"Candidate {candidate.name!r} ({candidate.total_params_b}B) is outside 30B-199B class"
        )
    if not cand_eval.zero_ssd_compliant:
        hard_failures.append(
            f"Candidate {candidate.name!r} failed 16 GB VRAM / 32 GB RAM 0-SSD compliance"
        )
    if not cand_eval.kld_gold_passed:
        hard_failures.extend(cand_eval.kld_failure_reasons)

    eligible_competitors: list[EvaluatedModelScores] = []
    excluded_out_of_class: list[str] = []
    seen_names: set[str] = {cand_eval.name}

    for comp in competitors:
        if comp.name in seen_names:
            raise ValueError(f"Duplicate model name in cohort: {comp.name!r}")
        seen_names.add(comp.name)
        comp_eval = evaluate_model_profile(comp)
        if not comp_eval.in_sub200b_class:
            excluded_out_of_class.append(comp_eval.name)
            continue
        eligible_competitors.append(comp_eval)

    pool: list[EvaluatedModelScores] = [cand_eval, *eligible_competitors]
    vecs = {m.name: m.six_axis_vector() for m in pool}

    frontier = [
        m.name
        for m in pool
        if not any(_dominates_vec(vecs[other.name], vecs[m.name]) for other in pool if other.name != m.name)
    ]

    dominated_by: list[str] = []
    strictly_dominates: list[str] = []
    pairwise: list[PairwiseComparison] = []

    cand_vec = vecs[cand_eval.name]
    for comp_eval in eligible_competitors:
        wins: list[str] = []
        ties: list[str] = []
        losses: list[str] = []
        comp_vec = vecs[comp_eval.name]
        for axis, higher_is_better in SIX_AXIS_DIRECTIONS.items():
            va = cand_vec[axis]
            vb = comp_vec[axis]
            if abs(va - vb) <= PARETO_EPS:
                ties.append(axis)
            elif (va > vb) if higher_is_better else (va < vb):
                wins.append(axis)
            else:
                losses.append(axis)

        c_dom_comp = not losses and bool(wins)
        comp_dom_c = not wins and bool(losses)
        if comp_dom_c:
            dominated_by.append(comp_eval.name)
        if c_dom_comp:
            strictly_dominates.append(comp_eval.name)

        pairwise.append(
            PairwiseComparison(
                competitor_name=comp_eval.name,
                candidate_dominates=c_dom_comp,
                competitor_dominates=comp_dom_c,
                axis_wins=tuple(wins),
                axis_ties=tuple(ties),
                axis_losses=tuple(losses),
            )
        )

    on_frontier = cand_eval.name in frontier
    if not on_frontier:
        hard_failures.append(
            f"Candidate {cand_eval.name!r} is Pareto-dominated by: {', '.join(dominated_by)}"
        )
    if require_dominate_all and len(strictly_dominates) < len(eligible_competitors):
        dom_set = set(strictly_dominates)
        non_dom = [c.name for c in eligible_competitors if c.name not in dom_set]
        hard_failures.append(
            f"Candidate {cand_eval.name!r} does not strictly dominate all competitors: {', '.join(non_dom)}"
        )

    return ParetoEvaluationResult(
        candidate_name=cand_eval.name,
        passed=len(hard_failures) == 0,
        candidate_on_pareto_frontier=on_frontier,
        pareto_frontier=tuple(frontier),
        dominated_by=tuple(dominated_by),
        strictly_dominates=tuple(strictly_dominates),
        excluded_out_of_class=tuple(excluded_out_of_class),
        hard_gate_failures=tuple(hard_failures),
        evaluated_models=tuple(pool),
        pairwise_comparisons=tuple(pairwise),
    )


@dataclass(frozen=True)
class ThinkingEvalSnapshot:
    """Quality & token-budget metrics for thinking-token reduction regression checks."""

    avg_thinking_tokens: float
    accuracy: float
    ja_leak_rate: float
    tool_call_failure_rate: float
    effective_answer_tok_s: float = 126.42
    avg_answer_tokens: float = 256.0
    sample_count: int = 100
    ja_leak_count: int | None = None
    tool_call_breakages: int | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ThinkingEvalSnapshot":
        return cls(
            avg_thinking_tokens=float(data["avg_thinking_tokens"]),
            accuracy=float(data["accuracy"]),
            ja_leak_rate=float(data["ja_leak_rate"]),
            tool_call_failure_rate=float(data["tool_call_failure_rate"]),
            effective_answer_tok_s=float(data.get("effective_answer_tok_s", 126.42)),
            avg_answer_tokens=float(data.get("avg_answer_tokens", 256.0)),
            sample_count=int(data.get("sample_count", 100)),
            ja_leak_count=None if data.get("ja_leak_count") is None else int(data["ja_leak_count"]),
            tool_call_breakages=(
                None if data.get("tool_call_breakages") is None else int(data["tool_call_breakages"])
            ),
        )


@dataclass(frozen=True)
class ThinkingReductionGateResult:
    """Result of the >= 50% thinking-token reduction zero-regression gate."""

    passed: bool
    thinking_reduction_ratio: float
    target_reduction_ratio: float
    accuracy_delta: float
    ja_leak_rate_delta: float
    tool_call_failure_rate_delta: float
    baseline_effective_intelligence_tok_s: float
    candidate_effective_intelligence_tok_s: float
    effective_intelligence_speedup: float
    failure_reasons: tuple[str, ...]


def evaluate_thinking_reduction_gate(
    baseline: ThinkingEvalSnapshot,
    candidate: ThinkingEvalSnapshot,
    *,
    min_thinking_reduction: float = DEFAULT_MIN_THINKING_REDUCTION,
    max_accuracy_drop: float = 0.0,
    max_ja_leak_increase: float = 0.0,
    max_tool_call_failure_increase: float = 0.0,
) -> ThinkingReductionGateResult:
    """Verify >= 50% thinking-token reduction with zero quality regression.

    Checks:
      1. Thinking token reduction ratio >= min_thinking_reduction (default 0.50).
      2. No accuracy regression: candidate.accuracy >= baseline.accuracy - max_accuracy_drop.
      3. No JA leak increase: candidate.ja_leak_rate <= baseline.ja_leak_rate + max_ja_leak_increase
         (and ja_leak_count <= baseline.ja_leak_count if counts are provided).
      4. No tool-call breakage increase:
         candidate.tool_call_failure_rate <= baseline.tool_call_failure_rate + max_tool_call_failure_increase
         (and tool_call_breakages <= baseline.tool_call_breakages if counts are provided).
    """
    _require_finite("min_thinking_reduction", min_thinking_reduction)
    _require_finite("max_accuracy_drop", max_accuracy_drop)
    _require_finite("max_ja_leak_increase", max_ja_leak_increase)
    _require_finite("max_tool_call_failure_increase", max_tool_call_failure_increase)
    _require_finite("baseline.avg_thinking_tokens", baseline.avg_thinking_tokens, gt=0.0)
    _require_finite("candidate.avg_thinking_tokens", candidate.avg_thinking_tokens, min_value=0.0)
    for label, snap in (("baseline", baseline), ("candidate", candidate)):
        _require_finite(f"{label}.accuracy", snap.accuracy, min_value=0.0, max_value=1.0)
        _require_finite(f"{label}.ja_leak_rate", snap.ja_leak_rate, min_value=0.0, max_value=1.0)
        _require_finite(f"{label}.tool_call_failure_rate", snap.tool_call_failure_rate, min_value=0.0, max_value=1.0)
        _require_finite(f"{label}.avg_answer_tokens", snap.avg_answer_tokens, gt=0.0)
        _require_finite(f"{label}.effective_answer_tok_s", snap.effective_answer_tok_s, gt=0.0)

    reduction_ratio = 1.0 - (candidate.avg_thinking_tokens / baseline.avg_thinking_tokens)
    acc_delta = candidate.accuracy - baseline.accuracy
    ja_delta = candidate.ja_leak_rate - baseline.ja_leak_rate
    tool_delta = candidate.tool_call_failure_rate - baseline.tool_call_failure_rate

    base_mult = (baseline.avg_answer_tokens + baseline.avg_thinking_tokens) / baseline.avg_answer_tokens
    cand_mult = (candidate.avg_answer_tokens + candidate.avg_thinking_tokens) / candidate.avg_answer_tokens
    base_eit = compute_effective_intelligence_throughput(
        baseline.accuracy, baseline.effective_answer_tok_s, base_mult
    )
    cand_eit = compute_effective_intelligence_throughput(
        candidate.accuracy, candidate.effective_answer_tok_s, cand_mult
    )
    speedup = cand_eit / base_eit if base_eit > 0.0 else 0.0

    failures: list[str] = []
    if reduction_ratio + PARETO_EPS < min_thinking_reduction:
        failures.append(
            f"Thinking token reduction {reduction_ratio:.4f} is below required {min_thinking_reduction:.4f}"
        )
    if acc_delta + PARETO_EPS < -max_accuracy_drop:
        failures.append(
            f"Accuracy regressed by {-acc_delta:.6f} (baseline={baseline.accuracy:.6f}, candidate={candidate.accuracy:.6f})"
        )
    if ja_delta > max_ja_leak_increase + PARETO_EPS:
        failures.append(
            f"JA leak rate increased by {ja_delta:.6f} (baseline={baseline.ja_leak_rate:.6f}, candidate={candidate.ja_leak_rate:.6f})"
        )
    if (
        baseline.ja_leak_count is not None
        and candidate.ja_leak_count is not None
        and candidate.ja_leak_count > baseline.ja_leak_count
    ):
        failures.append(
            f"JA leak count increased (baseline={baseline.ja_leak_count}, candidate={candidate.ja_leak_count})"
        )
    if tool_delta > max_tool_call_failure_increase + PARETO_EPS:
        failures.append(
            f"Tool-call failure rate increased by {tool_delta:.6f} "
            f"(baseline={baseline.tool_call_failure_rate:.6f}, candidate={candidate.tool_call_failure_rate:.6f})"
        )
    if (
        baseline.tool_call_breakages is not None
        and candidate.tool_call_breakages is not None
        and candidate.tool_call_breakages > baseline.tool_call_breakages
    ):
        failures.append(
            f"Tool-call breakages increased (baseline={baseline.tool_call_breakages}, candidate={candidate.tool_call_breakages})"
        )

    return ThinkingReductionGateResult(
        passed=len(failures) == 0,
        thinking_reduction_ratio=round(reduction_ratio, 6),
        target_reduction_ratio=min_thinking_reduction,
        accuracy_delta=round(acc_delta, 6),
        ja_leak_rate_delta=round(ja_delta, 6),
        tool_call_failure_rate_delta=round(tool_delta, 6),
        baseline_effective_intelligence_tok_s=round(base_eit, 6),
        candidate_effective_intelligence_tok_s=round(cand_eit, 6),
        effective_intelligence_speedup=round(speedup, 6),
        failure_reasons=tuple(failures),
    )


def evaluate_thinking_samples(
    baseline_samples: Sequence[Mapping[str, Any]],
    candidate_samples: Sequence[Mapping[str, Any]],
    *,
    baseline_answer_tok_s: float = 126.42,
    candidate_answer_tok_s: float = 126.42,
    min_thinking_reduction: float = DEFAULT_MIN_THINKING_REDUCTION,
) -> ThinkingReductionGateResult:
    """Aggregate per-sample outputs (with optional raw JA text inspection) and run the regression gate.

    Each sample dict supports:
      - thinking_tokens: int/float
      - answer_tokens: int/float (default 256)
      - correct: bool
      - tool_call_valid: bool (default True)
      - text: str (optional; if present, JA leak is checked via count_ja_leak_markers)
      - ja_leak: bool (optional override if text is omitted)
    """
    if not baseline_samples or not candidate_samples:
        raise ValueError("baseline_samples and candidate_samples must be non-empty")

    def _summarize(samples: Sequence[Mapping[str, Any]], tok_s: float) -> ThinkingEvalSnapshot:
        n = len(samples)
        think_sum = 0.0
        ans_sum = 0.0
        correct_count = 0
        ja_leaks = 0
        tool_breaks = 0
        for s in samples:
            think_sum += float(s["thinking_tokens"])
            ans_sum += float(s.get("answer_tokens", 256.0))
            if bool(s["correct"]):
                correct_count += 1
            text = s.get("text")
            has_leak = count_ja_leak_markers(str(text)) > 0 if text is not None else bool(s.get("ja_leak", False))
            if has_leak:
                ja_leaks += 1
            if not bool(s.get("tool_call_valid", True)):
                tool_breaks += 1
        return ThinkingEvalSnapshot(
            avg_thinking_tokens=think_sum / n,
            accuracy=correct_count / n,
            ja_leak_rate=ja_leaks / n,
            tool_call_failure_rate=tool_breaks / n,
            effective_answer_tok_s=tok_s,
            avg_answer_tokens=ans_sum / n,
            sample_count=n,
            ja_leak_count=ja_leaks,
            tool_call_breakages=tool_breaks,
        )

    return evaluate_thinking_reduction_gate(
        _summarize(baseline_samples, baseline_answer_tok_s),
        _summarize(candidate_samples, candidate_answer_tok_s),
        min_thinking_reduction=min_thinking_reduction,
    )


def default_sub200b_cohort() -> tuple[ModelBenchmarkProfile, list[ModelBenchmarkProfile]]:
    """Return a reference sub-200B (30B-199B) evaluation cohort for RX 7800 XT 0-SSD benchmarking."""
    candidate = ModelBenchmarkProfile(
        name="Strata-Qwen4-35B-A3B-RX7800XT-0SSD",
        total_params_b=35.0,
        active_params_b=3.0,
        accuracy=0.915,
        effective_answer_tok_s=155.0,
        thinking_token_multiplier=1.35,
        ruler_512k_retention=0.94,
        nolima_512k_retention=0.86,
        vram_gib=13.80,
        ram_gib=21.20,
        ssd_spill_bytes=0,
        gpu_power_w=180.0,
        cpu_power_w=20.0,
        jpy_per_kwh=DEFAULT_JPY_PER_KWH,
        base_w9_kld_mean=0.00042,
        kld_baseline="base_w9",
        kld_p999=0.042,
        kld_top1_match=0.9985,
        prefill_tok_s=4400.0,
        agent_output_tokens=256,
        cache_hit_rate=TARGET_CACHE_HIT_RATE,
        cache_restore_ms=8.0,
        tool_overhead_s=0.04,
    )
    competitors = [
        ModelBenchmarkProfile(
            name="Dense-32B-Q4-Competitor",
            total_params_b=32.0,
            active_params_b=32.0,
            accuracy=0.860,
            effective_answer_tok_s=34.0,
            thinking_token_multiplier=2.20,
            ruler_512k_retention=0.81,
            nolima_512k_retention=0.68,
            vram_gib=15.40,
            ram_gib=24.00,
            ssd_spill_bytes=0,
            gpu_power_w=230.0,
            cpu_power_w=25.0,
            jpy_per_kwh=DEFAULT_JPY_PER_KWH,
            base_w9_kld_mean=0.00380,
            kld_baseline="base_w9",
            prefill_tok_s=1800.0,
        ),
        ModelBenchmarkProfile(
            name="Dense-72B-IQ4-Offload",
            total_params_b=72.0,
            active_params_b=72.0,
            accuracy=0.895,
            effective_answer_tok_s=11.5,
            thinking_token_multiplier=2.10,
            ruler_512k_retention=0.85,
            nolima_512k_retention=0.73,
            vram_gib=14.40,
            ram_gib=29.80,
            ssd_spill_bytes=4_294_967_296,
            gpu_power_w=210.0,
            cpu_power_w=55.0,
            jpy_per_kwh=DEFAULT_JPY_PER_KWH,
            base_w9_kld_mean=0.00450,
            kld_baseline="base_w9",
            prefill_tok_s=620.0,
        ),
        ModelBenchmarkProfile(
            name="MoE-120B-A12B-Hybrid",
            total_params_b=120.0,
            active_params_b=12.0,
            accuracy=0.908,
            effective_answer_tok_s=28.0,
            thinking_token_multiplier=2.40,
            ruler_512k_retention=0.89,
            nolima_512k_retention=0.79,
            vram_gib=14.50,
            ram_gib=31.00,
            ssd_spill_bytes=8_589_934_592,
            gpu_power_w=220.0,
            cpu_power_w=60.0,
            jpy_per_kwh=DEFAULT_JPY_PER_KWH,
            base_w9_kld_mean=0.00290,
            kld_baseline="base_w9",
            prefill_tok_s=1250.0,
        ),
        ModelBenchmarkProfile(
            name="MoE-190B-A17B-Spill",
            total_params_b=190.0,
            active_params_b=17.0,
            accuracy=0.912,
            effective_answer_tok_s=14.0,
            thinking_token_multiplier=2.60,
            ruler_512k_retention=0.90,
            nolima_512k_retention=0.80,
            vram_gib=14.50,
            ram_gib=31.80,
            ssd_spill_bytes=21_474_836_480,
            gpu_power_w=235.0,
            cpu_power_w=65.0,
            jpy_per_kwh=DEFAULT_JPY_PER_KWH,
            base_w9_kld_mean=0.00310,
            kld_baseline="base_w9",
            prefill_tok_s=850.0,
        ),
    ]
    return candidate, competitors


def default_thinking_snapshots() -> tuple[ThinkingEvalSnapshot, ThinkingEvalSnapshot]:
    """Return reference baseline vs 50%-reduced thinking-token snapshots."""
    common = dict(
        accuracy=0.915,
        ja_leak_rate=0.0,
        tool_call_failure_rate=0.0,
        effective_answer_tok_s=155.0,
        avg_answer_tokens=256.0,
        sample_count=200,
        ja_leak_count=0,
        tool_call_breakages=0,
    )
    return (
        ThinkingEvalSnapshot(avg_thinking_tokens=640.0, **common),
        ThinkingEvalSnapshot(avg_thinking_tokens=300.0, **common),
    )


def run_full_gate(
    candidate: ModelBenchmarkProfile,
    competitors: Sequence[ModelBenchmarkProfile],
    thinking_baseline: ThinkingEvalSnapshot,
    thinking_candidate: ThinkingEvalSnapshot,
    *,
    require_dominate_all: bool = False,
    min_thinking_reduction: float = DEFAULT_MIN_THINKING_REDUCTION,
) -> dict[str, Any]:
    """Run both the 6-axis Pareto superiority engine and the 50% thinking-token regression gate."""
    pareto_res = evaluate_pareto_superiority(
        candidate,
        competitors,
        require_dominate_all=require_dominate_all,
    )
    thinking_res = evaluate_thinking_reduction_gate(
        thinking_baseline,
        thinking_candidate,
        min_thinking_reduction=min_thinking_reduction,
    )
    return {
        "passed": pareto_res.passed and thinking_res.passed,
        "pareto": asdict(pareto_res),
        "thinking_reduction_gate": asdict(thinking_res),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Frontier <200B (30B-199B) 6-Axis Pareto & 50% Thinking-Token Regression Gate"
    )
    parser.add_argument(
        "--mode",
        choices=("pareto", "thinking-gate", "full"),
        default="full",
        help="Evaluation mode to run (default: full)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to JSON input payload (defaults to built-in reference cohort/snapshots when omitted)",
    )
    parser.add_argument(
        "--require-dominate-all",
        action="store_true",
        help="Require candidate to strictly Pareto-dominate every eligible sub-200B competitor",
    )
    parser.add_argument(
        "--min-thinking-reduction",
        type=float,
        default=DEFAULT_MIN_THINKING_REDUCTION,
        help="Minimum required thinking-token reduction fraction (default: 0.50)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path to write the JSON report",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    payload: dict[str, Any] = (
        json.loads(args.input.read_text(encoding="utf-8")) if args.input is not None else {}
    )

    if args.mode in ("pareto", "full"):
        if "candidate" in payload and "competitors" in payload:
            candidate = ModelBenchmarkProfile.from_dict(payload["candidate"])
            competitors = [ModelBenchmarkProfile.from_dict(c) for c in payload["competitors"]]
        else:
            candidate, competitors = default_sub200b_cohort()

    if args.mode in ("thinking-gate", "full"):
        if "thinking_baseline" in payload and "thinking_candidate" in payload:
            t_base = ThinkingEvalSnapshot.from_dict(payload["thinking_baseline"])
            t_cand = ThinkingEvalSnapshot.from_dict(payload["thinking_candidate"])
        else:
            t_base, t_cand = default_thinking_snapshots()

    if args.mode == "pareto":
        res = evaluate_pareto_superiority(
            candidate,
            competitors,
            require_dominate_all=args.require_dominate_all,
        )
        output: dict[str, Any] = {"passed": res.passed, "pareto": asdict(res)}
    elif args.mode == "thinking-gate":
        res_t = evaluate_thinking_reduction_gate(
            t_base,
            t_cand,
            min_thinking_reduction=args.min_thinking_reduction,
        )
        output = {"passed": res_t.passed, "thinking_reduction_gate": asdict(res_t)}
    else:
        output = run_full_gate(
            candidate,
            competitors,
            t_base,
            t_cand,
            require_dominate_all=args.require_dominate_all,
            min_thinking_reduction=args.min_thinking_reduction,
        )

    rendered = json.dumps(output, ensure_ascii=False, indent=2)
    if args.out is not None:
        _atomic_write_text(args.out, rendered + "\n")
    else:
        print(rendered)

    return 0 if output["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
