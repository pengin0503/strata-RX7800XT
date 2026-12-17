#!/usr/bin/env python3
"""Multi-Objective Pareto Frontier & Conflict-Aware Arm Composition Search Engine.

Covers R8-R20 opt-in arms for `pengin0503/strata-RX7800XT` (`rx7800xt-opt`,
RX 7800 XT gfx1101, ROCm 10.2).

Zero external dependencies (Python 3.10+ stdlib only).

Core capabilities:
1. Explicit mutual-exclusion conflict matrix (group exclusions, pairwise
   exclusions, and raw environment-variable guards such as `STRATA_HC_Q8=1`
   vs exact Q8 paths).
2. 4D Multi-objective Pareto frontier extraction over:
   (decode_tok_s [max], prefill_tok_s [max], peak_vram_mib [min], max_kld [min])
   with strict Track A (`max_kld == 0.0`, Track A arms only) vs Track B
   (co-design / non-zero KLD) isolation and RX 7800 XT VRAM cap enforcement
   (`STRATA_HIP_SAFE_CAP_MIB = 15872`).
3. Budgeted UCB1 + sequential ABBA (`A -> B -> B -> A`) next-experiment
   recommender with deterministic tie-breaking for physical RX 7800 XT runs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from enum import Enum
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from typing import Iterable, Mapping, Sequence


SAFE_VRAM_CAP_MIB: float = 15872.0
BASELINE_KEY: tuple[str, ...] = ()


class Track(str, Enum):
    """Optimization track classification."""

    TRACK_A = "track_a"  # Exact: Delta-KLD == 0.0 invariant
    TRACK_B = "track_b"  # Co-design / bounded-KLD trade-off


@dataclass(frozen=True)
class ArmSpec:
    """Definition of a single R8-R20 opt-in optimization arm."""

    name: str
    round_id: str
    track: Track
    env: tuple[tuple[str, str], ...]
    conflict_groups: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    description: str = ""

    def env_dict(self) -> dict[str, str]:
        return dict(self.env)


@dataclass(frozen=True)
class ConflictRule:
    """Explicit pairwise or tag-based mutual-exclusion rule."""

    rule_id: str
    left_arms: frozenset[str]
    right_arms: frozenset[str]
    reason: str


@dataclass(frozen=True)
class ConflictViolation:
    """Detailed record of a violated conflict rule."""

    rule_id: str
    conflicting_items: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating a proposed arm composition and optional env overrides."""

    arms: tuple[str, ...]
    valid: bool
    inferred_track: Track
    violations: tuple[ConflictViolation, ...]
    resolved_env: dict[str, str]


@dataclass(frozen=True)
class Observation:
    """Single physical RX 7800 XT benchmark observation for an arm composition."""

    arms: tuple[str, ...]
    decode_tok_s: float
    prefill_tok_s: float
    peak_vram_mib: float
    max_kld: float
    run_id: str = ""
    extra_env: dict[str, str] = field(default_factory=dict)

    def canonical_arms(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.arms)))

    def objective_vector(self) -> tuple[float, float, float, float]:
        """Return (decode_tok_s, prefill_tok_s, peak_vram_mib, max_kld)."""
        return (
            float(self.decode_tok_s),
            float(self.prefill_tok_s),
            float(self.peak_vram_mib),
            float(self.max_kld),
        )


@dataclass(frozen=True)
class AggregatedPoint:
    """Aggregated empirical metrics for a unique arm composition."""

    arms: tuple[str, ...]
    track: Track
    sample_count: int
    decode_tok_s: float
    prefill_tok_s: float
    peak_vram_mib: float
    max_kld: float
    vram_ok: bool
    kld_violation_for_track_a: bool

    def objective_vector(self) -> tuple[float, float, float, float]:
        return (
            self.decode_tok_s,
            self.prefill_tok_s,
            self.peak_vram_mib,
            self.max_kld,
        )


@dataclass(frozen=True)
class FrontierReport:
    """Strictly isolated Track A and Track B Pareto frontiers."""

    track_a_frontier: tuple[AggregatedPoint, ...]
    track_b_frontier: tuple[AggregatedPoint, ...]
    quarantined_points: tuple[dict[str, object], ...]
    total_observations: int


@dataclass(frozen=True)
class ABBAStep:
    """One run step in a sequential ABBA physical benchmark pair."""

    step_index: int
    slot: str  # "A" or "B"
    label: str
    arms: tuple[str, ...]
    env: dict[str, str]


@dataclass(frozen=True)
class Recommendation:
    """Single highest-information next experiment recommended for physical RX 7800 XT."""

    status: str  # "ok" or "budget_exhausted" or "no_candidates"
    track: Track
    candidate_arms: tuple[str, ...]
    baseline_arms: tuple[str, ...]
    ucb1_score: float
    expected_utility: float
    exploration_bonus: float
    prior_samples: int
    budget_remaining: int
    resolved_env: dict[str, str]
    abba_schedule: tuple[ABBAStep, ...]
    rationale: str


# ---------------------------------------------------------------------------
# R8-R20 Opt-In Arm Catalog & Explicit Mutual-Exclusion Conflict Matrix
# ---------------------------------------------------------------------------

def _arm(name: str, rid: str, track: Track, ek: str, ev: str, grp: str, tags: tuple[str, ...], desc: str) -> ArmSpec:
    return ArmSpec(name=name, round_id=rid, track=track, env=((ek, ev),), conflict_groups=(grp,), tags=tags, description=desc)


_TA, _TB = Track.TRACK_A, Track.TRACK_B
DEFAULT_ARMS: tuple[ArmSpec, ...] = (
    _arm("hip-bf16-short-w32", "R8", _TA, "STRATA_HIP_BF16_SHORT_W32", "1", "hip_gemv_bf16", ("rdna3", "wave32"), "R8 Wave32 short-row BF16 HIP GEMV kernel."),
    _arm("hip-mmvq-il-rdna3", "R9", _TA, "STRATA_HIP_MMVQ_IL_RDNA3", "1", "hip_mmvq", ("rdna3", "mmvq"), "R9 RDNA3 interleaved MMVQ decode kernel."),
    _arm("q8-inplace", "R10", _TA, "STRATA_Q8_INPLACE", "1", "kv_q8_inplace", ("exact_q8", "vram"), "R10 exact in-place Q8 quantization path."),
    _arm("hip-graph-linux", "R11", _TA, "STRATA_HIP_GRAPH", "1", "hip_graph", ("graph", "decode"), "R11 Linux ROCm HIP Graph capture for decode step."),
    _arm("mall-prefetch-l2", "R12", _TA, "STRATA_MALL_PREFETCH", "1", "mall_policy", ("rdna3", "mall"), "R12 64 MiB Infinity Cache / MALL prefetch hints."),
    _arm("prefill-auto-16k", "R13", _TA, "STRATA_PREFILL_CHUNK", "16384", "prefill_chunk", ("prefill",), "R13 16384-token chunked prefill schedule for gfx1101."),
    _arm("hc-lossy-q8", "R14", _TB, "STRATA_HC_Q8", "1", "hc_q8_mode", ("lossy_q8", "hot_cache"), "R14 lossy hot-cache Q8 quantization (STRATA_HC_Q8=1, Track B)."),
    _arm("hc-up-exact-q8", "R15", _TA, "STRATA_HC_UP_EXACT_Q8", "1", "hc_up_q8", ("exact_q8", "hot_cache"), "R15 exact Q8 hot-cache up-projection path (Delta-KLD == 0.0)."),
    _arm("hc-up-compact-q8", "R16", _TA, "STRATA_HC_UP_COMPACT_Q8", "1", "hc_up_q8", ("exact_q8", "hot_cache"), "R16 compact exact Q8 hot-cache up-projection path."),
    _arm("mtp-round-chain", "R17", _TA, "STRATA_MTP_ROUND_CHAIN", "1", "mtp_scheduler", ("mtp", "speculative"), "R17 exact MTP round-chain speculative scheduler."),
    _arm("mtp-tail-relay", "R18", _TA, "STRATA_MTP_TAIL_RELAY", "1", "mtp_scheduler", ("mtp", "speculative"), "R18 exact MTP tail-relay speculative scheduler."),
    _arm("r19-adaptive-spec-depth", "R19", _TA, "STRATA_R19_ADAPTIVE_SPEC_DEPTH", "1", "mtp_scheduler", ("mtp", "speculative"), "R19 exact adaptive speculative depth controller."),
    _arm("r19-kv-int8-zero-spill", "R19", _TB, "STRATA_KV_INT8_ZERO_SPILL", "1", "kv_quant", ("kv_lossy", "vram"), "R19 INT8 KV cache zero-spill co-design path (Track B)."),
    _arm("r20-spec-tree-codesign", "R20", _TB, "STRATA_R20_SPEC_TREE_CODESIGN", "1", "mtp_scheduler", ("mtp", "codesign"), "R20 co-designed speculative verification tree (Track B)."),
    _arm("r20-flash-attn-wave32-fused", "R20", _TA, "STRATA_R20_FA_W32_FUSED", "1", "attn_kernel", ("rdna3", "wave32", "prefill", "decode"), "R20 fused Wave32 FlashAttention kernel for gfx1101."),
)

DEFAULT_CONFLICT_RULES: tuple[ConflictRule, ...] = (
    ConflictRule("MX-HC-UP-Q8", frozenset({"hc-up-exact-q8"}), frozenset({"hc-up-compact-q8"}),
                 "Never stack hc-up-exact-q8 with hc-up-compact-q8: both override the exact Q8 hot-cache up-projection kernel."),
    ConflictRule("MX-MTP-SCHEDULER", frozenset({"mtp-round-chain"}), frozenset({"mtp-tail-relay", "r19-adaptive-spec-depth", "r20-spec-tree-codesign"}),
                 "Never stack mtp-round-chain with mtp-tail-relay, r19-adaptive-spec-depth, or r20-spec-tree-codesign."),
    ConflictRule("MX-MTP-TAIL-VS-R19-R20", frozenset({"mtp-tail-relay"}), frozenset({"r19-adaptive-spec-depth", "r20-spec-tree-codesign"}),
                 "Never stack mtp-tail-relay with r19-adaptive-spec-depth or r20-spec-tree-codesign: single speculative scheduler ownership."),
    ConflictRule("MX-R19-SPEC-VS-R20-TREE", frozenset({"r19-adaptive-spec-depth"}), frozenset({"r20-spec-tree-codesign"}),
                 "Never stack r19-adaptive-spec-depth with r20-spec-tree-codesign."),
    ConflictRule("MX-LOSSY-HC-Q8-VS-EXACT-Q8", frozenset({"hc-lossy-q8"}), frozenset({"hc-up-exact-q8", "hc-up-compact-q8", "q8-inplace"}),
                 "Never stack lossy STRATA_HC_Q8=1 (hc-lossy-q8) with exact Q8 paths (hc-up-exact-q8, hc-up-compact-q8, q8-inplace)."),
)

EXACT_Q8_ARM_NAMES: frozenset[str] = frozenset({"hc-up-exact-q8", "hc-up-compact-q8", "q8-inplace"})


class ArmConflictMatrix:
    """Explicit mutual-exclusion conflict matrix for R8-R20 arm compositions."""

    def __init__(
        self,
        arms: Sequence[ArmSpec] = DEFAULT_ARMS,
        rules: Sequence[ConflictRule] = DEFAULT_CONFLICT_RULES,
    ) -> None:
        self._arms: dict[str, ArmSpec] = {arm.name: arm for arm in arms}
        self._rules: tuple[ConflictRule, ...] = tuple(rules)

    @property
    def arms(self) -> Mapping[str, ArmSpec]:
        return self._arms

    @property
    def rules(self) -> tuple[ConflictRule, ...]:
        return self._rules

    def validate(
        self,
        arm_names: Iterable[str],
        extra_env: Mapping[str, str] | None = None,
        allowed_track: Track | None = None,
    ) -> ValidationResult:
        """Validate an arm composition and optional raw env overrides."""
        raw_list = list(arm_names)
        violations: list[ConflictViolation] = []
        _viol = lambda rid, items, reason: violations.append(ConflictViolation(rid, tuple(items), reason))

        seen: set[str] = set()
        duplicates = [n for n in raw_list if n in seen or seen.add(n)]  # type: ignore[func-returns-value]
        if duplicates:
            _viol("ERR-DUPLICATE-ARM", sorted(set(duplicates)), "Duplicate arm names in composition.")

        canonical = tuple(sorted(seen))
        unknown = [n for n in canonical if n not in self._arms]
        if unknown:
            _viol("ERR-UNKNOWN-ARM", unknown, f"Unknown arm(s): {', '.join(unknown)}.")

        known_specs = [self._arms[n] for n in canonical if n in self._arms]
        env_map: dict[str, str] = {}
        extra_env_clean = {str(k): str(v) for k, v in (extra_env or {}).items()}
        has_tb = any(s.track == Track.TRACK_B for s in known_specs)
        lossy_hc = extra_env_clean.get("STRATA_HC_Q8") == "1"
        inferred_track = Track.TRACK_B if (has_tb or lossy_hc) else Track.TRACK_A

        if allowed_track == Track.TRACK_A and inferred_track != Track.TRACK_A:
            offenders = [s.name for s in known_specs if s.track == Track.TRACK_B]
            if lossy_hc and "STRATA_HC_Q8=1" not in offenders:
                offenders.append("STRATA_HC_Q8=1")
            _viol("MX-TRACK-A-ISOLATION", sorted(offenders), "Track A strictly forbids Track B / lossy arms or STRATA_HC_Q8=1.")

        arm_set = set(canonical)
        for rule in self._rules:
            lh, rh = sorted(arm_set & rule.left_arms), sorted(arm_set & rule.right_arms)
            if lh and rh:
                _viol(rule.rule_id, sorted(set(lh + rh)), rule.reason)

        group_members: dict[str, list[str]] = {}
        for spec in known_specs:
            for grp in spec.conflict_groups:
                group_members.setdefault(grp, []).append(spec.name)
        existing_pairs = {v.conflicting_items for v in violations}
        for grp, members in sorted(group_members.items()):
            if len(members) > 1:
                items = tuple(sorted(members))
                if items not in existing_pairs:
                    _viol(f"MX-GROUP-{grp.upper()}", items, f"Conflict group '{grp}' allows at most one active arm; got {', '.join(items)}.")

        env_sources: dict[str, tuple[str, str]] = {}
        for spec in known_specs:
            for k, v in spec.env:
                if k in env_sources and env_sources[k][0] != v:
                    _viol("MX-ENV-COLLISION", (env_sources[k][1], spec.name), f"Environment variable {k} set to conflicting values: {env_sources[k][0]} vs {v}.")
                env_sources[k] = (v, spec.name)
                env_map[k] = v

        for k, v in sorted(extra_env_clean.items()):
            if k in env_sources and env_sources[k][0] != v:
                _viol("MX-ENV-OVERRIDE-COLLISION", (env_sources[k][1], f"{k}={v}"), f"Extra env {k}={v} conflicts with arm {env_sources[k][1]} ({k}={env_sources[k][0]}).")
            env_map[k] = v

        if env_map.get("STRATA_HC_Q8") == "1":
            exact_hits = sorted(s.name for s in known_specs if "exact_q8" in s.tags or s.name in EXACT_Q8_ARM_NAMES)
            if exact_hits and not any(v.rule_id == "MX-LOSSY-HC-Q8-VS-EXACT-Q8" for v in violations):
                _viol("MX-ENV-LOSSY-HC-Q8-VS-EXACT-Q8", ["STRATA_HC_Q8=1", *exact_hits], f"Never stack lossy STRATA_HC_Q8=1 with exact Q8 paths ({', '.join(exact_hits)}).")

        return ValidationResult(canonical, len(violations) == 0, inferred_track, tuple(violations), env_map)

    def enumerate_valid_combinations(
        self,
        max_stack_size: int = 3,
        track: Track | None = None,
        include_baseline: bool = False,
        candidate_pool: Sequence[str] | None = None,
    ) -> list[tuple[str, ...]]:
        """Enumerate all conflict-free arm combinations up to `max_stack_size`.

        If `track == Track.TRACK_A`, only Track A arms are considered.
        If `track == Track.TRACK_B`, combinations must be valid and include at
        least one Track B arm (strict Track B separation).
        If `track is None`, all valid combinations across both tracks are
        returned.
        """
        if max_stack_size < 0:
            raise ValueError("max_stack_size must be >= 0")

        pool_names = (
            sorted(set(candidate_pool))
            if candidate_pool is not None
            else sorted(self._arms.keys())
        )
        if track == Track.TRACK_A:
            pool_names = [
                n for n in pool_names if self._arms[n].track == Track.TRACK_A
            ]

        valid_combos: list[tuple[str, ...]] = []
        if include_baseline and track != Track.TRACK_B:
            valid_combos.append(BASELINE_KEY)

        for r in range(1, min(max_stack_size, len(pool_names)) + 1):
            for combo in combinations(pool_names, r):
                res = self.validate(
                    combo,
                    allowed_track=Track.TRACK_A if track == Track.TRACK_A else None,
                )
                if not res.valid:
                    continue
                if track == Track.TRACK_B and res.inferred_track != Track.TRACK_B:
                    continue
                valid_combos.append(res.arms)

        return valid_combos


# ---------------------------------------------------------------------------
# Multi-Objective Pareto Frontier Engine (Strict Track A vs Track B)
# ---------------------------------------------------------------------------


def dominates(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """Return True iff objective vector `a` Pareto-dominates `b`: (decode[max], prefill[max], vram[min], kld[min])."""
    return (a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]) and (
        a[0] > b[0] or a[1] > b[1] or a[2] < b[2] or a[3] < b[3]
    )


def extract_pareto_frontier(points: Sequence[AggregatedPoint]) -> tuple[AggregatedPoint, ...]:
    """Extract non-dominated Pareto frontier, sorted deterministically."""
    vecs = [p.objective_vector() for p in points]
    frontier = [
        p for i, p in enumerate(points)
        if not any(i != j and dominates(vecs[j], vecs[i]) for j in range(len(points)))
    ]
    frontier.sort(key=lambda p: (-p.decode_tok_s, -p.prefill_tok_s, p.peak_vram_mib, p.max_kld, p.arms))
    return tuple(frontier)


def aggregate_and_extract_frontiers(
    observations: Sequence[Observation],
    matrix: ArmConflictMatrix,
    vram_cap_mib: float = SAFE_VRAM_CAP_MIB,
    track_b_max_kld: float | None = None,
) -> FrontierReport:
    """Aggregate observations per arm combo and build isolated Track A/B frontiers."""
    grouped: dict[tuple[str, ...], list[Observation]] = {}
    quarantined: list[dict[str, object]] = []
    for obs in observations:
        canonical = obs.canonical_arms()
        val = matrix.validate(canonical, extra_env=obs.extra_env)
        if not val.valid:
            quarantined.append({"arms": list(canonical), "reason": "conflict_violation", "violations": [asdict(v) for v in val.violations]})
        else:
            grouped.setdefault(canonical, []).append(obs)

    track_a_points: list[AggregatedPoint] = []
    track_b_points: list[AggregatedPoint] = []
    for canonical, obs_list in sorted(grouped.items()):
        merged_extra = {k: v for o in obs_list for k, v in o.extra_env.items()}
        val = matrix.validate(canonical, extra_env=merged_extra)
        n = len(obs_list)
        mean_dec = sum(o.decode_tok_s for o in obs_list) / n
        mean_pre = sum(o.prefill_tok_s for o in obs_list) / n
        worst_vram = max(o.peak_vram_mib for o in obs_list)
        worst_kld = max(o.max_kld for o in obs_list)
        if worst_vram > vram_cap_mib:
            quarantined.append({"arms": list(canonical), "reason": "vram_cap_exceeded", "peak_vram_mib": worst_vram, "vram_cap_mib": vram_cap_mib})
            continue
        if val.inferred_track == Track.TRACK_A:
            if worst_kld != 0.0:
                quarantined.append({"arms": list(canonical), "reason": "track_a_kld_nonzero", "max_kld": worst_kld})
                continue
            track_a_points.append(AggregatedPoint(canonical, Track.TRACK_A, n, mean_dec, mean_pre, worst_vram, 0.0, True, False))
        else:
            if track_b_max_kld is not None and worst_kld > track_b_max_kld:
                quarantined.append({"arms": list(canonical), "reason": "track_b_kld_budget_exceeded", "max_kld": worst_kld, "track_b_max_kld": track_b_max_kld})
                continue
            track_b_points.append(AggregatedPoint(canonical, Track.TRACK_B, n, mean_dec, mean_pre, worst_vram, worst_kld, True, False))

    return FrontierReport(
        track_a_frontier=extract_pareto_frontier(track_a_points),
        track_b_frontier=extract_pareto_frontier(track_b_points),
        quarantined_points=tuple(quarantined),
        total_observations=len(observations),
    )


# ---------------------------------------------------------------------------
# Budgeted UCB1 + Sequential ABBA Next-Experiment Recommender
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UtilityWeights:
    """Weights for scalarizing multi-objective utility inside UCB1."""

    decode: float = 0.55
    prefill: float = 0.25
    vram_headroom: float = 0.15
    kld_penalty: float = 0.05


def _scalar_utility(
    decode_tok_s: float,
    prefill_tok_s: float,
    peak_vram_mib: float,
    max_kld: float,
    ref_decode: float,
    ref_prefill: float,
    vram_cap_mib: float,
    weights: UtilityWeights,
) -> float:
    """Compute a normalized multi-objective utility score relative to baseline."""
    dec_ratio = decode_tok_s / max(ref_decode, 1e-6)
    pre_ratio = prefill_tok_s / max(ref_prefill, 1e-6)
    vram_headroom = max(0.0, (vram_cap_mib - peak_vram_mib) / max(vram_cap_mib, 1.0))
    kld_term = math.exp(-10.0 * max(0.0, max_kld))
    return (
        weights.decode * dec_ratio
        + weights.prefill * pre_ratio
        + weights.vram_headroom * vram_headroom
        + weights.kld_penalty * kld_term
    )


def build_abba_schedule(
    baseline_arms: tuple[str, ...],
    candidate_arms: tuple[str, ...],
    matrix: ArmConflictMatrix,
) -> tuple[ABBAStep, ...]:
    """Generate a deterministic sequential ABBA (`A -> B -> B -> A`) schedule."""
    base_env = matrix.validate(baseline_arms).resolved_env
    cand_env = matrix.validate(candidate_arms).resolved_env
    base_label = "+".join(baseline_arms) if baseline_arms else "baseline"
    cand_label = "+".join(candidate_arms) if candidate_arms else "baseline"
    return (
        ABBAStep(1, "A", base_label, baseline_arms, dict(sorted(base_env.items()))),
        ABBAStep(2, "B", cand_label, candidate_arms, dict(sorted(cand_env.items()))),
        ABBAStep(3, "B", cand_label, candidate_arms, dict(sorted(cand_env.items()))),
        ABBAStep(4, "A", base_label, baseline_arms, dict(sorted(base_env.items()))),
    )


def recommend_next_experiment(
    observations: Sequence[Observation],
    matrix: ArmConflictMatrix,
    track: Track = Track.TRACK_A,
    max_stack_size: int = 2,
    budget_remaining: int = 10,
    exploration_c: float = 0.75,
    vram_cap_mib: float = SAFE_VRAM_CAP_MIB,
    weights: UtilityWeights = UtilityWeights(),
    candidate_pool: Sequence[str] | None = None,
) -> Recommendation:
    """Select the single highest-information next experiment via Budgeted UCB1.

    - Strictly respects `matrix` mutual-exclusion rules and Track A/B isolation.
    - Uses empirical utility for previously tested combinations and an additive
      single-arm prior for untested combinations.
    - Applies a UCB1 exploration bonus scaled by `exploration_c` and remaining
      budget decay so late-budget runs focus on confirming top contenders while
      early-budget runs explore untested high-synergy combinations.
    - Deterministic tie-breaking: highest UCB1 score, then fewest prior samples,
      then smaller stack size, then lexicographical canonical arm tuple.
    """
    _empty = lambda status, bud, msg: Recommendation(status, track, (), BASELINE_KEY, 0.0, 0.0, 0.0, 0, bud, {}, (), msg)
    if budget_remaining <= 0:
        return _empty("budget_exhausted", 0, "Physical RX 7800 XT experiment budget is exhausted (0 remaining).")

    candidates = matrix.enumerate_valid_combinations(max_stack_size=max_stack_size, track=track, include_baseline=False, candidate_pool=candidate_pool)
    if not candidates:
        return _empty("no_candidates", budget_remaining, f"No valid conflict-free candidates exist for {track.value}.")

    grouped: dict[tuple[str, ...], list[Observation]] = {}
    for obs in observations:
        canonical = obs.canonical_arms()
        val = matrix.validate(canonical, extra_env=obs.extra_env)
        if not val.valid or obs.peak_vram_mib > vram_cap_mib:
            continue
        if track == Track.TRACK_A and (val.inferred_track != Track.TRACK_A or obs.max_kld != 0.0):
            continue
        grouped.setdefault(canonical, []).append(obs)

    ref_pool = grouped[BASELINE_KEY] if BASELINE_KEY in grouped else [o for lst in grouped.values() for o in lst]
    ref_decode = (sum(o.decode_tok_s for o in ref_pool) / len(ref_pool)) if ref_pool else 100.0
    ref_prefill = (sum(o.prefill_tok_s for o in ref_pool) / len(ref_pool)) if ref_pool else 1000.0

    empirical_utility: dict[tuple[str, ...], float] = {}
    sample_counts: dict[tuple[str, ...], int] = {}
    for combo, obs_list in grouped.items():
        utils = [_scalar_utility(o.decode_tok_s, o.prefill_tok_s, o.peak_vram_mib, o.max_kld, ref_decode, ref_prefill, vram_cap_mib, weights) for o in obs_list]
        empirical_utility[combo] = sum(utils) / len(utils)
        sample_counts[combo] = len(obs_list)

    base_utility = empirical_utility.get(BASELINE_KEY, 1.0)
    total_trials = max(1, sum(sample_counts.values()))
    track_leaders = [
        (u, combo) for combo, u in empirical_utility.items()
        if combo != BASELINE_KEY and (track == Track.TRACK_A or matrix.validate(combo).inferred_track == Track.TRACK_B)
    ]
    reference_baseline = min(track_leaders, key=lambda item: (-item[0], item[1]))[1] if track_leaders else BASELINE_KEY
    effective_c = exploration_c * math.sqrt(min(budget_remaining, 10) / 10.0)

    scored: list[tuple[float, int, int, tuple[str, ...], float, float]] = []
    for combo in candidates:
        n_i = sample_counts.get(combo, 0)
        if n_i > 0:
            est_util = empirical_utility[combo]
        else:
            deltas = [empirical_utility[(a,)] - base_utility for a in combo if (a,) in empirical_utility]
            est_util = base_utility + sum(deltas) if deltas else base_utility
        bonus = effective_c * math.sqrt(math.log(total_trials + 2.0) / (float(n_i) if n_i > 0 else 0.5))
        scored.append((est_util + bonus, n_i, len(combo), combo, est_util, bonus))

    scored.sort(key=lambda x: (-round(x[0], 12), x[1], x[2], x[3]))
    best_ucb, best_n, _, best_combo, best_util, best_bonus = scored[0]
    abba_a = BASELINE_KEY if best_combo == reference_baseline else reference_baseline
    rationale = (
        f"Selected {'+'.join(best_combo)} ({track.value}) with UCB1={best_ucb:.4f} "
        f"(est_utility={best_util:.4f}, exploration_bonus={best_bonus:.4f}, "
        f"prior_samples={best_n}, budget_remaining={budget_remaining}). "
        f"Paired in sequential ABBA against {'+'.join(abba_a) if abba_a else 'baseline'}."
    )
    return Recommendation(
        "ok", track, best_combo, abba_a, best_ucb, best_util, best_bonus, best_n,
        budget_remaining, matrix.validate(best_combo).resolved_env,
        build_abba_schedule(abba_a, best_combo, matrix), rationale,
    )


# ---------------------------------------------------------------------------
# Serialization & CLI
# ---------------------------------------------------------------------------


def load_observations_file(path: Path) -> list[Observation]:
    """Load observations from a JSON list or JSONL file."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    records: list[dict[str, object]]
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("JSON observations file must contain a list of objects.")
        records = parsed
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]

    observations: list[Observation] = []
    for idx, rec in enumerate(records):
        raw_arms = rec.get("arms", [])
        if not isinstance(raw_arms, list):
            raise ValueError(f"Record {idx}: 'arms' must be a list of strings.")
        observations.append(
            Observation(
                arms=tuple(str(a) for a in raw_arms),
                decode_tok_s=float(rec["decode_tok_s"]),
                prefill_tok_s=float(rec["prefill_tok_s"]),
                peak_vram_mib=float(rec["peak_vram_mib"]),
                max_kld=float(rec["max_kld"]),
                run_id=str(rec.get("run_id", f"obs-{idx}")),
                extra_env={
                    str(k): str(v)
                    for k, v in dict(rec.get("extra_env", {})).items()
                },
            )
        )
    return observations


def _parse_kv_pairs(pairs: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid env pair '{item}'; expected KEY=VALUE.")
        k, v = item.split("=", 1)
        result[k.strip()] = v.strip()
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="r20_pareto_arm_search", description="Multi-Objective Pareto Frontier & Conflict-Aware Arm Composition Search Engine for strata-RX7800XT (R8-R20).")
    sub = p.add_subparsers(dest="command", required=True)
    p_val = sub.add_parser("validate", help="Validate an arm composition.")
    p_val.add_argument("--arms", nargs="*", default=[], help="Arm names to stack.")
    p_val.add_argument("--env", nargs="*", default=[], help="Extra KEY=VALUE env overrides.")
    p_val.add_argument("--track", choices=["track_a", "track_b"], default=None, help="Optional track constraint.")
    p_enum = sub.add_parser("enumerate", help="Enumerate conflict-free compositions.")
    p_enum.add_argument("--max-stack", type=int, default=2)
    p_enum.add_argument("--track", choices=["track_a", "track_b", "all"], default="track_a")
    p_front = sub.add_parser("frontier", help="Extract isolated Track A and Track B Pareto frontiers.")
    p_front.add_argument("--observations", type=Path, required=True)
    p_front.add_argument("--vram-cap-mib", type=float, default=SAFE_VRAM_CAP_MIB)
    p_front.add_argument("--track-b-max-kld", type=float, default=None)
    p_rec = sub.add_parser("recommend", help="Recommend next physical RX 7800 XT ABBA experiment.")
    p_rec.add_argument("--observations", type=Path, required=True)
    p_rec.add_argument("--track", choices=["track_a", "track_b"], default="track_a")
    p_rec.add_argument("--max-stack", type=int, default=2)
    p_rec.add_argument("--budget-remaining", type=int, default=10)
    p_rec.add_argument("--exploration-c", type=float, default=0.75)
    p_rec.add_argument("--vram-cap-mib", type=float, default=SAFE_VRAM_CAP_MIB)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    matrix = ArmConflictMatrix()
    if args.command == "validate":
        res = matrix.validate(args.arms, extra_env=_parse_kv_pairs(args.env), allowed_track=Track(args.track) if args.track else None)
        print(json.dumps({"arms": list(res.arms), "valid": res.valid, "inferred_track": res.inferred_track.value, "violations": [asdict(v) for v in res.violations], "resolved_env": res.resolved_env}, indent=2, sort_keys=True))
        return 0 if res.valid else 2
    if args.command == "enumerate":
        combos = matrix.enumerate_valid_combinations(max_stack_size=args.max_stack, track=None if args.track == "all" else Track(args.track))
        print(json.dumps({"track": args.track, "max_stack": args.max_stack, "count": len(combos), "combinations": [list(c) for c in combos]}, indent=2))
        return 0
    if args.command == "frontier":
        report = aggregate_and_extract_frontiers(load_observations_file(args.observations), matrix=matrix, vram_cap_mib=args.vram_cap_mib, track_b_max_kld=args.track_b_max_kld)
        print(json.dumps(asdict(report), indent=2, default=str))
        return 0
    if args.command == "recommend":
        rec = recommend_next_experiment(load_observations_file(args.observations), matrix=matrix, track=Track(args.track), max_stack_size=args.max_stack, budget_remaining=args.budget_remaining, exploration_c=args.exploration_c, vram_cap_mib=args.vram_cap_mib)
        print(json.dumps(asdict(rec), indent=2, default=str))
        return 0
    parser.error(f"Unhandled command: {args.command}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
