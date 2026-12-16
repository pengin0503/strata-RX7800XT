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

DEFAULT_ARMS: tuple[ArmSpec, ...] = (
    # R8-R13 Foundation HIP / RDNA3 exact opt-in arms (Track A)
    ArmSpec(
        name="hip-bf16-short-w32",
        round_id="R8",
        track=Track.TRACK_A,
        env=(("STRATA_HIP_BF16_SHORT_W32", "1"),),
        conflict_groups=("hip_gemv_bf16",),
        tags=("rdna3", "wave32"),
        description="R8 Wave32 short-row BF16 HIP GEMV kernel.",
    ),
    ArmSpec(
        name="hip-mmvq-il-rdna3",
        round_id="R9",
        track=Track.TRACK_A,
        env=(("STRATA_HIP_MMVQ_IL_RDNA3", "1"),),
        conflict_groups=("hip_mmvq",),
        tags=("rdna3", "mmvq"),
        description="R9 RDNA3 interleaved MMVQ decode kernel.",
    ),
    ArmSpec(
        name="q8-inplace",
        round_id="R10",
        track=Track.TRACK_A,
        env=(("STRATA_Q8_INPLACE", "1"),),
        conflict_groups=("kv_q8_inplace",),
        tags=("exact_q8", "vram"),
        description="R10 exact in-place Q8 quantization path.",
    ),
    ArmSpec(
        name="hip-graph-linux",
        round_id="R11",
        track=Track.TRACK_A,
        env=(("STRATA_HIP_GRAPH", "1"),),
        conflict_groups=("hip_graph",),
        tags=("graph", "decode"),
        description="R11 Linux ROCm HIP Graph capture for decode step.",
    ),
    ArmSpec(
        name="mall-prefetch-l2",
        round_id="R12",
        track=Track.TRACK_A,
        env=(("STRATA_MALL_PREFETCH", "1"),),
        conflict_groups=("mall_policy",),
        tags=("rdna3", "mall"),
        description="R12 64 MiB Infinity Cache / MALL prefetch hints.",
    ),
    ArmSpec(
        name="prefill-auto-16k",
        round_id="R13",
        track=Track.TRACK_A,
        env=(("STRATA_PREFILL_CHUNK", "16384"),),
        conflict_groups=("prefill_chunk",),
        tags=("prefill",),
        description="R13 16384-token chunked prefill schedule for gfx1101.",
    ),
    # R14-R16 Hot-cache Q8 paths (Track B lossy vs Track A exact variants)
    ArmSpec(
        name="hc-lossy-q8",
        round_id="R14",
        track=Track.TRACK_B,
        env=(("STRATA_HC_Q8", "1"),),
        conflict_groups=("hc_q8_mode",),
        tags=("lossy_q8", "hot_cache"),
        description="R14 lossy hot-cache Q8 quantization (STRATA_HC_Q8=1, Track B).",
    ),
    ArmSpec(
        name="hc-up-exact-q8",
        round_id="R15",
        track=Track.TRACK_A,
        env=(("STRATA_HC_UP_EXACT_Q8", "1"),),
        conflict_groups=("hc_up_q8",),
        tags=("exact_q8", "hot_cache"),
        description="R15 exact Q8 hot-cache up-projection path (Delta-KLD == 0.0).",
    ),
    ArmSpec(
        name="hc-up-compact-q8",
        round_id="R16",
        track=Track.TRACK_A,
        env=(("STRATA_HC_UP_COMPACT_Q8", "1"),),
        conflict_groups=("hc_up_q8",),
        tags=("exact_q8", "hot_cache"),
        description="R16 compact exact Q8 hot-cache up-projection path.",
    ),
    # R17-R20 MTP / Speculative & Fused Attention arms
    ArmSpec(
        name="mtp-round-chain",
        round_id="R17",
        track=Track.TRACK_A,
        env=(("STRATA_MTP_ROUND_CHAIN", "1"),),
        conflict_groups=("mtp_scheduler",),
        tags=("mtp", "speculative"),
        description="R17 exact MTP round-chain speculative scheduler.",
    ),
    ArmSpec(
        name="mtp-tail-relay",
        round_id="R18",
        track=Track.TRACK_A,
        env=(("STRATA_MTP_TAIL_RELAY", "1"),),
        conflict_groups=("mtp_scheduler",),
        tags=("mtp", "speculative"),
        description="R18 exact MTP tail-relay speculative scheduler.",
    ),
    ArmSpec(
        name="r19-adaptive-spec-depth",
        round_id="R19",
        track=Track.TRACK_A,
        env=(("STRATA_R19_ADAPTIVE_SPEC_DEPTH", "1"),),
        conflict_groups=("mtp_scheduler",),
        tags=("mtp", "speculative"),
        description="R19 exact adaptive speculative depth controller.",
    ),
    ArmSpec(
        name="r19-kv-int8-zero-spill",
        round_id="R19",
        track=Track.TRACK_B,
        env=(("STRATA_KV_INT8_ZERO_SPILL", "1"),),
        conflict_groups=("kv_quant",),
        tags=("kv_lossy", "vram"),
        description="R19 INT8 KV cache zero-spill co-design path (Track B).",
    ),
    ArmSpec(
        name="r20-spec-tree-codesign",
        round_id="R20",
        track=Track.TRACK_B,
        env=(("STRATA_R20_SPEC_TREE_CODESIGN", "1"),),
        conflict_groups=("mtp_scheduler",),
        tags=("mtp", "codesign"),
        description="R20 co-designed speculative verification tree (Track B).",
    ),
    ArmSpec(
        name="r20-flash-attn-wave32-fused",
        round_id="R20",
        track=Track.TRACK_A,
        env=(("STRATA_R20_FA_W32_FUSED", "1"),),
        conflict_groups=("attn_kernel",),
        tags=("rdna3", "wave32", "prefill", "decode"),
        description="R20 fused Wave32 FlashAttention kernel for gfx1101.",
    ),
)


DEFAULT_CONFLICT_RULES: tuple[ConflictRule, ...] = (
    ConflictRule(
        rule_id="MX-HC-UP-Q8",
        left_arms=frozenset({"hc-up-exact-q8"}),
        right_arms=frozenset({"hc-up-compact-q8"}),
        reason=(
            "Never stack hc-up-exact-q8 with hc-up-compact-q8: both override "
            "the exact Q8 hot-cache up-projection kernel."
        ),
    ),
    ConflictRule(
        rule_id="MX-MTP-SCHEDULER",
        left_arms=frozenset({"mtp-round-chain"}),
        right_arms=frozenset(
            {"mtp-tail-relay", "r19-adaptive-spec-depth", "r20-spec-tree-codesign"}
        ),
        reason=(
            "Never stack mtp-round-chain with mtp-tail-relay, "
            "r19-adaptive-spec-depth, or r20-spec-tree-codesign."
        ),
    ),
    ConflictRule(
        rule_id="MX-MTP-TAIL-VS-R19-R20",
        left_arms=frozenset({"mtp-tail-relay"}),
        right_arms=frozenset({"r19-adaptive-spec-depth", "r20-spec-tree-codesign"}),
        reason=(
            "Never stack mtp-tail-relay with r19-adaptive-spec-depth or "
            "r20-spec-tree-codesign: single speculative scheduler ownership."
        ),
    ),
    ConflictRule(
        rule_id="MX-R19-SPEC-VS-R20-TREE",
        left_arms=frozenset({"r19-adaptive-spec-depth"}),
        right_arms=frozenset({"r20-spec-tree-codesign"}),
        reason=(
            "Never stack r19-adaptive-spec-depth with r20-spec-tree-codesign."
        ),
    ),
    ConflictRule(
        rule_id="MX-LOSSY-HC-Q8-VS-EXACT-Q8",
        left_arms=frozenset({"hc-lossy-q8"}),
        right_arms=frozenset({"hc-up-exact-q8", "hc-up-compact-q8", "q8-inplace"}),
        reason=(
            "Never stack lossy STRATA_HC_Q8=1 (hc-lossy-q8) with exact Q8 "
            "paths (hc-up-exact-q8, hc-up-compact-q8, q8-inplace)."
        ),
    ),
)

EXACT_Q8_ARM_NAMES: frozenset[str] = frozenset(
    {"hc-up-exact-q8", "hc-up-compact-q8", "q8-inplace"}
)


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

        # 1. Duplicate check
        seen: set[str] = set()
        duplicates: list[str] = []
        for name in raw_list:
            if name in seen:
                duplicates.append(name)
            seen.add(name)
        if duplicates:
            violations.append(
                ConflictViolation(
                    rule_id="ERR-DUPLICATE-ARM",
                    conflicting_items=tuple(sorted(set(duplicates))),
                    reason="Duplicate arm names in composition.",
                )
            )

        canonical = tuple(sorted(seen))

        # 2. Unknown arm check
        unknown = [name for name in canonical if name not in self._arms]
        if unknown:
            violations.append(
                ConflictViolation(
                    rule_id="ERR-UNKNOWN-ARM",
                    conflicting_items=tuple(unknown),
                    reason=f"Unknown arm(s): {', '.join(unknown)}.",
                )
            )

        known_specs = [self._arms[name] for name in canonical if name in self._arms]

        # 3. Infer track from arms and raw env
        env_map: dict[str, str] = {}
        extra_env_clean = {str(k): str(v) for k, v in (extra_env or {}).items()}
        has_track_b_arm = any(spec.track == Track.TRACK_B for spec in known_specs)
        lossy_hc_env_active = extra_env_clean.get("STRATA_HC_Q8") == "1"
        inferred_track = (
            Track.TRACK_B
            if (has_track_b_arm or lossy_hc_env_active)
            else Track.TRACK_A
        )

        # 4. Track A strict isolation check
        if allowed_track == Track.TRACK_A and inferred_track != Track.TRACK_A:
            offenders = [
                spec.name for spec in known_specs if spec.track == Track.TRACK_B
            ]
            if lossy_hc_env_active and "STRATA_HC_Q8=1" not in offenders:
                offenders.append("STRATA_HC_Q8=1")
            violations.append(
                ConflictViolation(
                    rule_id="MX-TRACK-A-ISOLATION",
                    conflicting_items=tuple(sorted(offenders)),
                    reason=(
                        "Track A strictly forbids Track B / lossy arms or "
                        "STRATA_HC_Q8=1."
                    ),
                )
            )

        # 5. Explicit pairwise conflict rules
        arm_set = set(canonical)
        for rule in self._rules:
            left_hit = sorted(arm_set & rule.left_arms)
            right_hit = sorted(arm_set & rule.right_arms)
            if left_hit and right_hit:
                violations.append(
                    ConflictViolation(
                        rule_id=rule.rule_id,
                        conflicting_items=tuple(sorted(set(left_hit + right_hit))),
                        reason=rule.reason,
                    )
                )

        # 6. Conflict-group mutual exclusion (catches any group overlap not
        #    already listed pairwise)
        group_members: dict[str, list[str]] = {}
        for spec in known_specs:
            for grp in spec.conflict_groups:
                group_members.setdefault(grp, []).append(spec.name)
        existing_pairs = {v.conflicting_items for v in violations}
        for grp, members in sorted(group_members.items()):
            if len(members) > 1:
                items = tuple(sorted(members))
                if items not in existing_pairs:
                    violations.append(
                        ConflictViolation(
                            rule_id=f"MX-GROUP-{grp.upper()}",
                            conflicting_items=items,
                            reason=(
                                f"Conflict group '{grp}' allows at most one "
                                f"active arm; got {', '.join(items)}."
                            ),
                        )
                    )

        # 7. Resolve env vars & check env-level conflicts
        env_sources: dict[str, tuple[str, str]] = {}
        for spec in known_specs:
            for k, v in spec.env:
                if k in env_sources and env_sources[k][0] != v:
                    violations.append(
                        ConflictViolation(
                            rule_id="MX-ENV-COLLISION",
                            conflicting_items=(env_sources[k][1], spec.name),
                            reason=(
                                f"Environment variable {k} set to conflicting "
                                f"values: {env_sources[k][0]} vs {v}."
                            ),
                        )
                    )
                env_sources[k] = (v, spec.name)
                env_map[k] = v

        for k, v in sorted(extra_env_clean.items()):
            if k in env_sources and env_sources[k][0] != v:
                violations.append(
                    ConflictViolation(
                        rule_id="MX-ENV-OVERRIDE-COLLISION",
                        conflicting_items=(env_sources[k][1], f"{k}={v}"),
                        reason=(
                            f"Extra env {k}={v} conflicts with arm "
                            f"{env_sources[k][1]} ({k}={env_sources[k][0]})."
                        ),
                    )
                )
            env_map[k] = v

        # 8. Raw env guard: STRATA_HC_Q8=1 vs exact Q8 paths
        if env_map.get("STRATA_HC_Q8") == "1":
            exact_hits = sorted(
                spec.name
                for spec in known_specs
                if "exact_q8" in spec.tags or spec.name in EXACT_Q8_ARM_NAMES
            )
            if exact_hits:
                already = any(
                    v.rule_id == "MX-LOSSY-HC-Q8-VS-EXACT-Q8" for v in violations
                )
                if not already:
                    violations.append(
                        ConflictViolation(
                            rule_id="MX-ENV-LOSSY-HC-Q8-VS-EXACT-Q8",
                            conflicting_items=tuple(["STRATA_HC_Q8=1", *exact_hits]),
                            reason=(
                                "Never stack lossy STRATA_HC_Q8=1 with exact Q8 "
                                f"paths ({', '.join(exact_hits)})."
                            ),
                        )
                    )

        return ValidationResult(
            arms=canonical,
            valid=len(violations) == 0,
            inferred_track=inferred_track,
            violations=tuple(violations),
            resolved_env=env_map,
        )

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


def dominates(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    """Return True iff objective vector `a` Pareto-dominates `b`.

    Vector layout: (decode_tok_s [max], prefill_tok_s [max],
                    peak_vram_mib [min], max_kld [min]).
    """
    a_dec, a_pre, a_vram, a_kld = a
    b_dec, b_pre, b_vram, b_kld = b

    no_worse = (
        a_dec >= b_dec
        and a_pre >= b_pre
        and a_vram <= b_vram
        and a_kld <= b_kld
    )
    strictly_better = (
        a_dec > b_dec
        or a_pre > b_pre
        or a_vram < b_vram
        or a_kld < b_kld
    )
    return no_worse and strictly_better


def extract_pareto_frontier(
    points: Sequence[AggregatedPoint],
) -> tuple[AggregatedPoint, ...]:
    """Extract non-dominated Pareto frontier, sorted deterministically."""
    frontier: list[AggregatedPoint] = []
    for idx, candidate in enumerate(points):
        cand_vec = candidate.objective_vector()
        is_dominated = False
        for jdx, other in enumerate(points):
            if idx == jdx:
                continue
            if dominates(other.objective_vector(), cand_vec):
                is_dominated = True
                break
        if not is_dominated:
            frontier.append(candidate)

    # Deterministic sort: highest decode, then highest prefill, lowest VRAM,
    # lowest KLD, then canonical arms.
    frontier.sort(
        key=lambda p: (
            -p.decode_tok_s,
            -p.prefill_tok_s,
            p.peak_vram_mib,
            p.max_kld,
            p.arms,
        )
    )
    return tuple(frontier)


def aggregate_and_extract_frontiers(
    observations: Sequence[Observation],
    matrix: ArmConflictMatrix,
    vram_cap_mib: float = SAFE_VRAM_CAP_MIB,
    track_b_max_kld: float | None = None,
) -> FrontierReport:
    """Aggregate observations per arm combo and build isolated Track A/B frontiers.

    Rules:
    - Conflict-invalid compositions are quarantined and excluded from frontiers.
    - Observations exceeding `vram_cap_mib` (default 15872 MiB) are quarantined.
    - Track A requires: all arms are Track A, no lossy env, AND aggregated
      `max_kld == 0.0` (worst-case max across samples == 0.0).
      If a Track A arm composition exhibits `max_kld > 0.0`, it is quarantined
      as a Track A KLD invariant violation and NEVER enters Track A frontier.
    - Track B contains valid Track B compositions (optionally bounded by
      `track_b_max_kld`). Track B points NEVER compete with Track A points.
    """
    grouped: dict[tuple[str, ...], list[Observation]] = {}
    quarantined: list[dict[str, object]] = []

    for obs in observations:
        canonical = obs.canonical_arms()
        val = matrix.validate(canonical, extra_env=obs.extra_env)
        if not val.valid:
            quarantined.append(
                {
                    "arms": list(canonical),
                    "reason": "conflict_violation",
                    "violations": [asdict(v) for v in val.violations],
                }
            )
            continue
        grouped.setdefault(canonical, []).append(obs)

    track_a_points: list[AggregatedPoint] = []
    track_b_points: list[AggregatedPoint] = []

    for canonical, obs_list in sorted(grouped.items()):
        # Re-validate combined extra_env presence
        merged_extra: dict[str, str] = {}
        for o in obs_list:
            merged_extra.update(o.extra_env)
        val = matrix.validate(canonical, extra_env=merged_extra)

        n = len(obs_list)
        mean_decode = sum(o.decode_tok_s for o in obs_list) / n
        mean_prefill = sum(o.prefill_tok_s for o in obs_list) / n
        # Conservative aggregation for safety bounds: max peak VRAM and max KLD
        worst_vram = max(o.peak_vram_mib for o in obs_list)
        worst_kld = max(o.max_kld for o in obs_list)
        vram_ok = worst_vram <= vram_cap_mib

        if not vram_ok:
            quarantined.append(
                {
                    "arms": list(canonical),
                    "reason": "vram_cap_exceeded",
                    "peak_vram_mib": worst_vram,
                    "vram_cap_mib": vram_cap_mib,
                }
            )
            continue

        if val.inferred_track == Track.TRACK_A:
            if worst_kld != 0.0:
                quarantined.append(
                    {
                        "arms": list(canonical),
                        "reason": "track_a_kld_nonzero",
                        "max_kld": worst_kld,
                    }
                )
                continue
            track_a_points.append(
                AggregatedPoint(
                    arms=canonical,
                    track=Track.TRACK_A,
                    sample_count=n,
                    decode_tok_s=mean_decode,
                    prefill_tok_s=mean_prefill,
                    peak_vram_mib=worst_vram,
                    max_kld=0.0,
                    vram_ok=True,
                    kld_violation_for_track_a=False,
                )
            )
        else:
            if track_b_max_kld is not None and worst_kld > track_b_max_kld:
                quarantined.append(
                    {
                        "arms": list(canonical),
                        "reason": "track_b_kld_budget_exceeded",
                        "max_kld": worst_kld,
                        "track_b_max_kld": track_b_max_kld,
                    }
                )
                continue
            track_b_points.append(
                AggregatedPoint(
                    arms=canonical,
                    track=Track.TRACK_B,
                    sample_count=n,
                    decode_tok_s=mean_decode,
                    prefill_tok_s=mean_prefill,
                    peak_vram_mib=worst_vram,
                    max_kld=worst_kld,
                    vram_ok=True,
                    kld_violation_for_track_a=False,
                )
            )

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
    if budget_remaining <= 0:
        return Recommendation(
            status="budget_exhausted",
            track=track,
            candidate_arms=(),
            baseline_arms=BASELINE_KEY,
            ucb1_score=0.0,
            expected_utility=0.0,
            exploration_bonus=0.0,
            prior_samples=0,
            budget_remaining=0,
            resolved_env={},
            abba_schedule=(),
            rationale="Physical RX 7800 XT experiment budget is exhausted (0 remaining).",
        )

    candidates = matrix.enumerate_valid_combinations(
        max_stack_size=max_stack_size,
        track=track,
        include_baseline=False,
        candidate_pool=candidate_pool,
    )
    if not candidates:
        return Recommendation(
            status="no_candidates",
            track=track,
            candidate_arms=(),
            baseline_arms=BASELINE_KEY,
            ucb1_score=0.0,
            expected_utility=0.0,
            exploration_bonus=0.0,
            prior_samples=0,
            budget_remaining=budget_remaining,
            resolved_env={},
            abba_schedule=(),
            rationale=f"No valid conflict-free candidates exist for {track.value}.",
        )

    # Filter observations to valid entries matching VRAM cap (and KLD==0 for Track A)
    grouped: dict[tuple[str, ...], list[Observation]] = {}
    for obs in observations:
        canonical = obs.canonical_arms()
        val = matrix.validate(canonical, extra_env=obs.extra_env)
        if not val.valid:
            continue
        if obs.peak_vram_mib > vram_cap_mib:
            continue
        if track == Track.TRACK_A and (
            val.inferred_track != Track.TRACK_A or obs.max_kld != 0.0
        ):
            continue
        grouped.setdefault(canonical, []).append(obs)

    # Determine reference baseline metrics for normalization
    if BASELINE_KEY in grouped:
        base_obs = grouped[BASELINE_KEY]
        ref_decode = sum(o.decode_tok_s for o in base_obs) / len(base_obs)
        ref_prefill = sum(o.prefill_tok_s for o in base_obs) / len(base_obs)
    elif grouped:
        all_valid = [o for lst in grouped.values() for o in lst]
        ref_decode = sum(o.decode_tok_s for o in all_valid) / len(all_valid)
        ref_prefill = sum(o.prefill_tok_s for o in all_valid) / len(all_valid)
    else:
        ref_decode = 100.0
        ref_prefill = 1000.0

    # Compute empirical utilities for observed combinations
    empirical_utility: dict[tuple[str, ...], float] = {}
    sample_counts: dict[tuple[str, ...], int] = {}
    for combo, obs_list in grouped.items():
        utils = [
            _scalar_utility(
                o.decode_tok_s,
                o.prefill_tok_s,
                o.peak_vram_mib,
                o.max_kld,
                ref_decode,
                ref_prefill,
                vram_cap_mib,
                weights,
            )
            for o in obs_list
        ]
        empirical_utility[combo] = sum(utils) / len(utils)
        sample_counts[combo] = len(obs_list)

    base_utility = empirical_utility.get(BASELINE_KEY, 1.0)
    total_trials = max(1, sum(sample_counts.values()))

    # Choose reference A for ABBA: current best observed leader in this track,
    # falling back to baseline ().
    track_leaders = [
        (u, combo)
        for combo, u in empirical_utility.items()
        if combo != BASELINE_KEY
        and (
            track == Track.TRACK_A
            or matrix.validate(combo).inferred_track == Track.TRACK_B
        )
    ]
    if track_leaders:
        track_leaders.sort(key=lambda item: (-item[0], item[1]))
        reference_baseline = track_leaders[0][1]
    else:
        reference_baseline = BASELINE_KEY

    # Budget-aware exploration scaling: smoothly tapers when budget_remaining == 1
    budget_scale = math.sqrt(min(budget_remaining, 10) / 10.0)
    effective_c = exploration_c * budget_scale

    # Score every valid candidate deterministically
    scored: list[tuple[float, int, int, tuple[str, ...], float, float]] = []
    for combo in candidates:
        n_i = sample_counts.get(combo, 0)
        if n_i > 0:
            est_util = empirical_utility[combo]
        else:
            # Additive gain prior from tested singletons (if any), else baseline
            deltas = []
            for arm in combo:
                single = (arm,)
                if single in empirical_utility:
                    deltas.append(empirical_utility[single] - base_utility)
            if deltas:
                est_util = base_utility + sum(deltas)
            else:
                est_util = base_utility

        # UCB1 exploration bonus; untested arms use denominator 0.5 for finite
        # deterministic ranking that preserves prior utility ordering.
        denom = float(n_i) if n_i > 0 else 0.5
        bonus = effective_c * math.sqrt(math.log(total_trials + 2.0) / denom)
        ucb_score = est_util + bonus
        scored.append((ucb_score, n_i, len(combo), combo, est_util, bonus))

    # Maximize ucb_score; tie-break by fewer samples, smaller stack, lexicographic arms
    scored.sort(key=lambda x: (-round(x[0], 12), x[1], x[2], x[3]))
    best_ucb, best_n, _, best_combo, best_util, best_bonus = scored[0]

    # If the chosen candidate equals the current leader, pair it against baseline ()
    abba_a = BASELINE_KEY if best_combo == reference_baseline else reference_baseline
    abba = build_abba_schedule(abba_a, best_combo, matrix)
    resolved_env = matrix.validate(best_combo).resolved_env

    rationale = (
        f"Selected {'+'.join(best_combo)} ({track.value}) with UCB1={best_ucb:.4f} "
        f"(est_utility={best_util:.4f}, exploration_bonus={best_bonus:.4f}, "
        f"prior_samples={best_n}, budget_remaining={budget_remaining}). "
        f"Paired in sequential ABBA against "
        f"{'+'.join(abba_a) if abba_a else 'baseline'}."
    )

    return Recommendation(
        status="ok",
        track=track,
        candidate_arms=best_combo,
        baseline_arms=abba_a,
        ucb1_score=best_ucb,
        expected_utility=best_util,
        exploration_bonus=best_bonus,
        prior_samples=best_n,
        budget_remaining=budget_remaining,
        resolved_env=resolved_env,
        abba_schedule=abba,
        rationale=rationale,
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
    parser = argparse.ArgumentParser(
        prog="r20_pareto_arm_search",
        description=(
            "Multi-Objective Pareto Frontier & Conflict-Aware Arm Composition "
            "Search Engine for strata-RX7800XT (R8-R20)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # validate
    p_val = sub.add_parser("validate", help="Validate an arm composition.")
    p_val.add_argument("--arms", nargs="*", default=[], help="Arm names to stack.")
    p_val.add_argument(
        "--env", nargs="*", default=[], help="Extra KEY=VALUE env overrides."
    )
    p_val.add_argument(
        "--track",
        choices=["track_a", "track_b"],
        default=None,
        help="Optional track constraint.",
    )

    # enumerate
    p_enum = sub.add_parser("enumerate", help="Enumerate conflict-free compositions.")
    p_enum.add_argument("--max-stack", type=int, default=2)
    p_enum.add_argument(
        "--track", choices=["track_a", "track_b", "all"], default="track_a"
    )

    # frontier
    p_front = sub.add_parser(
        "frontier", help="Extract isolated Track A and Track B Pareto frontiers."
    )
    p_front.add_argument("--observations", type=Path, required=True)
    p_front.add_argument("--vram-cap-mib", type=float, default=SAFE_VRAM_CAP_MIB)
    p_front.add_argument("--track-b-max-kld", type=float, default=None)

    # recommend
    p_rec = sub.add_parser(
        "recommend", help="Recommend next physical RX 7800 XT ABBA experiment."
    )
    p_rec.add_argument("--observations", type=Path, required=True)
    p_rec.add_argument(
        "--track", choices=["track_a", "track_b"], default="track_a"
    )
    p_rec.add_argument("--max-stack", type=int, default=2)
    p_rec.add_argument("--budget-remaining", type=int, default=10)
    p_rec.add_argument("--exploration-c", type=float, default=0.75)
    p_rec.add_argument("--vram-cap-mib", type=float, default=SAFE_VRAM_CAP_MIB)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    matrix = ArmConflictMatrix()

    if args.command == "validate":
        extra_env = _parse_kv_pairs(args.env)
        allowed = Track(args.track) if args.track else None
        res = matrix.validate(args.arms, extra_env=extra_env, allowed_track=allowed)
        payload = {
            "arms": list(res.arms),
            "valid": res.valid,
            "inferred_track": res.inferred_track.value,
            "violations": [asdict(v) for v in res.violations],
            "resolved_env": res.resolved_env,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if res.valid else 2

    if args.command == "enumerate":
        track_filter = None if args.track == "all" else Track(args.track)
        combos = matrix.enumerate_valid_combinations(
            max_stack_size=args.max_stack, track=track_filter
        )
        print(
            json.dumps(
                {
                    "track": args.track,
                    "max_stack": args.max_stack,
                    "count": len(combos),
                    "combinations": [list(c) for c in combos],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "frontier":
        obs = load_observations_file(args.observations)
        report = aggregate_and_extract_frontiers(
            obs,
            matrix=matrix,
            vram_cap_mib=args.vram_cap_mib,
            track_b_max_kld=args.track_b_max_kld,
        )
        print(json.dumps(asdict(report), indent=2, default=str))
        return 0

    if args.command == "recommend":
        obs = load_observations_file(args.observations)
        rec = recommend_next_experiment(
            obs,
            matrix=matrix,
            track=Track(args.track),
            max_stack_size=args.max_stack,
            budget_remaining=args.budget_remaining,
            exploration_c=args.exploration_c,
            vram_cap_mib=args.vram_cap_mib,
        )
        print(json.dumps(asdict(rec), indent=2, default=str))
        return 0

    parser.error(f"Unhandled command: {args.command}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
