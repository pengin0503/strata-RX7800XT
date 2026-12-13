#!/usr/bin/env python3
"""RX 7800 XT First-Boot Automated A/B & 1-Flag-Per-PR Gate Runner (R33-T9).

Operationalizes the Round 30-33 Strata optimization stack for AMD Radeon RX 7800 XT
(gfx1101, 16 GiB VRAM / 14.50 GiB WDDM cap, 32 GB DDR5 0-SSD, 31 JPY/kWh) while
remaining 100% testable hardware-free (--hardware-free / --dry-run --json).

Pure Python standard library only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0.0"
TASK_ID = "R33-T9"
TASK_DATE = "2026-12-09"

# Hardware & Invariant Constants (AMD Radeon RX 7800 XT / gfx1101 / Win11 WDDM)
GPU_NAME = "AMD Radeon RX 7800 XT"
GPU_ARCH = "gfx1101"
VRAM_TOTAL_GIB = 16.0
VRAM_WDDM_CAP_GIB = 14.50
VRAM_WDDM_CAP_MIB = 14848  # 14.50 * 1024 MiB
RAM_TOTAL_GB = 32
RAM_SOFT_CAP_GIB = 24.50
RAM_HARD_CAP_GIB = 25.50
ELECTRICITY_RATE_JPY_PER_KWH = 31.0

# Strict Hard Invariant Thresholds
GOLD_KLD_MAX = 0.001
GOLD_KLD_P999_MAX = 0.15
GOLD_TOP1_MIN = 0.995
VGPR_COUNT_MAX = 120
VGPR_SPILL_MAX = 0
PAGEFILE_MAX = 0.0
IO_READ_MAX = 0.0
T_MEM_MAX_C = 84.0
TDR_COUNT_MAX = 0

# Verdict Thresholds
DEFAULT_PROMOTE_MIN_GAIN_PCT = 0.5
DEFAULT_ROLLBACK_REGRESSION_PCT = -1.0
DEFAULT_TURNS_PER_TASK = 20
DEFAULT_TOKENS_PER_TURN = 512

# Verdict Strings
VERDICT_PROMOTE = "PROMOTE"
VERDICT_HOLD = "HOLD"
VERDICT_ROLLBACK = "ROLLBACK"

# Phase-2 Ladder Tiers (strictly ordered)
TIER_FOUNDATION_ZERO_KLD = "FOUNDATION_ZERO_KLD"
TIER_MALL_SPEC = "MALL_SPEC"
TIER_KV_QUANT = "KV_QUANT"
TIER_RUNTIME_OPTIN = "RUNTIME_OPTIN"

TIER_ORDER: Tuple[str, ...] = (
    TIER_FOUNDATION_ZERO_KLD,
    TIER_MALL_SPEC,
    TIER_KV_QUANT,
    TIER_RUNTIME_OPTIN,
)
TIER_RANK: Dict[str, int] = {tier: idx for idx, tier in enumerate(TIER_ORDER)}

# Forbidden Flags
FORBIDDEN_ENABLED_FLAGS: Tuple[str, ...] = (
    "STRATA_KV_FP8",
    "STRATA_HC_Q8",
    "STRATA_HIP_GRAPH",
)
FORBIDDEN_SET_FLAGS: Tuple[str, ...] = (
    "STRATA_DRIVE_TEMP",
)

# Truthy values for env flags
_TRUTHY_VALUES = {"1", "true", "yes", "on", "enable", "enabled"}


@dataclass(frozen=True)
class LadderStep:
    """Single step in the Phase-2 1-flag-per-PR activation ladder."""

    step_index: int
    flag_id: str
    env_var: str
    round_id: str
    layer: str  # "hip" or "runtime_optin"
    tier: str
    expected_delta_kld: float
    mutex_group: Optional[str] = None
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _build_phase2_ladder() -> Tuple[LadderStep, ...]:
    """Build the canonical Phase-2 1-flag-per-PR activation ladder.

    Ordering invariant:
      1. FOUNDATION_ZERO_KLD (delta_kld == 0.0) first
      2. MALL_SPEC (MALL residency & speculative decoding) second
      3. KV_QUANT (KV cache quantization) third
      4. RUNTIME_OPTIN (Python/Node opt-in flags) last

    Contains all 15 HIP prototypes (9 R31 + 2 R32 + 4 R33) + 2 runtime opt-in flags.
    """
    raw_specs: List[Dict[str, Any]] = [
        # --- Tier 1: FOUNDATION_ZERO_KLD (delta_kld == 0.0) ---
        {
            "flag_id": "W32_SWIZZLE_LDS_GEMV",
            "env_var": "STRATA_W32_SWIZZLE_LDS_GEMV",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "description": "Wave32 bank-conflict-free LDS swizzled GEMV microkernel.",
        },
        {
            "flag_id": "W32_DPP_RMSNORM_FUSED",
            "env_var": "STRATA_W32_DPP_RMSNORM_FUSED",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "description": "Wave32 DPP reduction fused RMSNorm kernel.",
        },
        {
            "flag_id": "W32_SUBWARP_MOE_ROUTER",
            "env_var": "STRATA_W32_SUBWARP_MOE_ROUTER",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "description": "Wave32 sub-warp top-k MoE router dispatch without LDS stalls.",
        },
        {
            "flag_id": "W32_ASYNC_WEIGHT_PREFETCH",
            "env_var": "STRATA_W32_ASYNC_WEIGHT_PREFETCH",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "description": "Double-buffered global-to-VGPR weight prefetch for gfx1101.",
        },
        {
            "flag_id": "GDN_RECURRENCE_MMA_W32",
            "env_var": "STRATA_GDN_RECURRENCE_MMA_W32",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "description": "Wave32 WMMA-assisted GDN linear recurrence update.",
        },
        {
            "flag_id": "W32_PLE_ZERO_COPY_STREAM",
            "env_var": "STRATA_W32_PLE_ZERO_COPY_STREAM",
            "round_id": "R32",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "description": "Pinned DDR5 PLE zero-copy streaming with strict 0-SSD.",
        },
        {
            "flag_id": "W32_FUSED_GATE_PREFETCH",
            "env_var": "STRATA_W32_FUSED_GATE_PREFETCH",
            "round_id": "R33",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "description": "Wave32 fused SiLU gate-up projection with next-tile prefetch.",
        },
        {
            "flag_id": "ZRGDN_RADIX_STATETIER",
            "env_var": "STRATA_ZRGDN_RADIX_STATETIER",
            "round_id": "R33",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "description": "Zero-redundancy GDN radix prefix state tiering across VRAM/RAM.",
        },
        # --- Tier 2: MALL_SPEC (MALL residency & speculative decoding) ---
        {
            "flag_id": "MALL_PINNED_HOT_EXPERTS",
            "env_var": "STRATA_MALL_PINNED_HOT_EXPERTS",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_MALL_SPEC,
            "expected_delta_kld": 0.0,
            "description": "64 MiB MALL residency pinning for hot MoE experts.",
        },
        {
            "flag_id": "MALL_SPEC_DRAFT_TREE",
            "env_var": "STRATA_MALL_SPEC_DRAFT_TREE",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_MALL_SPEC,
            "expected_delta_kld": 0.0,
            "description": "MALL-resident speculative draft tree verification kernel.",
        },
        {
            "flag_id": "MALL_QSA_PHOTON_INDEX",
            "env_var": "STRATA_MALL_QSA_PHOTON_INDEX",
            "round_id": "R32",
            "layer": "hip",
            "tier": TIER_MALL_SPEC,
            "expected_delta_kld": 0.0,
            "description": "MALL-cached QSA Photon int8 sparse attention indexer.",
        },
        {
            "flag_id": "MRCS_COUPLED_SPEC",
            "env_var": "STRATA_MRCS_COUPLED_SPEC",
            "round_id": "R33",
            "layer": "hip",
            "tier": TIER_MALL_SPEC,
            "expected_delta_kld": 0.0,
            "description": "MALL-resident coupled speculative decode and target verification.",
        },
        # --- Tier 3: KV_QUANT (KV cache quantization, mutually exclusive codecs) ---
        {
            "flag_id": "OCTAVE_K3V4",
            "env_var": "STRATA_OCTAVE_K3V4",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_KV_QUANT,
            "expected_delta_kld": 0.0006,
            "mutex_group": "kv_quant_codec",
            "description": "Octave K3/V4 asymmetric KV cache quantization kernel.",
        },
        {
            "flag_id": "TURBOQUANT_POLAR_QJL",
            "env_var": "STRATA_TURBOQUANT_POLAR_QJL",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_KV_QUANT,
            "expected_delta_kld": 0.0005,
            "mutex_group": "kv_quant_codec",
            "description": "TurboQuant Polar + QJL residual KV cache quantization kernel.",
        },
        {
            "flag_id": "SBKV_SPECTRAL_TURBO",
            "env_var": "STRATA_SBKV_SPECTRAL_TURBO",
            "round_id": "R33",
            "layer": "hip",
            "tier": TIER_KV_QUANT,
            "expected_delta_kld": 0.0004,
            "mutex_group": "kv_quant_codec",
            "description": "Spectral-basis KV turbo compression with bounded KLD.",
        },
        # --- Tier 4: RUNTIME_OPTIN (Python / Node opt-in flags) ---
        {
            "flag_id": "STRATA_THINKING_BUDGET_V2",
            "env_var": "STRATA_THINKING_BUDGET_V2",
            "round_id": "R33",
            "layer": "runtime_optin",
            "tier": TIER_RUNTIME_OPTIN,
            "expected_delta_kld": 0.0,
            "description": "Adaptive thinking-token budget controller v2 (Python/Node).",
        },
        {
            "flag_id": "STRATA_EG_STCS",
            "env_var": "STRATA_EG_STCS",
            "round_id": "R33",
            "layer": "runtime_optin",
            "tier": TIER_RUNTIME_OPTIN,
            "expected_delta_kld": 0.0,
            "description": "Entropy-guided speculative token commitment scheduler (Python/Node).",
        },
    ]

    steps: List[LadderStep] = []
    for idx, spec in enumerate(raw_specs, start=1):
        steps.append(
            LadderStep(
                step_index=idx,
                flag_id=spec["flag_id"],
                env_var=spec["env_var"],
                round_id=spec["round_id"],
                layer=spec["layer"],
                tier=spec["tier"],
                expected_delta_kld=float(spec["expected_delta_kld"]),
                mutex_group=spec.get("mutex_group"),
                description=spec.get("description", ""),
            )
        )
    return tuple(steps)


PHASE2_LADDER: Tuple[LadderStep, ...] = _build_phase2_ladder()
STEP_BY_FLAG: Dict[str, LadderStep] = {}
for _step in PHASE2_LADDER:
    STEP_BY_FLAG[_step.flag_id] = _step
    STEP_BY_FLAG[_step.env_var] = _step


@dataclass(frozen=True)
class RunMetrics:
    """Measured or simulated telemetry from a single A/B run on RX 7800 XT."""

    effective_answer_tok_s: float
    avg_power_w: float
    kld: float = 0.0
    kld_p99_9: float = 0.0
    top1: float = 1.0
    vgpr_count: int = 96
    vgpr_spill_count: int = 0
    vram_mib: float = 14100.0
    ram_gib: float = 19.5
    pagefile_mib: float = 0.0
    io_read_mib: float = 0.0
    t_mem_c: float = 76.0
    tdr_count: int = 0
    active_flags: Tuple[str, ...] = field(default_factory=tuple)
    env_vars: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunMetrics":
        raw_flags = data.get("active_flags", ())
        if isinstance(raw_flags, str):
            active_flags = (raw_flags,)
        else:
            active_flags = tuple(str(f) for f in raw_flags)
        raw_env = data.get("env_vars", {})
        env_vars = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, Mapping) else {}
        return cls(
            effective_answer_tok_s=float(data["effective_answer_tok_s"]),
            avg_power_w=float(data["avg_power_w"]),
            kld=float(data.get("kld", 0.0)),
            kld_p99_9=float(data.get("kld_p99_9", 0.0)),
            top1=float(data.get("top1", 1.0)),
            vgpr_count=int(data.get("vgpr_count", 96)),
            vgpr_spill_count=int(data.get("vgpr_spill_count", 0)),
            vram_mib=float(data.get("vram_mib", 14100.0)),
            ram_gib=float(data.get("ram_gib", 19.5)),
            pagefile_mib=float(data.get("pagefile_mib", 0.0)),
            io_read_mib=float(data.get("io_read_mib", 0.0)),
            t_mem_c=float(data.get("t_mem_c", 76.0)),
            tdr_count=int(data.get("tdr_count", 0)),
            active_flags=active_flags,
            env_vars=env_vars,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        out["active_flags"] = list(self.active_flags)
        return out


@dataclass(frozen=True)
class GateViolation:
    """Structured record for a hard or soft gate violation."""

    code: str
    severity: str  # "HARD" or "SOFT"
    message: str
    observed: Any = None
    limit: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class EconomicsReport:
    """Throughput, efficiency (tok/s/W), and electricity cost (JPY/20-turn task)."""

    turns_per_task: int
    tokens_per_turn: int
    electricity_rate_jpy_per_kwh: float
    effective_answer_tok_s_baseline: float
    effective_answer_tok_s_candidate: float
    effective_answer_tok_s_delta: float
    effective_answer_tok_s_delta_pct: float
    tok_per_s_per_w_baseline: float
    tok_per_s_per_w_candidate: float
    tok_per_s_per_w_delta: float
    tok_per_s_per_w_delta_pct: float
    jpy_per_20_turn_task_baseline: float
    jpy_per_20_turn_task_candidate: float
    jpy_per_20_turn_task_delta: float

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ABVerdictReport:
    """Composite A/B gate verdict for a candidate run vs Base_W9 baseline."""

    flag_id: str
    verdict: str
    hard_violations: Tuple[GateViolation, ...]
    soft_violations: Tuple[GateViolation, ...]
    economics: EconomicsReport
    baseline: RunMetrics
    candidate: RunMetrics
    powershell_commands: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flag_id": self.flag_id,
            "verdict": self.verdict,
            "hard_violations": [v.to_dict() for v in self.hard_violations],
            "soft_violations": [v.to_dict() for v in self.soft_violations],
            "economics": self.economics.to_dict(),
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "powershell_commands": dict(self.powershell_commands),
        }


def is_flag_enabled(value: Any) -> bool:
    """Return True if an environment flag value represents an enabled state."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUTHY_VALUES


def collect_active_flag_ids(
    active_flags: Iterable[str],
    env_vars: Mapping[str, str],
) -> List[str]:
    """Normalize active flag identifiers from both active_flags and env_vars."""
    seen: List[str] = []

    def _add(flag_name: str) -> None:
        step = STEP_BY_FLAG.get(flag_name)
        canonical = step.flag_id if step is not None else flag_name
        if canonical not in seen:
            seen.append(canonical)

    for flag in active_flags:
        cleaned = str(flag).strip()
        if cleaned:
            _add(cleaned)

    for key, val in env_vars.items():
        if is_flag_enabled(val):
            cleaned_key = str(key).strip()
            if cleaned_key in STEP_BY_FLAG:
                _add(cleaned_key)

    return seen


def check_forbidden_flags(
    env_vars: Mapping[str, str],
    active_flags: Iterable[str] = (),
) -> List[GateViolation]:
    """Check for prohibited RX 7800 XT Win11 WDDM flags."""
    violations: List[GateViolation] = []
    active_set = {str(f).strip() for f in active_flags}

    for flag in FORBIDDEN_ENABLED_FLAGS:
        env_val = env_vars.get(flag)
        if is_flag_enabled(env_val) or flag in active_set:
            violations.append(
                GateViolation(
                    code="FORBIDDEN_FLAG_ACTIVE",
                    severity="HARD",
                    message=f"Forbidden flag {flag}=1 is active.",
                    observed=env_val if env_val is not None else "active",
                    limit="0 / unset",
                )
            )

    for flag in FORBIDDEN_SET_FLAGS:
        if flag in env_vars and str(env_vars[flag]).strip() != "":
            violations.append(
                GateViolation(
                    code="FORBIDDEN_FLAG_ACTIVE",
                    severity="HARD",
                    message=f"Forbidden flag {flag} must be unset.",
                    observed=env_vars[flag],
                    limit="unset",
                )
            )
        elif flag in active_set:
            violations.append(
                GateViolation(
                    code="FORBIDDEN_FLAG_ACTIVE",
                    severity="HARD",
                    message=f"Forbidden flag {flag} must be unset.",
                    observed="active",
                    limit="unset",
                )
            )

    return violations


def check_mutual_exclusion(
    active_flags: Iterable[str],
    env_vars: Mapping[str, str] = (),  # type: ignore[assignment]
) -> List[GateViolation]:
    """Detect mutually exclusive prototypes simultaneously active."""
    env_map: Mapping[str, str] = env_vars if isinstance(env_vars, Mapping) else {}
    normalized = collect_active_flag_ids(active_flags, env_map)
    groups: Dict[str, List[str]] = {}
    for flag_id in normalized:
        step = STEP_BY_FLAG.get(flag_id)
        if step is not None and step.mutex_group:
            groups.setdefault(step.mutex_group, []).append(step.flag_id)

    violations: List[GateViolation] = []
    for group_name, members in sorted(groups.items()):
        if len(members) > 1:
            violations.append(
                GateViolation(
                    code="MUTUAL_EXCLUSION_CONFLICT",
                    severity="HARD",
                    message=(
                        f"Mutually exclusive flags in group '{group_name}' "
                        f"are simultaneously active: {', '.join(members)}."
                    ),
                    observed=members,
                    limit=f"<= 1 active flag in {group_name}",
                )
            )
    return violations


def validate_ladder_order(ladder: Sequence[LadderStep] = PHASE2_LADDER) -> Tuple[bool, List[str]]:
    """Verify strict Phase-2 1-flag-per-PR ladder ordering invariants."""
    errors: List[str] = []
    seen_flags = set()
    seen_envs = set()
    last_tier_rank = -1

    for expected_idx, step in enumerate(ladder, start=1):
        if step.step_index != expected_idx:
            errors.append(
                f"Step {step.flag_id} has step_index={step.step_index}, expected {expected_idx}."
            )
        if step.flag_id in seen_flags:
            errors.append(f"Duplicate flag_id in ladder: {step.flag_id}.")
        seen_flags.add(step.flag_id)

        if step.env_var in seen_envs:
            errors.append(f"Duplicate env_var in ladder: {step.env_var}.")
        seen_envs.add(step.env_var)

        if step.tier not in TIER_RANK:
            errors.append(f"Unknown tier '{step.tier}' for {step.flag_id}.")
            continue

        rank = TIER_RANK[step.tier]
        if rank < last_tier_rank:
            errors.append(
                f"Ladder order violation: {step.flag_id} (tier {step.tier}) appears after higher tier."
            )
        last_tier_rank = rank

        if step.tier == TIER_FOUNDATION_ZERO_KLD and step.expected_delta_kld != 0.0:
            errors.append(
                f"Foundation step {step.flag_id} must have expected_delta_kld == 0.0, "
                f"got {step.expected_delta_kld}."
            )

    hip_steps = [s for s in ladder if s.layer == "hip"]
    if len(hip_steps) != 15:
        errors.append(f"Expected 15 HIP prototypes in ladder, found {len(hip_steps)}.")

    return (len(errors) == 0, errors)


def compute_economics(
    baseline: RunMetrics,
    candidate: RunMetrics,
    *,
    turns_per_task: int = DEFAULT_TURNS_PER_TASK,
    tokens_per_turn: int = DEFAULT_TOKENS_PER_TURN,
    electricity_rate_jpy_per_kwh: float = ELECTRICITY_RATE_JPY_PER_KWH,
) -> EconomicsReport:
    """Compute effective_answer_tok_s delta, tok/s/W, and JPY/20-turn task."""
    if (
        not math.isfinite(baseline.effective_answer_tok_s)
        or not math.isfinite(candidate.effective_answer_tok_s)
        or baseline.effective_answer_tok_s <= 0
        or candidate.effective_answer_tok_s <= 0
    ):
        raise ValueError("effective_answer_tok_s must be finite and > 0 for baseline and candidate.")
    if (
        not math.isfinite(baseline.avg_power_w)
        or not math.isfinite(candidate.avg_power_w)
        or baseline.avg_power_w <= 0
        or candidate.avg_power_w <= 0
    ):
        raise ValueError("avg_power_w must be finite and > 0 for baseline and candidate.")
    if not math.isfinite(electricity_rate_jpy_per_kwh) or electricity_rate_jpy_per_kwh < 0:
        raise ValueError("electricity_rate_jpy_per_kwh must be finite and >= 0.")

    tok_delta = candidate.effective_answer_tok_s - baseline.effective_answer_tok_s
    tok_delta_pct = (tok_delta / baseline.effective_answer_tok_s) * 100.0

    tsw_base = baseline.effective_answer_tok_s / baseline.avg_power_w
    tsw_cand = candidate.effective_answer_tok_s / candidate.avg_power_w
    tsw_delta = tsw_cand - tsw_base
    tsw_delta_pct = (tsw_delta / tsw_base) * 100.0

    total_tokens = turns_per_task * tokens_per_turn
    base_hours = (total_tokens / baseline.effective_answer_tok_s) / 3600.0
    cand_hours = (total_tokens / candidate.effective_answer_tok_s) / 3600.0

    base_jpy = (baseline.avg_power_w / 1000.0) * base_hours * electricity_rate_jpy_per_kwh
    cand_jpy = (candidate.avg_power_w / 1000.0) * cand_hours * electricity_rate_jpy_per_kwh
    jpy_delta = cand_jpy - base_jpy

    return EconomicsReport(
        turns_per_task=turns_per_task,
        tokens_per_turn=tokens_per_turn,
        electricity_rate_jpy_per_kwh=electricity_rate_jpy_per_kwh,
        effective_answer_tok_s_baseline=round(baseline.effective_answer_tok_s, 4),
        effective_answer_tok_s_candidate=round(candidate.effective_answer_tok_s, 4),
        effective_answer_tok_s_delta=round(tok_delta, 4),
        effective_answer_tok_s_delta_pct=round(tok_delta_pct, 4),
        tok_per_s_per_w_baseline=round(tsw_base, 6),
        tok_per_s_per_w_candidate=round(tsw_cand, 6),
        tok_per_s_per_w_delta=round(tsw_delta, 6),
        tok_per_s_per_w_delta_pct=round(tsw_delta_pct, 4),
        jpy_per_20_turn_task_baseline=round(base_jpy, 6),
        jpy_per_20_turn_task_candidate=round(cand_jpy, 6),
        jpy_per_20_turn_task_delta=round(jpy_delta, 6),
    )


def build_powershell_commands(
    flag_id: str,
    *,
    repo_root: str = r"K:\Strata",
    bench_exe: str = r".\build\bin\strata-bench.exe",
    model_path: str = r"K:\Strata\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf",
    baseline_tag: str = "Base_W9",
) -> Dict[str, str]:
    """Emit exact PowerShell 7 command lines for real RX 7800 XT A/B execution."""
    step = STEP_BY_FLAG.get(flag_id)
    env_var = step.env_var if step is not None else flag_id

    cleanup_prefix = (
        f"Set-Location '{repo_root}'; "
        "$env:STRATA_HIP_GRAPH='0'; "
        "$env:STRATA_KV_FP8='0'; "
        "$env:STRATA_HC_Q8='0'; "
        "Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue; "
        "Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue; "
        "Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue"
    )

    reset_all_flags = "; ".join(f"$env:{s.env_var}='0'" for s in PHASE2_LADDER)

    baseline_cmd = (
        f"pwsh -NoProfile -Command \"{cleanup_prefix}; {reset_all_flags}; "
        f"& '{bench_exe}' --model '{model_path}' --kv k8v4 --ctx 262144 "
        f"--baseline '{baseline_tag}' --telemetry-hwinfo --json-out 'artifacts\\ab_{baseline_tag}.json'\""
    )

    candidate_cmd = (
        f"pwsh -NoProfile -Command \"{cleanup_prefix}; {reset_all_flags}; "
        f"$env:{env_var}='1'; "
        f"& '{bench_exe}' --model '{model_path}' --kv k8v4 --ctx 262144 "
        f"--baseline '{baseline_tag}' --candidate-flag '{env_var}' --telemetry-hwinfo "
        f"--json-out 'artifacts\\ab_{flag_id}.json'\""
    )

    evaluate_cmd = (
        f"pwsh -NoProfile -Command \"Set-Location '{repo_root}'; "
        f"python tools\\rx7800xt_first_boot_ab.py "
        f"--baseline-json 'artifacts\\ab_{baseline_tag}.json' "
        f"--candidate-json 'artifacts\\ab_{flag_id}.json' "
        f"--step '{flag_id}' --json\""
    )

    return {
        "baseline": baseline_cmd,
        "candidate": candidate_cmd,
        "evaluate": evaluate_cmd,
    }


def build_linux_rocm_commands(
    flag_id: str,
    *,
    repo_root: str = "~/Strata",
    bench_exe: str = "./build/bin/strata-bench",
    model_path: str = "~/Strata/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf",
    baseline_tag: str = "Base_W9",
    hip_device: str = "0",
) -> Dict[str, str]:
    """Emit bash command lines for Ubuntu 24.04.5 LTS + ROCm 10.2 RX 7800 XT (gfx1101) A/B runs."""
    step = STEP_BY_FLAG.get(flag_id)
    env_var = step.env_var if step is not None else flag_id
    cleanup_prefix = (
        f"cd {repo_root} && "
        "unset STRATA_DRIVE_TEMP GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION && "
        f"export HIP_VISIBLE_DEVICES={hip_device} STRATA_HIP_GRAPH=0 STRATA_KV_FP8=0 STRATA_HC_Q8=0"
    )
    reset_all_flags = " ".join(f"{s.env_var}=0" for s in PHASE2_LADDER)
    baseline_cmd = (
        f"{cleanup_prefix} && env {reset_all_flags} "
        f"{bench_exe} --model {model_path} --kv k8v4 --ctx 262144 "
        f"--baseline {baseline_tag} --json-out artifacts/ab_{baseline_tag}.json"
    )
    candidate_cmd = (
        f"{cleanup_prefix} && env {reset_all_flags} {env_var}=1 "
        f"{bench_exe} --model {model_path} --kv k8v4 --ctx 262144 "
        f"--baseline {baseline_tag} --candidate-flag {env_var} "
        f"--json-out artifacts/ab_{flag_id}.json"
    )
    evaluate_cmd = (
        f"cd {repo_root} && python3 tools/rx7800xt_first_boot_ab.py "
        f"--baseline-json artifacts/ab_{baseline_tag}.json "
        f"--candidate-json artifacts/ab_{flag_id}.json "
        f"--step {flag_id} --json"
    )
    return {"baseline": baseline_cmd, "candidate": candidate_cmd, "evaluate": evaluate_cmd}


def evaluate_ab_run(
    flag_id: str,
    baseline: RunMetrics,
    candidate: RunMetrics,
    *,
    promote_min_gain_pct: float = DEFAULT_PROMOTE_MIN_GAIN_PCT,
    rollback_regression_pct: float = DEFAULT_ROLLBACK_REGRESSION_PCT,
    turns_per_task: int = DEFAULT_TURNS_PER_TASK,
    tokens_per_turn: int = DEFAULT_TOKENS_PER_TURN,
    electricity_rate_jpy_per_kwh: float = ELECTRICITY_RATE_JPY_PER_KWH,
) -> ABVerdictReport:
    """Evaluate a candidate A/B run against all RX 7800 XT hard/soft invariants."""
    hard_violations: List[GateViolation] = []
    soft_violations: List[GateViolation] = []

    # 0. Non-finite metric safety gate (NaN/Inf must never silently pass thresholds)
    for metric_name, metric_val in (
        ("kld", candidate.kld),
        ("kld_p99_9", candidate.kld_p99_9),
        ("top1", candidate.top1),
        ("vram_mib", candidate.vram_mib),
        ("ram_gib", candidate.ram_gib),
        ("pagefile_mib", candidate.pagefile_mib),
        ("io_read_mib", candidate.io_read_mib),
        ("t_mem_c", candidate.t_mem_c),
    ):
        if not math.isfinite(metric_val):
            hard_violations.append(
                GateViolation(
                    code="NON_FINITE_METRIC",
                    severity="HARD",
                    message=f"Metric {metric_name} is non-finite ({metric_val!r}).",
                    observed=metric_val,
                    limit="finite",
                )
            )

    # 1. Base_W9 Gold KLD gates
    if math.isfinite(candidate.kld) and candidate.kld > GOLD_KLD_MAX:
        hard_violations.append(
            GateViolation(
                code="KLD_GOLD_EXCEEDED",
                severity="HARD",
                message=f"Gold KLD {candidate.kld:.6f} exceeds limit {GOLD_KLD_MAX}.",
                observed=candidate.kld,
                limit=GOLD_KLD_MAX,
            )
        )
    if candidate.kld_p99_9 > GOLD_KLD_P999_MAX:
        hard_violations.append(
            GateViolation(
                code="KLD_P999_EXCEEDED",
                severity="HARD",
                message=f"KLD p99.9 {candidate.kld_p99_9:.4f} exceeds limit {GOLD_KLD_P999_MAX}.",
                observed=candidate.kld_p99_9,
                limit=GOLD_KLD_P999_MAX,
            )
        )
    if candidate.top1 < GOLD_TOP1_MIN:
        hard_violations.append(
            GateViolation(
                code="TOP1_ACCURACY_BELOW_FLOOR",
                severity="HARD",
                message=f"Top-1 agreement {candidate.top1:.4f} below floor {GOLD_TOP1_MIN}.",
                observed=candidate.top1,
                limit=GOLD_TOP1_MIN,
            )
        )

    # 2. gfx1101 Wave32 VGPR gates
    if candidate.vgpr_count > VGPR_COUNT_MAX:
        hard_violations.append(
            GateViolation(
                code="VGPR_COUNT_EXCEEDED",
                severity="HARD",
                message=f"VGPR count {candidate.vgpr_count} exceeds limit {VGPR_COUNT_MAX}.",
                observed=candidate.vgpr_count,
                limit=VGPR_COUNT_MAX,
            )
        )
    if candidate.vgpr_spill_count > VGPR_SPILL_MAX:
        hard_violations.append(
            GateViolation(
                code="VGPR_SPILL_NONZERO",
                severity="HARD",
                message=f"VGPR spill count {candidate.vgpr_spill_count} must be 0.",
                observed=candidate.vgpr_spill_count,
                limit=VGPR_SPILL_MAX,
            )
        )

    # 3. Win11 WDDM VRAM / RAM / 0-SSD gates
    if candidate.vram_mib > VRAM_WDDM_CAP_MIB:
        hard_violations.append(
            GateViolation(
                code="VRAM_CAP_EXCEEDED",
                severity="HARD",
                message=(
                    f"VRAM usage {candidate.vram_mib:.1f} MiB exceeds WDDM cap "
                    f"{VRAM_WDDM_CAP_MIB} MiB ({VRAM_WDDM_CAP_GIB:.2f} GiB)."
                ),
                observed=candidate.vram_mib,
                limit=VRAM_WDDM_CAP_MIB,
            )
        )
    if candidate.ram_gib > RAM_HARD_CAP_GIB:
        hard_violations.append(
            GateViolation(
                code="RAM_HARD_CAP_EXCEEDED",
                severity="HARD",
                message=f"RAM usage {candidate.ram_gib:.2f} GiB exceeds hard cap {RAM_HARD_CAP_GIB:.2f} GiB.",
                observed=candidate.ram_gib,
                limit=RAM_HARD_CAP_GIB,
            )
        )
    elif candidate.ram_gib > RAM_SOFT_CAP_GIB:
        soft_violations.append(
            GateViolation(
                code="RAM_SOFT_CAP_EXCEEDED",
                severity="SOFT",
                message=(
                    f"RAM usage {candidate.ram_gib:.2f} GiB exceeds soft target "
                    f"{RAM_SOFT_CAP_GIB:.2f} GiB (hard cap {RAM_HARD_CAP_GIB:.2f} GiB)."
                ),
                observed=candidate.ram_gib,
                limit=RAM_SOFT_CAP_GIB,
            )
        )

    if candidate.pagefile_mib > PAGEFILE_MAX:
        hard_violations.append(
            GateViolation(
                code="PAGEFILE_NONZERO",
                severity="HARD",
                message=f"Pagefile usage {candidate.pagefile_mib:.2f} MiB violates 0-SSD invariant.",
                observed=candidate.pagefile_mib,
                limit=PAGEFILE_MAX,
            )
        )
    if candidate.io_read_mib > IO_READ_MAX:
        hard_violations.append(
            GateViolation(
                code="IO_READ_NONZERO",
                severity="HARD",
                message=f"Disk IO Read {candidate.io_read_mib:.2f} MiB violates 0-SSD invariant.",
                observed=candidate.io_read_mib,
                limit=IO_READ_MAX,
            )
        )

    # 4. Thermal & TDR stability gates
    if candidate.t_mem_c > T_MEM_MAX_C:
        hard_violations.append(
            GateViolation(
                code="T_MEM_EXCEEDED",
                severity="HARD",
                message=f"Memory junction temperature {candidate.t_mem_c:.1f}°C exceeds {T_MEM_MAX_C:.1f}°C.",
                observed=candidate.t_mem_c,
                limit=T_MEM_MAX_C,
            )
        )
    if candidate.tdr_count > TDR_COUNT_MAX:
        hard_violations.append(
            GateViolation(
                code="TDR_DETECTED",
                severity="HARD",
                message=f"WDDM TDR count {candidate.tdr_count} must be 0.",
                observed=candidate.tdr_count,
                limit=TDR_COUNT_MAX,
            )
        )

    # 5. Forbidden flags & mutual exclusion
    hard_violations.extend(check_forbidden_flags(candidate.env_vars, candidate.active_flags))
    hard_violations.extend(check_mutual_exclusion(candidate.active_flags, candidate.env_vars))

    # 6. Economics & composite verdict
    economics = compute_economics(
        baseline,
        candidate,
        turns_per_task=turns_per_task,
        tokens_per_turn=tokens_per_turn,
        electricity_rate_jpy_per_kwh=electricity_rate_jpy_per_kwh,
    )

    if hard_violations:
        verdict = VERDICT_ROLLBACK
    elif economics.effective_answer_tok_s_delta_pct < rollback_regression_pct:
        hard_violations.append(
            GateViolation(
                code="THROUGHPUT_REGRESSION",
                severity="HARD",
                message=(
                    f"effective_answer_tok_s delta {economics.effective_answer_tok_s_delta_pct:.2f}% "
                    f"regressed below {rollback_regression_pct:.2f}%."
                ),
                observed=economics.effective_answer_tok_s_delta_pct,
                limit=rollback_regression_pct,
            )
        )
        verdict = VERDICT_ROLLBACK
    elif soft_violations or economics.effective_answer_tok_s_delta_pct < promote_min_gain_pct:
        verdict = VERDICT_HOLD
    else:
        verdict = VERDICT_PROMOTE

    return ABVerdictReport(
        flag_id=flag_id,
        verdict=verdict,
        hard_violations=tuple(hard_violations),
        soft_violations=tuple(soft_violations),
        economics=economics,
        baseline=baseline,
        candidate=candidate,
        powershell_commands=build_powershell_commands(flag_id),
    )


def build_hardware_free_simulation(
    target_step: Optional[str] = None,
) -> Dict[str, Any]:
    """Run deterministic hardware-free simulation across the Phase-2 ladder."""
    ladder_valid, ladder_errors = validate_ladder_order(PHASE2_LADDER)
    if target_step:
        if target_step not in STEP_BY_FLAG:
            raise ValueError(f"Unknown ladder step/flag: {target_step}")
        selected_steps = [STEP_BY_FLAG[target_step]]
    else:
        selected_steps = list(PHASE2_LADDER)

    base_metrics = RunMetrics(
        effective_answer_tok_s=48.0,
        avg_power_w=198.0,
        kld=0.0,
        kld_p99_9=0.0,
        top1=1.0,
        vgpr_count=96,
        vgpr_spill_count=0,
        vram_mib=14120.0,
        ram_gib=19.8,
        pagefile_mib=0.0,
        io_read_mib=0.0,
        t_mem_c=76.0,
        tdr_count=0,
        active_flags=(),
        env_vars={"STRATA_HIP_GRAPH": "0", "STRATA_KV_FP8": "0", "STRATA_HC_Q8": "0"},
    )

    ab_results: List[Dict[str, Any]] = []
    step_commands: Dict[str, Dict[str, str]] = {}

    for step in selected_steps:
        # Deterministic per-tier synthetic candidate metrics (clean passing gains)
        if step.tier == TIER_FOUNDATION_ZERO_KLD:
            gain = 1.0 + 0.025 + (step.step_index * 0.002)
            power_w = 196.0
            vram_mib = 14120.0
            kld = 0.0
            p999 = 0.0
            top1 = 1.0
        elif step.tier == TIER_MALL_SPEC:
            gain = 1.0 + 0.065 + ((step.step_index - 8) * 0.005)
            power_w = 199.0
            vram_mib = 14240.0
            kld = 0.0
            p999 = 0.0
            top1 = 1.0
        elif step.tier == TIER_KV_QUANT:
            gain = 1.0 + 0.045
            power_w = 194.0
            vram_mib = 13680.0
            kld = step.expected_delta_kld
            p999 = 0.08
            top1 = 0.998
        else:  # TIER_RUNTIME_OPTIN
            gain = 1.0 + 0.055
            power_w = 192.0
            vram_mib = 14120.0
            kld = 0.0
            p999 = 0.0
            top1 = 1.0

        cand_metrics = RunMetrics(
            effective_answer_tok_s=round(base_metrics.effective_answer_tok_s * gain, 3),
            avg_power_w=power_w,
            kld=kld,
            kld_p99_9=p999,
            top1=top1,
            vgpr_count=108,
            vgpr_spill_count=0,
            vram_mib=vram_mib,
            ram_gib=20.1,
            pagefile_mib=0.0,
            io_read_mib=0.0,
            t_mem_c=77.5,
            tdr_count=0,
            active_flags=(step.flag_id,),
            env_vars={
                "STRATA_HIP_GRAPH": "0",
                "STRATA_KV_FP8": "0",
                "STRATA_HC_Q8": "0",
                step.env_var: "1",
            },
        )
        verdict = evaluate_ab_run(step.flag_id, base_metrics, cand_metrics)
        ab_results.append(verdict.to_dict())
        step_commands[step.flag_id] = verdict.powershell_commands

    hip_by_round: Dict[str, int] = {}
    for s in PHASE2_LADDER:
        if s.layer == "hip":
            hip_by_round[s.round_id] = hip_by_round.get(s.round_id, 0) + 1

    all_promoted = all(r["verdict"] == VERDICT_PROMOTE for r in ab_results)
    status = "PASS" if (ladder_valid and all_promoted) else "FAIL"

    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "task_date": TASK_DATE,
        "mode": "hardware_free",
        "status": status,
        "hardware_target": {
            "gpu": GPU_NAME,
            "arch": GPU_ARCH,
            "vram_total_gib": VRAM_TOTAL_GIB,
            "vram_wddm_cap_gib": VRAM_WDDM_CAP_GIB,
            "vram_wddm_cap_mib": VRAM_WDDM_CAP_MIB,
            "ram_total_gb": RAM_TOTAL_GB,
            "ram_soft_cap_gib": RAM_SOFT_CAP_GIB,
            "ram_hard_cap_gib": RAM_HARD_CAP_GIB,
            "zero_ssd": True,
            "electricity_rate_jpy_per_kwh": ELECTRICITY_RATE_JPY_PER_KWH,
        },
        "invariants": {
            "base_w9_gold_kld_max": GOLD_KLD_MAX,
            "kld_p99_9_max": GOLD_KLD_P999_MAX,
            "top1_min": GOLD_TOP1_MIN,
            "vgpr_count_max": VGPR_COUNT_MAX,
            "vgpr_spill_max": VGPR_SPILL_MAX,
            "vram_cap_mib": VRAM_WDDM_CAP_MIB,
            "ram_soft_cap_gib": RAM_SOFT_CAP_GIB,
            "ram_hard_cap_gib": RAM_HARD_CAP_GIB,
            "pagefile_mib_max": PAGEFILE_MAX,
            "io_read_mib_max": IO_READ_MAX,
            "t_mem_max_c": T_MEM_MAX_C,
            "tdr_count_max": TDR_COUNT_MAX,
            "forbidden_enabled_flags": list(FORBIDDEN_ENABLED_FLAGS),
            "forbidden_set_flags": list(FORBIDDEN_SET_FLAGS),
        },
        "ladder_summary": {
            "valid": ladder_valid,
            "errors": ladder_errors,
            "total_steps": len(PHASE2_LADDER),
            "hip_prototypes": sum(1 for s in PHASE2_LADDER if s.layer == "hip"),
            "hip_by_round": hip_by_round,
            "runtime_optin": sum(1 for s in PHASE2_LADDER if s.layer == "runtime_optin"),
            "tier_order": list(TIER_ORDER),
        },
        "ladder": [s.to_dict() for s in PHASE2_LADDER],
        "ab_results": ab_results,
        "powershell_plan": {
            "baseline_command": build_powershell_commands(selected_steps[0].flag_id)["baseline"],
            "step_commands": step_commands,
        },
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _load_metrics_json(path: Path) -> RunMetrics:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return RunMetrics.from_dict(data)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "RX 7800 XT First-Boot Automated A/B & 1-Flag-Per-PR Gate Runner (R33-T9)."
        )
    )
    parser.add_argument(
        "--hardware-free",
        action="store_true",
        help="Run deterministic hardware-free simulation across the Phase-2 ladder.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry-run mode without invoking real RX 7800 XT binaries.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit structured JSON output to stdout.",
    )
    parser.add_argument(
        "--list-ladder",
        action="store_true",
        help="List all steps in the Phase-2 1-flag-per-PR activation ladder.",
    )
    parser.add_argument(
        "--step",
        type=str,
        default=None,
        help="Target a specific flag_id or env_var from the Phase-2 ladder.",
    )
    parser.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Path to Base_W9 baseline telemetry JSON file.",
    )
    parser.add_argument(
        "--candidate-json",
        type=Path,
        default=None,
        help="Path to candidate run telemetry JSON file.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Atomically write structured JSON output (UTF-8) to this file path.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_ladder:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": TASK_ID,
            "total_steps": len(PHASE2_LADDER),
            "ladder": [s.to_dict() for s in PHASE2_LADDER],
        }
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            for s in PHASE2_LADDER:
                print(
                    f"{s.step_index:2d}. [{s.round_id}] [{s.tier}] "
                    f"{s.flag_id} ({s.env_var}) dKLD={s.expected_delta_kld}"
                )
        return 0

    if (args.baseline_json is None) != (args.candidate_json is None):
        parser.error("Both --baseline-json and --candidate-json must be provided together.")

    if args.baseline_json is not None and args.candidate_json is not None:
        baseline = _load_metrics_json(args.baseline_json)
        candidate = _load_metrics_json(args.candidate_json)
        flag_id = args.step or (candidate.active_flags[0] if candidate.active_flags else "CUSTOM_CANDIDATE")
        report = evaluate_ab_run(flag_id, baseline, candidate)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": TASK_ID,
            "mode": "evaluate",
            "status": "PASS" if report.verdict == VERDICT_PROMOTE else report.verdict,
            "result": report.to_dict(),
        }
        if args.json_out is not None:
            _atomic_write_text(args.json_out, json.dumps(payload, indent=2) + "\n")
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"[{report.verdict}] {report.flag_id}: "
                f"delta={report.economics.effective_answer_tok_s_delta_pct:+.2f}% "
                f"({report.economics.tok_per_s_per_w_candidate:.4f} tok/s/W, "
                f"{report.economics.jpy_per_20_turn_task_candidate:.4f} JPY/20-turn)"
            )
        return 0 if report.verdict != VERDICT_ROLLBACK else 1

    # Default to hardware-free / dry-run simulation
    mode_name = "hardware_free" if args.hardware_free or not args.dry_run else "dry_run"
    result = build_hardware_free_simulation(target_step=args.step)
    result["mode"] = mode_name

    if args.json_out is not None:
        _atomic_write_text(args.json_out, json.dumps(result, indent=2) + "\n")
    if args.emit_json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"RX 7800 XT First-Boot A/B Runner ({TASK_ID}) — mode={mode_name}, "
            f"status={result['status']}, steps={len(result['ab_results'])}/{result['ladder_summary']['total_steps']}"
        )
        for item in result["ab_results"]:
            econ = item["economics"]
            print(
                f"  - {item['flag_id']}: {item['verdict']} "
                f"(+{econ['effective_answer_tok_s_delta_pct']:.2f}% tok/s, "
                f"{econ['tok_per_s_per_w_candidate']:.4f} tok/s/W, "
                f"{econ['jpy_per_20_turn_task_candidate']:.4f} JPY/20-turn)"
            )

    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
