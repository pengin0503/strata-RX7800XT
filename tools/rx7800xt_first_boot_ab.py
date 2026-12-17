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

# Verdict Thresholds & Strings
DEFAULT_PROMOTE_MIN_GAIN_PCT = 0.5
DEFAULT_ROLLBACK_REGRESSION_PCT = -1.0
DEFAULT_REPEATS = 3
DEFAULT_TURNS_PER_TASK = 20
DEFAULT_TOKENS_PER_TURN = 512
DEFAULT_CTX = 262144

# --sprint convenience mode (~10x per-pass token cut + 3x repeat cut for rapid RX 7800 XT runs)
SPRINT_REPEATS = 1
SPRINT_TURNS_PER_TASK = 4
SPRINT_TOKENS_PER_TURN = 256
SPRINT_CTX = 32768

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
FORBIDDEN_ENABLED_FLAGS: Tuple[str, ...] = ("STRATA_KV_FP8", "STRATA_HC_Q8", "STRATA_HIP_GRAPH")
FORBIDDEN_SET_FLAGS: Tuple[str, ...] = ("STRATA_DRIVE_TEMP",)
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on", "enable", "enabled"})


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


# Canonical Phase-2 ladder: 15 HIP prototypes (9 R31 + 2 R32 + 4 R33) + 2 runtime opt-in flags.
# (flag_id, env_var, round_id, layer, tier, expected_delta_kld, mutex_group, description)
_RAW_LADDER_SPECS: Tuple[Tuple[str, str, str, str, str, float, Optional[str], str], ...] = (
    # Tier 1: FOUNDATION_ZERO_KLD (delta_kld == 0.0)
    ("W32_SWIZZLE_LDS_GEMV", "STRATA_W32_SWIZZLE_LDS_GEMV", "R31", "hip", TIER_FOUNDATION_ZERO_KLD, 0.0, None, "Wave32 bank-conflict-free LDS swizzled GEMV microkernel."),
    ("W32_DPP_RMSNORM_FUSED", "STRATA_W32_DPP_RMSNORM_FUSED", "R31", "hip", TIER_FOUNDATION_ZERO_KLD, 0.0, None, "Wave32 DPP reduction fused RMSNorm kernel."),
    ("W32_SUBWARP_MOE_ROUTER", "STRATA_W32_SUBWARP_MOE_ROUTER", "R31", "hip", TIER_FOUNDATION_ZERO_KLD, 0.0, None, "Wave32 sub-warp top-k MoE router dispatch without LDS stalls."),
    ("W32_ASYNC_WEIGHT_PREFETCH", "STRATA_W32_ASYNC_WEIGHT_PREFETCH", "R31", "hip", TIER_FOUNDATION_ZERO_KLD, 0.0, None, "Double-buffered global-to-VGPR weight prefetch for gfx1101."),
    ("GDN_RECURRENCE_MMA_W32", "STRATA_GDN_RECURRENCE_MMA_W32", "R31", "hip", TIER_FOUNDATION_ZERO_KLD, 0.0, None, "Wave32 WMMA-assisted GDN linear recurrence update."),
    ("W32_PLE_ZERO_COPY_STREAM", "STRATA_W32_PLE_ZERO_COPY_STREAM", "R32", "hip", TIER_FOUNDATION_ZERO_KLD, 0.0, None, "Pinned DDR5 PLE zero-copy streaming with strict 0-SSD."),
    ("W32_FUSED_GATE_PREFETCH", "STRATA_W32_FUSED_GATE_PREFETCH", "R33", "hip", TIER_FOUNDATION_ZERO_KLD, 0.0, None, "Wave32 fused SiLU gate-up projection with next-tile prefetch."),
    ("ZRGDN_RADIX_STATETIER", "STRATA_ZRGDN_RADIX_STATETIER", "R33", "hip", TIER_FOUNDATION_ZERO_KLD, 0.0, None, "Zero-redundancy GDN radix prefix state tiering across VRAM/RAM."),
    # Tier 2: MALL_SPEC (MALL residency & speculative decoding)
    ("MALL_PINNED_HOT_EXPERTS", "STRATA_MALL_PINNED_HOT_EXPERTS", "R31", "hip", TIER_MALL_SPEC, 0.0, None, "64 MiB MALL residency pinning for hot MoE experts."),
    ("MALL_SPEC_DRAFT_TREE", "STRATA_MALL_SPEC_DRAFT_TREE", "R31", "hip", TIER_MALL_SPEC, 0.0, None, "MALL-resident speculative draft tree verification kernel."),
    ("MALL_QSA_PHOTON_INDEX", "STRATA_MALL_QSA_PHOTON_INDEX", "R32", "hip", TIER_MALL_SPEC, 0.0, None, "MALL-cached QSA Photon int8 sparse attention indexer."),
    ("MRCS_COUPLED_SPEC", "STRATA_MRCS_COUPLED_SPEC", "R33", "hip", TIER_MALL_SPEC, 0.0, None, "MALL-resident coupled speculative decode and target verification."),
    # Tier 3: KV_QUANT (mutually exclusive codecs)
    ("OCTAVE_K3V4", "STRATA_OCTAVE_K3V4", "R31", "hip", TIER_KV_QUANT, 0.0006, "kv_quant_codec", "Octave K3/V4 asymmetric KV cache quantization kernel."),
    ("TURBOQUANT_POLAR_QJL", "STRATA_TURBOQUANT_POLAR_QJL", "R31", "hip", TIER_KV_QUANT, 0.0005, "kv_quant_codec", "TurboQuant Polar + QJL residual KV cache quantization kernel."),
    ("SBKV_SPECTRAL_TURBO", "STRATA_SBKV_SPECTRAL_TURBO", "R33", "hip", TIER_KV_QUANT, 0.0004, "kv_quant_codec", "Spectral-basis KV turbo compression with bounded KLD."),
    # Tier 4: RUNTIME_OPTIN (Python / Node opt-in flags)
    ("STRATA_THINKING_BUDGET_V2", "STRATA_THINKING_BUDGET_V2", "R33", "runtime_optin", TIER_RUNTIME_OPTIN, 0.0, None, "Adaptive thinking-token budget controller v2 (Python/Node)."),
    ("STRATA_EG_STCS", "STRATA_EG_STCS", "R33", "runtime_optin", TIER_RUNTIME_OPTIN, 0.0, None, "Entropy-guided speculative token commitment scheduler (Python/Node)."),
)

PHASE2_LADDER: Tuple[LadderStep, ...] = tuple(
    LadderStep(idx, *spec) for idx, spec in enumerate(_RAW_LADDER_SPECS, start=1)
)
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
        active_flags = (raw_flags,) if isinstance(raw_flags, str) else tuple(str(f) for f in raw_flags)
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


def collect_active_flag_ids(active_flags: Iterable[str], env_vars: Mapping[str, str]) -> List[str]:
    """Normalize active flag identifiers from both active_flags and env_vars."""
    seen: List[str] = []
    seen_set = set()

    def _add(flag_name: str) -> None:
        step = STEP_BY_FLAG.get(flag_name)
        canonical = step.flag_id if step is not None else flag_name
        if canonical not in seen_set:
            seen_set.add(canonical)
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
            violations.append(GateViolation(
                code="FORBIDDEN_FLAG_ACTIVE", severity="HARD",
                message=f"Forbidden flag {flag}=1 is active.",
                observed=env_val if env_val is not None else "active", limit="0 / unset",
            ))

    for flag in FORBIDDEN_SET_FLAGS:
        if flag in env_vars and str(env_vars[flag]).strip() != "":
            obs = env_vars[flag]
        elif flag in active_set:
            obs = "active"
        else:
            continue
        violations.append(GateViolation(
            code="FORBIDDEN_FLAG_ACTIVE", severity="HARD",
            message=f"Forbidden flag {flag} must be unset.", observed=obs, limit="unset",
        ))
    return violations


def check_mutual_exclusion(
    active_flags: Iterable[str],
    env_vars: Optional[Mapping[str, str]] = None,
) -> List[GateViolation]:
    """Detect mutually exclusive prototypes simultaneously active."""
    env_map: Mapping[str, str] = env_vars if isinstance(env_vars, Mapping) else {}
    groups: Dict[str, List[str]] = {}
    for flag_id in collect_active_flag_ids(active_flags, env_map):
        step = STEP_BY_FLAG.get(flag_id)
        if step is not None and step.mutex_group:
            groups.setdefault(step.mutex_group, []).append(step.flag_id)

    return [
        GateViolation(
            code="MUTUAL_EXCLUSION_CONFLICT", severity="HARD",
            message=f"Mutually exclusive flags in group '{grp}' are simultaneously active: {', '.join(members)}.",
            observed=members, limit=f"<= 1 active flag in {grp}",
        )
        for grp, members in sorted(groups.items())
        if len(members) > 1
    ]


def validate_ladder_order(ladder: Sequence[LadderStep] = PHASE2_LADDER) -> Tuple[bool, List[str]]:
    """Verify strict Phase-2 1-flag-per-PR ladder ordering invariants."""
    errors: List[str] = []
    seen_flags, seen_envs = set(), set()
    last_tier_rank = -1

    for expected_idx, step in enumerate(ladder, start=1):
        if step.step_index != expected_idx:
            errors.append(f"Step {step.flag_id} has step_index={step.step_index}, expected {expected_idx}.")
        if step.flag_id in seen_flags:
            errors.append(f"Duplicate flag_id in ladder: {step.flag_id}.")
        seen_flags.add(step.flag_id)
        if step.env_var in seen_envs:
            errors.append(f"Duplicate env_var in ladder: {step.env_var}.")
        seen_envs.add(step.env_var)

        rank = TIER_RANK.get(step.tier)
        if rank is None:
            errors.append(f"Unknown tier '{step.tier}' for {step.flag_id}.")
            continue
        if rank < last_tier_rank:
            errors.append(f"Ladder order violation: {step.flag_id} (tier {step.tier}) appears after higher tier.")
        last_tier_rank = rank
        if step.tier == TIER_FOUNDATION_ZERO_KLD and step.expected_delta_kld != 0.0:
            errors.append(f"Foundation step {step.flag_id} must have expected_delta_kld == 0.0, got {step.expected_delta_kld}.")

    hip_count = sum(1 for s in ladder if s.layer == "hip")
    if hip_count != 15:
        errors.append(f"Expected 15 HIP prototypes in ladder, found {hip_count}.")
    return (not errors, errors)


def compute_economics(
    baseline: RunMetrics,
    candidate: RunMetrics,
    *,
    turns_per_task: int = DEFAULT_TURNS_PER_TASK,
    tokens_per_turn: int = DEFAULT_TOKENS_PER_TURN,
    electricity_rate_jpy_per_kwh: float = ELECTRICITY_RATE_JPY_PER_KWH,
) -> EconomicsReport:
    """Compute effective_answer_tok_s delta, tok/s/W, and JPY/20-turn task."""
    for name, a, b in (
        ("effective_answer_tok_s", baseline.effective_answer_tok_s, candidate.effective_answer_tok_s),
        ("avg_power_w", baseline.avg_power_w, candidate.avg_power_w),
    ):
        if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
            raise ValueError(f"{name} must be finite and > 0 for baseline and candidate.")
    if not math.isfinite(electricity_rate_jpy_per_kwh) or electricity_rate_jpy_per_kwh < 0:
        raise ValueError("electricity_rate_jpy_per_kwh must be finite and >= 0.")

    tok_delta = candidate.effective_answer_tok_s - baseline.effective_answer_tok_s
    tok_delta_pct = (tok_delta / baseline.effective_answer_tok_s) * 100.0
    tsw_base = baseline.effective_answer_tok_s / baseline.avg_power_w
    tsw_cand = candidate.effective_answer_tok_s / candidate.avg_power_w
    tsw_delta = tsw_cand - tsw_base
    tsw_delta_pct = (tsw_delta / tsw_base) * 100.0

    total_tokens = turns_per_task * tokens_per_turn
    jpy_factor = (total_tokens / 3_600_000.0) * electricity_rate_jpy_per_kwh
    base_jpy = (baseline.avg_power_w / baseline.effective_answer_tok_s) * jpy_factor
    cand_jpy = (candidate.avg_power_w / candidate.effective_answer_tok_s) * jpy_factor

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
        jpy_per_20_turn_task_delta=round(cand_jpy - base_jpy, 6),
    )


def build_powershell_commands(
    flag_id: str,
    *,
    repo_root: str = r"K:\Strata",
    bench_exe: str = r".\build\bin\strata-bench.exe",
    model_path: str = r"K:\Strata\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf",
    baseline_tag: str = "Base_W9",
    sprint: bool = False,
) -> Dict[str, str]:
    """Emit exact PowerShell 7 command lines for real RX 7800 XT A/B execution."""
    step = STEP_BY_FLAG.get(flag_id)
    env_var = step.env_var if step is not None else flag_id
    cleanup = (
        f"Set-Location '{repo_root}'; "
        "$env:STRATA_HIP_GRAPH='0'; $env:STRATA_KV_FP8='0'; $env:STRATA_HC_Q8='0'; "
        "Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue; "
        "Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue; "
        "Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue"
    )
    reset_all = "; ".join(f"$env:{s.env_var}='0'" for s in PHASE2_LADDER)
    ctx_val = SPRINT_CTX if sprint else DEFAULT_CTX
    sprint_flags = (
        f" --repeats {SPRINT_REPEATS} --turns {SPRINT_TURNS_PER_TASK} --max-tokens {SPRINT_TOKENS_PER_TURN}"
        if sprint
        else ""
    )
    common = f"& '{bench_exe}' --model '{model_path}' --kv k8v4 --ctx {ctx_val} --baseline '{baseline_tag}'{sprint_flags}"
    eval_sprint = " --sprint" if sprint else ""
    return {
        "baseline": f"pwsh -NoProfile -Command \"{cleanup}; {reset_all}; {common} --telemetry-hwinfo --json-out 'artifacts\\ab_{baseline_tag}.json'\"",
        "candidate": f"pwsh -NoProfile -Command \"{cleanup}; {reset_all}; $env:{env_var}='1'; {common} --candidate-flag '{env_var}' --telemetry-hwinfo --json-out 'artifacts\\ab_{flag_id}.json'\"",
        "evaluate": f"pwsh -NoProfile -Command \"Set-Location '{repo_root}'; python tools\\rx7800xt_first_boot_ab.py --baseline-json 'artifacts\\ab_{baseline_tag}.json' --candidate-json 'artifacts\\ab_{flag_id}.json' --step '{flag_id}'{eval_sprint} --json\"",
    }


def build_linux_rocm_commands(
    flag_id: str,
    *,
    repo_root: str = "~/Strata",
    bench_exe: str = "./build/bin/strata-bench",
    model_path: str = "~/Strata/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf",
    baseline_tag: str = "Base_W9",
    hip_device: str = "0",
    sprint: bool = False,
) -> Dict[str, str]:
    """Emit bash command lines for Ubuntu 24.04.5 LTS + ROCm 10.2 RX 7800 XT (gfx1101) A/B runs."""
    step = STEP_BY_FLAG.get(flag_id)
    env_var = step.env_var if step is not None else flag_id
    cleanup = (
        f"cd {repo_root} && unset STRATA_DRIVE_TEMP GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION && "
        f"export HIP_VISIBLE_DEVICES={hip_device} STRATA_HIP_GRAPH=0 STRATA_KV_FP8=0 STRATA_HC_Q8=0"
    )
    reset_all = " ".join(f"{s.env_var}=0" for s in PHASE2_LADDER)
    ctx_val = SPRINT_CTX if sprint else DEFAULT_CTX
    sprint_flags = (
        f" --repeats {SPRINT_REPEATS} --turns {SPRINT_TURNS_PER_TASK} --max-tokens {SPRINT_TOKENS_PER_TURN}"
        if sprint
        else ""
    )
    common = f"{bench_exe} --model {model_path} --kv k8v4 --ctx {ctx_val} --baseline {baseline_tag}{sprint_flags}"
    eval_sprint = " --sprint" if sprint else ""
    return {
        "baseline": f"{cleanup} && env {reset_all} {common} --json-out artifacts/ab_{baseline_tag}.json",
        "candidate": f"{cleanup} && env {reset_all} {env_var}=1 {common} --candidate-flag {env_var} --json-out artifacts/ab_{flag_id}.json",
        "evaluate": f"cd {repo_root} && python3 tools/rx7800xt_first_boot_ab.py --baseline-json artifacts/ab_{baseline_tag}.json --candidate-json artifacts/ab_{flag_id}.json --step {flag_id}{eval_sprint} --json",
    }


def evaluate_ab_run(
    flag_id: str,
    baseline: RunMetrics,
    candidate: RunMetrics,
    *,
    promote_min_gain_pct: float = DEFAULT_PROMOTE_MIN_GAIN_PCT,
    rollback_regression_pct: float = DEFAULT_ROLLBACK_REGRESSION_PCT,
    turns_per_task: Optional[int] = None,
    tokens_per_turn: Optional[int] = None,
    electricity_rate_jpy_per_kwh: float = ELECTRICITY_RATE_JPY_PER_KWH,
    sprint: bool = False,
) -> ABVerdictReport:
    """Evaluate a candidate A/B run against all RX 7800 XT hard/soft invariants."""
    hard: List[GateViolation] = []
    soft: List[GateViolation] = []

    def _add(target: List[GateViolation], code: str, sev: str, msg: str, obs: Any, lim: Any) -> None:
        target.append(GateViolation(code=code, severity=sev, message=msg, observed=obs, limit=lim))

    # 0. Non-finite metric safety gate (NaN/Inf must never silently pass thresholds)
    finite_checks = (
        ("kld", candidate.kld), ("kld_p99_9", candidate.kld_p99_9), ("top1", candidate.top1),
        ("vram_mib", candidate.vram_mib), ("ram_gib", candidate.ram_gib),
        ("pagefile_mib", candidate.pagefile_mib), ("io_read_mib", candidate.io_read_mib),
        ("t_mem_c", candidate.t_mem_c),
    )
    for name, val in finite_checks:
        if not math.isfinite(val):
            _add(hard, "NON_FINITE_METRIC", "HARD", f"Metric {name} is non-finite ({val!r}).", val, "finite")

    # 1-4. Threshold gates (only compare finite floats to avoid duplicate violations on Inf)
    upper_gates = (
        ("KLD_GOLD_EXCEEDED", candidate.kld, GOLD_KLD_MAX, f"Gold KLD {candidate.kld:.6f} exceeds limit {GOLD_KLD_MAX}."),
        ("KLD_P999_EXCEEDED", candidate.kld_p99_9, GOLD_KLD_P999_MAX, f"KLD p99.9 {candidate.kld_p99_9:.4f} exceeds limit {GOLD_KLD_P999_MAX}."),
        ("VGPR_COUNT_EXCEEDED", candidate.vgpr_count, VGPR_COUNT_MAX, f"VGPR count {candidate.vgpr_count} exceeds limit {VGPR_COUNT_MAX}."),
        ("VGPR_SPILL_NONZERO", candidate.vgpr_spill_count, VGPR_SPILL_MAX, f"VGPR spill count {candidate.vgpr_spill_count} must be 0."),
        ("VRAM_CAP_EXCEEDED", candidate.vram_mib, VRAM_WDDM_CAP_MIB, f"VRAM usage {candidate.vram_mib:.1f} MiB exceeds WDDM cap {VRAM_WDDM_CAP_MIB} MiB ({VRAM_WDDM_CAP_GIB:.2f} GiB)."),
        ("PAGEFILE_NONZERO", candidate.pagefile_mib, PAGEFILE_MAX, f"Pagefile usage {candidate.pagefile_mib:.2f} MiB violates 0-SSD invariant."),
        ("IO_READ_NONZERO", candidate.io_read_mib, IO_READ_MAX, f"Disk IO Read {candidate.io_read_mib:.2f} MiB violates 0-SSD invariant."),
        ("T_MEM_EXCEEDED", candidate.t_mem_c, T_MEM_MAX_C, f"Memory junction temperature {candidate.t_mem_c:.1f}°C exceeds {T_MEM_MAX_C:.1f}°C."),
        ("TDR_DETECTED", candidate.tdr_count, TDR_COUNT_MAX, f"WDDM TDR count {candidate.tdr_count} must be 0."),
    )
    for code, obs, lim, msg in upper_gates:
        if math.isfinite(obs) and obs > lim:
            _add(hard, code, "HARD", msg, obs, lim)

    if math.isfinite(candidate.top1) and candidate.top1 < GOLD_TOP1_MIN:
        _add(hard, "TOP1_ACCURACY_BELOW_FLOOR", "HARD",
             f"Top-1 agreement {candidate.top1:.4f} below floor {GOLD_TOP1_MIN}.", candidate.top1, GOLD_TOP1_MIN)

    if math.isfinite(candidate.ram_gib):
        if candidate.ram_gib > RAM_HARD_CAP_GIB:
            _add(hard, "RAM_HARD_CAP_EXCEEDED", "HARD",
                 f"RAM usage {candidate.ram_gib:.2f} GiB exceeds hard cap {RAM_HARD_CAP_GIB:.2f} GiB.",
                 candidate.ram_gib, RAM_HARD_CAP_GIB)
        elif candidate.ram_gib > RAM_SOFT_CAP_GIB:
            _add(soft, "RAM_SOFT_CAP_EXCEEDED", "SOFT",
                 f"RAM usage {candidate.ram_gib:.2f} GiB exceeds soft target {RAM_SOFT_CAP_GIB:.2f} GiB (hard cap {RAM_HARD_CAP_GIB:.2f} GiB).",
                 candidate.ram_gib, RAM_SOFT_CAP_GIB)

    # 5. Forbidden flags & mutual exclusion
    hard.extend(check_forbidden_flags(candidate.env_vars, candidate.active_flags))
    hard.extend(check_mutual_exclusion(candidate.active_flags, candidate.env_vars))

    # 6. Economics & composite verdict
    eff_turns = turns_per_task if turns_per_task is not None else (SPRINT_TURNS_PER_TASK if sprint else DEFAULT_TURNS_PER_TASK)
    eff_tokens = tokens_per_turn if tokens_per_turn is not None else (SPRINT_TOKENS_PER_TURN if sprint else DEFAULT_TOKENS_PER_TURN)
    economics = compute_economics(
        baseline, candidate,
        turns_per_task=eff_turns,
        tokens_per_turn=eff_tokens,
        electricity_rate_jpy_per_kwh=electricity_rate_jpy_per_kwh,
    )

    if hard:
        verdict = VERDICT_ROLLBACK
    elif economics.effective_answer_tok_s_delta_pct < rollback_regression_pct:
        _add(hard, "THROUGHPUT_REGRESSION", "HARD",
             f"effective_answer_tok_s delta {economics.effective_answer_tok_s_delta_pct:.2f}% regressed below {rollback_regression_pct:.2f}%.",
             economics.effective_answer_tok_s_delta_pct, rollback_regression_pct)
        verdict = VERDICT_ROLLBACK
    elif soft or economics.effective_answer_tok_s_delta_pct < promote_min_gain_pct:
        verdict = VERDICT_HOLD
    else:
        verdict = VERDICT_PROMOTE

    return ABVerdictReport(
        flag_id=flag_id,
        verdict=verdict,
        hard_violations=tuple(hard),
        soft_violations=tuple(soft),
        economics=economics,
        baseline=baseline,
        candidate=candidate,
        powershell_commands=build_powershell_commands(flag_id, sprint=sprint),
    )


def build_hardware_free_simulation(target_step: Optional[str] = None, *, sprint: bool = False) -> Dict[str, Any]:
    """Run deterministic hardware-free simulation across the Phase-2 ladder."""
    ladder_valid, ladder_errors = validate_ladder_order(PHASE2_LADDER)
    if target_step:
        if target_step not in STEP_BY_FLAG:
            raise ValueError(f"Unknown ladder step/flag: {target_step}")
        selected_steps = [STEP_BY_FLAG[target_step]]
    else:
        selected_steps = list(PHASE2_LADDER)

    base_env = {"STRATA_HIP_GRAPH": "0", "STRATA_KV_FP8": "0", "STRATA_HC_Q8": "0"}
    base_metrics = RunMetrics(
        effective_answer_tok_s=48.0, avg_power_w=198.0, vram_mib=14120.0,
        ram_gib=19.8, env_vars=dict(base_env),
    )

    ab_results: List[Dict[str, Any]] = []
    step_commands: Dict[str, Dict[str, str]] = {}

    for step in selected_steps:
        if step.tier == TIER_FOUNDATION_ZERO_KLD:
            gain, power_w, vram_mib, kld, p999, top1 = 1.025 + step.step_index * 0.002, 196.0, 14120.0, 0.0, 0.0, 1.0
        elif step.tier == TIER_MALL_SPEC:
            gain, power_w, vram_mib, kld, p999, top1 = 1.065 + (step.step_index - 8) * 0.005, 199.0, 14240.0, 0.0, 0.0, 1.0
        elif step.tier == TIER_KV_QUANT:
            gain, power_w, vram_mib, kld, p999, top1 = 1.045, 194.0, 13680.0, step.expected_delta_kld, 0.08, 0.998
        else:
            gain, power_w, vram_mib, kld, p999, top1 = 1.055, 192.0, 14120.0, 0.0, 0.0, 1.0

        cand_metrics = RunMetrics(
            effective_answer_tok_s=round(base_metrics.effective_answer_tok_s * gain, 3),
            avg_power_w=power_w, kld=kld, kld_p99_9=p999, top1=top1,
            vgpr_count=108, vram_mib=vram_mib, ram_gib=20.1, t_mem_c=77.5,
            active_flags=(step.flag_id,), env_vars={**base_env, step.env_var: "1"},
        )
        verdict = evaluate_ab_run(step.flag_id, base_metrics, cand_metrics, sprint=sprint)
        ab_results.append(verdict.to_dict())
        step_commands[step.flag_id] = verdict.powershell_commands

    hip_by_round: Dict[str, int] = {}
    for s in PHASE2_LADDER:
        if s.layer == "hip":
            hip_by_round[s.round_id] = hip_by_round.get(s.round_id, 0) + 1

    status = "PASS" if (ladder_valid and all(r["verdict"] == VERDICT_PROMOTE for r in ab_results)) else "FAIL"
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "task_date": TASK_DATE,
        "mode": "hardware_free",
        "status": status,
        "hardware_target": {
            "gpu": GPU_NAME, "arch": GPU_ARCH, "vram_total_gib": VRAM_TOTAL_GIB,
            "vram_wddm_cap_gib": VRAM_WDDM_CAP_GIB, "vram_wddm_cap_mib": VRAM_WDDM_CAP_MIB,
            "ram_total_gb": RAM_TOTAL_GB, "ram_soft_cap_gib": RAM_SOFT_CAP_GIB,
            "ram_hard_cap_gib": RAM_HARD_CAP_GIB, "zero_ssd": True,
            "electricity_rate_jpy_per_kwh": ELECTRICITY_RATE_JPY_PER_KWH,
        },
        "invariants": {
            "base_w9_gold_kld_max": GOLD_KLD_MAX, "kld_p99_9_max": GOLD_KLD_P999_MAX,
            "top1_min": GOLD_TOP1_MIN, "vgpr_count_max": VGPR_COUNT_MAX,
            "vgpr_spill_max": VGPR_SPILL_MAX, "vram_cap_mib": VRAM_WDDM_CAP_MIB,
            "ram_soft_cap_gib": RAM_SOFT_CAP_GIB, "ram_hard_cap_gib": RAM_HARD_CAP_GIB,
            "pagefile_mib_max": PAGEFILE_MAX, "io_read_mib_max": IO_READ_MAX,
            "t_mem_max_c": T_MEM_MAX_C, "tdr_count_max": TDR_COUNT_MAX,
            "forbidden_enabled_flags": list(FORBIDDEN_ENABLED_FLAGS),
            "forbidden_set_flags": list(FORBIDDEN_SET_FLAGS),
        },
        "ladder_summary": {
            "valid": ladder_valid, "errors": ladder_errors,
            "total_steps": len(PHASE2_LADDER),
            "hip_prototypes": sum(1 for s in PHASE2_LADDER if s.layer == "hip"),
            "hip_by_round": hip_by_round,
            "runtime_optin": sum(1 for s in PHASE2_LADDER if s.layer == "runtime_optin"),
            "tier_order": list(TIER_ORDER),
        },
        "ladder": [s.to_dict() for s in PHASE2_LADDER],
        "ab_results": ab_results,
        "run_budget": {
            "sprint": sprint,
            "repeats": SPRINT_REPEATS if sprint else DEFAULT_REPEATS,
            "turns_per_task": SPRINT_TURNS_PER_TASK if sprint else DEFAULT_TURNS_PER_TASK,
            "tokens_per_turn": SPRINT_TOKENS_PER_TURN if sprint else DEFAULT_TOKENS_PER_TURN,
            "ctx": SPRINT_CTX if sprint else DEFAULT_CTX,
            "total_tokens_per_arm": (
                SPRINT_REPEATS * SPRINT_TURNS_PER_TASK * SPRINT_TOKENS_PER_TURN
                if sprint
                else DEFAULT_REPEATS * DEFAULT_TURNS_PER_TASK * DEFAULT_TOKENS_PER_TURN
            ),
        },
        "powershell_plan": {
            "baseline_command": build_powershell_commands(selected_steps[0].flag_id, sprint=sprint)["baseline"],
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
    return RunMetrics.from_dict(json.loads(path.read_text(encoding="utf-8-sig")))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RX 7800 XT First-Boot Automated A/B & 1-Flag-Per-PR Gate Runner (R33-T9)."
    )
    parser.add_argument("--hardware-free", action="store_true", help="Run deterministic hardware-free simulation across the Phase-2 ladder.")
    parser.add_argument("--dry-run", action="store_true", help="Dry-run mode without invoking real RX 7800 XT binaries.")
    parser.add_argument("--json", action="store_true", dest="emit_json", help="Emit structured JSON output to stdout.")
    parser.add_argument("--list-ladder", action="store_true", help="List all steps in the Phase-2 1-flag-per-PR activation ladder.")
    parser.add_argument("--step", type=str, default=None, help="Target a specific flag_id or env_var from the Phase-2 ladder.")
    parser.add_argument("--baseline-json", type=Path, default=None, help="Path to Base_W9 baseline telemetry JSON file.")
    parser.add_argument("--candidate-json", type=Path, default=None, help="Path to candidate run telemetry JSON file.")
    parser.add_argument("--json-out", type=Path, default=None, help="Atomically write structured JSON output (UTF-8) to this file path.")
    parser.add_argument("--sprint", action="store_true", help="Rapid physical RX 7800 XT verification mode (~10x per-pass token cut, repeats=1, turns=4, max-tokens=256).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    def _write_json(payload: Dict[str, Any]) -> None:
        if args.json_out is not None:
            _atomic_write_text(args.json_out, json.dumps(payload, indent=2) + "\n")

    if args.list_ladder:
        payload = {
            "schema_version": SCHEMA_VERSION, "task_id": TASK_ID,
            "total_steps": len(PHASE2_LADDER), "ladder": [s.to_dict() for s in PHASE2_LADDER],
        }
        _write_json(payload)
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            for s in PHASE2_LADDER:
                print(f"{s.step_index:2d}. [{s.round_id}] [{s.tier}] {s.flag_id} ({s.env_var}) dKLD={s.expected_delta_kld}")
        return 0

    if (args.baseline_json is None) != (args.candidate_json is None):
        parser.error("Both --baseline-json and --candidate-json must be provided together.")

    if args.baseline_json is not None and args.candidate_json is not None:
        baseline, candidate = _load_metrics_json(args.baseline_json), _load_metrics_json(args.candidate_json)
        flag_id = args.step or (candidate.active_flags[0] if candidate.active_flags else "CUSTOM_CANDIDATE")
        report = evaluate_ab_run(flag_id, baseline, candidate, sprint=args.sprint)
        payload = {
            "schema_version": SCHEMA_VERSION, "task_id": TASK_ID, "mode": "evaluate",
            "status": "PASS" if report.verdict == VERDICT_PROMOTE else report.verdict,
            "result": report.to_dict(),
        }
        _write_json(payload)
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            e = report.economics
            print(f"[{report.verdict}] {report.flag_id}: delta={e.effective_answer_tok_s_delta_pct:+.2f}% ({e.tok_per_s_per_w_candidate:.4f} tok/s/W, {e.jpy_per_20_turn_task_candidate:.4f} JPY/20-turn)")
        return 0 if report.verdict != VERDICT_ROLLBACK else 1

    mode_name = "hardware_free" if args.hardware_free or not args.dry_run else "dry_run"
    result = build_hardware_free_simulation(target_step=args.step, sprint=args.sprint)
    result["mode"] = mode_name
    _write_json(result)
    if args.emit_json:
        print(json.dumps(result, indent=2))
    else:
        print(f"RX 7800 XT First-Boot A/B Runner ({TASK_ID}) — mode={mode_name}, status={result['status']}, steps={len(result['ab_results'])}/{result['ladder_summary']['total_steps']}")
        for item in result["ab_results"]:
            e = item["economics"]
            print(f"  - {item['flag_id']}: {item['verdict']} (+{e['effective_answer_tok_s_delta_pct']:.2f}% tok/s, {e['tok_per_s_per_w_candidate']:.4f} tok/s/W, {e['jpy_per_20_turn_task_candidate']:.4f} JPY/20-turn)")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
