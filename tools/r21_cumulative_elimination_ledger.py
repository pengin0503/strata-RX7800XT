#!/usr/bin/env python3
"""R21 Lane 10: Cumulative Elimination Ledger & Unified R20+R21 Roofline Audit.

Aggregates all 20 optimization lanes (R20 L01-L10 + R21 L01-L10) into ONE
non-double-counted RX 7800 XT Roofline budget, strictly separating GDDR6 DRAM
bytes, LDS bytes, FLOPs, and kernel launches, isolating Track A (Delta-KLD=0.0)
from Track B co-design, and auditing C/C++/HIP directories for hard invariants.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

RAW_GDDR6_BW_GBS: float = 624.0
EMP_GDDR6_BW_GBS: float = 540.0
RAW_FP16_TFLOPS: float = 74.6
EMP_FP16_TFLOPS: float = 56.0
MALL_SIZE_MIB: float = 64.0
VRAM_HEADLESS_CAP_MIB: float = 15872.0

R8_BASELINE_T1_MB: float = 2540.90
R18_BASELINE_T1_MB: float = 2223.90
TRACK_A_TARGET_CEILING_MB: float = 1650.00


class Track(str, Enum):
    TRACK_A = "A"
    TRACK_B = "B"


class Regime(str, Enum):
    T1 = "T1"
    T3 = "T3"
    PREFILL_8K = "PREFILL_8K"
    DECODE_32K = "DECODE_32K"


class ResourceDomain(str, Enum):
    GDDR_DRAM = "GDDR_DRAM"
    LDS = "LDS"
    FLOPS = "FLOPS"
    LAUNCH_BOUNDARY = "LAUNCH_BOUNDARY"
    GOVERNANCE = "GOVERNANCE"


@dataclass(frozen=True)
class RegimeBaseline:
    regime: Regime
    r8_dram_mb_per_tok: float
    r18_dram_mb_per_tok: float
    r18_dram_pools_mb: Dict[str, float]
    r18_lds_mb_per_tok: float
    r18_gflops_per_tok: float
    r18_launches_per_tok: int
    target_tok_s: float


@dataclass(frozen=True)
class LaneContribution:
    lane_id: str
    wave: str
    lane_number: int
    name: str
    track: Track
    max_delta_kld: float
    pillars: Tuple[int, ...]
    primary_domain: ResourceDomain
    budget_pool: str
    claim_key: str
    dram_delta_mb: Dict[Regime, float]
    lds_delta_mb: Dict[Regime, float]
    gflops_delta: Dict[Regime, float]
    launch_delta: Dict[Regime, int]
    default_off: bool = True
    notes: str = ""


_T1_POOLS = {
    "gdn_weights": 641.14,
    "target_head_q6k": 425.57,
    "routed_moe_weights": 378.40,
    "hc_weights_q8": 359.33,
    "qsa_static_weights": 201.72,
    "shared_expert_weights": 133.86,
    "activations_state_overhead": 83.88,
}

REGIME_BASELINES: Dict[Regime, RegimeBaseline] = {
    Regime.T1: RegimeBaseline(
        Regime.T1, R8_BASELINE_T1_MB, R18_BASELINE_T1_MB, dict(_T1_POOLS),
        12.40, 6.20, 520, 260.0,
    ),
    Regime.T3: RegimeBaseline(
        Regime.T3, 1153.83, 1034.21,
        {
            "gdn_weights": 241.94, "target_head_q6k": 160.59, "routed_moe_weights": 214.19,
            "hc_weights_q8": 135.60, "qsa_static_weights": 76.12, "shared_expert_weights": 50.51,
            "activations_state_overhead": 35.26, "spec_draft_overhead": 120.00,
        },
        14.80, 8.40, 245, 1000.0,
    ),
    Regime.PREFILL_8K: RegimeBaseline(
        Regime.PREFILL_8K, 72.40, 64.80,
        {
            "gdn_weights": 4.20, "target_head_q6k": 0.50, "routed_moe_weights": 18.60,
            "hc_weights_q8": 2.40, "qsa_static_weights": 1.60, "shared_expert_weights": 1.10,
            "activations_state_overhead": 12.90, "prefill_8k_pipeline": 23.50,
        },
        4.20, 6.20, 180, 12000.0,
    ),
    Regime.DECODE_32K: RegimeBaseline(
        Regime.DECODE_32K, 3211.99, 2894.99,
        {**_T1_POOLS, "qsa_kv_32k": 671.09},
        16.80, 6.85, 540, 300.0,
    ),
}


def _zero_float_map() -> Dict[Regime, float]:
    return {r: 0.0 for r in Regime}


def _zero_int_map() -> Dict[Regime, int]:
    return {r: 0 for r in Regime}


def _float_map(
    t1: float = 0.0, t3: float = 0.0, prefill_8k: float = 0.0, decode_32k: float = 0.0,
) -> Dict[Regime, float]:
    return {Regime.T1: t1, Regime.T3: t3, Regime.PREFILL_8K: prefill_8k, Regime.DECODE_32K: decode_32k}


def _int_map(
    t1: int = 0, t3: int = 0, prefill_8k: int = 0, decode_32k: int = 0,
) -> Dict[Regime, int]:
    return {Regime.T1: t1, Regime.T3: t3, Regime.PREFILL_8K: prefill_8k, Regime.DECODE_32K: decode_32k}


def _lane(
    lane_id: str,
    wave: str,
    lane_number: int,
    name: str,
    pillars: Tuple[int, ...],
    primary_domain: ResourceDomain,
    budget_pool: str,
    claim_key: str,
    notes: str,
    *,
    track: Track = Track.TRACK_A,
    max_delta_kld: float = 0.0,
    dram: Optional[Tuple[float, float, float, float]] = None,
    lds: Optional[Tuple[float, float, float, float]] = None,
    gflops: Optional[Tuple[float, float, float, float]] = None,
    launches: Optional[Tuple[int, int, int, int]] = None,
) -> LaneContribution:
    return LaneContribution(
        lane_id=lane_id, wave=wave, lane_number=lane_number, name=name,
        track=track, max_delta_kld=max_delta_kld, pillars=pillars,
        primary_domain=primary_domain, budget_pool=budget_pool, claim_key=claim_key,
        dram_delta_mb=_float_map(*dram) if dram else _zero_float_map(),
        lds_delta_mb=_float_map(*lds) if lds else _zero_float_map(),
        gflops_delta=_float_map(*gflops) if gflops else _zero_float_map(),
        launch_delta=_int_map(*launches) if launches else _zero_int_map(),
        notes=notes,
    )


ALL_20_LANES: Tuple[LaneContribution, ...] = (
    # ---- R20 Wave (L01-L10) ----
    _lane("R20_L01", "R20", 1, "GDN 30-Layer Compact Q8_0 Decode Slab",
          (1, 3, 7), ResourceDomain.GDDR_DRAM, "gdn_weights", "gdn_weights:compact_q8_decode",
          "Exact 15/32 (46.875%) BF16->Q8_0 decode read cut; bit-exact FP16*int8->BF16 RNE.",
          dram=(-300.53, -113.41, -1.97, -300.53)),
    _lane("R20_L02", "R20", 2, "Two-Level Hierarchical Cauchy-Schwarz Q6_K Output Head Pruner",
          (4, 7), ResourceDomain.GDDR_DRAM, "target_head_q6k", "target_head_q6k:cauchy_schwarz_exact_prune",
          "Exact greedy argmax pruning (50% conservative Q6_K row skip); 4,852 B norm table.",
          dram=(-208.59, -78.71, 0.0, -208.59), lds=(0.005, 0.005, 0.0, 0.005), gflops=(-0.51, -0.19, 0.0, -0.51)),
    _lane("R20_L03", "R20", 3, "Exact Cross-Row MoE Expert Deduplication & Double-Buffered Async DMA",
          (1, 2, 8), ResourceDomain.GDDR_DRAM, "routed_moe_weights", "routed_moe_weights:cross_row_dedup_t3",
          "Bit-identical CSR dedup for T>=2 windows + 2-stage async H2D cold-expert ring.",
          dram=(0.0, -42.84, -3.72, 0.0)),
    _lane("R20_L04", "R20", 4, "MoE Shared Expert + Routed Combine + Residual Add Epilogue Fusion",
          (2, 8), ResourceDomain.LAUNCH_BOUNDARY, "activations_state_overhead",
          "activations_state_overhead:moe_shared_epilogue_fusion",
          "Collapses 120->40 kernels/tok across 40L (-80 barriers, -2.50 MiB activation roundtrips).",
          dram=(-2.62, -2.62, -2.10, -2.62), launches=(-80, -30, -40, -80)),
    _lane("R20_L05", "R20", 5, "Prefill vs Decode VRAM Lifetime & Arena Separation Planner",
          (1, 3), ResourceDomain.GOVERNANCE, "vram_residency_arena", "governance:vram_arena_lifetime_split",
          "Zero duplicate BF16; 4-16 MiB scoped prefill tile; 0-SSD spill <= 15,872 MiB."),
    _lane("R20_L06", "R20", 6, "Adaptive Speculative Horizon & Confidence-Gated Draft Engine",
          (4,), ResourceDomain.GDDR_DRAM, "spec_draft_overhead", "spec_draft_overhead:adaptive_horizon_cutoff",
          "Track B opt-in: dynamic T in {1,2,3,4,6} + confidence cutoff skips wasted draft reads.",
          track=Track.TRACK_B, max_delta_kld=0.002,
          dram=(0.0, -68.40, 0.0, 0.0), gflops=(0.0, -1.10, 0.0, 0.0), launches=(0, -22, 0, 0)),
    _lane("R20_L07", "R20", 7, "Long-Context QSA 2-Tier KV Hot-Window & INT8 Cold Compression",
          (1, 4, 7), ResourceDomain.GDDR_DRAM, "qsa_kv_32k", "qsa_kv_32k:two_tier_int8_cold_kv",
          "Track B opt-in: 45 MiB MALL-resident hot window + 64p INT8 cold tier at 32K+.",
          track=Track.TRACK_B, max_delta_kld=0.005,
          dram=(0.0, 0.0, 0.0, -579.34), gflops=(0.0, 0.0, 0.0, -0.42)),
    _lane("R20_L08", "R20", 8, "Sub-Second Physical ABBA Receipt & Invariant Verifier",
          (7,), ResourceDomain.GOVERNANCE, "governance_audit", "governance:abba_receipt_verifier",
          "Hard-invariant promotion gate (<5 ms) with exact Mann-Whitney U verification."),
    _lane("R20_L09", "R20", 9, "Data-Driven Roofline Counter Inverter & Dead-End Micro-Tuning Detector",
          (6, 7), ResourceDomain.GOVERNANCE, "governance_audit", "governance:roofline_counter_inverter",
          "Inverts T1/T3/Prefill tok/s targets into hard empirical GDDR6 byte ceilings."),
    _lane("R20_L10", "R20", 10, "Multi-Objective Pareto Frontier & Conflict-Aware Arm Composition Search",
          (9,), ResourceDomain.GOVERNANCE, "governance_audit", "governance:pareto_arm_search",
          "Enforces mutual-exclusion conflict matrix and Pareto frontier selection."),
    # ---- R21 Wave (L01-L10) ----
    _lane("R21_L01", "R21", 1, "QSA 10-Layer Compact Q8_0 Static Weight Decode Slab",
          (1, 3), ResourceDomain.GDDR_DRAM, "qsa_static_weights", "qsa_static_weights:compact_q8_decode",
          "Exact 15/32 BF16->Q8_0 decode slab for 10 QSA layers (disjoint from R20_L01 GDN).",
          dram=(-94.56, -35.68, -0.75, -94.56)),
    _lane("R21_L02", "R21", 2, "MoE Shared Expert 40-Layer Compact Q8_0 Decode Slab",
          (1, 3), ResourceDomain.GDDR_DRAM, "shared_expert_weights", "shared_expert_weights:compact_q8_decode",
          "Exact 15/32 BF16->Q8_0 decode slab for 40L Shared Experts (disjoint from R20_L04 epilogue).",
          dram=(-62.75, -23.68, -0.52, -62.75)),
    _lane("R21_L03", "R21", 3, "GDN Recurrent State In-Place Wave32 Fused Update & Conv1D Fusion",
          (2, 8), ResourceDomain.GDDR_DRAM, "activations_state_overhead",
          "activations_state_overhead:gdn_state_inplace_fusion",
          "Eliminates intermediate GDN recurrent state & Conv1D DRAM staging across 30 layers.",
          dram=(-24.80, -10.20, -4.60, -24.80), lds=(0.064, 0.064, 0.128, 0.064), launches=(-60, -25, -30, -60)),
    _lane("R21_L04", "R21", 4, "HC + RMSNorm + QKV-Gate Persistent Kernel Boundary Elimination",
          (2, 8), ResourceDomain.LAUNCH_BOUNDARY, "activations_state_overhead",
          "activations_state_overhead:hc_rmsnorm_qkv_fusion",
          "Fuses 40L RMSNorm and HC-down projection boundaries into Wave32 register chain.",
          dram=(-12.40, -5.10, -3.40, -12.40), lds=(0.032, 0.032, 0.064, 0.032), launches=(-80, -30, -40, -80)),
    _lane("R21_L05", "R21", 5, "MALL-Pinned Hot-Expert L2 Residency & Wave32 Coalesced Gather",
          (1, 2), ResourceDomain.GDDR_DRAM, "routed_moe_weights", "routed_moe_weights:mall_hot_expert_residency",
          "Conservative 10% 64 MiB MALL hit credit on residual non-deduped hot routed experts.",
          dram=(-37.84, -17.14, -1.49, -37.84), launches=(-40, -15, -10, -40)),
    _lane("R21_L06", "R21", 6, "Prefill 8K Tiled hipBLASLt WMMA Schedule & Scoped Q8 Unpack Pipeline",
          (3, 5), ResourceDomain.FLOPS, "prefill_8k_pipeline", "prefill_8k_pipeline:tiled_wmma_scoped_unpack",
          "Strictly Prefill-only pipeline; eliminates redundant BF16 staging & redundant prefill ops.",
          dram=(0.0, 0.0, -16.40, 0.0), lds=(0.0, 0.0, 0.256, 0.0),
          gflops=(0.0, 0.0, -1.55, 0.0), launches=(0, 0, -45, 0)),
    _lane("R21_L07", "R21", 7, "Track B: Dynamic-Bitwidth Q4_K Cold Routed MoE Expert Co-Design",
          (4,), ResourceDomain.GDDR_DRAM, "routed_moe_weights", "routed_moe_weights:track_b_q4k_cold_experts",
          "Track B opt-in: applied strictly to post-Track-A residual routed MoE weights.",
          track=Track.TRACK_B, max_delta_kld=0.006, dram=(-119.20, -53.97, -4.69, -119.20)),
    _lane("R21_L08", "R21", 8, "Track B: Speculative Sub-Vocab Output Head Shortlist Co-Design",
          (4,), ResourceDomain.GDDR_DRAM, "target_head_q6k", "target_head_q6k:track_b_subvocab_shortlist",
          "Track B opt-in: applied strictly to post-Track-A residual Q6_K output head.",
          track=Track.TRACK_B, max_delta_kld=0.004,
          dram=(-65.09, -24.56, 0.0, -65.09), gflops=(-0.18, -0.07, 0.0, -0.18)),
    _lane("R21_L09", "R21", 9, "Linux HIP Graph Capture & Persistent Command-Queue Launch Compaction",
          (8,), ResourceDomain.LAUNCH_BOUNDARY, "launch_overhead", "launch_overhead:hip_graph_linux_compaction",
          "STRATA_HIP_GRAPH=1 capture compacts host launch boundaries without claiming DRAM cuts.",
          launches=(-140, -65, -10, -140)),
    _lane("R21_L10", "R21", 10, "Cumulative Elimination Ledger & Unified R20+R21 Roofline Audit",
          (5, 6, 9), ResourceDomain.GOVERNANCE, "governance_audit", "governance:r21_cumulative_elimination_ledger",
          "Master non-double-counted ledger, Roofline ceiling calculator, and invariant auditor."),
)


@dataclass(frozen=True)
class RooflineSnapshot:
    label: str
    regime: str
    dram_mb_per_tok: float
    lds_mb_per_tok: float
    gflops_per_tok: float
    launches_per_tok: int
    raw_dram_ceiling_tok_s: float
    emp_dram_ceiling_tok_s: float
    raw_compute_ceiling_tok_s: float
    emp_compute_ceiling_tok_s: float
    raw_roofline_tok_s: float
    emp_roofline_tok_s: float
    bottleneck: str
    max_delta_kld: float
    pool_residuals_mb: Dict[str, float]


def _validate_lanes_core(
    lanes: Sequence[LaneContribution], expected_count: int, wave_label: str
) -> List[str]:
    errors: List[str] = []
    if len(lanes) != expected_count:
        errors.append(f"Expected exactly {expected_count} lanes ({wave_label}), found {len(lanes)}.")

    seen_lane_ids, seen_claim_keys = set(), set()
    for lane in lanes:
        if lane.lane_id in seen_lane_ids:
            errors.append(f"Duplicate lane_id: {lane.lane_id}")
        seen_lane_ids.add(lane.lane_id)
        if lane.claim_key in seen_claim_keys:
            errors.append(f"Double-counted claim_key: {lane.claim_key} ({lane.lane_id})")
        seen_claim_keys.add(lane.claim_key)

        if lane.track == Track.TRACK_A and lane.max_delta_kld != 0.0:
            errors.append(f"Track A lane {lane.lane_id} violates Delta-KLD == 0.0 (got {lane.max_delta_kld}).")
        if lane.track == Track.TRACK_B and lane.max_delta_kld <= 0.0:
            errors.append(f"Track B lane {lane.lane_id} must declare bounded max_delta_kld > 0.0.")
        for regime, delta in lane.dram_delta_mb.items():
            if delta > 0.0:
                errors.append(f"Lane {lane.lane_id} has positive DRAM delta {delta} in {regime.value}.")

    for regime, base in REGIME_BASELINES.items():
        pool_sum = round(sum(base.r18_dram_pools_mb.values()), 2)
        if abs(pool_sum - base.r18_dram_mb_per_tok) > 0.02:
            errors.append(f"Regime {regime.value} pool sum ({pool_sum}) != R18 baseline ({base.r18_dram_mb_per_tok}).")
        residuals = dict(base.r18_dram_pools_mb)
        for lane in lanes:
            delta = lane.dram_delta_mb.get(regime, 0.0)
            if delta == 0.0:
                continue
            if lane.budget_pool not in residuals:
                errors.append(
                    f"Lane {lane.lane_id} claims DRAM delta {delta} on unknown pool "
                    f"'{lane.budget_pool}' in {regime.value}."
                )
                continue
            residuals[lane.budget_pool] = round(residuals[lane.budget_pool] + delta, 4)
            if residuals[lane.budget_pool] < 0.0:
                errors.append(
                    f"Pool '{lane.budget_pool}' over-eliminated in {regime.value} "
                    f"after {lane.lane_id}: {residuals[lane.budget_pool]} MB."
                )
    return errors


def validate_ledger_integrity(lanes: Sequence[LaneContribution] = ALL_20_LANES) -> List[str]:
    """Verify strict non-double-counting and Track A/B isolation invariants."""
    return _validate_lanes_core(lanes, 20, "R20+R21")


def compute_roofline_snapshot(
    label: str,
    regime: Regime,
    lanes: Sequence[LaneContribution],
    raw_bw_gbs: float = RAW_GDDR6_BW_GBS,
    emp_bw_gbs: float = EMP_GDDR6_BW_GBS,
    override_dram_mb: Optional[float] = None,
) -> RooflineSnapshot:
    """Compute a strictly separated Roofline snapshot for a regime and lane set."""
    base = REGIME_BASELINES[regime]
    residuals = dict(base.r18_dram_pools_mb)
    dram_delta = lds_delta = gflops_delta = max_kld = 0.0
    launch_delta = 0

    for lane in lanes:
        d_dram = lane.dram_delta_mb.get(regime, 0.0)
        dram_delta += d_dram
        if d_dram != 0.0 and lane.budget_pool in residuals:
            residuals[lane.budget_pool] = round(residuals[lane.budget_pool] + d_dram, 2)
        lds_delta += lane.lds_delta_mb.get(regime, 0.0)
        gflops_delta += lane.gflops_delta.get(regime, 0.0)
        launch_delta += lane.launch_delta.get(regime, 0)
        max_kld = max(max_kld, lane.max_delta_kld)

    dram_mb = round(override_dram_mb if override_dram_mb is not None else base.r18_dram_mb_per_tok + dram_delta, 2)
    lds_mb = round(max(0.0, base.r18_lds_mb_per_tok + lds_delta), 3)
    gflops = round(max(0.1, base.r18_gflops_per_tok + gflops_delta), 3)
    launches = max(1, base.r18_launches_per_tok + launch_delta)

    raw_dram_tok_s = (raw_bw_gbs * 1000.0) / dram_mb
    emp_dram_tok_s = (emp_bw_gbs * 1000.0) / dram_mb
    raw_comp_tok_s = (RAW_FP16_TFLOPS * 1000.0) / gflops
    emp_comp_tok_s = (EMP_FP16_TFLOPS * 1000.0) / gflops

    return RooflineSnapshot(
        label=label, regime=regime.value,
        dram_mb_per_tok=dram_mb, lds_mb_per_tok=lds_mb, gflops_per_tok=gflops, launches_per_tok=launches,
        raw_dram_ceiling_tok_s=round(raw_dram_tok_s, 2),
        emp_dram_ceiling_tok_s=round(emp_dram_tok_s, 2),
        raw_compute_ceiling_tok_s=round(raw_comp_tok_s, 2),
        emp_compute_ceiling_tok_s=round(emp_comp_tok_s, 2),
        raw_roofline_tok_s=round(min(raw_dram_tok_s, raw_comp_tok_s), 2),
        emp_roofline_tok_s=round(min(emp_dram_tok_s, emp_comp_tok_s), 2),
        bottleneck="GDDR6_BW" if raw_dram_tok_s <= raw_comp_tok_s else "FP16_COMPUTE",
        max_delta_kld=round(max_kld, 4),
        pool_residuals_mb=residuals,
    )


def compute_regime_progression(
    regime: Regime,
    lanes: Sequence[LaneContribution] = ALL_20_LANES,
    raw_bw_gbs: float = RAW_GDDR6_BW_GBS,
    emp_bw_gbs: float = EMP_GDDR6_BW_GBS,
) -> Dict[str, RooflineSnapshot]:
    """Compute R8 -> R18 -> R20 Track A -> R20+R21 Track A -> R20+R21 Track A+B."""
    base = REGIME_BASELINES[regime]
    stages = (
        ("R8_BASELINE", "R8 Baseline", [], base.r8_dram_mb_per_tok),
        ("R18_BASELINE", "R18 Baseline", [], None),
        ("R20_TRACK_A", "R20 Track A (Delta-KLD=0.0)", [l for l in lanes if l.wave == "R20" and l.track == Track.TRACK_A], None),
        ("R20_R21_TRACK_A", "R20+R21 Track A (Delta-KLD=0.0)", [l for l in lanes if l.track == Track.TRACK_A], None),
        ("R20_R21_TRACK_AB", "R20+R21 Track A+B (Co-Design)", list(lanes), None),
    )
    return {
        key: compute_roofline_snapshot(
            label, regime, subset, raw_bw_gbs=raw_bw_gbs, emp_bw_gbs=emp_bw_gbs, override_dram_mb=ovr
        )
        for key, label, subset, ovr in stages
    }


CPP_HEADER_EXTS = {".h", ".hpp", ".hh", ".cuh"}
CPP_SOURCE_EXTS = {".h", ".hpp", ".hh", ".cuh", ".c", ".cc", ".cpp", ".cu", ".hip"}

FORBIDDEN_ENV_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("FORBIDDEN_STATIC_CONST_GETENV", re.compile(r"\bstatic\s+const\b[^;\n]*\b(?:std::)?getenv\s*\(")),
    ("FORBIDDEN_RAW_ATOI_GETENV", re.compile(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\(")),
    ("FORBIDDEN_GPU_MAX_HW_QUEUES", re.compile(r"\bGPU_MAX_HW_QUEUES\b")),
)
UNCHECKED_DPP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("UNCHECKED_DPP_BOUND_CTRL_FALSE", re.compile(r"\bbound_ctrl\s*[:=]\s*(?:false|0)\b", re.IGNORECASE)),
    ("UNCHECKED_DPP_BUILTIN_FALSE", re.compile(r"__builtin_amdgcn_mov_dpp\s*\([^;\n]*,\s*(?:false|0)\s*\)", re.IGNORECASE)),
)
AUDIT_ANCHOR_RE = re.compile(r"getenv|GPU_MAX_HW_QUEUES|bound_ctrl|__builtin_amdgcn_mov_dpp", re.IGNORECASE)
CPP_LEXER_SPECIAL_RE = re.compile(r"""[/"']""")
PRAGMA_ONCE_RE = re.compile(r"^\s*#\s*pragma\s+once\b", re.MULTILINE)


@dataclass(frozen=True)
class AuditViolation:
    rule_id: str
    file_path: str
    line: int
    snippet: str


@dataclass(frozen=True)
class DirectoryAuditReport:
    target_dir: str
    scanned_files: int
    checked_headers: int
    forbidden_env_count: int
    unchecked_dpp_count: int
    missing_pragma_once_count: int
    passed: bool
    violations: Tuple[AuditViolation, ...] = field(default_factory=tuple)


def _strip_cpp_comments_preserve_lines(source: str) -> str:
    """Replace C/C++ comments with spaces while preserving line numbers."""
    result: List[str] = []
    i, n = 0, len(source)
    state = "code"  # "code" | "line" | "block" | '"' | "'"

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if state == "line":
            if ch == "\n":
                state = "code"
                result.append("\n")
            else:
                result.append(" ")
            i += 1
        elif state == "block":
            if ch == "*" and nxt == "/":
                state = "code"
                result.append("  ")
                i += 2
            else:
                result.append("\n" if ch == "\n" else " ")
                i += 1
        elif state in ('"', "'"):
            result.append(ch)
            if ch == "\\" and i + 1 < n:
                result.append(nxt)
                i += 2
            else:
                if ch == state:
                    state = "code"
                i += 1
        else:
            special = CPP_LEXER_SPECIAL_RE.search(source, i)
            if special is None:
                result.append(source[i:])
                break
            if special.start() > i:
                result.append(source[i:special.start()])
                i = special.start()
                continue
            if ch == "/" and nxt in ("/", "*"):
                state = "line" if nxt == "/" else "block"
                result.append("  ")
                i += 2
            elif ch in ('"', "'"):
                state = ch
                result.append(ch)
                i += 1
            else:
                result.append(ch)
                i += 1

    return "".join(result)


def audit_directory(target_dir: str | Path) -> DirectoryAuditReport:
    """Audit a directory tree for RX 7800 XT hard invariants."""
    root = Path(target_dir)
    if not root.exists():
        raise FileNotFoundError(f"Audit target directory does not exist: {root}")

    violations: List[AuditViolation] = []
    scanned_files = checked_headers = forbidden_env_count = unchecked_dpp_count = missing_pragma_once_count = 0

    for path in sorted(root.rglob("*")):
        ext = path.suffix.lower()
        if ext not in CPP_SOURCE_EXTS or not path.is_file():
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in path.parts):
            continue

        scanned_files += 1
        try:
            raw_text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        cleaned = _strip_cpp_comments_preserve_lines(raw_text)
        rel_path = str(path.relative_to(root))

        if ext in CPP_HEADER_EXTS:
            checked_headers += 1
            if not PRAGMA_ONCE_RE.search(cleaned):
                missing_pragma_once_count += 1
                violations.append(AuditViolation("MISSING_PRAGMA_ONCE", rel_path, 1, "Header missing `#pragma once` directive"))

        for idx, line_text in enumerate(cleaned.splitlines(), start=1):
            if not AUDIT_ANCHOR_RE.search(line_text):
                continue
            snippet = line_text.strip()[:120]
            for rule_id, pattern in FORBIDDEN_ENV_PATTERNS:
                if pattern.search(line_text):
                    forbidden_env_count += 1
                    violations.append(AuditViolation(rule_id, rel_path, idx, snippet))
            for rule_id, pattern in UNCHECKED_DPP_PATTERNS:
                if pattern.search(line_text):
                    unchecked_dpp_count += 1
                    violations.append(AuditViolation(rule_id, rel_path, idx, snippet))

    return DirectoryAuditReport(
        str(root), scanned_files, checked_headers, forbidden_env_count,
        unchecked_dpp_count, missing_pragma_once_count, not violations, tuple(violations),
    )


def _format_summary_core(
    header: str,
    target_line: str,
    lanes: Sequence[LaneContribution],
    regimes: Sequence[Regime],
    stage_keys: Sequence[str],
    stage_width: int,
    prog_fn: Callable[..., Dict[str, RooflineSnapshot]],
    raw_bw_gbs: float,
    emp_bw_gbs: float,
    audit_report: Optional[DirectoryAuditReport],
) -> str:
    track_a = sum(1 for l in lanes if l.track == Track.TRACK_A)
    track_b = sum(1 for l in lanes if l.track == Track.TRACK_B)
    lines: List[str] = [
        header,
        target_line,
        f"Cataloged Lanes: {len(lanes)} (Track A Exact: {track_a}, Track B Co-Design: {track_b})",
        "",
    ]
    for regime in regimes:
        prog = prog_fn(regime, raw_bw_gbs=raw_bw_gbs, emp_bw_gbs=emp_bw_gbs)
        lines.append(f"[{regime.value}] Roofline Progression (Target: {REGIME_BASELINES[regime].target_tok_s:.0f} tok/s)")
        lines.append(
            f"  {'Stage':<{stage_width}} {'DRAM MB/t':>10} {'LDS MB/t':>9} {'GFLOP/t':>8} "
            f"{'Launch':>7} {'Raw tok/s':>10} {'Emp tok/s':>10} {'Bound':<12}"
        )
        for key in stage_keys:
            s = prog[key]
            lines.append(
                f"  {s.label:<{stage_width}} {s.dram_mb_per_tok:>10.2f} {s.lds_mb_per_tok:>9.3f} "
                f"{s.gflops_per_tok:>8.2f} {s.launches_per_tok:>7d} "
                f"{s.raw_roofline_tok_s:>10.2f} {s.emp_roofline_tok_s:>10.2f} {s.bottleneck:<12}"
            )
        lines.append("")

    if audit_report is not None:
        status = "PASS" if audit_report.passed else "FAIL"
        lines.append(f"[Directory Invariant Audit] {status} -> {audit_report.target_dir}")
        lines.append(
            f"  Scanned C/C++/HIP files: {audit_report.scanned_files} | "
            f"Headers checked: {audit_report.checked_headers} | "
            f"Forbidden env: {audit_report.forbidden_env_count} | "
            f"Unchecked DPP: {audit_report.unchecked_dpp_count} | "
            f"Missing #pragma once: {audit_report.missing_pragma_once_count}"
        )
        for v in audit_report.violations[:20]:
            lines.append(f"  - [{v.rule_id}] {v.file_path}:{v.line}: {v.snippet}")
    return "\n".join(lines)


def _build_json_payload_core(
    lanes: Sequence[LaneContribution],
    validate_fn: Callable[[Sequence[LaneContribution]], List[str]],
    prog_fn: Callable[..., Dict[str, RooflineSnapshot]],
    hardware: Dict[str, object],
    regimes: Sequence[Regime],
    raw_bw_gbs: float,
    emp_bw_gbs: float,
    audit_report: Optional[DirectoryAuditReport],
) -> Dict[str, object]:
    integrity_errors = validate_fn(lanes)
    regimes_out = {
        r.value: {k: asdict(v) for k, v in prog_fn(r, raw_bw_gbs=raw_bw_gbs, emp_bw_gbs=emp_bw_gbs).items()}
        for r in regimes
    }
    lanes_out = [
        {
            "lane_id": l.lane_id, "wave": l.wave, "lane_number": l.lane_number, "name": l.name,
            "track": l.track.value, "max_delta_kld": l.max_delta_kld, "pillars": list(l.pillars),
            "primary_domain": l.primary_domain.value, "budget_pool": l.budget_pool, "claim_key": l.claim_key,
            "dram_delta_mb": {r.value: v for r, v in l.dram_delta_mb.items()},
            "lds_delta_mb": {r.value: v for r, v in l.lds_delta_mb.items()},
            "gflops_delta": {r.value: v for r, v in l.gflops_delta.items()},
            "launch_delta": {r.value: v for r, v in l.launch_delta.items()},
            "default_off": l.default_off, "notes": l.notes,
        }
        for l in lanes
    ]
    payload: Dict[str, object] = {
        "hardware": hardware,
        "integrity_passed": not integrity_errors,
        "integrity_errors": integrity_errors,
        "lane_count": len(lanes),
        "lanes": lanes_out,
        "regimes": regimes_out,
    }
    if audit_report is not None:
        payload["directory_audit"] = {
            **asdict(audit_report),
            "violations": [asdict(v) for v in audit_report.violations],
        }
    return payload


def _parse_ledger_args(
    description: str, lane_count: int, argv: Optional[Sequence[str]] = None, *, include_emp_bw: bool = False
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--summary", action="store_true", help=f"Print human-readable {lane_count}-lane Roofline summary.")
    parser.add_argument("--json", action="store_true", help="Emit full machine-readable JSON ledger.")
    parser.add_argument("--regime", choices=["ALL", "T1", "T3", "PREFILL_8K", "DECODE_32K"], default="ALL",
                        help="Select inference regime (default: ALL).")
    parser.add_argument("--bandwidth-gbs", type=float, default=RAW_GDDR6_BW_GBS,
                        help=f"Override raw GDDR6 bandwidth in GB/s (default: {RAW_GDDR6_BW_GBS}).")
    if include_emp_bw:
        parser.add_argument("--emp-bandwidth-gbs", type=float, default=EMP_GDDR6_BW_GBS,
                            help=f"Override empirical GDDR6 bandwidth in GB/s (default: {EMP_GDDR6_BW_GBS}).")
    parser.add_argument("--audit-dir", type=str, default=None,
                        help="Audit target directory for hard invariants (env, DPP, #pragma once).")
    parser.add_argument("--verify-invariants", action="store_true",
                        help="Verify internal ledger invariants and exit non-zero on failure.")
    return parser.parse_args(argv)


def _run_ledger_cli(
    args: argparse.Namespace,
    lanes: Sequence[LaneContribution],
    validate_fn: Callable[[Sequence[LaneContribution]], List[str]],
    json_fn: Callable[..., Dict[str, object]],
    summary_fn: Callable[..., str],
    emp_bw_gbs: float = EMP_GDDR6_BW_GBS,
) -> int:
    regimes = list(Regime) if args.regime == "ALL" else [Regime(args.regime)]
    integrity_errors = validate_fn(lanes)
    if integrity_errors:
        for err in integrity_errors:
            print(f"[LEDGER ERROR] {err}", file=sys.stderr)
        return 1

    audit_report = audit_directory(args.audit_dir) if args.audit_dir is not None else None
    kwargs = {"raw_bw_gbs": args.bandwidth_gbs, "emp_bw_gbs": emp_bw_gbs, "audit_report": audit_report}
    if args.json:
        print(json.dumps(json_fn(regimes, **kwargs), indent=2))
    else:
        print(summary_fn(regimes, **kwargs))
    return 2 if (audit_report is not None and not audit_report.passed) else 0


def format_summary(
    regimes: Sequence[Regime],
    raw_bw_gbs: float = RAW_GDDR6_BW_GBS,
    emp_bw_gbs: float = EMP_GDDR6_BW_GBS,
    audit_report: Optional[DirectoryAuditReport] = None,
) -> str:
    """Format a human-readable Roofline & 20-lane cumulative ledger summary."""
    return _format_summary_core(
        "=== R21 Lane 10: Cumulative Elimination Ledger & Unified R20+R21 Roofline Audit ===",
        f"Target: RX 7800 XT (gfx1101) | Raw GDDR6: {raw_bw_gbs:.1f} GB/s | "
        f"Emp GDDR6: {emp_bw_gbs:.1f} GB/s | FP16: {RAW_FP16_TFLOPS:.1f} TFLOP/s",
        ALL_20_LANES, regimes,
        ("R8_BASELINE", "R18_BASELINE", "R20_TRACK_A", "R20_R21_TRACK_A", "R20_R21_TRACK_AB"),
        34, compute_regime_progression, raw_bw_gbs, emp_bw_gbs, audit_report,
    )


def build_json_payload(
    regimes: Sequence[Regime],
    raw_bw_gbs: float = RAW_GDDR6_BW_GBS,
    emp_bw_gbs: float = EMP_GDDR6_BW_GBS,
    audit_report: Optional[DirectoryAuditReport] = None,
) -> Dict[str, object]:
    """Serialize full 20-lane ledger, Roofline progression, and audit report."""
    hardware: Dict[str, object] = {
        "gpu": "AMD Radeon RX 7800 XT (gfx1101)", "rocm": "10.2",
        "raw_gddr6_bw_gbs": raw_bw_gbs, "emp_gddr6_bw_gbs": emp_bw_gbs,
        "raw_fp16_tflops": RAW_FP16_TFLOPS, "emp_fp16_tflops": EMP_FP16_TFLOPS,
        "mall_mib": MALL_SIZE_MIB, "headless_cap_mib": VRAM_HEADLESS_CAP_MIB,
    }
    return _build_json_payload_core(
        ALL_20_LANES, validate_ledger_integrity, compute_regime_progression,
        hardware, regimes, raw_bw_gbs, emp_bw_gbs, audit_report,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return _parse_ledger_args("R21 Lane 10 Cumulative Elimination Ledger & Roofline Auditor.", 20, argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _run_ledger_cli(parse_args(argv), ALL_20_LANES, validate_ledger_integrity, build_json_payload, format_summary)


if __name__ == "__main__":
    raise SystemExit(main())
