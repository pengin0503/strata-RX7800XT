#!/usr/bin/env python3
"""R22 Lane 10: Cumulative Elimination Ledger & Unified R20+R21+R22 Roofline Audit.

Zero-dependency Python 3.10+ CLI tool for `pengin0503/strata-RX7800XT`
(`rx7800xt-opt`, AMD Radeon RX 7800 XT gfx1101, 60 CUs, 64 MiB MALL,
624 GB/s raw / 540 GB/s empirical sustained GDDR6, ROCm 10.2).

Extends the verified R20+R21 cumulative baseline (20 lanes) with R22 Lanes 01-10
(30 lanes total) into ONE non-double-counted RX 7800 XT Roofline budget:
  - Preserves every verified R8 / R18 / R20 / R20+R21 anchor unchanged.
  - Strictly separates GDDR6 DRAM bytes, LDS bytes, FLOPs, and kernel launches.
  - Strictly isolates Track A (`Delta-KLD = 0.0`) from Track B co-design.
  - Enforces non-negative component pool residuals, unique claim keys, and
    monotonic non-increasing DRAM bytes across waves.
  - Computes explicit theoretical raw (624 GB/s) and empirical sustained (540 GB/s)
    RX 7800 XT tok/s ceilings across T1, T3, 8K Prefill, and 32K Decode.
  - Audits any target directory for hard invariants:
      * 0 forbidden env patterns (`static const ... getenv`, raw `atoi(getenv)`,
        `GPU_MAX_HW_QUEUES`)
      * 0 unchecked DPP patterns (`bound_ctrl=false` / `bound_ctrl:0` /
        unchecked `__builtin_amdgcn_mov_dpp`)
      * All C++ headers contain `#pragma once`
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Hardware & Baseline Constants (RX 7800 XT gfx1101, ROCm 10.2)
# ---------------------------------------------------------------------------

RAW_GDDR6_BW_GBS: float = 624.0
EMP_GDDR6_BW_GBS: float = 540.0
RAW_FP16_TFLOPS: float = 74.6
EMP_FP16_TFLOPS: float = 56.0
COMPUTE_UNITS: int = 60
MALL_SIZE_MIB: float = 64.0
VRAM_HEADLESS_CAP_MIB: float = 15872.0

# Baseline effective GDDR6 DRAM MB/token (decimal MB = 1e6 B so MB / (GB/s) = ms)
R8_BASELINE_T1_MB: float = 2540.90
R18_BASELINE_T1_MB: float = 2223.90
TRACK_A_TARGET_CEILING_MB: float = 1650.00


class Track(str, Enum):
    """Strict isolation between bit-exact Track A and co-design Track B."""

    TRACK_A = "A"
    TRACK_B = "B"


class Regime(str, Enum):
    """Evaluated inference regimes on RX 7800 XT."""

    T1 = "T1"
    T3 = "T3"
    PREFILL_8K = "PREFILL_8K"
    DECODE_32K = "DECODE_32K"


class ResourceDomain(str, Enum):
    """Orthogonal hardware resource domains that must never be conflated."""

    GDDR_DRAM = "GDDR_DRAM"
    LDS = "LDS"
    FLOPS = "FLOPS"
    LAUNCH_BOUNDARY = "LAUNCH_BOUNDARY"
    GOVERNANCE = "GOVERNANCE"


@dataclass(frozen=True)
class RegimeBaseline:
    """Per-regime R8 and R18 baseline budgets with disjoint GDDR6 pools."""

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
    """Non-overlapping per-lane budget contribution across orthogonal domains.

    All `dram_delta_mb` values are <= 0.0 (reductions in MB/token).
    Each lane owns a specific `budget_pool` and unique `claim_key` so two lanes
    cannot double-count the same byte reduction in the same regime.
    """

    lane_id: str
    wave: str  # "R20", "R21", or "R22"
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


# ---------------------------------------------------------------------------
# Regime Baselines (Swift-Qwen4-35B-A3B on RX 7800 XT gfx1101)
# Verified R8/R18 anchors — DO NOT ALTER
# ---------------------------------------------------------------------------

REGIME_BASELINES: Dict[Regime, RegimeBaseline] = {
    Regime.T1: RegimeBaseline(
        regime=Regime.T1,
        r8_dram_mb_per_tok=R8_BASELINE_T1_MB,  # 2,540.90 MB/tok
        r18_dram_mb_per_tok=R18_BASELINE_T1_MB,  # 2,223.90 MB/tok (-317.00 HC Q8)
        r18_dram_pools_mb={
            "gdn_weights": 641.14,
            "target_head_q6k": 425.57,
            "routed_moe_weights": 378.40,
            "hc_weights_q8": 359.33,
            "qsa_static_weights": 201.72,
            "shared_expert_weights": 133.86,
            "activations_state_overhead": 83.88,
        },
        r18_lds_mb_per_tok=12.40,
        r18_gflops_per_tok=6.20,
        r18_launches_per_tok=520,
        target_tok_s=260.0,
    ),
    Regime.T3: RegimeBaseline(
        regime=Regime.T3,
        # Speculative T=3 effective per committed token (amortized trunk + draft overhead)
        r8_dram_mb_per_tok=1153.83,
        r18_dram_mb_per_tok=1034.21,
        r18_dram_pools_mb={
            "gdn_weights": 241.94,
            "target_head_q6k": 160.59,
            "routed_moe_weights": 214.19,
            "hc_weights_q8": 135.60,
            "qsa_static_weights": 76.12,
            "shared_expert_weights": 50.51,
            "activations_state_overhead": 35.26,
            "spec_draft_overhead": 120.00,
        },
        r18_lds_mb_per_tok=14.80,
        r18_gflops_per_tok=8.40,
        r18_launches_per_tok=245,
        target_tok_s=1000.0,
    ),
    Regime.PREFILL_8K: RegimeBaseline(
        regime=Regime.PREFILL_8K,
        # 8K chunked prefill: weights heavily amortized across 8,192 tokens;
        # dominated by activation/KV/staging traffic and FP16 WMMA compute.
        r8_dram_mb_per_tok=72.40,
        r18_dram_mb_per_tok=64.80,
        r18_dram_pools_mb={
            "gdn_weights": 4.20,
            "target_head_q6k": 0.50,
            "routed_moe_weights": 18.60,
            "hc_weights_q8": 2.40,
            "qsa_static_weights": 1.60,
            "shared_expert_weights": 1.10,
            "activations_state_overhead": 12.90,
            "prefill_8k_pipeline": 23.50,
        },
        r18_lds_mb_per_tok=4.20,
        r18_gflops_per_tok=6.20,
        r18_launches_per_tok=180,
        target_tok_s=12000.0,
    ),
    Regime.DECODE_32K: RegimeBaseline(
        regime=Regime.DECODE_32K,
        # 32K decode = T1 trunk + dense FP16 10-layer QSA KV (640 MiB = 671.09 MB/tok)
        r8_dram_mb_per_tok=3211.99,
        r18_dram_mb_per_tok=2894.99,
        r18_dram_pools_mb={
            "gdn_weights": 641.14,
            "target_head_q6k": 425.57,
            "routed_moe_weights": 378.40,
            "hc_weights_q8": 359.33,
            "qsa_static_weights": 201.72,
            "shared_expert_weights": 133.86,
            "activations_state_overhead": 83.88,
            "qsa_kv_32k": 671.09,
        },
        r18_lds_mb_per_tok=16.80,
        r18_gflops_per_tok=6.85,
        r18_launches_per_tok=540,
        target_tok_s=300.0,
    ),
}


def _zero_float_map() -> Dict[Regime, float]:
    return {r: 0.0 for r in Regime}


def _zero_int_map() -> Dict[Regime, int]:
    return {r: 0 for r in Regime}


def _float_map(
    t1: float = 0.0,
    t3: float = 0.0,
    prefill_8k: float = 0.0,
    decode_32k: float = 0.0,
) -> Dict[Regime, float]:
    return {
        Regime.T1: t1,
        Regime.T3: t3,
        Regime.PREFILL_8K: prefill_8k,
        Regime.DECODE_32K: decode_32k,
    }


def _int_map(
    t1: int = 0,
    t3: int = 0,
    prefill_8k: int = 0,
    decode_32k: int = 0,
) -> Dict[Regime, int]:
    return {
        Regime.T1: t1,
        Regime.T3: t3,
        Regime.PREFILL_8K: prefill_8k,
        Regime.DECODE_32K: decode_32k,
    }


# ---------------------------------------------------------------------------
# All 30 Lanes: R20 L01-L10 + R21 L01-L10 (Verified Anchors) + R22 L01-L10
# ---------------------------------------------------------------------------

R20_R21_LANES: Tuple[LaneContribution, ...] = (
    # ---- R20 Wave (L01-L10) ----
    LaneContribution(
        lane_id="R20_L01",
        wave="R20",
        lane_number=1,
        name="GDN 30-Layer Compact Q8_0 Decode Slab",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(1, 3, 7),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="gdn_weights",
        claim_key="gdn_weights:compact_q8_decode",
        dram_delta_mb=_float_map(
            t1=-300.53,
            t3=-113.41,
            prefill_8k=-1.97,
            decode_32k=-300.53,
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Exact 15/32 (46.875%) BF16->Q8_0 decode read cut; bit-exact FP16*int8->BF16 RNE.",
    ),
    LaneContribution(
        lane_id="R20_L02",
        wave="R20",
        lane_number=2,
        name="Two-Level Hierarchical Cauchy-Schwarz Q6_K Output Head Pruner",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(4, 7),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="target_head_q6k",
        claim_key="target_head_q6k:cauchy_schwarz_exact_prune",
        dram_delta_mb=_float_map(
            t1=-208.59,
            t3=-78.71,
            prefill_8k=0.0,
            decode_32k=-208.59,
        ),
        lds_delta_mb=_float_map(t1=0.005, t3=0.005, prefill_8k=0.0, decode_32k=0.005),
        gflops_delta=_float_map(t1=-0.51, t3=-0.19, prefill_8k=0.0, decode_32k=-0.51),
        launch_delta=_zero_int_map(),
        notes="Exact greedy argmax pruning (50% conservative Q6_K row skip); 4,852 B norm table.",
    ),
    LaneContribution(
        lane_id="R20_L03",
        wave="R20",
        lane_number=3,
        name="Exact Cross-Row MoE Expert Deduplication & Double-Buffered Async DMA",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(1, 2, 8),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="routed_moe_weights",
        claim_key="routed_moe_weights:cross_row_dedup_t3",
        dram_delta_mb=_float_map(
            t1=0.0,
            t3=-42.84,
            prefill_8k=-3.72,
            decode_32k=0.0,
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Bit-identical CSR dedup for T>=2 windows + 2-stage async H2D cold-expert ring.",
    ),
    LaneContribution(
        lane_id="R20_L04",
        wave="R20",
        lane_number=4,
        name="MoE Shared Expert + Routed Combine + Residual Add Epilogue Fusion",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(2, 8),
        primary_domain=ResourceDomain.LAUNCH_BOUNDARY,
        budget_pool="activations_state_overhead",
        claim_key="activations_state_overhead:moe_shared_epilogue_fusion",
        dram_delta_mb=_float_map(
            t1=-2.62,
            t3=-2.62,
            prefill_8k=-2.10,
            decode_32k=-2.62,
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_int_map(t1=-80, t3=-30, prefill_8k=-40, decode_32k=-80),
        notes="Collapses 120->40 kernels/tok across 40L (-80 barriers, -2.50 MiB activation roundtrips).",
    ),
    LaneContribution(
        lane_id="R20_L05",
        wave="R20",
        lane_number=5,
        name="Prefill vs Decode VRAM Lifetime & Arena Separation Planner",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(1, 3),
        primary_domain=ResourceDomain.GOVERNANCE,
        budget_pool="vram_residency_arena",
        claim_key="governance:vram_arena_lifetime_split",
        dram_delta_mb=_zero_float_map(),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Zero duplicate BF16; 4-16 MiB scoped prefill tile; 0-SSD spill <= 15,872 MiB.",
    ),
    LaneContribution(
        lane_id="R20_L06",
        wave="R20",
        lane_number=6,
        name="Adaptive Speculative Horizon & Confidence-Gated Draft Engine",
        track=Track.TRACK_B,
        max_delta_kld=0.002,
        pillars=(4,),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="spec_draft_overhead",
        claim_key="spec_draft_overhead:adaptive_horizon_cutoff",
        dram_delta_mb=_float_map(
            t1=0.0,
            t3=-68.40,
            prefill_8k=0.0,
            decode_32k=0.0,
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_float_map(t1=0.0, t3=-1.10, prefill_8k=0.0, decode_32k=0.0),
        launch_delta=_int_map(t1=0, t3=-22, prefill_8k=0, decode_32k=0),
        notes="Track B opt-in: dynamic T in {1,2,3,4,6} + confidence cutoff skips wasted draft reads.",
    ),
    LaneContribution(
        lane_id="R20_L07",
        wave="R20",
        lane_number=7,
        name="Long-Context QSA 2-Tier KV Hot-Window & INT8 Cold Compression",
        track=Track.TRACK_B,
        max_delta_kld=0.005,
        pillars=(1, 4, 7),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="qsa_kv_32k",
        claim_key="qsa_kv_32k:two_tier_int8_cold_kv",
        dram_delta_mb=_float_map(
            t1=0.0,
            t3=0.0,
            prefill_8k=0.0,
            decode_32k=-579.34,
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_float_map(t1=0.0, t3=0.0, prefill_8k=0.0, decode_32k=-0.42),
        launch_delta=_zero_int_map(),
        notes="Track B opt-in: 45 MiB MALL-resident hot window + 64p INT8 cold tier at 32K+.",
    ),
    LaneContribution(
        lane_id="R20_L08",
        wave="R20",
        lane_number=8,
        name="Sub-Second Physical ABBA Receipt & Invariant Verifier",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(7,),
        primary_domain=ResourceDomain.GOVERNANCE,
        budget_pool="governance_audit",
        claim_key="governance:abba_receipt_verifier",
        dram_delta_mb=_zero_float_map(),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Hard-invariant promotion gate (<5 ms) with exact Mann-Whitney U verification.",
    ),
    LaneContribution(
        lane_id="R20_L09",
        wave="R20",
        lane_number=9,
        name="Data-Driven Roofline Counter Inverter & Dead-End Micro-Tuning Detector",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(6, 7),
        primary_domain=ResourceDomain.GOVERNANCE,
        budget_pool="governance_audit",
        claim_key="governance:roofline_counter_inverter",
        dram_delta_mb=_zero_float_map(),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Inverts T1/T3/Prefill tok/s targets into hard empirical GDDR6 byte ceilings.",
    ),
    LaneContribution(
        lane_id="R20_L10",
        wave="R20",
        lane_number=10,
        name="Multi-Objective Pareto Frontier & Conflict-Aware Arm Composition Search",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(9,),
        primary_domain=ResourceDomain.GOVERNANCE,
        budget_pool="governance_audit",
        claim_key="governance:pareto_arm_search",
        dram_delta_mb=_zero_float_map(),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Enforces mutual-exclusion conflict matrix and Pareto frontier selection.",
    ),
    # ---- R21 Wave (L01-L10) ----
    LaneContribution(
        lane_id="R21_L01",
        wave="R21",
        lane_number=1,
        name="QSA 10-Layer Compact Q8_0 Static Weight Decode Slab",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(1, 3),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="qsa_static_weights",
        claim_key="qsa_static_weights:compact_q8_decode",
        dram_delta_mb=_float_map(
            t1=-94.56,
            t3=-35.68,
            prefill_8k=-0.75,
            decode_32k=-94.56,
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Exact 15/32 BF16->Q8_0 decode slab for 10 QSA layers (disjoint from R20_L01 GDN).",
    ),
    LaneContribution(
        lane_id="R21_L02",
        wave="R21",
        lane_number=2,
        name="MoE Shared Expert 40-Layer Compact Q8_0 Decode Slab",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(1, 3),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="shared_expert_weights",
        claim_key="shared_expert_weights:compact_q8_decode",
        dram_delta_mb=_float_map(
            t1=-62.75,
            t3=-23.68,
            prefill_8k=-0.52,
            decode_32k=-62.75,
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Exact 15/32 BF16->Q8_0 decode slab for 40L Shared Experts (disjoint from R20_L04 epilogue).",
    ),
    LaneContribution(
        lane_id="R21_L03",
        wave="R21",
        lane_number=3,
        name="GDN Recurrent State In-Place Wave32 Fused Update & Conv1D Fusion",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(2, 8),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="activations_state_overhead",
        claim_key="activations_state_overhead:gdn_state_inplace_fusion",
        dram_delta_mb=_float_map(
            t1=-24.80,
            t3=-10.20,
            prefill_8k=-4.60,
            decode_32k=-24.80,
        ),
        lds_delta_mb=_float_map(t1=0.064, t3=0.064, prefill_8k=0.128, decode_32k=0.064),
        gflops_delta=_zero_float_map(),
        launch_delta=_int_map(t1=-60, t3=-25, prefill_8k=-30, decode_32k=-60),
        notes="Eliminates intermediate GDN recurrent state & Conv1D DRAM staging across 30 layers.",
    ),
    LaneContribution(
        lane_id="R21_L04",
        wave="R21",
        lane_number=4,
        name="HC + RMSNorm + QKV-Gate Persistent Kernel Boundary Elimination",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(2, 8),
        primary_domain=ResourceDomain.LAUNCH_BOUNDARY,
        budget_pool="activations_state_overhead",
        claim_key="activations_state_overhead:hc_rmsnorm_qkv_fusion",
        dram_delta_mb=_float_map(
            t1=-12.40,
            t3=-5.10,
            prefill_8k=-3.40,
            decode_32k=-12.40,
        ),
        lds_delta_mb=_float_map(t1=0.032, t3=0.032, prefill_8k=0.064, decode_32k=0.032),
        gflops_delta=_zero_float_map(),
        launch_delta=_int_map(t1=-80, t3=-30, prefill_8k=-40, decode_32k=-80),
        notes="Fuses 40L RMSNorm and HC-down projection boundaries into Wave32 register chain.",
    ),
    LaneContribution(
        lane_id="R21_L05",
        wave="R21",
        lane_number=5,
        name="MALL-Pinned Hot-Expert L2 Residency & Wave32 Coalesced Gather",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(1, 2),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="routed_moe_weights",
        claim_key="routed_moe_weights:mall_hot_expert_residency",
        dram_delta_mb=_float_map(
            t1=-37.84,
            t3=-17.14,
            prefill_8k=-1.49,
            decode_32k=-37.84,
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_int_map(t1=-40, t3=-15, prefill_8k=-10, decode_32k=-40),
        notes="Conservative 10% 64 MiB MALL hit credit on residual non-deduped hot routed experts.",
    ),
    LaneContribution(
        lane_id="R21_L06",
        wave="R21",
        lane_number=6,
        name="Prefill 8K Tiled hipBLASLt WMMA Schedule & Scoped Q8 Unpack Pipeline",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(3, 5),
        primary_domain=ResourceDomain.FLOPS,
        budget_pool="prefill_8k_pipeline",
        claim_key="prefill_8k_pipeline:tiled_wmma_scoped_unpack",
        dram_delta_mb=_float_map(
            t1=0.0,
            t3=0.0,
            prefill_8k=-16.40,
            decode_32k=0.0,
        ),
        lds_delta_mb=_float_map(t1=0.0, t3=0.0, prefill_8k=0.256, decode_32k=0.0),
        gflops_delta=_float_map(t1=0.0, t3=0.0, prefill_8k=-1.55, decode_32k=0.0),
        launch_delta=_int_map(t1=0, t3=0, prefill_8k=-45, decode_32k=0),
        notes="Strictly Prefill-only pipeline; eliminates redundant BF16 staging & redundant prefill ops.",
    ),
    LaneContribution(
        lane_id="R21_L07",
        wave="R21",
        lane_number=7,
        name="Track B: Dynamic-Bitwidth Q4_K Cold Routed MoE Expert Co-Design",
        track=Track.TRACK_B,
        max_delta_kld=0.006,
        pillars=(4,),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="routed_moe_weights",
        claim_key="routed_moe_weights:track_b_q4k_cold_experts",
        dram_delta_mb=_float_map(
            t1=-119.20,
            t3=-53.97,
            prefill_8k=-4.69,
            decode_32k=-119.20,
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Track B opt-in: applied strictly to post-Track-A residual routed MoE weights.",
    ),
    LaneContribution(
        lane_id="R21_L08",
        wave="R21",
        lane_number=8,
        name="Track B: Speculative Sub-Vocab Output Head Shortlist Co-Design",
        track=Track.TRACK_B,
        max_delta_kld=0.004,
        pillars=(4,),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="target_head_q6k",
        claim_key="target_head_q6k:track_b_subvocab_shortlist",
        dram_delta_mb=_float_map(
            t1=-65.09,
            t3=-24.56,
            prefill_8k=0.0,
            decode_32k=-65.09,
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_float_map(t1=-0.18, t3=-0.07, prefill_8k=0.0, decode_32k=-0.18),
        launch_delta=_zero_int_map(),
        notes="Track B opt-in: applied strictly to post-Track-A residual Q6_K output head.",
    ),
    LaneContribution(
        lane_id="R21_L09",
        wave="R21",
        lane_number=9,
        name="Linux HIP Graph Capture & Persistent Command-Queue Launch Compaction",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(8,),
        primary_domain=ResourceDomain.LAUNCH_BOUNDARY,
        budget_pool="launch_overhead",
        claim_key="launch_overhead:hip_graph_linux_compaction",
        dram_delta_mb=_zero_float_map(),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_int_map(t1=-140, t3=-65, prefill_8k=-10, decode_32k=-140),
        notes="STRATA_HIP_GRAPH=1 capture compacts host launch boundaries without claiming DRAM cuts.",
    ),
    LaneContribution(
        lane_id="R21_L10",
        wave="R21",
        lane_number=10,
        name="Cumulative Elimination Ledger & Unified R20+R21 Roofline Audit",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(5, 6, 9),
        primary_domain=ResourceDomain.GOVERNANCE,
        budget_pool="governance_audit",
        claim_key="governance:r21_cumulative_elimination_ledger",
        dram_delta_mb=_zero_float_map(),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="R21 master non-double-counted ledger, Roofline ceiling calculator, and invariant auditor.",
    ),
)

R22_LANES: Tuple[LaneContribution, ...] = (
    # ---- R22 Wave (L01-L10): Strictly Incremental, Non-Overlapping Savings ----
    LaneContribution(
        lane_id="R22_L01",
        wave="R22",
        lane_number=1,
        name="Target Head Batched Multi-Token Weight Reuse (T3 Verification)",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(1, 2, 7),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="target_head_q6k",
        claim_key="target_head_q6k:r22_t3_batch_reuse",
        dram_delta_mb=_float_map(
            t1=0.0,  # T=1 has single token; strictly 0.0
            t3=-14.33,  # Conservative 25% reuse on post-R21 Track A+B residual (57.32 MB)
            prefill_8k=0.0,
            decode_32k=0.0,
        ),
        lds_delta_mb=_float_map(t1=0.0, t3=0.016, prefill_8k=0.0, decode_32k=0.0),
        gflops_delta=_zero_float_map(),
        launch_delta=_int_map(t1=0, t3=-2, prefill_8k=0, decode_32k=0),
        notes="Batches speculative T=3 target-head verification rows; strictly non-overlapping with R20_L02/R21_L08.",
    ),
    LaneContribution(
        lane_id="R22_L02",
        wave="R22",
        lane_number=2,
        name="GDN Conv1d+SiLU Circular Ring Register/LDS Fusion",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(2, 8),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="activations_state_overhead",
        claim_key="activations_state_overhead:r22_gdn_conv1d_silu_ring_fusion",
        dram_delta_mb=_float_map(
            t1=-6.40,  # Incremental Conv1d ring + SiLU staging cut on post-R21 residual (44.06 MB)
            t3=-2.50,  # Post-R21 residual 17.34 MB
            prefill_8k=-0.45,  # Post-R21 residual 2.80 MB
            decode_32k=-6.40,
        ),
        lds_delta_mb=_float_map(t1=0.048, t3=0.048, prefill_8k=0.064, decode_32k=0.048),
        gflops_delta=_zero_float_map(),
        launch_delta=_int_map(t1=-15, t3=-6, prefill_8k=0, decode_32k=-15),
        notes="Eliminates residual 30L Conv1d ring-buffer + SiLU activation DRAM traffic beyond R21_L03.",
    ),
    LaneContribution(
        lane_id="R22_L03",
        wave="R22",
        lane_number=3,
        name="MoE Token-Group Coalesced Weight Reuse (T3 & Prefill 8K)",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(1, 2),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="routed_moe_weights",
        claim_key="routed_moe_weights:r22_token_group_weight_reuse",
        dram_delta_mb=_float_map(
            t1=0.0,  # Single-token decode has no cross-token group reuse; strictly 0.0
            t3=-12.03,  # Conservative 12% incremental reuse on post-R21 Track A+B residual (100.24 MB)
            prefill_8k=-1.74,  # Conservative 20% token-group reuse on post-R21 Track A+B residual (8.70 MB)
            decode_32k=0.0,
        ),
        lds_delta_mb=_float_map(t1=0.0, t3=0.032, prefill_8k=0.064, decode_32k=0.0),
        gflops_delta=_zero_float_map(),
        launch_delta=_int_map(t1=0, t3=-6, prefill_8k=-1, decode_32k=0),
        notes="Groups multi-token MoE dispatches by expert ID; strictly additive to R20_L03 CSR dedup & R21_L05 MALL.",
    ),
    LaneContribution(
        lane_id="R22_L04",
        wave="R22",
        lane_number=4,
        name="MALL 64 MiB Hot-Residency Hit-Rate Credit on Remaining Hot HC Reads",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(1, 6),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="hc_weights_q8",
        claim_key="hc_weights_q8:r22_mall_64mib_hot_residency",
        dram_delta_mb=_float_map(
            t1=-28.75,  # Conservative 8% MALL hit credit on untouched 359.33 MB hc_weights_q8 pool
            t3=-10.85,  # Conservative 8% on 135.60 MB hc_weights_q8 pool
            prefill_8k=-0.19,  # Conservative 8% on 2.40 MB hc_weights_q8 pool
            decode_32k=-14.37,  # Halved to 4% under 32K KV MALL contention (45 MiB hot KV window)
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Disjoint from R21_L05 routed-MoE MALL credit; targets previously uncredited hc_weights_q8 hot slabs.",
    ),
    LaneContribution(
        lane_id="R22_L05",
        wave="R22",
        lane_number=5,
        name="SwiGLU Wave32 Register Fusion (Intermediate FFN DRAM Elimination)",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(2, 8),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="activations_state_overhead",
        claim_key="activations_state_overhead:r22_swiglu_register_fusion",
        dram_delta_mb=_float_map(
            t1=-9.60,  # Eliminates gate/up intermediate FFN DRAM write+read (residual 37.66 -> 28.06 MB)
            t3=-3.80,  # Residual 14.84 -> 11.04 MB
            prefill_8k=-0.75,  # Residual 2.35 -> 1.60 MB
            decode_32k=-9.60,
        ),
        lds_delta_mb=_float_map(t1=0.024, t3=0.024, prefill_8k=0.032, decode_32k=0.024),
        gflops_delta=_zero_float_map(),
        launch_delta=_int_map(t1=-20, t3=-8, prefill_8k=0, decode_32k=-20),
        notes="Fuses gate*silu(up) in Wave32 VGPRs across 40L FFN blocks; zero intermediate DRAM spill.",
    ),
    LaneContribution(
        lane_id="R22_L06",
        wave="R22",
        lane_number=6,
        name="Zero-Copy Speculative State Rollback & Ring-Pointer Rewind",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(2, 8),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="spec_draft_overhead",
        claim_key="spec_draft_overhead:r22_zero_copy_rollback",
        dram_delta_mb=_float_map(
            t1=0.0,
            t3=-8.50,  # Eliminates rejected-draft state copy/restore on post-R20_L06 residual (51.60 MB)
            prefill_8k=0.0,
            decode_32k=0.0,
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_int_map(t1=0, t3=-4, prefill_8k=0, decode_32k=0),
        notes="O(1) generation-counter pointer rewind replaces DRAM snapshot copies on speculative rejection.",
    ),
    LaneContribution(
        lane_id="R22_L07",
        wave="R22",
        lane_number=7,
        name="Wave32 Software-Pipelined Async Prefetch & Launch Compaction",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(6, 8),
        primary_domain=ResourceDomain.LAUNCH_BOUNDARY,
        budget_pool="launch_overhead",
        claim_key="launch_overhead:r22_wave32_async_prefetch_compaction",
        dram_delta_mb=_zero_float_map(),  # Strictly launch/latency-hiding domain: 0.0 MB DRAM
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_int_map(t1=-10, t3=-4, prefill_8k=0, decode_32k=-10),
        notes="Compacts residual host/device sync boundaries beyond R21_L09 HIP Graph capture; 0.0 MB DRAM claim.",
    ),
    LaneContribution(
        lane_id="R22_L08",
        wave="R22",
        lane_number=8,
        name="Track B: 3-Tier Ultra-Cold Q4_0 KV Tail Compression (32K Decode)",
        track=Track.TRACK_B,
        max_delta_kld=0.008,
        pillars=(1, 4, 7),
        primary_domain=ResourceDomain.GDDR_DRAM,
        budget_pool="qsa_kv_32k",
        claim_key="qsa_kv_32k:r22_tiered_kv_q4_ultracold",
        dram_delta_mb=_float_map(
            t1=0.0,
            t3=0.0,
            prefill_8k=0.0,
            decode_32k=-32.11,  # Conservative 35% compression on post-R20_L07 residual (91.75 -> 59.64 MB)
        ),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_float_map(t1=0.0, t3=0.0, prefill_8k=0.0, decode_32k=-0.12),
        launch_delta=_zero_int_map(),
        notes="Track B opt-in: adds Q4_0 ultra-cold KV tail tier strictly on post-R20_L07 residual KV bytes.",
    ),
    LaneContribution(
        lane_id="R22_L09",
        wave="R22",
        lane_number=9,
        name="R22 Automated Physical ABBA & Cross-Wave Regression Gate",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(6, 7),
        primary_domain=ResourceDomain.GOVERNANCE,
        budget_pool="governance_audit",
        claim_key="governance:r22_abba_regression_gate",
        dram_delta_mb=_zero_float_map(),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Verifies R22 physical ABBA speedups and hard KLD/VRAM/SSD invariants prior to promotion.",
    ),
    LaneContribution(
        lane_id="R22_L10",
        wave="R22",
        lane_number=10,
        name="Non-Double-Counted R20+R21+R22 Cumulative Roofline Ledger",
        track=Track.TRACK_A,
        max_delta_kld=0.0,
        pillars=(6, 7),
        primary_domain=ResourceDomain.GOVERNANCE,
        budget_pool="governance_audit",
        claim_key="governance:r22_cumulative_elimination_ledger",
        dram_delta_mb=_zero_float_map(),
        lds_delta_mb=_zero_float_map(),
        gflops_delta=_zero_float_map(),
        launch_delta=_zero_int_map(),
        notes="Master 30-lane non-double-counted ledger, Roofline ceiling calculator, and invariant auditor.",
    ),
)

ALL_30_LANES: Tuple[LaneContribution, ...] = R20_R21_LANES + R22_LANES


# ---------------------------------------------------------------------------
# Ledger Validation & Roofline Computation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RooflineSnapshot:
    """Computed Roofline metrics for a given regime and lane subset."""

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


def validate_ledger_integrity(
    lanes: Sequence[LaneContribution] = ALL_30_LANES,
) -> List[str]:
    """Verify strict non-double-counting, Track A/B isolation, and monotonicity."""
    errors: List[str] = []

    if len(lanes) != 30:
        errors.append(f"Expected exactly 30 lanes (R20+R21+R22), found {len(lanes)}.")

    seen_lane_ids = set()
    seen_claim_keys = set()
    for lane in lanes:
        if lane.lane_id in seen_lane_ids:
            errors.append(f"Duplicate lane_id: {lane.lane_id}")
        seen_lane_ids.add(lane.lane_id)

        if lane.claim_key in seen_claim_keys:
            errors.append(f"Double-counted claim_key: {lane.claim_key} ({lane.lane_id})")
        seen_claim_keys.add(lane.claim_key)

        if lane.track == Track.TRACK_A and lane.max_delta_kld != 0.0:
            errors.append(
                f"Track A lane {lane.lane_id} violates Delta-KLD == 0.0 "
                f"(got {lane.max_delta_kld})."
            )
        if lane.track == Track.TRACK_B and lane.max_delta_kld <= 0.0:
            errors.append(
                f"Track B lane {lane.lane_id} must declare bounded max_delta_kld > 0.0."
            )

        for regime, delta in lane.dram_delta_mb.items():
            if delta > 0.0:
                errors.append(
                    f"Lane {lane.lane_id} has positive DRAM delta {delta} in {regime.value}."
                )

    # Check pool non-negativity across every regime (prevents over-claiming any pool)
    for regime, base in REGIME_BASELINES.items():
        pool_sum = round(sum(base.r18_dram_pools_mb.values()), 2)
        if abs(pool_sum - base.r18_dram_mb_per_tok) > 0.02:
            errors.append(
                f"Regime {regime.value} pool sum ({pool_sum}) != R18 baseline "
                f"({base.r18_dram_mb_per_tok})."
            )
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

    # Enforce monotonic non-increasing DRAM bytes across waves in every regime
    for regime in Regime:
        prog = compute_regime_progression(regime, lanes=lanes)
        track_a_chain = [
            "R8_BASELINE",
            "R18_BASELINE",
            "R20_TRACK_A",
            "R20_R21_TRACK_A",
            "R20_R21_R22_TRACK_A",
        ]
        for prev_k, next_k in zip(track_a_chain, track_a_chain[1:]):
            if prog[next_k].dram_mb_per_tok > prog[prev_k].dram_mb_per_tok:
                errors.append(
                    f"Non-monotonic Track A DRAM in {regime.value}: "
                    f"{prev_k}={prog[prev_k].dram_mb_per_tok} < "
                    f"{next_k}={prog[next_k].dram_mb_per_tok}."
                )
        if prog["R20_R21_TRACK_AB"].dram_mb_per_tok > prog["R20_R21_TRACK_A"].dram_mb_per_tok:
            errors.append(
                f"Non-monotonic R20+R21 Track A+B in {regime.value}."
            )
        if prog["R20_R21_R22_TRACK_AB"].dram_mb_per_tok > prog["R20_R21_R22_TRACK_A"].dram_mb_per_tok:
            errors.append(
                f"Non-monotonic R20+R21+R22 Track A+B in {regime.value}."
            )
        if prog["R20_R21_R22_TRACK_AB"].dram_mb_per_tok > prog["R20_R21_TRACK_AB"].dram_mb_per_tok:
            errors.append(
                f"Non-monotonic Track A+B progression R21->R22 in {regime.value}."
            )

    return errors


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

    dram_delta = 0.0
    lds_delta = 0.0
    gflops_delta = 0.0
    launch_delta = 0
    max_kld = 0.0

    for lane in lanes:
        d_dram = lane.dram_delta_mb.get(regime, 0.0)
        dram_delta += d_dram
        if d_dram != 0.0 and lane.budget_pool in residuals:
            residuals[lane.budget_pool] = round(residuals[lane.budget_pool] + d_dram, 2)
        lds_delta += lane.lds_delta_mb.get(regime, 0.0)
        gflops_delta += lane.gflops_delta.get(regime, 0.0)
        launch_delta += lane.launch_delta.get(regime, 0)
        max_kld = max(max_kld, lane.max_delta_kld)

    dram_mb = (
        round(override_dram_mb, 2)
        if override_dram_mb is not None
        else round(base.r18_dram_mb_per_tok + dram_delta, 2)
    )
    lds_mb = round(max(0.0, base.r18_lds_mb_per_tok + lds_delta), 3)
    gflops = round(max(0.1, base.r18_gflops_per_tok + gflops_delta), 3)
    launches = max(1, base.r18_launches_per_tok + launch_delta)

    # 1 GB/s = 1,000 MB/s (decimal); 1 TFLOP/s = 1,000 GFLOP/s
    raw_dram_tok_s = (raw_bw_gbs * 1000.0) / dram_mb
    emp_dram_tok_s = (emp_bw_gbs * 1000.0) / dram_mb
    raw_comp_tok_s = (RAW_FP16_TFLOPS * 1000.0) / gflops
    emp_comp_tok_s = (EMP_FP16_TFLOPS * 1000.0) / gflops

    raw_roof = min(raw_dram_tok_s, raw_comp_tok_s)
    emp_roof = min(emp_dram_tok_s, emp_comp_tok_s)
    bottleneck = "GDDR6_BW" if raw_dram_tok_s <= raw_comp_tok_s else "FP16_COMPUTE"

    return RooflineSnapshot(
        label=label,
        regime=regime.value,
        dram_mb_per_tok=dram_mb,
        lds_mb_per_tok=lds_mb,
        gflops_per_tok=gflops,
        launches_per_tok=launches,
        raw_dram_ceiling_tok_s=round(raw_dram_tok_s, 2),
        emp_dram_ceiling_tok_s=round(emp_dram_tok_s, 2),
        raw_compute_ceiling_tok_s=round(raw_comp_tok_s, 2),
        emp_compute_ceiling_tok_s=round(emp_comp_tok_s, 2),
        raw_roofline_tok_s=round(raw_roof, 2),
        emp_roofline_tok_s=round(emp_roof, 2),
        bottleneck=bottleneck,
        max_delta_kld=round(max_kld, 4),
        pool_residuals_mb=residuals,
    )


def compute_regime_progression(
    regime: Regime,
    lanes: Sequence[LaneContribution] = ALL_30_LANES,
    raw_bw_gbs: float = RAW_GDDR6_BW_GBS,
    emp_bw_gbs: float = EMP_GDDR6_BW_GBS,
) -> Dict[str, RooflineSnapshot]:
    """Compute R8 -> R18 -> R20 A -> R20+R21 A -> R20+R21 A+B -> R20+R21+R22 A -> A+B."""
    base = REGIME_BASELINES[regime]
    r20_track_a = [l for l in lanes if l.wave == "R20" and l.track == Track.TRACK_A]
    r20_r21_track_a = [
        l for l in lanes if l.wave in ("R20", "R21") and l.track == Track.TRACK_A
    ]
    r20_r21_all = [l for l in lanes if l.wave in ("R20", "R21")]
    r20_r21_r22_track_a = [l for l in lanes if l.track == Track.TRACK_A]
    r20_r21_r22_all = list(lanes)

    return {
        "R8_BASELINE": compute_roofline_snapshot(
            "R8 Baseline",
            regime,
            [],
            raw_bw_gbs=raw_bw_gbs,
            emp_bw_gbs=emp_bw_gbs,
            override_dram_mb=base.r8_dram_mb_per_tok,
        ),
        "R18_BASELINE": compute_roofline_snapshot(
            "R18 Baseline",
            regime,
            [],
            raw_bw_gbs=raw_bw_gbs,
            emp_bw_gbs=emp_bw_gbs,
        ),
        "R20_TRACK_A": compute_roofline_snapshot(
            "R20 Track A (Delta-KLD=0.0)",
            regime,
            r20_track_a,
            raw_bw_gbs=raw_bw_gbs,
            emp_bw_gbs=emp_bw_gbs,
        ),
        "R20_R21_TRACK_A": compute_roofline_snapshot(
            "R20+R21 Track A (Delta-KLD=0.0)",
            regime,
            r20_r21_track_a,
            raw_bw_gbs=raw_bw_gbs,
            emp_bw_gbs=emp_bw_gbs,
        ),
        "R20_R21_TRACK_AB": compute_roofline_snapshot(
            "R20+R21 Track A+B (Co-Design)",
            regime,
            r20_r21_all,
            raw_bw_gbs=raw_bw_gbs,
            emp_bw_gbs=emp_bw_gbs,
        ),
        "R20_R21_R22_TRACK_A": compute_roofline_snapshot(
            "R20+R21+R22 Track A (Delta-KLD=0.0)",
            regime,
            r20_r21_r22_track_a,
            raw_bw_gbs=raw_bw_gbs,
            emp_bw_gbs=emp_bw_gbs,
        ),
        "R20_R21_R22_TRACK_AB": compute_roofline_snapshot(
            "R20+R21+R22 Track A+B (Co-Design)",
            regime,
            r20_r21_r22_all,
            raw_bw_gbs=raw_bw_gbs,
            emp_bw_gbs=emp_bw_gbs,
        ),
    }


# ---------------------------------------------------------------------------
# Hard Invariant Directory Auditor
# ---------------------------------------------------------------------------

CPP_HEADER_EXTS = {".h", ".hpp", ".hh", ".cuh"}
CPP_SOURCE_EXTS = {".h", ".hpp", ".hh", ".cuh", ".c", ".cc", ".cpp", ".cu", ".hip"}

FORBIDDEN_ENV_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "FORBIDDEN_STATIC_CONST_GETENV",
        re.compile(r"\bstatic\s+const\b[^;\n]*\b(?:std::)?getenv\s*\("),
    ),
    (
        "FORBIDDEN_RAW_ATOI_GETENV",
        re.compile(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\("),
    ),
    (
        "FORBIDDEN_GPU_MAX_HW_QUEUES",
        re.compile(r"\bGPU_MAX_HW_QUEUES\b"),
    ),
)

UNCHECKED_DPP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "UNCHECKED_DPP_BOUND_CTRL_FALSE",
        re.compile(r"\bbound_ctrl\s*[:=]\s*(?:false|0)\b", re.IGNORECASE),
    ),
    (
        "UNCHECKED_DPP_BUILTIN_FALSE",
        re.compile(
            r"__builtin_amdgcn_mov_dpp\s*\([^;\n]*,\s*(?:false|0)\s*\)",
            re.IGNORECASE,
        ),
    ),
)

PRAGMA_ONCE_RE = re.compile(r"^\s*#\s*pragma\s+once\b", re.MULTILINE)


@dataclass(frozen=True)
class AuditViolation:
    """Single hard-invariant violation found during directory audit."""

    rule_id: str
    file_path: str
    line: int
    snippet: str


@dataclass(frozen=True)
class DirectoryAuditReport:
    """Summary of hard-invariant audit over a target directory."""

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
    i = 0
    n = len(source)
    in_line_comment = False
    in_block_comment = False
    in_string = False
    in_char = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                result.append("\n")
            else:
                result.append(" ")
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                result.append("  ")
                i += 2
            elif ch == "\n":
                result.append("\n")
                i += 1
            else:
                result.append(" ")
                i += 1
            continue

        if in_string:
            result.append(ch)
            if ch == "\\" and i + 1 < n:
                result.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if in_char:
            result.append(ch)
            if ch == "\\" and i + 1 < n:
                result.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            result.append("  ")
            i += 2
        elif ch == "/" and nxt == "*":
            in_block_comment = True
            result.append("  ")
            i += 2
        elif ch == '"':
            in_string = True
            result.append(ch)
            i += 1
        elif ch == "'":
            in_char = True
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
    scanned_files = 0
    checked_headers = 0
    forbidden_env_count = 0
    unchecked_dpp_count = 0
    missing_pragma_once_count = 0

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in path.parts):
            continue

        ext = path.suffix.lower()
        if ext not in CPP_SOURCE_EXTS:
            continue

        scanned_files += 1
        try:
            raw_text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        cleaned = _strip_cpp_comments_preserve_lines(raw_text)
        lines = cleaned.splitlines()
        rel_path = str(path.relative_to(root))

        if ext in CPP_HEADER_EXTS:
            checked_headers += 1
            if not PRAGMA_ONCE_RE.search(cleaned):
                missing_pragma_once_count += 1
                violations.append(
                    AuditViolation(
                        rule_id="MISSING_PRAGMA_ONCE",
                        file_path=rel_path,
                        line=1,
                        snippet="Header missing `#pragma once` directive",
                    )
                )

        for idx, line_text in enumerate(lines, start=1):
            for rule_id, pattern in FORBIDDEN_ENV_PATTERNS:
                if pattern.search(line_text):
                    forbidden_env_count += 1
                    violations.append(
                        AuditViolation(
                            rule_id=rule_id,
                            file_path=rel_path,
                            line=idx,
                            snippet=line_text.strip()[:120],
                        )
                    )
            for rule_id, pattern in UNCHECKED_DPP_PATTERNS:
                if pattern.search(line_text):
                    unchecked_dpp_count += 1
                    violations.append(
                        AuditViolation(
                            rule_id=rule_id,
                            file_path=rel_path,
                            line=idx,
                            snippet=line_text.strip()[:120],
                        )
                    )

    return DirectoryAuditReport(
        target_dir=str(root),
        scanned_files=scanned_files,
        checked_headers=checked_headers,
        forbidden_env_count=forbidden_env_count,
        unchecked_dpp_count=unchecked_dpp_count,
        missing_pragma_once_count=missing_pragma_once_count,
        passed=len(violations) == 0,
        violations=tuple(violations),
    )


# ---------------------------------------------------------------------------
# Formatting & CLI
# ---------------------------------------------------------------------------

STAGE_KEYS: Tuple[str, ...] = (
    "R8_BASELINE",
    "R18_BASELINE",
    "R20_TRACK_A",
    "R20_R21_TRACK_A",
    "R20_R21_TRACK_AB",
    "R20_R21_R22_TRACK_A",
    "R20_R21_R22_TRACK_AB",
)


def format_summary(
    regimes: Sequence[Regime],
    raw_bw_gbs: float = RAW_GDDR6_BW_GBS,
    emp_bw_gbs: float = EMP_GDDR6_BW_GBS,
    audit_report: Optional[DirectoryAuditReport] = None,
) -> str:
    """Format a human-readable Roofline & 30-lane cumulative ledger summary."""
    lines: List[str] = []
    lines.append(
        "=== R22 Lane 10: Non-Double-Counted R20+R21+R22 Cumulative Roofline Ledger ==="
    )
    lines.append(
        f"Target: RX 7800 XT (gfx1101, {COMPUTE_UNITS} CUs, {MALL_SIZE_MIB:.0f} MiB MALL) | "
        f"Raw GDDR6: {raw_bw_gbs:.1f} GB/s | Emp GDDR6: {emp_bw_gbs:.1f} GB/s | "
        f"FP16: {RAW_FP16_TFLOPS:.1f} TFLOP/s"
    )
    lines.append(
        f"Cataloged Lanes: {len(ALL_30_LANES)} "
        f"(Track A Exact: {sum(1 for l in ALL_30_LANES if l.track == Track.TRACK_A)}, "
        f"Track B Co-Design: {sum(1 for l in ALL_30_LANES if l.track == Track.TRACK_B)})"
    )
    lines.append("")

    for regime in regimes:
        prog = compute_regime_progression(
            regime, raw_bw_gbs=raw_bw_gbs, emp_bw_gbs=emp_bw_gbs
        )
        lines.append(
            f"[{regime.value}] Roofline Progression (Target: {REGIME_BASELINES[regime].target_tok_s:.0f} tok/s)"
        )
        lines.append(
            f"  {'Stage':<38} {'DRAM MB/t':>10} {'LDS MB/t':>9} {'GFLOP/t':>8} "
            f"{'Launch':>7} {'Raw tok/s':>10} {'Emp tok/s':>10} {'Bound':<12}"
        )
        for key in STAGE_KEYS:
            s = prog[key]
            lines.append(
                f"  {s.label:<38} {s.dram_mb_per_tok:>10.2f} {s.lds_mb_per_tok:>9.3f} "
                f"{s.gflops_per_tok:>8.2f} {s.launches_per_tok:>7d} "
                f"{s.raw_roofline_tok_s:>10.2f} {s.emp_roofline_tok_s:>10.2f} "
                f"{s.bottleneck:<12}"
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


def build_json_payload(
    regimes: Sequence[Regime],
    raw_bw_gbs: float = RAW_GDDR6_BW_GBS,
    emp_bw_gbs: float = EMP_GDDR6_BW_GBS,
    audit_report: Optional[DirectoryAuditReport] = None,
) -> Dict[str, object]:
    """Serialize full 30-lane ledger, Roofline progression, and audit report."""
    integrity_errors = validate_ledger_integrity(ALL_30_LANES)
    regimes_out = {
        r.value: {
            k: asdict(v)
            for k, v in compute_regime_progression(
                r, raw_bw_gbs=raw_bw_gbs, emp_bw_gbs=emp_bw_gbs
            ).items()
        }
        for r in regimes
    }
    lanes_out = [
        {
            "lane_id": l.lane_id,
            "wave": l.wave,
            "lane_number": l.lane_number,
            "name": l.name,
            "track": l.track.value,
            "max_delta_kld": l.max_delta_kld,
            "pillars": list(l.pillars),
            "primary_domain": l.primary_domain.value,
            "budget_pool": l.budget_pool,
            "claim_key": l.claim_key,
            "dram_delta_mb": {r.value: v for r, v in l.dram_delta_mb.items()},
            "lds_delta_mb": {r.value: v for r, v in l.lds_delta_mb.items()},
            "gflops_delta": {r.value: v for r, v in l.gflops_delta.items()},
            "launch_delta": {r.value: v for r, v in l.launch_delta.items()},
            "default_off": l.default_off,
            "notes": l.notes,
        }
        for l in ALL_30_LANES
    ]

    payload: Dict[str, object] = {
        "hardware": {
            "gpu": "AMD Radeon RX 7800 XT (gfx1101)",
            "rocm": "10.2",
            "compute_units": COMPUTE_UNITS,
            "raw_gddr6_bw_gbs": raw_bw_gbs,
            "emp_gddr6_bw_gbs": emp_bw_gbs,
            "raw_fp16_tflops": RAW_FP16_TFLOPS,
            "emp_fp16_tflops": EMP_FP16_TFLOPS,
            "mall_mib": MALL_SIZE_MIB,
            "headless_cap_mib": VRAM_HEADLESS_CAP_MIB,
        },
        "integrity_passed": len(integrity_errors) == 0,
        "integrity_errors": integrity_errors,
        "lane_count": len(ALL_30_LANES),
        "lanes": lanes_out,
        "regimes": regimes_out,
    }
    if audit_report is not None:
        payload["directory_audit"] = {
            **asdict(audit_report),
            "violations": [asdict(v) for v in audit_report.violations],
        }
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="R22 Lane 10 Cumulative Elimination Ledger & Roofline Auditor."
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print human-readable 30-lane Roofline summary.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full machine-readable JSON ledger.",
    )
    parser.add_argument(
        "--regime",
        choices=["ALL", "T1", "T3", "PREFILL_8K", "DECODE_32K"],
        default="ALL",
        help="Select inference regime (default: ALL).",
    )
    parser.add_argument(
        "--bandwidth-gbs",
        type=float,
        default=RAW_GDDR6_BW_GBS,
        help=f"Override raw GDDR6 bandwidth in GB/s (default: {RAW_GDDR6_BW_GBS}).",
    )
    parser.add_argument(
        "--emp-bandwidth-gbs",
        type=float,
        default=EMP_GDDR6_BW_GBS,
        help=f"Override empirical GDDR6 bandwidth in GB/s (default: {EMP_GDDR6_BW_GBS}).",
    )
    parser.add_argument(
        "--audit-dir",
        type=str,
        default=None,
        help="Audit target directory for hard invariants (env, DPP, #pragma once).",
    )
    parser.add_argument(
        "--verify-invariants",
        action="store_true",
        help="Verify internal ledger invariants and exit non-zero on failure.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    regimes = list(Regime) if args.regime == "ALL" else [Regime(args.regime)]

    integrity_errors = validate_ledger_integrity(ALL_30_LANES)
    if integrity_errors:
        for err in integrity_errors:
            print(f"[LEDGER ERROR] {err}", file=sys.stderr)
        return 1

    audit_report: Optional[DirectoryAuditReport] = None
    if args.audit_dir is not None:
        audit_report = audit_directory(args.audit_dir)

    if args.json:
        payload = build_json_payload(
            regimes,
            raw_bw_gbs=args.bandwidth_gbs,
            emp_bw_gbs=args.emp_bandwidth_gbs,
            audit_report=audit_report,
        )
        print(json.dumps(payload, indent=2))
    else:
        print(
            format_summary(
                regimes,
                raw_bw_gbs=args.bandwidth_gbs,
                emp_bw_gbs=args.emp_bandwidth_gbs,
                audit_report=audit_report,
            )
        )

    if audit_report is not None and not audit_report.passed:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
