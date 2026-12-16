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
import sys
from dataclasses import asdict, replace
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


# Reuse the same model, immutable baseline table and invariant scanner as R21.
# Keep this CLI and the R22-only report independently versioned.
if __package__:
    from . import r21_cumulative_elimination_ledger as _r21
else:
    import r21_cumulative_elimination_ledger as _r21

Track = _r21.Track
Regime = _r21.Regime
ResourceDomain = _r21.ResourceDomain
RegimeBaseline = _r21.RegimeBaseline
LaneContribution = _r21.LaneContribution
REGIME_BASELINES = _r21.REGIME_BASELINES
_float_map = _r21._float_map
_int_map = _r21._int_map
_zero_float_map = _r21._zero_float_map
_zero_int_map = _r21._zero_int_map

R20_R21_LANES = (*_r21.ALL_20_LANES[:-1], replace(
    _r21.ALL_20_LANES[-1],
    notes='R21 master non-double-counted ledger, Roofline ceiling calculator, and invariant auditor.',
))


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

RooflineSnapshot = _r21.RooflineSnapshot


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


compute_roofline_snapshot = _r21.compute_roofline_snapshot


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

CPP_HEADER_EXTS = _r21.CPP_HEADER_EXTS
CPP_SOURCE_EXTS = _r21.CPP_SOURCE_EXTS
FORBIDDEN_ENV_PATTERNS = _r21.FORBIDDEN_ENV_PATTERNS
UNCHECKED_DPP_PATTERNS = _r21.UNCHECKED_DPP_PATTERNS
PRAGMA_ONCE_RE = _r21.PRAGMA_ONCE_RE
AuditViolation = _r21.AuditViolation
DirectoryAuditReport = _r21.DirectoryAuditReport
_strip_cpp_comments_preserve_lines = _r21._strip_cpp_comments_preserve_lines
audit_directory = _r21.audit_directory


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
