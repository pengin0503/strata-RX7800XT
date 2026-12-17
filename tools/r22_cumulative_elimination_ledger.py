#!/usr/bin/env python3
"""R22 Lane 10: Cumulative Elimination Ledger & Unified R20+R21+R22 Roofline Audit.

Extends the verified R20+R21 cumulative baseline (20 lanes) with R22 Lanes 01-10
(30 lanes total) into ONE non-double-counted RX 7800 XT Roofline budget while
reusing R21's immutable baseline table, model, and invariant scanner.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

RAW_GDDR6_BW_GBS: float = 624.0
EMP_GDDR6_BW_GBS: float = 540.0
RAW_FP16_TFLOPS: float = 74.6
EMP_FP16_TFLOPS: float = 56.0
COMPUTE_UNITS: int = 60
MALL_SIZE_MIB: float = 64.0
VRAM_HEADLESS_CAP_MIB: float = 15872.0

R8_BASELINE_T1_MB: float = 2540.90
R18_BASELINE_T1_MB: float = 2223.90
TRACK_A_TARGET_CEILING_MB: float = 1650.00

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
_lane = _r21._lane

R20_R21_LANES = (
    *_r21.ALL_20_LANES[:-1],
    replace(
        _r21.ALL_20_LANES[-1],
        notes="R21 master non-double-counted ledger, Roofline ceiling calculator, and invariant auditor.",
    ),
)

R22_LANES: Tuple[LaneContribution, ...] = (
    _lane("R22_L01", "R22", 1, "Target Head Batched Multi-Token Weight Reuse (T3 Verification)",
          (1, 2, 7), ResourceDomain.GDDR_DRAM, "target_head_q6k", "target_head_q6k:r22_t3_batch_reuse",
          "Batches speculative T=3 target-head verification rows; strictly non-overlapping with R20_L02/R21_L08.",
          dram=(0.0, -14.33, 0.0, 0.0), lds=(0.0, 0.016, 0.0, 0.0), launches=(0, -2, 0, 0)),
    _lane("R22_L02", "R22", 2, "GDN Conv1d+SiLU Circular Ring Register/LDS Fusion",
          (2, 8), ResourceDomain.GDDR_DRAM, "activations_state_overhead",
          "activations_state_overhead:r22_gdn_conv1d_silu_ring_fusion",
          "Eliminates residual 30L Conv1d ring-buffer + SiLU activation DRAM traffic beyond R21_L03.",
          dram=(-6.40, -2.50, -0.45, -6.40), lds=(0.048, 0.048, 0.064, 0.048), launches=(-15, -6, 0, -15)),
    _lane("R22_L03", "R22", 3, "MoE Token-Group Coalesced Weight Reuse (T3 & Prefill 8K)",
          (1, 2), ResourceDomain.GDDR_DRAM, "routed_moe_weights",
          "routed_moe_weights:r22_token_group_weight_reuse",
          "Groups multi-token MoE dispatches by expert ID; strictly additive to R20_L03 CSR dedup & R21_L05 MALL.",
          dram=(0.0, -12.03, -1.74, 0.0), lds=(0.0, 0.032, 0.064, 0.0), launches=(0, -6, -1, 0)),
    _lane("R22_L04", "R22", 4, "MALL 64 MiB Hot-Residency Hit-Rate Credit on Remaining Hot HC Reads",
          (1, 6), ResourceDomain.GDDR_DRAM, "hc_weights_q8", "hc_weights_q8:r22_mall_64mib_hot_residency",
          "Disjoint from R21_L05 routed-MoE MALL credit; targets previously uncredited hc_weights_q8 hot slabs.",
          dram=(-28.75, -10.85, -0.19, -14.37)),
    _lane("R22_L05", "R22", 5, "SwiGLU Wave32 Register Fusion (Intermediate FFN DRAM Elimination)",
          (2, 8), ResourceDomain.GDDR_DRAM, "activations_state_overhead",
          "activations_state_overhead:r22_swiglu_register_fusion",
          "Fuses gate*silu(up) in Wave32 VGPRs across 40L FFN blocks; zero intermediate DRAM spill.",
          dram=(-9.60, -3.80, -0.75, -9.60), lds=(0.024, 0.024, 0.032, 0.024), launches=(-20, -8, 0, -20)),
    _lane("R22_L06", "R22", 6, "Zero-Copy Speculative State Rollback & Ring-Pointer Rewind",
          (2, 8), ResourceDomain.GDDR_DRAM, "spec_draft_overhead", "spec_draft_overhead:r22_zero_copy_rollback",
          "O(1) generation-counter pointer rewind replaces DRAM snapshot copies on speculative rejection.",
          dram=(0.0, -8.50, 0.0, 0.0), launches=(0, -4, 0, 0)),
    _lane("R22_L07", "R22", 7, "Wave32 Software-Pipelined Async Prefetch & Launch Compaction",
          (6, 8), ResourceDomain.LAUNCH_BOUNDARY, "launch_overhead",
          "launch_overhead:r22_wave32_async_prefetch_compaction",
          "Compacts residual host/device sync boundaries beyond R21_L09 HIP Graph capture; 0.0 MB DRAM claim.",
          launches=(-10, -4, 0, -10)),
    _lane("R22_L08", "R22", 8, "Track B: 3-Tier Ultra-Cold Q4_0 KV Tail Compression (32K Decode)",
          (1, 4, 7), ResourceDomain.GDDR_DRAM, "qsa_kv_32k", "qsa_kv_32k:r22_tiered_kv_q4_ultracold",
          "Track B opt-in: adds Q4_0 ultra-cold KV tail tier strictly on post-R20_L07 residual KV bytes.",
          track=Track.TRACK_B, max_delta_kld=0.008, dram=(0.0, 0.0, 0.0, -32.11), gflops=(0.0, 0.0, 0.0, -0.12)),
    _lane("R22_L09", "R22", 9, "R22 Automated Physical ABBA & Cross-Wave Regression Gate",
          (6, 7), ResourceDomain.GOVERNANCE, "governance_audit", "governance:r22_abba_regression_gate",
          "Verifies R22 physical ABBA speedups and hard KLD/VRAM/SSD invariants prior to promotion."),
    _lane("R22_L10", "R22", 10, "Non-Double-Counted R20+R21+R22 Cumulative Roofline Ledger",
          (6, 7), ResourceDomain.GOVERNANCE, "governance_audit", "governance:r22_cumulative_elimination_ledger",
          "Master 30-lane non-double-counted ledger, Roofline ceiling calculator, and invariant auditor."),
)

ALL_30_LANES: Tuple[LaneContribution, ...] = R20_R21_LANES + R22_LANES
RooflineSnapshot = _r21.RooflineSnapshot
compute_roofline_snapshot = _r21.compute_roofline_snapshot

CPP_HEADER_EXTS = _r21.CPP_HEADER_EXTS
CPP_SOURCE_EXTS = _r21.CPP_SOURCE_EXTS
FORBIDDEN_ENV_PATTERNS = _r21.FORBIDDEN_ENV_PATTERNS
UNCHECKED_DPP_PATTERNS = _r21.UNCHECKED_DPP_PATTERNS
PRAGMA_ONCE_RE = _r21.PRAGMA_ONCE_RE
AuditViolation = _r21.AuditViolation
DirectoryAuditReport = _r21.DirectoryAuditReport
_strip_cpp_comments_preserve_lines = _r21._strip_cpp_comments_preserve_lines
audit_directory = _r21.audit_directory

STAGE_KEYS: Tuple[str, ...] = (
    "R8_BASELINE", "R18_BASELINE", "R20_TRACK_A",
    "R20_R21_TRACK_A", "R20_R21_TRACK_AB",
    "R20_R21_R22_TRACK_A", "R20_R21_R22_TRACK_AB",
)


def validate_ledger_integrity(lanes: Sequence[LaneContribution] = ALL_30_LANES) -> List[str]:
    """Verify strict non-double-counting, Track A/B isolation, and monotonicity."""
    errors = _r21._validate_lanes_core(lanes, 30, "R20+R21+R22")
    track_a_chain = ("R8_BASELINE", "R18_BASELINE", "R20_TRACK_A", "R20_R21_TRACK_A", "R20_R21_R22_TRACK_A")
    ab_checks = (
        ("R20_R21_TRACK_AB", "R20_R21_TRACK_A", "Non-monotonic R20+R21 Track A+B"),
        ("R20_R21_R22_TRACK_AB", "R20_R21_R22_TRACK_A", "Non-monotonic R20+R21+R22 Track A+B"),
        ("R20_R21_R22_TRACK_AB", "R20_R21_TRACK_AB", "Non-monotonic Track A+B progression R21->R22"),
    )
    for regime in Regime:
        prog = compute_regime_progression(regime, lanes=lanes)
        for prev_k, next_k in zip(track_a_chain, track_a_chain[1:]):
            if prog[next_k].dram_mb_per_tok > prog[prev_k].dram_mb_per_tok:
                errors.append(
                    f"Non-monotonic Track A DRAM in {regime.value}: "
                    f"{prev_k}={prog[prev_k].dram_mb_per_tok} < {next_k}={prog[next_k].dram_mb_per_tok}."
                )
        for hi_k, lo_k, msg in ab_checks:
            if prog[hi_k].dram_mb_per_tok > prog[lo_k].dram_mb_per_tok:
                errors.append(f"{msg} in {regime.value}.")
    return errors


def compute_regime_progression(
    regime: Regime,
    lanes: Sequence[LaneContribution] = ALL_30_LANES,
    raw_bw_gbs: float = RAW_GDDR6_BW_GBS,
    emp_bw_gbs: float = EMP_GDDR6_BW_GBS,
) -> Dict[str, RooflineSnapshot]:
    """Compute R8 -> R18 -> R20 A -> R20+R21 A -> R20+R21 A+B -> R20+R21+R22 A -> A+B."""
    base = REGIME_BASELINES[regime]
    stages = (
        ("R8_BASELINE", "R8 Baseline", [], base.r8_dram_mb_per_tok),
        ("R18_BASELINE", "R18 Baseline", [], None),
        ("R20_TRACK_A", "R20 Track A (Delta-KLD=0.0)", [l for l in lanes if l.wave == "R20" and l.track == Track.TRACK_A], None),
        ("R20_R21_TRACK_A", "R20+R21 Track A (Delta-KLD=0.0)", [l for l in lanes if l.wave in ("R20", "R21") and l.track == Track.TRACK_A], None),
        ("R20_R21_TRACK_AB", "R20+R21 Track A+B (Co-Design)", [l for l in lanes if l.wave in ("R20", "R21")], None),
        ("R20_R21_R22_TRACK_A", "R20+R21+R22 Track A (Delta-KLD=0.0)", [l for l in lanes if l.track == Track.TRACK_A], None),
        ("R20_R21_R22_TRACK_AB", "R20+R21+R22 Track A+B (Co-Design)", list(lanes), None),
    )
    return {
        key: compute_roofline_snapshot(
            label, regime, subset, raw_bw_gbs=raw_bw_gbs, emp_bw_gbs=emp_bw_gbs, override_dram_mb=ovr
        )
        for key, label, subset, ovr in stages
    }


def format_summary(
    regimes: Sequence[Regime],
    raw_bw_gbs: float = RAW_GDDR6_BW_GBS,
    emp_bw_gbs: float = EMP_GDDR6_BW_GBS,
    audit_report: Optional[DirectoryAuditReport] = None,
) -> str:
    """Format a human-readable Roofline & 30-lane cumulative ledger summary."""
    return _r21._format_summary_core(
        "=== R22 Lane 10: Non-Double-Counted R20+R21+R22 Cumulative Roofline Ledger ===",
        f"Target: RX 7800 XT (gfx1101, {COMPUTE_UNITS} CUs, {MALL_SIZE_MIB:.0f} MiB MALL) | "
        f"Raw GDDR6: {raw_bw_gbs:.1f} GB/s | Emp GDDR6: {emp_bw_gbs:.1f} GB/s | "
        f"FP16: {RAW_FP16_TFLOPS:.1f} TFLOP/s",
        ALL_30_LANES, regimes, STAGE_KEYS, 38,
        compute_regime_progression, raw_bw_gbs, emp_bw_gbs, audit_report,
    )


def build_json_payload(
    regimes: Sequence[Regime],
    raw_bw_gbs: float = RAW_GDDR6_BW_GBS,
    emp_bw_gbs: float = EMP_GDDR6_BW_GBS,
    audit_report: Optional[DirectoryAuditReport] = None,
) -> Dict[str, object]:
    """Serialize full 30-lane ledger, Roofline progression, and audit report."""
    hardware: Dict[str, object] = {
        "gpu": "AMD Radeon RX 7800 XT (gfx1101)", "rocm": "10.2",
        "compute_units": COMPUTE_UNITS, "raw_gddr6_bw_gbs": raw_bw_gbs,
        "emp_gddr6_bw_gbs": emp_bw_gbs, "raw_fp16_tflops": RAW_FP16_TFLOPS,
        "emp_fp16_tflops": EMP_FP16_TFLOPS, "mall_mib": MALL_SIZE_MIB,
        "headless_cap_mib": VRAM_HEADLESS_CAP_MIB,
    }
    return _r21._build_json_payload_core(
        ALL_30_LANES, validate_ledger_integrity, compute_regime_progression,
        hardware, regimes, raw_bw_gbs, emp_bw_gbs, audit_report,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return _r21._parse_ledger_args(
        "R22 Lane 10 Cumulative Elimination Ledger & Roofline Auditor.", 30, argv, include_emp_bw=True
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    return _r21._run_ledger_cli(
        args, ALL_30_LANES, validate_ledger_integrity, build_json_payload, format_summary, args.emp_bandwidth_gbs
    )


if __name__ == "__main__":
    raise SystemExit(main())
