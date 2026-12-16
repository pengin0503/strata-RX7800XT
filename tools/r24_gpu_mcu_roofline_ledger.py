#!/usr/bin/env python3
"""R24 GPU-MCU Roofline Ledger for AMD Radeon RX 7800 XT (gfx1101).

Standard-library-only theoretical performance model comparing:
  1. R20-R23 HIP Graph Baseline (30 WGP)
  2. R24 GPU-MCU Exclusive (29 Worker WGP + 1 Dedicated MCU WGP)
  3. R24 GPU-MCU Shared-WGP0 (30 WGP, MCU co-scheduled on WGP0)

across 5 RX 7800 XT scenarios at both 540 GB/s empirical and 624 GB/s raw GDDR6
bandwidth. All reported figures are THEORETICAL MODEL CEILINGS pending physical
RX 7800 XT ABBA receipts (r22.abba.receipt.v1).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from typing import Dict, List, Tuple

THEORETICAL_DISCLAIMER = (
    "THEORETICAL MODEL CEILINGS ONLY — PENDING PHYSICAL RX 7800 XT ABBA RECEIPTS "
    "(r22.abba.receipt.v1)"
)

# AMD Radeon RX 7800 XT (gfx1101, RDNA3, Ubuntu 24.04.5 LTS, ROCm 10.2)
RX7800XT_TOTAL_WGP = 30
RX7800XT_EXCLUSIVE_WORKER_WGP = 29
RX7800XT_TOTAL_CU = 60
RX7800XT_VRAM_GIB = 16.0
RX7800XT_SAFE_CAP_MIB = 15872
RX7800XT_EMPIRICAL_BW_GB_S = 540.0
RX7800XT_RAW_BW_GB_S = 624.0
RX7800XT_SUSTAINED_FP16_TFLOPS = 52.0  # Sustained empirical FP16/BF16 WMMA on 30 WGP

EXCLUSIVE_CORE_PENALTY_PCT = (
    (RX7800XT_EXCLUSIVE_WORKER_WGP - RX7800XT_TOTAL_WGP) / RX7800XT_TOTAL_WGP
) * 100.0  # -3.3333...%


@dataclasses.dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    name: str
    track: str  # "track_a" or "track_b"
    regime: str  # "memory_bound" or "compute_bound"
    tokens_per_base_step: float  # 1.0 for T1/32K, 8.0 for Batch c=8, 8192.0 for Prefill 8K
    bytes_per_step_gb: float
    flops_per_step_gflop: float
    # Disjoint baseline non-overlapped overhead budgets (us/step)
    host_roundtrip_us: float
    barrier_bubble_us: float
    moe_waste_us: float
    # Non-double-counted savings per architecture (strictly <= baseline budget)
    excl_host_rt_saved_us: float
    excl_barrier_saved_us: float
    excl_moe_waste_saved_us: float
    shared_host_rt_saved_us: float
    shared_barrier_saved_us: float
    shared_moe_waste_saved_us: float
    # Shared-WGP0 co-residency overhead (us/step or fraction of compute)
    shared_wgp_fixed_overhead_us: float
    shared_wgp_compute_overhead_frac: float
    # Track B speculative decode parameters (0.0 for Track A scenarios)
    spec_base_accepted_tokens: float = 1.0
    spec_dyn_k_gain_tokens: float = 0.0
    spec_top2_tree_gain_tokens: float = 0.0
    spec_shadow_ngram_gain_tokens: float = 0.0
    spec_on_device_verify_overhead_us: float = 0.0
    prefill_bypass_recommended: bool = False


SCENARIOS: Tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        scenario_id="t1_decode",
        name="T1 Decode",
        track="track_a",
        regime="memory_bound",
        tokens_per_base_step=1.0,
        bytes_per_step_gb=4.50,
        flops_per_step_gflop=18.0,
        host_roundtrip_us=185.0,
        barrier_bubble_us=210.0,
        moe_waste_us=190.0,
        excl_host_rt_saved_us=160.0,
        excl_barrier_saved_us=145.0,
        excl_moe_waste_saved_us=140.0,
        shared_host_rt_saved_us=150.0,
        shared_barrier_saved_us=135.0,
        shared_moe_waste_saved_us=135.0,
        shared_wgp_fixed_overhead_us=35.0,
        shared_wgp_compute_overhead_frac=0.0,
    ),
    ScenarioSpec(
        scenario_id="t3_spec_decode",
        name="T3 Speculative Decode",
        track="track_b",
        regime="memory_bound",
        tokens_per_base_step=1.0,
        bytes_per_step_gb=5.10,
        flops_per_step_gflop=95.0,
        host_roundtrip_us=340.0,
        barrier_bubble_us=260.0,
        moe_waste_us=220.0,
        excl_host_rt_saved_us=295.0,
        excl_barrier_saved_us=185.0,
        excl_moe_waste_saved_us=160.0,
        shared_host_rt_saved_us=280.0,
        shared_barrier_saved_us=170.0,
        shared_moe_waste_saved_us=150.0,
        shared_wgp_fixed_overhead_us=45.0,
        shared_wgp_compute_overhead_frac=0.0,
        spec_base_accepted_tokens=2.40,
        spec_dyn_k_gain_tokens=0.28,
        spec_top2_tree_gain_tokens=0.34,
        spec_shadow_ngram_gain_tokens=0.23,
        spec_on_device_verify_overhead_us=180.0,
    ),
    ScenarioSpec(
        scenario_id="batch_decode_c8",
        name="Batch Decode c=8",
        track="track_a",
        regime="memory_bound",
        tokens_per_base_step=8.0,
        bytes_per_step_gb=6.40,
        flops_per_step_gflop=144.0,
        host_roundtrip_us=240.0,
        barrier_bubble_us=280.0,
        moe_waste_us=620.0,
        excl_host_rt_saved_us=205.0,
        excl_barrier_saved_us=195.0,
        excl_moe_waste_saved_us=470.0,
        shared_host_rt_saved_us=195.0,
        shared_barrier_saved_us=180.0,
        shared_moe_waste_saved_us=445.0,
        shared_wgp_fixed_overhead_us=55.0,
        shared_wgp_compute_overhead_frac=0.0,
    ),
    ScenarioSpec(
        scenario_id="prefill_8k",
        name="Prefill 8K",
        track="track_a",
        regime="compute_bound",
        tokens_per_base_step=8192.0,
        bytes_per_step_gb=48.0,
        flops_per_step_gflop=118000.0,
        host_roundtrip_us=210.0,
        barrier_bubble_us=360.0,
        moe_waste_us=480.0,
        excl_host_rt_saved_us=180.0,
        excl_barrier_saved_us=240.0,
        excl_moe_waste_saved_us=320.0,
        shared_host_rt_saved_us=170.0,
        shared_barrier_saved_us=220.0,
        shared_moe_waste_saved_us=300.0,
        shared_wgp_fixed_overhead_us=60.0,
        shared_wgp_compute_overhead_frac=0.0015,
        prefill_bypass_recommended=True,
    ),
    ScenarioSpec(
        scenario_id="decode_32k",
        name="Decode 32K",
        track="track_a",
        regime="memory_bound",
        tokens_per_base_step=1.0,
        bytes_per_step_gb=6.70,
        flops_per_step_gflop=42.0,
        host_roundtrip_us=195.0,
        barrier_bubble_us=340.0,
        moe_waste_us=195.0,
        excl_host_rt_saved_us=165.0,
        excl_barrier_saved_us=245.0,
        excl_moe_waste_saved_us=145.0,
        shared_host_rt_saved_us=155.0,
        shared_barrier_saved_us=230.0,
        shared_moe_waste_saved_us=135.0,
        shared_wgp_fixed_overhead_us=40.0,
        shared_wgp_compute_overhead_frac=0.0,
    ),
)


@dataclasses.dataclass(frozen=True)
class ArchMetrics:
    arch_id: str
    arch_name: str
    worker_wgp: int
    compute_us: float
    bw_us: float
    roofline_floor_us: float
    host_rt_saved_us: float
    barrier_saved_us: float
    moe_waste_saved_us: float
    total_overhead_saved_us: float
    residual_overhead_us: float
    shared_wgp_overhead_us: float
    spec_verify_overhead_us: float
    step_time_us: float
    effective_tokens_per_step: float
    throughput_tok_s: float
    effective_bw_gb_s: float
    delta_vs_baseline_pct: float
    compute_core_penalty_pct: float


@dataclasses.dataclass(frozen=True)
class ScenarioEvaluation:
    scenario_id: str
    scenario_name: str
    track: str
    regime: str
    bandwidth_mode: str
    bandwidth_gb_s: float
    roofline_ceiling_tok_s: float
    baseline: ArchMetrics
    exclusive_29wgp: ArchMetrics
    shared_wgp0_30wgp: ArchMetrics
    recommended_mode: str
    note: str


def _validate_scenario_disjointness(s: ScenarioSpec) -> None:
    """Enforce non-double-counting invariants on overhead budgets."""
    if s.excl_host_rt_saved_us > s.host_roundtrip_us:
        raise ValueError(f"{s.scenario_id}: exclusive host_rt savings exceed budget")
    if s.excl_barrier_saved_us > s.barrier_bubble_us:
        raise ValueError(f"{s.scenario_id}: exclusive barrier savings exceed budget")
    if s.excl_moe_waste_saved_us > s.moe_waste_us:
        raise ValueError(f"{s.scenario_id}: exclusive moe_waste savings exceed budget")
    if s.shared_host_rt_saved_us > s.host_roundtrip_us:
        raise ValueError(f"{s.scenario_id}: shared host_rt savings exceed budget")
    if s.shared_barrier_saved_us > s.barrier_bubble_us:
        raise ValueError(f"{s.scenario_id}: shared barrier savings exceed budget")
    if s.shared_moe_waste_saved_us > s.moe_waste_us:
        raise ValueError(f"{s.scenario_id}: shared moe_waste savings exceed budget")
    if s.track == "track_a":
        if (
            s.spec_dyn_k_gain_tokens != 0.0
            or s.spec_top2_tree_gain_tokens != 0.0
            or s.spec_shadow_ngram_gain_tokens != 0.0
        ):
            raise ValueError(f"{s.scenario_id}: Track A scenario must not include Track B spec gains")


def evaluate_scenario(
    scenario: ScenarioSpec, bandwidth_gb_s: float, bandwidth_mode: str
) -> ScenarioEvaluation:
    _validate_scenario_disjointness(scenario)

    # Base hardware roofline times (us/step)
    t_bw_us = (scenario.bytes_per_step_gb / bandwidth_gb_s) * 1e6
    t_compute_30_us = (scenario.flops_per_step_gflop / (RX7800XT_SUSTAINED_FP16_TFLOPS * 1e3)) * 1e6
    t_compute_29_us = t_compute_30_us * (RX7800XT_TOTAL_WGP / RX7800XT_EXCLUSIVE_WORKER_WGP)

    base_overhead_us = (
        scenario.host_roundtrip_us + scenario.barrier_bubble_us + scenario.moe_waste_us
    )

    # Effective tokens per step
    base_eff_tokens = (
        scenario.spec_base_accepted_tokens
        if scenario.track == "track_b"
        else scenario.tokens_per_base_step
    )
    r24_eff_tokens = (
        scenario.spec_base_accepted_tokens
        + scenario.spec_dyn_k_gain_tokens
        + scenario.spec_top2_tree_gain_tokens
        + scenario.spec_shadow_ngram_gain_tokens
        if scenario.track == "track_b"
        else scenario.tokens_per_base_step
    )

    # 1. R20-R23 HIP Graph Baseline (30 WGP)
    base_floor_us = max(t_compute_30_us, t_bw_us)
    base_step_us = base_floor_us + base_overhead_us
    base_tok_s = (base_eff_tokens / base_step_us) * 1e6
    base_eff_bw = (scenario.bytes_per_step_gb / base_step_us) * 1e6

    baseline = ArchMetrics(
        arch_id="hip_graph_baseline",
        arch_name="R20-R23 HIP Graph Baseline (30 WGP)",
        worker_wgp=RX7800XT_TOTAL_WGP,
        compute_us=t_compute_30_us,
        bw_us=t_bw_us,
        roofline_floor_us=base_floor_us,
        host_rt_saved_us=0.0,
        barrier_saved_us=0.0,
        moe_waste_saved_us=0.0,
        total_overhead_saved_us=0.0,
        residual_overhead_us=base_overhead_us,
        shared_wgp_overhead_us=0.0,
        spec_verify_overhead_us=0.0,
        step_time_us=base_step_us,
        effective_tokens_per_step=base_eff_tokens,
        throughput_tok_s=base_tok_s,
        effective_bw_gb_s=base_eff_bw,
        delta_vs_baseline_pct=0.0,
        compute_core_penalty_pct=0.0,
    )

    # 2. R24 GPU-MCU Exclusive (29 Worker WGP)
    excl_saved_us = (
        scenario.excl_host_rt_saved_us
        + scenario.excl_barrier_saved_us
        + scenario.excl_moe_waste_saved_us
    )
    excl_residual_us = base_overhead_us - excl_saved_us
    excl_floor_us = max(t_compute_29_us, t_bw_us)
    excl_step_us = excl_floor_us + excl_residual_us + scenario.spec_on_device_verify_overhead_us
    excl_tok_s = (r24_eff_tokens / excl_step_us) * 1e6
    excl_eff_bw = (scenario.bytes_per_step_gb / excl_step_us) * 1e6
    excl_delta_pct = ((excl_tok_s - base_tok_s) / base_tok_s) * 100.0
    excl_core_penalty_pct = (
        EXCLUSIVE_CORE_PENALTY_PCT if scenario.regime == "compute_bound" else 0.0
    )

    exclusive = ArchMetrics(
        arch_id="gpu_mcu_exclusive_29wgp",
        arch_name="R24 GPU-MCU Exclusive (29 Worker WGP)",
        worker_wgp=RX7800XT_EXCLUSIVE_WORKER_WGP,
        compute_us=t_compute_29_us,
        bw_us=t_bw_us,
        roofline_floor_us=excl_floor_us,
        host_rt_saved_us=scenario.excl_host_rt_saved_us,
        barrier_saved_us=scenario.excl_barrier_saved_us,
        moe_waste_saved_us=scenario.excl_moe_waste_saved_us,
        total_overhead_saved_us=excl_saved_us,
        residual_overhead_us=excl_residual_us,
        shared_wgp_overhead_us=0.0,
        spec_verify_overhead_us=scenario.spec_on_device_verify_overhead_us,
        step_time_us=excl_step_us,
        effective_tokens_per_step=r24_eff_tokens,
        throughput_tok_s=excl_tok_s,
        effective_bw_gb_s=excl_eff_bw,
        delta_vs_baseline_pct=excl_delta_pct,
        compute_core_penalty_pct=excl_core_penalty_pct,
    )

    # 3. R24 GPU-MCU Shared-WGP0 (30 WGP)
    shared_saved_us = (
        scenario.shared_host_rt_saved_us
        + scenario.shared_barrier_saved_us
        + scenario.shared_moe_waste_saved_us
    )
    shared_residual_us = base_overhead_us - shared_saved_us
    shared_wgp_ovh_us = (
        scenario.shared_wgp_fixed_overhead_us
        + t_compute_30_us * scenario.shared_wgp_compute_overhead_frac
    )
    shared_floor_us = max(t_compute_30_us, t_bw_us)
    shared_step_us = (
        shared_floor_us
        + shared_residual_us
        + shared_wgp_ovh_us
        + scenario.spec_on_device_verify_overhead_us
    )
    shared_tok_s = (r24_eff_tokens / shared_step_us) * 1e6
    shared_eff_bw = (scenario.bytes_per_step_gb / shared_step_us) * 1e6
    shared_delta_pct = ((shared_tok_s - base_tok_s) / base_tok_s) * 100.0

    shared = ArchMetrics(
        arch_id="gpu_mcu_shared_wgp0_30wgp",
        arch_name="R24 GPU-MCU Shared-WGP0 (30 WGP)",
        worker_wgp=RX7800XT_TOTAL_WGP,
        compute_us=t_compute_30_us,
        bw_us=t_bw_us,
        roofline_floor_us=shared_floor_us,
        host_rt_saved_us=scenario.shared_host_rt_saved_us,
        barrier_saved_us=scenario.shared_barrier_saved_us,
        moe_waste_saved_us=scenario.shared_moe_waste_saved_us,
        total_overhead_saved_us=shared_saved_us,
        residual_overhead_us=shared_residual_us,
        shared_wgp_overhead_us=shared_wgp_ovh_us,
        spec_verify_overhead_us=scenario.spec_on_device_verify_overhead_us,
        step_time_us=shared_step_us,
        effective_tokens_per_step=r24_eff_tokens,
        throughput_tok_s=shared_tok_s,
        effective_bw_gb_s=shared_eff_bw,
        delta_vs_baseline_pct=shared_delta_pct,
        compute_core_penalty_pct=0.0,
    )

    roofline_ceiling_tok_s = (r24_eff_tokens / base_floor_us) * 1e6

    if scenario.prefill_bypass_recommended:
        recommended = "Shared-WGP0 or HIP-Graph Bypass"
        note = (
            "Compute-bound: Exclusive 29 WGP incurs honest -3.33% compute-core penalty "
            "(29/30 WGP); use Shared-WGP0 or HIP-Graph bypass for Prefill."
        )
    elif exclusive.throughput_tok_s >= shared.throughput_tok_s:
        recommended = "Exclusive 29 WGP"
        note = (
            "Memory-bound: 29 WGP saturates GDDR6 bandwidth while eliminating WGP0 contention."
        )
    else:
        recommended = "Shared-WGP0 (30 WGP)"
        note = "Shared-WGP0 yields highest theoretical ceiling."

    return ScenarioEvaluation(
        scenario_id=scenario.scenario_id,
        scenario_name=scenario.name,
        track=scenario.track,
        regime=scenario.regime,
        bandwidth_mode=bandwidth_mode,
        bandwidth_gb_s=bandwidth_gb_s,
        roofline_ceiling_tok_s=roofline_ceiling_tok_s,
        baseline=baseline,
        exclusive_29wgp=exclusive,
        shared_wgp0_30wgp=shared,
        recommended_mode=recommended,
        note=note,
    )


def build_ledger(bandwidth_mode: str = "both") -> Dict[str, object]:
    modes: List[Tuple[str, float]] = []
    if bandwidth_mode in ("empirical", "both"):
        modes.append(("empirical_540gbs", RX7800XT_EMPIRICAL_BW_GB_S))
    if bandwidth_mode in ("raw", "both"):
        modes.append(("raw_624gbs", RX7800XT_RAW_BW_GB_S))

    evaluations: Dict[str, List[Dict[str, object]]] = {}
    for mode_key, bw in modes:
        evals = [evaluate_scenario(s, bw, mode_key) for s in SCENARIOS]
        evaluations[mode_key] = [dataclasses.asdict(ev) for ev in evals]

    return {
        "schema": "r24.gpu_mcu.roofline_ledger.v1",
        "receipt_target_schema": "r22.abba.receipt.v1",
        "disclaimer": THEORETICAL_DISCLAIMER,
        "hardware": {
            "gpu": "AMD Radeon RX 7800 XT (gfx1101, RDNA3)",
            "total_wgp": RX7800XT_TOTAL_WGP,
            "exclusive_worker_wgp": RX7800XT_EXCLUSIVE_WORKER_WGP,
            "total_cu": RX7800XT_TOTAL_CU,
            "vram_gib": RX7800XT_VRAM_GIB,
            "safe_cap_mib": RX7800XT_SAFE_CAP_MIB,
            "empirical_bandwidth_gb_s": RX7800XT_EMPIRICAL_BW_GB_S,
            "raw_bandwidth_gb_s": RX7800XT_RAW_BW_GB_S,
            "sustained_fp16_tflops": RX7800XT_SUSTAINED_FP16_TFLOPS,
            "exclusive_core_penalty_pct": round(EXCLUSIVE_CORE_PENALTY_PCT, 4),
            "os_rocm": "Ubuntu 24.04.5 LTS / ROCm 10.2",
        },
        "evaluations": evaluations,
    }


def format_markdown_table(evals: List[ScenarioEvaluation], title: str) -> str:
    lines = [
        f"### {title}",
        f"> **{THEORETICAL_DISCLAIMER}**",
        "",
        "| Scenario | Track | Regime | R20-R23 HIP Graph (tok/s) | R24 Exclusive 29 WGP (tok/s, Δ%) | R24 Shared-WGP0 30 WGP (tok/s, Δ%) | Overhead Saved Excl/Sh (us) | Recommended Mode |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for ev in evals:
        b = ev.baseline
        e = ev.exclusive_29wgp
        s = ev.shared_wgp0_30wgp
        lines.append(
            f"| {ev.scenario_name} | {ev.track.upper()} | {ev.regime} "
            f"| {b.throughput_tok_s:,.2f} "
            f"| {e.throughput_tok_s:,.2f} ({e.delta_vs_baseline_pct:+.2f}%) "
            f"| {s.throughput_tok_s:,.2f} ({s.delta_vs_baseline_pct:+.2f}%) "
            f"| {e.total_overhead_saved_us:.0f} / {s.total_overhead_saved_us:.0f} "
            f"| {ev.recommended_mode} |"
        )
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="R24 GPU-MCU Roofline Ledger for AMD Radeon RX 7800 XT (gfx1101)"
    )
    parser.add_argument(
        "--bandwidth-mode",
        choices=("empirical", "raw", "both"),
        default="both",
        help="Bandwidth ceiling to evaluate (default: both 540 GB/s empirical and 624 GB/s raw)",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown)",
    )
    args = parser.parse_args(argv)

    if args.format == "json":
        ledger = build_ledger(args.bandwidth_mode)
        print(json.dumps(ledger, indent=2))
        return 0

    print(f"# R24 GPU-MCU Roofline Ledger — AMD Radeon RX 7800 XT (gfx1101)")
    print(f"{THEORETICAL_DISCLAIMER}\n")
    if args.bandwidth_mode in ("empirical", "both"):
        emp_evals = [
            evaluate_scenario(s, RX7800XT_EMPIRICAL_BW_GB_S, "empirical_540gbs")
            for s in SCENARIOS
        ]
        print(format_markdown_table(emp_evals, "Empirical Bandwidth Ceiling (540 GB/s GDDR6)"))
        print()
    if args.bandwidth_mode in ("raw", "both"):
        raw_evals = [
            evaluate_scenario(s, RX7800XT_RAW_BW_GB_S, "raw_624gbs") for s in SCENARIOS
        ]
        print(format_markdown_table(raw_evals, "Raw Bandwidth Ceiling (624 GB/s GDDR6)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
