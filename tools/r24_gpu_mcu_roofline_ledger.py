#!/usr/bin/env python3
"""R24 GPU-MCU Roofline Ledger for AMD Radeon RX 7800 XT (gfx1101).

Compares R20-R23 HIP Graph Baseline (30 WGP), R24 GPU-MCU Exclusive (29 Worker
WGP + 1 MCU WGP), and R24 GPU-MCU Shared-WGP0 (30 WGP) across 5 RX 7800 XT
scenarios at 540 GB/s empirical and 624 GB/s raw GDDR6 bandwidth.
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

RX7800XT_TOTAL_WGP = 30
RX7800XT_EXCLUSIVE_WORKER_WGP = 29
RX7800XT_TOTAL_CU = 60
RX7800XT_VRAM_GIB = 16.0
RX7800XT_SAFE_CAP_MIB = 15872
RX7800XT_EMPIRICAL_BW_GB_S = 540.0
RX7800XT_RAW_BW_GB_S = 624.0
RX7800XT_SUSTAINED_FP16_TFLOPS = 52.0
EXCLUSIVE_CORE_PENALTY_PCT = (
    (RX7800XT_EXCLUSIVE_WORKER_WGP - RX7800XT_TOTAL_WGP) / RX7800XT_TOTAL_WGP
) * 100.0


@dataclasses.dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    name: str
    track: str
    regime: str
    tokens_per_base_step: float
    bytes_per_step_gb: float
    flops_per_step_gflop: float
    host_roundtrip_us: float
    barrier_bubble_us: float
    moe_waste_us: float
    excl_host_rt_saved_us: float
    excl_barrier_saved_us: float
    excl_moe_waste_saved_us: float
    shared_host_rt_saved_us: float
    shared_barrier_saved_us: float
    shared_moe_waste_saved_us: float
    shared_wgp_fixed_overhead_us: float
    shared_wgp_compute_overhead_frac: float
    spec_base_accepted_tokens: float = 1.0
    spec_dyn_k_gain_tokens: float = 0.0
    spec_top2_tree_gain_tokens: float = 0.0
    spec_shadow_ngram_gain_tokens: float = 0.0
    spec_on_device_verify_overhead_us: float = 0.0
    prefill_bypass_recommended: bool = False


SCENARIOS: Tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        "t1_decode", "T1 Decode", "track_a", "memory_bound", 1.0, 4.50, 18.0,
        185.0, 210.0, 190.0, 160.0, 145.0, 140.0, 150.0, 135.0, 135.0, 35.0, 0.0,
    ),
    ScenarioSpec(
        "t3_spec_decode", "T3 Speculative Decode", "track_b", "memory_bound", 1.0, 5.10, 95.0,
        340.0, 260.0, 220.0, 295.0, 185.0, 160.0, 280.0, 170.0, 150.0, 45.0, 0.0,
        spec_base_accepted_tokens=2.40, spec_dyn_k_gain_tokens=0.28,
        spec_top2_tree_gain_tokens=0.34, spec_shadow_ngram_gain_tokens=0.23,
        spec_on_device_verify_overhead_us=180.0,
    ),
    ScenarioSpec(
        "batch_decode_c8", "Batch Decode c=8", "track_a", "memory_bound", 8.0, 6.40, 144.0,
        240.0, 280.0, 620.0, 205.0, 195.0, 470.0, 195.0, 180.0, 445.0, 55.0, 0.0,
    ),
    ScenarioSpec(
        "prefill_8k", "Prefill 8K", "track_a", "compute_bound", 8192.0, 48.0, 118000.0,
        210.0, 360.0, 480.0, 180.0, 240.0, 320.0, 170.0, 220.0, 300.0, 60.0, 0.0015,
        prefill_bypass_recommended=True,
    ),
    ScenarioSpec(
        "decode_32k", "Decode 32K", "track_a", "memory_bound", 1.0, 6.70, 42.0,
        195.0, 340.0, 195.0, 165.0, 245.0, 145.0, 155.0, 230.0, 135.0, 40.0, 0.0,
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


_BW_MODES: Tuple[Tuple[str, str, float, str], ...] = (
    ("empirical", "empirical_540gbs", RX7800XT_EMPIRICAL_BW_GB_S, "Empirical Bandwidth Ceiling (540 GB/s GDDR6)"),
    ("raw", "raw_624gbs", RX7800XT_RAW_BW_GB_S, "Raw Bandwidth Ceiling (624 GB/s GDDR6)"),
)


def _validate_scenario_disjointness(s: ScenarioSpec) -> None:
    """Enforce non-double-counting invariants on overhead budgets."""
    checks = (
        ("exclusive host_rt", s.excl_host_rt_saved_us, s.host_roundtrip_us),
        ("exclusive barrier", s.excl_barrier_saved_us, s.barrier_bubble_us),
        ("exclusive moe_waste", s.excl_moe_waste_saved_us, s.moe_waste_us),
        ("shared host_rt", s.shared_host_rt_saved_us, s.host_roundtrip_us),
        ("shared barrier", s.shared_barrier_saved_us, s.barrier_bubble_us),
        ("shared moe_waste", s.shared_moe_waste_saved_us, s.moe_waste_us),
    )
    for label, saved, budget in checks:
        if saved > budget:
            raise ValueError(f"{s.scenario_id}: {label} savings exceed budget")
    if s.track == "track_a" and any((
        s.spec_dyn_k_gain_tokens,
        s.spec_top2_tree_gain_tokens,
        s.spec_shadow_ngram_gain_tokens,
    )):
        raise ValueError(f"{s.scenario_id}: Track A scenario must not include Track B spec gains")


def evaluate_scenario(
    scenario: ScenarioSpec, bandwidth_gb_s: float, bandwidth_mode: str
) -> ScenarioEvaluation:
    _validate_scenario_disjointness(scenario)

    t_bw_us = (scenario.bytes_per_step_gb / bandwidth_gb_s) * 1e6
    t_compute_30_us = (scenario.flops_per_step_gflop / (RX7800XT_SUSTAINED_FP16_TFLOPS * 1e3)) * 1e6
    t_compute_29_us = t_compute_30_us * (RX7800XT_TOTAL_WGP / RX7800XT_EXCLUSIVE_WORKER_WGP)
    base_overhead_us = scenario.host_roundtrip_us + scenario.barrier_bubble_us + scenario.moe_waste_us

    is_tb = scenario.track == "track_b"
    base_eff_tokens = scenario.spec_base_accepted_tokens if is_tb else scenario.tokens_per_base_step
    r24_eff_tokens = (
        scenario.spec_base_accepted_tokens
        + scenario.spec_dyn_k_gain_tokens
        + scenario.spec_top2_tree_gain_tokens
        + scenario.spec_shadow_ngram_gain_tokens
        if is_tb
        else scenario.tokens_per_base_step
    )

    def _make_arch(
        arch_id: str,
        arch_name: str,
        worker_wgp: int,
        compute_us: float,
        host_saved: float,
        barrier_saved: float,
        moe_saved: float,
        shared_ovh_us: float,
        spec_verify_us: float,
        eff_tokens: float,
        base_tok_s: float | None,
        core_penalty_pct: float = 0.0,
    ) -> ArchMetrics:
        saved = host_saved + barrier_saved + moe_saved
        residual = base_overhead_us - saved
        floor_us = max(compute_us, t_bw_us)
        step_us = floor_us + residual + shared_ovh_us + spec_verify_us
        tok_s = (eff_tokens / step_us) * 1e6
        eff_bw = (scenario.bytes_per_step_gb / step_us) * 1e6
        delta_pct = 0.0 if base_tok_s is None else ((tok_s - base_tok_s) / base_tok_s) * 100.0
        return ArchMetrics(
            arch_id, arch_name, worker_wgp, compute_us, t_bw_us, floor_us,
            host_saved, barrier_saved, moe_saved, saved, residual,
            shared_ovh_us, spec_verify_us, step_us, eff_tokens,
            tok_s, eff_bw, delta_pct, core_penalty_pct,
        )

    baseline = _make_arch(
        "hip_graph_baseline", "R20-R23 HIP Graph Baseline (30 WGP)", RX7800XT_TOTAL_WGP,
        t_compute_30_us, 0.0, 0.0, 0.0, 0.0, 0.0, base_eff_tokens, None,
    )
    exclusive = _make_arch(
        "gpu_mcu_exclusive_29wgp", "R24 GPU-MCU Exclusive (29 Worker WGP)",
        RX7800XT_EXCLUSIVE_WORKER_WGP, t_compute_29_us,
        scenario.excl_host_rt_saved_us, scenario.excl_barrier_saved_us,
        scenario.excl_moe_waste_saved_us, 0.0, scenario.spec_on_device_verify_overhead_us,
        r24_eff_tokens, baseline.throughput_tok_s,
        EXCLUSIVE_CORE_PENALTY_PCT if scenario.regime == "compute_bound" else 0.0,
    )
    shared_ovh = (
        scenario.shared_wgp_fixed_overhead_us
        + t_compute_30_us * scenario.shared_wgp_compute_overhead_frac
    )
    shared = _make_arch(
        "gpu_mcu_shared_wgp0_30wgp", "R24 GPU-MCU Shared-WGP0 (30 WGP)", RX7800XT_TOTAL_WGP,
        t_compute_30_us, scenario.shared_host_rt_saved_us, scenario.shared_barrier_saved_us,
        scenario.shared_moe_waste_saved_us, shared_ovh, scenario.spec_on_device_verify_overhead_us,
        r24_eff_tokens, baseline.throughput_tok_s,
    )

    if scenario.prefill_bypass_recommended:
        recommended = "Shared-WGP0 or HIP-Graph Bypass"
        note = (
            "Compute-bound: Exclusive 29 WGP incurs honest -3.33% compute-core penalty "
            "(29/30 WGP); use Shared-WGP0 or HIP-Graph bypass for Prefill."
        )
    elif exclusive.throughput_tok_s >= shared.throughput_tok_s:
        recommended = "Exclusive 29 WGP"
        note = "Memory-bound: 29 WGP saturates GDDR6 bandwidth while eliminating WGP0 contention."
    else:
        recommended = "Shared-WGP0 (30 WGP)"
        note = "Shared-WGP0 yields highest theoretical ceiling."

    return ScenarioEvaluation(
        scenario.scenario_id, scenario.name, scenario.track, scenario.regime,
        bandwidth_mode, bandwidth_gb_s, (r24_eff_tokens / baseline.roofline_floor_us) * 1e6,
        baseline, exclusive, shared, recommended, note,
    )


def _selected_modes(bandwidth_mode: str) -> List[Tuple[str, float, str]]:
    return [
        (mode_key, bw, title)
        for flag, mode_key, bw, title in _BW_MODES
        if bandwidth_mode in (flag, "both")
    ]


def build_ledger(bandwidth_mode: str = "both") -> Dict[str, object]:
    evaluations = {
        mode_key: [dataclasses.asdict(evaluate_scenario(s, bw, mode_key)) for s in SCENARIOS]
        for mode_key, bw, _ in _selected_modes(bandwidth_mode)
    }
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
        b, e, s = ev.baseline, ev.exclusive_29wgp, ev.shared_wgp0_30wgp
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
        "--bandwidth-mode", choices=("empirical", "raw", "both"), default="both",
        help="Bandwidth ceiling to evaluate (default: both 540 GB/s empirical and 624 GB/s raw)",
    )
    parser.add_argument(
        "--format", choices=("markdown", "json"), default="markdown",
        help="Output format (default: markdown)",
    )
    args = parser.parse_args(argv)

    if args.format == "json":
        print(json.dumps(build_ledger(args.bandwidth_mode), indent=2))
        return 0

    print("# R24 GPU-MCU Roofline Ledger — AMD Radeon RX 7800 XT (gfx1101)")
    print(f"{THEORETICAL_DISCLAIMER}\n")
    modes = _selected_modes(args.bandwidth_mode)
    for idx, (mode_key, bw, title) in enumerate(modes):
        evals = [evaluate_scenario(s, bw, mode_key) for s in SCENARIOS]
        print(format_markdown_table(evals, title))
        if idx == 0 and len(modes) > 1:
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
