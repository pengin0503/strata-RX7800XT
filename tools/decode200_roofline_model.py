#!/usr/bin/env python3
"""RX 7800 XT (gfx1101) Theoretical Decode-200 Roofline Model (CLI + Library).

ANALYTICAL ROOFLINE MODEL ONLY — NEVER MEASURED GPU NUMBERS.

Models the theoretical decode ceiling on AMD Radeon RX 7800 XT (gfx1101:
624 GB/s GDDR6, 64 MiB MALL ~1.6 TB/s effective, 60 CUs, Wave32, 15,872 MiB VRAM)
across JA, Code, 32K, and 128K workloads:
  - Exact minimum DRAM bytes/round breakdown:
      active routed experts + dense projections + HC + lm_head + KV + GDN + PLE
  - 64 MiB MALL (Infinity Cache) hit-rate impact on effective bandwidth
  - Kernel launch-overhead floor (dispatches * launch_us) & launch collapse savings
  - Theoretical max tok/s vs. accepted_tok/round (1.0 .. 3.5) compared against
    the historical ee5cd1799 baseline (14.24 ms/round) and post-Wave1+2 projected
    critical-path budget.

Pure Python 3.11+ standard library; zero GPU hardware required.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from typing import Any, Mapping, Sequence

MODEL_KIND: str = "ANALYTICAL_ROOFLINE_MODEL_NOT_MEASURED_GPU"
ANALYTICAL_DISCLAIMER: str = (
    "ANALYTICAL ROOFLINE MODEL ONLY — NOT MEASURED GPU NUMBERS. "
    "Projected post-Wave1+2 budgets and theoretical ceilings require live paired A/B "
    "hardware verification on RX 7800 XT (gfx1101) before promotion."
)

BASELINE_ROUND_MS: float = 14.24
TARGET_DECODE_TOK_S: float = 200.0
DEFAULT_ACCEPTED_POINTS: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
WORKLOAD_ORDER: tuple[str, ...] = ("ja", "code", "ctx_32k", "ctx_128k")


def _check_positive(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return f


def _check_non_negative(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def _check_unit_interval(val: float, name: str) -> float:
    f = _check_non_negative(val, name)
    if f > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {val!r}")
    return f


@dataclass(frozen=True)
class Rx7800XtHardwareSpec:
    """AMD Radeon RX 7800 XT (gfx1101 / Navi 32) analytical hardware parameters."""

    arch: str = "gfx1101"
    gpu_name: str = "AMD Radeon RX 7800 XT"
    gddr6_bw_gb_s: float = 624.0
    sustained_gddr6_bw_gb_s: float = 530.0
    mall_mib: float = 64.0
    mall_bw_gb_s: float = 1600.0
    cu_count: int = 60
    wave_size: int = 32
    vram_mib: int = 15872
    launch_us: float = 2.8

    def validate(self) -> None:
        _check_positive(self.gddr6_bw_gb_s, "gddr6_bw_gb_s")
        _check_positive(self.sustained_gddr6_bw_gb_s, "sustained_gddr6_bw_gb_s")
        _check_positive(self.mall_mib, "mall_mib")
        _check_positive(self.mall_bw_gb_s, "mall_bw_gb_s")
        _check_positive(float(self.cu_count), "cu_count")
        if self.wave_size != 32:
            raise ValueError(f"gfx1101 wave_size must be 32, got {self.wave_size}")
        _check_positive(float(self.vram_mib), "vram_mib")
        _check_non_negative(self.launch_us, "launch_us")


@dataclass(frozen=True)
class WorkloadProfile:
    """Analytical workload parameters for RX 7800 XT decode roofline modeling."""

    key: str
    label: str
    context_tokens: int
    verify_window_tokens: int
    reference_accepted_tok_per_round: float
    # Component traffic parameters (bytes/round before MALL filtering)
    n_layers: int
    n_attn_layers: int
    n_gdn_layers: int
    distinct_experts_per_layer: float
    expert_bytes_each: int
    dense_proj_bytes_per_layer: int
    hc_bytes_per_layer_baseline: int
    hc_bytes_per_layer_wave12: int
    target_lm_head_bytes: int
    mtp_lm_head_bytes: int
    kv_active_tokens: int
    kv_bytes_per_token_per_attn_layer: int
    gdn_state_bytes_per_layer: int
    gdn_rw_factor_baseline: float
    gdn_rw_factor_wave12: float
    ple_bytes_per_layer_per_token: int
    # MALL hit rates (0..1)
    mall_hit_rate_baseline: float
    mall_hit_rate_wave12: float
    # Kernel dispatches/round
    dispatches_baseline: int
    dispatches_wave12: int
    # Baseline & projected post-Wave1+2 critical-path round times (analytical only)
    baseline_round_ms: float
    projected_wave12_round_ms: float


DEFAULT_HW = Rx7800XtHardwareSpec()

# Representative analytical workload profiles for Qwen4-35B-A3B Swift (IQ3_XXS + Q8_0 PLE + MTP Q4)
# on RX 7800 XT (gfx1101, 15,872 MiB VRAM). These are analytical byte/dispatch models, NOT GPU measurements.
DEFAULT_WORKLOADS: dict[str, WorkloadProfile] = {
    "ja": WorkloadProfile(
        key="ja",
        label="JA Short (512 ctx)",
        context_tokens=512,
        verify_window_tokens=4,
        reference_accepted_tok_per_round=1.61,
        n_layers=48,
        n_attn_layers=12,
        n_gdn_layers=36,
        distinct_experts_per_layer=9.5,
        expert_bytes_each=2_621_440,  # ~2.50 MiB IQ3_XXS routed expert blob
        dense_proj_bytes_per_layer=10_485_760,  # ~10.0 MiB dense QKV/O + shared expert + router
        hc_bytes_per_layer_baseline=14_155_776,  # ~13.5 MiB/layer (~679 MB/round total)
        hc_bytes_per_layer_wave12=7_340_032,  # ~7.0 MiB/layer after Wave1+2 HC superfusion
        target_lm_head_bytes=210_000_000,  # ~210 MB Q4/Q6 target lm_head
        mtp_lm_head_bytes=120_000_000,  # ~120 MB 95K draft vocab MTP head
        kv_active_tokens=512,
        kv_bytes_per_token_per_attn_layer=1024,  # K/V quantized heads per attn layer
        gdn_state_bytes_per_layer=2_097_152,  # 2 MiB recurrent state/layer
        gdn_rw_factor_baseline=2.5,
        gdn_rw_factor_wave12=1.0,  # zero-copy rollback/commit
        ple_bytes_per_layer_per_token=65_536,  # 64 KiB Q8_0 PLE row/layer/token
        mall_hit_rate_baseline=0.14,
        mall_hit_rate_wave12=0.26,
        dispatches_baseline=520,
        dispatches_wave12=190,
        baseline_round_ms=BASELINE_ROUND_MS,
        projected_wave12_round_ms=7.85,
    ),
    "code": WorkloadProfile(
        key="code",
        label="Code Short (512 ctx)",
        context_tokens=512,
        verify_window_tokens=4,
        reference_accepted_tok_per_round=2.20,
        n_layers=48,
        n_attn_layers=12,
        n_gdn_layers=36,
        distinct_experts_per_layer=9.0,
        expert_bytes_each=2_621_440,
        dense_proj_bytes_per_layer=10_485_760,
        hc_bytes_per_layer_baseline=14_155_776,
        hc_bytes_per_layer_wave12=7_340_032,
        target_lm_head_bytes=210_000_000,
        mtp_lm_head_bytes=120_000_000,
        kv_active_tokens=512,
        kv_bytes_per_token_per_attn_layer=1024,
        gdn_state_bytes_per_layer=2_097_152,
        gdn_rw_factor_baseline=2.5,
        gdn_rw_factor_wave12=1.0,
        ple_bytes_per_layer_per_token=65_536,
        mall_hit_rate_baseline=0.16,
        mall_hit_rate_wave12=0.28,
        dispatches_baseline=520,
        dispatches_wave12=185,
        baseline_round_ms=BASELINE_ROUND_MS,
        projected_wave12_round_ms=7.65,
    ),
    "ctx_32k": WorkloadProfile(
        key="ctx_32k",
        label="32K Needle (32,768 ctx)",
        context_tokens=32768,
        verify_window_tokens=4,
        reference_accepted_tok_per_round=2.15,
        n_layers=48,
        n_attn_layers=12,
        n_gdn_layers=36,
        distinct_experts_per_layer=9.5,
        expert_bytes_each=2_621_440,
        dense_proj_bytes_per_layer=10_485_760,
        hc_bytes_per_layer_baseline=14_155_776,
        hc_bytes_per_layer_wave12=7_340_032,
        target_lm_head_bytes=210_000_000,
        mtp_lm_head_bytes=120_000_000,
        kv_active_tokens=8192,  # QSA top-k selected + hot window at 32K
        kv_bytes_per_token_per_attn_layer=1024,
        gdn_state_bytes_per_layer=2_097_152,
        gdn_rw_factor_baseline=2.5,
        gdn_rw_factor_wave12=1.0,
        ple_bytes_per_layer_per_token=65_536,
        mall_hit_rate_baseline=0.12,
        mall_hit_rate_wave12=0.23,
        dispatches_baseline=548,
        dispatches_wave12=202,
        baseline_round_ms=14.65,
        projected_wave12_round_ms=8.35,
    ),
    "ctx_128k": WorkloadProfile(
        key="ctx_128k",
        label="128K Long Context (131,072 ctx)",
        context_tokens=131072,
        verify_window_tokens=4,
        reference_accepted_tok_per_round=1.95,
        n_layers=48,
        n_attn_layers=12,
        n_gdn_layers=36,
        distinct_experts_per_layer=10.0,
        expert_bytes_each=2_621_440,
        dense_proj_bytes_per_layer=10_485_760,
        hc_bytes_per_layer_baseline=14_155_776,
        hc_bytes_per_layer_wave12=7_340_032,
        target_lm_head_bytes=210_000_000,
        mtp_lm_head_bytes=120_000_000,
        kv_active_tokens=24576,  # QSA top-k + hot window + index scan at 128K
        kv_bytes_per_token_per_attn_layer=1024,
        gdn_state_bytes_per_layer=2_097_152,
        gdn_rw_factor_baseline=2.5,
        gdn_rw_factor_wave12=1.0,
        ple_bytes_per_layer_per_token=65_536,
        mall_hit_rate_baseline=0.09,
        mall_hit_rate_wave12=0.19,
        dispatches_baseline=584,
        dispatches_wave12=218,
        baseline_round_ms=16.80,
        projected_wave12_round_ms=9.45,
    ),
}


@dataclass(frozen=True)
class DramBytesBreakdown:
    """Exact minimum DRAM byte budget per decode round before MALL filtering."""

    active_routed_experts_bytes: int
    dense_projections_bytes: int
    hc_bytes: int
    lm_head_bytes: int
    kv_bytes: int
    gdn_bytes: int
    ple_bytes: int
    total_bytes: int

    @property
    def total_mib(self) -> float:
        return self.total_bytes / (1024.0 * 1024.0)

    @property
    def total_gb(self) -> float:
        return self.total_bytes / 1e9


@dataclass(frozen=True)
class LaunchCollapseMetrics:
    """Kernel dispatch floor and launch collapse savings."""

    baseline_dispatches: int
    collapsed_dispatches: int
    dispatches_saved: int
    reduction_pct: float
    launch_us: float
    baseline_floor_ms: float
    collapsed_floor_ms: float
    saved_ms: float


@dataclass(frozen=True)
class RooflineTiming:
    """Analytical memory + launch-overhead floor for a single decode round."""

    total_bytes: int
    mall_hit_rate: float
    mall_bytes: float
    dram_bytes: float
    effective_bw_gb_s: float
    mem_time_peak_ms: float
    mem_time_sustained_ms: float
    launch_floor_ms: float
    roofline_peak_round_ms: float
    roofline_sustained_round_ms: float


def compute_dram_bytes_breakdown(
    profile: WorkloadProfile,
    *,
    post_wave12: bool = True,
) -> DramBytesBreakdown:
    """Compute exact minimum DRAM bytes/round across all 7 decode subsystems."""
    active_routed_experts = int(round(profile.n_layers * profile.distinct_experts_per_layer * profile.expert_bytes_each))
    dense_projections = int(profile.n_layers * profile.dense_proj_bytes_per_layer)
    hc_per_layer = profile.hc_bytes_per_layer_wave12 if post_wave12 else profile.hc_bytes_per_layer_baseline
    hc = int(profile.n_layers * hc_per_layer)
    lm_head = int(profile.target_lm_head_bytes + profile.mtp_lm_head_bytes)
    kv = int(profile.n_attn_layers * profile.kv_active_tokens * profile.kv_bytes_per_token_per_attn_layer)
    gdn_rw = profile.gdn_rw_factor_wave12 if post_wave12 else profile.gdn_rw_factor_baseline
    gdn = int(round(profile.n_gdn_layers * profile.gdn_state_bytes_per_layer * gdn_rw))
    ple = int(profile.n_layers * profile.ple_bytes_per_layer_per_token * profile.verify_window_tokens)
    total = active_routed_experts + dense_projections + hc + lm_head + kv + gdn + ple
    return DramBytesBreakdown(
        active_routed_experts_bytes=active_routed_experts,
        dense_projections_bytes=dense_projections,
        hc_bytes=hc,
        lm_head_bytes=lm_head,
        kv_bytes=kv,
        gdn_bytes=gdn,
        ple_bytes=ple,
        total_bytes=total,
    )


def compute_launch_floor_ms(dispatches: int, launch_us: float) -> float:
    """Kernel launch-overhead floor in ms: dispatches * launch_us / 1000."""
    if isinstance(dispatches, bool) or not isinstance(dispatches, int) or dispatches < 0:
        raise ValueError(f"dispatches must be a non-negative integer, got {dispatches!r}")
    us = _check_non_negative(launch_us, "launch_us")
    return (dispatches * us) / 1000.0


def compute_launch_collapse(
    baseline_dispatches: int,
    collapsed_dispatches: int,
    launch_us: float = DEFAULT_HW.launch_us,
) -> LaunchCollapseMetrics:
    """Quantify dispatch reduction and launch-overhead floor savings."""
    base_ms = compute_launch_floor_ms(baseline_dispatches, launch_us)
    col_ms = compute_launch_floor_ms(collapsed_dispatches, launch_us)
    saved = baseline_dispatches - collapsed_dispatches
    pct = (100.0 * saved / baseline_dispatches) if baseline_dispatches > 0 else 0.0
    return LaunchCollapseMetrics(
        baseline_dispatches=baseline_dispatches,
        collapsed_dispatches=collapsed_dispatches,
        dispatches_saved=saved,
        reduction_pct=pct,
        launch_us=float(launch_us),
        baseline_floor_ms=base_ms,
        collapsed_floor_ms=col_ms,
        saved_ms=base_ms - col_ms,
    )


def compute_roofline_timing(
    total_bytes: int,
    *,
    mall_hit_rate: float,
    dispatches: int,
    hw: Rx7800XtHardwareSpec = DEFAULT_HW,
) -> RooflineTiming:
    """Compute memory-time (with MALL hit rate) + launch-overhead floor for one round."""
    hw.validate()
    if isinstance(total_bytes, bool) or not isinstance(total_bytes, int) or total_bytes <= 0:
        raise ValueError(f"total_bytes must be a positive integer, got {total_bytes!r}")
    h = _check_unit_interval(mall_hit_rate, "mall_hit_rate")

    mall_bytes = total_bytes * h
    dram_bytes = total_bytes * (1.0 - h)

    # 1 GB/s = 1e9 bytes/s = 1e6 bytes/ms
    mem_time_peak_ms = (mall_bytes / (hw.mall_bw_gb_s * 1e6)) + (dram_bytes / (hw.gddr6_bw_gb_s * 1e6))
    mem_time_sustained_ms = (mall_bytes / (hw.mall_bw_gb_s * 1e6)) + (
        dram_bytes / (hw.sustained_gddr6_bw_gb_s * 1e6)
    )
    effective_bw_gb_s = (total_bytes / 1e6) / mem_time_peak_ms
    launch_floor_ms = compute_launch_floor_ms(dispatches, hw.launch_us)

    # Additive floor: memory transfer time + non-overlapped dispatch floor
    roofline_peak_round_ms = mem_time_peak_ms + launch_floor_ms
    roofline_sustained_round_ms = mem_time_sustained_ms + launch_floor_ms

    return RooflineTiming(
        total_bytes=total_bytes,
        mall_hit_rate=h,
        mall_bytes=mall_bytes,
        dram_bytes=dram_bytes,
        effective_bw_gb_s=effective_bw_gb_s,
        mem_time_peak_ms=mem_time_peak_ms,
        mem_time_sustained_ms=mem_time_sustained_ms,
        launch_floor_ms=launch_floor_ms,
        roofline_peak_round_ms=roofline_peak_round_ms,
        roofline_sustained_round_ms=roofline_sustained_round_ms,
    )


def decode_tok_s(accepted_tok_per_round: float, round_ms: float) -> float:
    """Compute effective decode throughput = 1000 * accepted_tok_per_round / round_ms."""
    acc = _check_positive(accepted_tok_per_round, "accepted_tok_per_round")
    ms = _check_positive(round_ms, "round_ms")
    return 1000.0 * acc / ms


def evaluate_workload_roofline(
    profile: WorkloadProfile,
    *,
    hw: Rx7800XtHardwareSpec = DEFAULT_HW,
    accepted_points: Sequence[float] = DEFAULT_ACCEPTED_POINTS,
    mall_hit_rate_override: float | None = None,
) -> dict[str, Any]:
    """Evaluate baseline vs post-Wave1+2 analytical roofline for a single workload."""
    hw.validate()
    bytes_base = compute_dram_bytes_breakdown(profile, post_wave12=False)
    bytes_w12 = compute_dram_bytes_breakdown(profile, post_wave12=True)

    mall_base = (
        _check_unit_interval(mall_hit_rate_override, "mall_hit_rate_override")
        if mall_hit_rate_override is not None
        else profile.mall_hit_rate_baseline
    )
    mall_w12 = (
        _check_unit_interval(mall_hit_rate_override, "mall_hit_rate_override")
        if mall_hit_rate_override is not None
        else profile.mall_hit_rate_wave12
    )

    timing_base = compute_roofline_timing(
        bytes_base.total_bytes,
        mall_hit_rate=mall_base,
        dispatches=profile.dispatches_baseline,
        hw=hw,
    )
    timing_w12 = compute_roofline_timing(
        bytes_w12.total_bytes,
        mall_hit_rate=mall_w12,
        dispatches=profile.dispatches_wave12,
        hw=hw,
    )
    collapse = compute_launch_collapse(
        profile.dispatches_baseline,
        profile.dispatches_wave12,
        launch_us=hw.launch_us,
    )

    sweep: list[dict[str, Any]] = []
    for pt in accepted_points:
        acc = _check_positive(pt, "accepted_tok_per_round")
        peak_tps = decode_tok_s(acc, timing_w12.roofline_peak_round_ms)
        sustained_tps = decode_tok_s(acc, timing_w12.roofline_sustained_round_ms)
        base_tps = decode_tok_s(acc, profile.baseline_round_ms)
        proj_tps = decode_tok_s(acc, profile.projected_wave12_round_ms)
        req_ms_200 = 1000.0 * acc / TARGET_DECODE_TOK_S
        sweep.append(
            {
                "accepted_tok_per_round": round(acc, 3),
                "required_max_ms_for_200_tok_s": round(req_ms_200, 3),
                "baseline_tok_s": round(base_tps, 2),
                "projected_wave12_tok_s": round(proj_tps, 2),
                "roofline_sustained_tok_s": round(sustained_tps, 2),
                "roofline_peak_tok_s": round(peak_tps, 2),
                "hits_200_roofline_peak": peak_tps >= TARGET_DECODE_TOK_S,
                "hits_200_projected_wave12": proj_tps >= TARGET_DECODE_TOK_S,
            }
        )

    ref_acc = profile.reference_accepted_tok_per_round
    return {
        "workload": profile.key,
        "label": profile.label,
        "context_tokens": profile.context_tokens,
        "verify_window_tokens": profile.verify_window_tokens,
        "reference_accepted_tok_per_round": ref_acc,
        "dram_bytes_baseline": asdict(bytes_base),
        "dram_bytes_wave12": asdict(bytes_w12),
        "dram_bytes_saved": bytes_base.total_bytes - bytes_w12.total_bytes,
        "launch_collapse": asdict(collapse),
        "roofline_timing_baseline": asdict(timing_base),
        "roofline_timing_wave12": asdict(timing_w12),
        "baseline_round_ms": profile.baseline_round_ms,
        "projected_wave12_round_ms": profile.projected_wave12_round_ms,
        "reference_baseline_tok_s": round(decode_tok_s(ref_acc, profile.baseline_round_ms), 2),
        "reference_projected_wave12_tok_s": round(decode_tok_s(ref_acc, profile.projected_wave12_round_ms), 2),
        "reference_roofline_peak_tok_s": round(decode_tok_s(ref_acc, timing_w12.roofline_peak_round_ms), 2),
        "accepted_sweep": sweep,
    }


def build_roofline_report(
    *,
    hw: Rx7800XtHardwareSpec = DEFAULT_HW,
    workload_keys: Sequence[str] = WORKLOAD_ORDER,
    accepted_points: Sequence[float] = DEFAULT_ACCEPTED_POINTS,
    mall_hit_rate_override: float | None = None,
) -> dict[str, Any]:
    """Build complete multi-workload RX 7800 XT analytical roofline report."""
    hw.validate()
    workloads_out: list[dict[str, Any]] = []
    for key in workload_keys:
        if key not in DEFAULT_WORKLOADS:
            raise ValueError(f"Unknown workload {key!r}. Valid workloads: {', '.join(WORKLOAD_ORDER)}")
        workloads_out.append(
            evaluate_workload_roofline(
                DEFAULT_WORKLOADS[key],
                hw=hw,
                accepted_points=accepted_points,
                mall_hit_rate_override=mall_hit_rate_override,
            )
        )
    return {
        "model_kind": MODEL_KIND,
        "is_measured_gpu": False,
        "disclaimer": ANALYTICAL_DISCLAIMER,
        "target_decode_tok_s": TARGET_DECODE_TOK_S,
        "historical_baseline_round_ms": BASELINE_ROUND_MS,
        "hardware": asdict(hw),
        "workloads": workloads_out,
    }


def format_report_table(report: Mapping[str, Any]) -> str:
    """Render a concise human-readable analytical roofline summary table."""
    hw = report["hardware"]
    lines: list[str] = [
        f"=== RX 7800 XT ({hw['arch']}) Theoretical Decode-200 Roofline Model ===",
        f"Status: {report['model_kind']} (is_measured_gpu={report['is_measured_gpu']})",
        f"Note:   {report['disclaimer']}",
        (
            f"HW:     {hw['gpu_name']} | GDDR6 {hw['gddr6_bw_gb_s']:.0f} GB/s peak "
            f"({hw['sustained_gddr6_bw_gb_s']:.0f} GB/s sustained) | "
            f"MALL {hw['mall_mib']:.0f} MiB @ {hw['mall_bw_gb_s']:.0f} GB/s | "
            f"{hw['cu_count']} CUs Wave{hw['wave_size']} | {hw['vram_mib']} MiB VRAM | "
            f"launch={hw['launch_us']:.2f} us"
        ),
        "",
        "Workload Summary (Analytical Roofline vs. Historical 14.24 ms Baseline & Projected Wave1+2):",
        (
            f"{'Workload':<10} {'MinBytes(MB)':>12} {'MALL%':>6} {'Disp(B->W)':>12} "
            f"{'Launch(ms)':>10} {'RoofPeak(ms)':>12} {'ProjW12(ms)':>11} {'RefAcc':>7} "
            f"{'Base(t/s)':>10} {'Proj(t/s)':>10} {'Roof(t/s)':>10}"
        ),
        "-" * 118,
    ]
    for w in report["workloads"]:
        w12_b = w["dram_bytes_wave12"]["total_bytes"] / 1e6
        mall_pct = w["roofline_timing_wave12"]["mall_hit_rate"] * 100.0
        lc = w["launch_collapse"]
        disp_str = f"{lc['baseline_dispatches']}->{lc['collapsed_dispatches']}"
        lines.append(
            f"{w['workload']:<10} {w12_b:>12.1f} {mall_pct:>5.1f}% {disp_str:>12} "
            f"{w['roofline_timing_wave12']['launch_floor_ms']:>10.3f} "
            f"{w['roofline_timing_wave12']['roofline_peak_round_ms']:>12.3f} "
            f"{w['projected_wave12_round_ms']:>11.2f} {w['reference_accepted_tok_per_round']:>7.2f} "
            f"{w['reference_baseline_tok_s']:>10.1f} {w['reference_projected_wave12_tok_s']:>10.1f} "
            f"{w['reference_roofline_peak_tok_s']:>10.1f}"
        )

    lines.append("")
    lines.append("Accepted tok/round Sweep (Analytical tok/s: Base | ProjW12 | RoofPeak):")
    for w in report["workloads"]:
        pts = "  ".join(
            f"acc={row['accepted_tok_per_round']:.1f}:"
            f"{row['baseline_tok_s']:.0f}|{row['projected_wave12_tok_s']:.0f}|{row['roofline_peak_tok_s']:.0f}"
            for row in w["accepted_sweep"]
        )
        lines.append(f"  {w['workload']:<9} {pts}")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RX 7800 XT (gfx1101) Theoretical Decode-200 Roofline Calculator (Analytical Only)."
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    parser.add_argument(
        "--workloads",
        nargs="+",
        choices=WORKLOAD_ORDER,
        default=list(WORKLOAD_ORDER),
        help="Workloads to evaluate (default: all four: ja code ctx_32k ctx_128k)",
    )
    parser.add_argument(
        "--gddr6-bw",
        type=float,
        default=DEFAULT_HW.gddr6_bw_gb_s,
        help="Peak GDDR6 bandwidth in GB/s (default: 624.0)",
    )
    parser.add_argument(
        "--sustained-bw",
        type=float,
        default=DEFAULT_HW.sustained_gddr6_bw_gb_s,
        help="Sustained GDDR6 bandwidth in GB/s (default: 530.0)",
    )
    parser.add_argument(
        "--mall-bw",
        type=float,
        default=DEFAULT_HW.mall_bw_gb_s,
        help="Effective 64 MiB MALL bandwidth in GB/s (default: 1600.0)",
    )
    parser.add_argument(
        "--mall-hit-rate",
        type=float,
        default=None,
        help="Optional uniform MALL hit-rate override in [0.0, 1.0]",
    )
    parser.add_argument(
        "--launch-us",
        type=float,
        default=DEFAULT_HW.launch_us,
        help="Kernel launch overhead in microseconds per dispatch (default: 2.8)",
    )
    parser.add_argument(
        "--accepted-points",
        nargs="+",
        type=float,
        default=list(DEFAULT_ACCEPTED_POINTS),
        help="accepted_tok/round sweep points (default: 1.0 1.5 2.0 2.5 3.0 3.5)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    hw = Rx7800XtHardwareSpec(
        gddr6_bw_gb_s=args.gddr6_bw,
        sustained_gddr6_bw_gb_s=args.sustained_bw,
        mall_bw_gb_s=args.mall_bw,
        launch_us=args.launch_us,
    )
    report = build_roofline_report(
        hw=hw,
        workload_keys=args.workloads,
        accepted_points=args.accepted_points,
        mall_hit_rate_override=args.mall_hit_rate,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
