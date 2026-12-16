#!/usr/bin/env python3
"""Data-Driven Roofline Counter Inverter & Dead-End Micro-Tuning Detector.

Lane 09 (Pillars #6 & #7: Stop Micro-Tuning & Roofline Re-Analysis) for
pengin0503/strata-RX7800XT (RX 7800 XT / gfx1101).

Zero-dependency Python 3.10+ CLI tool that ingests empirical rocprofv3 counter
JSON, hardware calibration JSON, and STRATA_ROUTE_STATS summaries to:
  1. Enforce strict calibration agent and clock_profile matching.
  2. Compute achieved DRAM BW, MALL hit rate, MALL BW, and FP16 compute util.
  3. Compute empirical Roofline conditional_time = max(bytes/emp_bw, ops/emp_flops).
  4. Classify each Strata stage (GDN, HC, QSA, MoE, Target Head, MTP) as
     DRAM_BOUND, MALL_BOUND, COMPUTE_BOUND, or LAUNCH_BOUND.
  5. Invert target throughput goals (260 tok/s T1, 1,000 tok/s T3, 12,000 tok/s
     Prefill) into hard byte-volume budgets and required byte cuts.
  6. Block dead-end micro-tuning when DRAM_BOUND requires byte-volume reduction.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Hardware Constants: AMD Radeon RX 7800 XT (gfx1101 / RDNA 3)
# ---------------------------------------------------------------------------
RX7800XT_RAW_DRAM_BW_GBS: float = 624.0
RX7800XT_PEAK_FP16_TFLOPS: float = 74.6
RX7800XT_MALL_SIZE_MIB: float = 64.0
RX7800XT_DEFAULT_EMP_DRAM_BW_GBS: float = 540.0
RX7800XT_DEFAULT_EMP_MALL_BW_GBS: float = 2200.0
RX7800XT_DEFAULT_EMP_FP16_TFLOPS: float = 58.0
RX7800XT_DEFAULT_LAUNCH_OVERHEAD_US: float = 3.5

# Official Strata RX 7800 XT throughput targets (tokens / second)
TARGET_TOK_S: dict[str, float] = {
    "T1": 260.0,
    "T3": 1000.0,
    "PREFILL": 12000.0,
}

# Canonical Strata pipeline stages
CANONICAL_STAGES: tuple[str, ...] = (
    "GDN",
    "HC",
    "QSA",
    "MoE",
    "Target Head",
    "MTP",
)

# Classification decision thresholds
LAUNCH_OVERHEAD_RATIO_THRESHOLD: float = 0.35
LAUNCH_LOW_UTIL_CEILING: float = 0.45
MALL_HIT_RATE_THRESHOLD: float = 0.65
MALL_BW_UTIL_THRESHOLD: float = 0.50
DRAM_SATURATION_BLOCK_THRESHOLD: float = 0.65
COMPUTE_UTIL_THRESHOLD: float = 0.50


class CalibrationMismatchError(ValueError):
    """Raised when calibration metadata does not match profile metadata."""


@dataclass(frozen=True)
class CalibrationSpec:
    """Empirical hardware ceilings measured on a specific GPU and clock profile."""

    agent: str
    clock_profile: str
    emp_dram_bw_gbs: float = RX7800XT_DEFAULT_EMP_DRAM_BW_GBS
    emp_mall_bw_gbs: float = RX7800XT_DEFAULT_EMP_MALL_BW_GBS
    emp_fp16_tflops: float = RX7800XT_DEFAULT_EMP_FP16_TFLOPS
    launch_overhead_us: float = RX7800XT_DEFAULT_LAUNCH_OVERHEAD_US
    raw_dram_bw_gbs: float = RX7800XT_RAW_DRAM_BW_GBS
    peak_fp16_tflops: float = RX7800XT_PEAK_FP16_TFLOPS
    mall_size_mib: float = RX7800XT_MALL_SIZE_MIB

    def __post_init__(self) -> None:
        if self.emp_dram_bw_gbs <= 0:
            raise ValueError("emp_dram_bw_gbs must be > 0")
        if self.emp_mall_bw_gbs <= 0:
            raise ValueError("emp_mall_bw_gbs must be > 0")
        if self.emp_fp16_tflops <= 0:
            raise ValueError("emp_fp16_tflops must be > 0")
        if self.launch_overhead_us < 0:
            raise ValueError("launch_overhead_us must be >= 0")

    @property
    def ridge_point_flops_per_byte(self) -> float:
        """Empirical DRAM roofline ridge point in FLOP/byte."""
        return (self.emp_fp16_tflops * 1e12) / (self.emp_dram_bw_gbs * 1e9)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CalibrationSpec":
        agent = str(data.get("agent", "")).strip()
        clock_profile = str(data.get("clock_profile", "")).strip()
        return cls(
            agent=agent,
            clock_profile=clock_profile,
            emp_dram_bw_gbs=float(
                data.get("emp_dram_bw_gbs", RX7800XT_DEFAULT_EMP_DRAM_BW_GBS)
            ),
            emp_mall_bw_gbs=float(
                data.get("emp_mall_bw_gbs", RX7800XT_DEFAULT_EMP_MALL_BW_GBS)
            ),
            emp_fp16_tflops=float(
                data.get("emp_fp16_tflops", RX7800XT_DEFAULT_EMP_FP16_TFLOPS)
            ),
            launch_overhead_us=float(
                data.get("launch_overhead_us", RX7800XT_DEFAULT_LAUNCH_OVERHEAD_US)
            ),
            raw_dram_bw_gbs=float(
                data.get("raw_dram_bw_gbs", RX7800XT_RAW_DRAM_BW_GBS)
            ),
            peak_fp16_tflops=float(
                data.get("peak_fp16_tflops", RX7800XT_PEAK_FP16_TFLOPS)
            ),
            mall_size_mib=float(data.get("mall_size_mib", RX7800XT_MALL_SIZE_MIB)),
        )


@dataclass(frozen=True)
class StageCounters:
    """Empirical rocprofv3 + STRATA_ROUTE_STATS counters for a single stage."""

    stage: str
    duration_us: float
    dram_bytes: float
    fp16_ops: float
    mall_bytes: float = 0.0
    mall_hits: float = 0.0
    mall_misses: float = 0.0
    mall_hit_rate: float | None = None
    kernel_launches: int = 1
    working_set_bytes: float | None = None
    route_notes: str = ""

    def __post_init__(self) -> None:
        if self.duration_us <= 0:
            raise ValueError(f"Stage '{self.stage}': duration_us must be > 0")
        if self.dram_bytes < 0 or self.fp16_ops < 0 or self.mall_bytes < 0:
            raise ValueError(f"Stage '{self.stage}': byte/op counters must be >= 0")
        if self.kernel_launches < 0:
            raise ValueError(f"Stage '{self.stage}': kernel_launches must be >= 0")

    def resolved_mall_hit_rate(self) -> float:
        """Return MALL hit rate in [0.0, 1.0]."""
        if self.mall_hit_rate is not None:
            return max(0.0, min(1.0, float(self.mall_hit_rate)))
        total = self.mall_hits + self.mall_misses
        if total > 0:
            return max(0.0, min(1.0, self.mall_hits / total))
        if self.mall_bytes > 0 and (self.mall_bytes + self.dram_bytes) > 0:
            return max(
                0.0,
                min(1.0, self.mall_bytes / (self.mall_bytes + self.dram_bytes)),
            )
        return 0.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StageCounters":
        # Support both direct dram_bytes and rocprofv3-style read/write breakdown
        if "dram_bytes" in data:
            dram_bytes = float(data["dram_bytes"])
        else:
            dram_bytes = float(data.get("ea_rdreq_bytes", 0.0)) + float(
                data.get("ea_wrreq_bytes", 0.0)
            )

        fp16_ops = float(data.get("fp16_ops", data.get("flops", 0.0)))
        mall_bytes = float(data.get("mall_bytes", 0.0))
        mall_hits = float(data.get("mall_hits", 0.0))
        mall_misses = float(data.get("mall_misses", 0.0))
        raw_hit_rate = data.get("mall_hit_rate")
        mall_hit_rate = None if raw_hit_rate is None else float(raw_hit_rate)
        ws = data.get("working_set_bytes")
        working_set_bytes = None if ws is None else float(ws)

        return cls(
            stage=str(data["stage"]),
            duration_us=float(data["duration_us"]),
            dram_bytes=dram_bytes,
            fp16_ops=fp16_ops,
            mall_bytes=mall_bytes,
            mall_hits=mall_hits,
            mall_misses=mall_misses,
            mall_hit_rate=mall_hit_rate,
            kernel_launches=int(data.get("kernel_launches", data.get("dispatches", 1))),
            working_set_bytes=working_set_bytes,
            route_notes=str(data.get("route_notes", "")),
        )


@dataclass(frozen=True)
class StageAnalysis:
    """Computed roofline inversion and bottleneck verdict for one stage."""

    stage: str
    duration_us: float
    dram_bytes: float
    mall_bytes: float
    fp16_ops: float
    kernel_launches: int
    achieved_dram_bw_gbs: float
    dram_bw_util_emp: float
    dram_bw_util_raw: float
    mall_hit_rate: float
    achieved_mall_bw_gbs: float
    mall_bw_util_emp: float
    achieved_fp16_tflops: float
    compute_util_emp: float
    arithmetic_intensity: float
    t_dram_us: float
    t_mall_us: float
    t_compute_us: float
    conditional_time_us: float
    launch_overhead_us: float
    launch_overhead_ratio: float
    roofline_efficiency: float
    classification: str
    block_micro_tuning: bool
    policy_action: str
    warning: str
    mall_spill_risk: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class TargetInversion:
    """Required byte-volume and compute inversion for a target tok/s regime."""

    regime: str
    target_tok_s: float
    target_time_per_tok_us: float
    current_time_per_tok_us: float
    current_tok_s: float
    current_dram_bytes_per_tok: float
    current_fp16_ops_per_tok: float
    emp_bw_max_bytes_per_tok: float
    raw_bw_max_bytes_per_tok: float
    emp_compute_max_ops_per_tok: float
    required_byte_cut_bytes: float
    required_byte_cut_pct: float
    theoretical_max_tok_s_current_bytes_emp: float
    theoretical_max_tok_s_current_bytes_raw: float
    theoretical_max_tok_s_roofline_emp: float
    byte_reduction_mandatory: bool
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class InverterReport:
    """Complete Roofline Counter Inverter report."""

    agent: str
    clock_profile: str
    regime: str
    tokens_per_step: float
    calibration_guard_passed: bool
    calibration_warnings: list[str] = field(default_factory=list)
    stages: list[StageAnalysis] = field(default_factory=list)
    target_inversions: list[TargetInversion] = field(default_factory=list)
    blocked_stages: list[str] = field(default_factory=list)
    global_micro_tuning_blocked: bool = False
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "clock_profile": self.clock_profile,
            "regime": self.regime,
            "tokens_per_step": self.tokens_per_step,
            "calibration_guard_passed": self.calibration_guard_passed,
            "calibration_warnings": list(self.calibration_warnings),
            "blocked_stages": list(self.blocked_stages),
            "global_micro_tuning_blocked": self.global_micro_tuning_blocked,
            "summary": dict(self.summary),
            "stages": [s.to_dict() for s in self.stages],
            "target_inversions": [t.to_dict() for t in self.target_inversions],
        }


def validate_calibration_match(
    calibration: CalibrationSpec,
    profile_agent: str,
    profile_clock_profile: str,
    *,
    allow_mismatch: bool = False,
) -> list[str]:
    """Verify calibration agent and clock_profile match the profiled run.

    Raises CalibrationMismatchError unless allow_mismatch=True.
    """
    mismatches: list[str] = []
    cal_agent = calibration.agent.strip()
    cal_clock = calibration.clock_profile.strip()
    prof_agent = profile_agent.strip()
    prof_clock = profile_clock_profile.strip()

    if not cal_agent or not prof_agent:
        mismatches.append(
            f"Missing GPU agent metadata (calibration='{cal_agent}', profile='{prof_agent}')."
        )
    elif cal_agent.lower() != prof_agent.lower():
        mismatches.append(
            f"GPU agent mismatch: calibration='{cal_agent}' != profile='{prof_agent}'."
        )

    if not cal_clock or not prof_clock:
        mismatches.append(
            f"Missing clock_profile metadata (calibration='{cal_clock}', profile='{prof_clock}')."
        )
    elif cal_clock.lower() != prof_clock.lower():
        mismatches.append(
            f"clock_profile mismatch: calibration='{cal_clock}' != profile='{prof_clock}'."
        )

    if mismatches and not allow_mismatch:
        raise CalibrationMismatchError(
            "Calibration guard failed: " + " ".join(mismatches)
        )
    return mismatches


def compute_conditional_time_us(
    dram_bytes: float,
    fp16_ops: float,
    calibration: CalibrationSpec,
) -> tuple[float, float, float]:
    """Compute empirical Roofline lower bound: max(bytes/emp_bw, ops/emp_flops).

    Returns:
        (conditional_time_us, t_dram_us, t_compute_us)
    """
    # bytes / (GB/s * 1e9 B/s) * 1e6 us/s = bytes / (GB/s * 1e3)
    t_dram_us = dram_bytes / (calibration.emp_dram_bw_gbs * 1e3)
    # ops / (TFLOP/s * 1e12 op/s) * 1e6 us/s = ops / (TFLOP/s * 1e6)
    t_compute_us = fp16_ops / (calibration.emp_fp16_tflops * 1e6)
    conditional_time_us = max(t_dram_us, t_compute_us)
    return conditional_time_us, t_dram_us, t_compute_us


def analyze_stage(
    counters: StageCounters,
    calibration: CalibrationSpec,
) -> StageAnalysis:
    """Invert empirical counters and classify bottleneck for a single stage."""
    dur_us = counters.duration_us
    achieved_dram_bw_gbs = counters.dram_bytes / (dur_us * 1e3)
    dram_bw_util_emp = achieved_dram_bw_gbs / calibration.emp_dram_bw_gbs
    dram_bw_util_raw = achieved_dram_bw_gbs / calibration.raw_dram_bw_gbs

    mall_hit_rate = counters.resolved_mall_hit_rate()
    achieved_mall_bw_gbs = counters.mall_bytes / (dur_us * 1e3)
    mall_bw_util_emp = achieved_mall_bw_gbs / calibration.emp_mall_bw_gbs
    t_mall_us = counters.mall_bytes / (calibration.emp_mall_bw_gbs * 1e3)

    achieved_fp16_tflops = counters.fp16_ops / (dur_us * 1e6)
    compute_util_emp = achieved_fp16_tflops / calibration.emp_fp16_tflops

    conditional_time_us, t_dram_us, t_compute_us = compute_conditional_time_us(
        counters.dram_bytes, counters.fp16_ops, calibration
    )

    if counters.dram_bytes > 0:
        arithmetic_intensity = counters.fp16_ops / counters.dram_bytes
    elif counters.mall_bytes > 0:
        arithmetic_intensity = counters.fp16_ops / counters.mall_bytes
    else:
        arithmetic_intensity = math.inf if counters.fp16_ops > 0 else 0.0

    launch_overhead_us = counters.kernel_launches * calibration.launch_overhead_us
    launch_overhead_ratio = min(1.0, launch_overhead_us / dur_us)

    roofline_floor_us = max(conditional_time_us, t_mall_us)
    roofline_efficiency = min(1.0, roofline_floor_us / dur_us) if dur_us > 0 else 0.0

    mall_size_bytes = calibration.mall_size_mib * 1024.0 * 1024.0
    mall_spill_risk = (
        counters.working_set_bytes is not None
        and counters.working_set_bytes > mall_size_bytes
    ) or (counters.dram_bytes > mall_size_bytes and mall_hit_rate < MALL_HIT_RATE_THRESHOLD)

    # Classification hierarchy:
    # 1. LAUNCH_BOUND: launch overhead dominates wall time while BW & compute are low
    # 2. COMPUTE_BOUND: compute floor >= memory floors (or high compute util above ridge)
    # 3. MALL_BOUND: high MALL hit rate with MALL traffic dominating DRAM traffic
    # 4. DRAM_BOUND: external GDDR6 bandwidth dominates conditional time
    if (
        launch_overhead_ratio >= LAUNCH_OVERHEAD_RATIO_THRESHOLD
        and dram_bw_util_emp < LAUNCH_LOW_UTIL_CEILING
        and compute_util_emp < LAUNCH_LOW_UTIL_CEILING
        and mall_bw_util_emp < LAUNCH_LOW_UTIL_CEILING
    ):
        classification = "LAUNCH_BOUND"
    elif (
        t_compute_us > 0
        and t_compute_us >= t_dram_us
        and t_compute_us >= t_mall_us
        and (
            compute_util_emp >= COMPUTE_UTIL_THRESHOLD
            or arithmetic_intensity >= calibration.ridge_point_flops_per_byte
        )
    ):
        classification = "COMPUTE_BOUND"
    elif (
        mall_hit_rate >= MALL_HIT_RATE_THRESHOLD
        and (
            t_mall_us > t_dram_us
            or (
                mall_bw_util_emp >= MALL_BW_UTIL_THRESHOLD
                and dram_bw_util_emp < LAUNCH_LOW_UTIL_CEILING
            )
        )
    ):
        classification = "MALL_BOUND"
    else:
        classification = "DRAM_BOUND"

    # Dead-end micro-tuning blocker policy
    block_micro_tuning = False
    if classification == "DRAM_BOUND":
        if dram_bw_util_emp >= DRAM_SATURATION_BLOCK_THRESHOLD:
            block_micro_tuning = True
            policy_action = "BLOCK_MICRO_TUNING_REQUIRE_BYTE_REDUCTION"
            warning = (
                f"DEAD-END MICRO-TUNING BLOCKED [{counters.stage}]: "
                f"Achieved {achieved_dram_bw_gbs:.1f} GB/s ({dram_bw_util_emp * 100:.1f}% of "
                f"empirical {calibration.emp_dram_bw_gbs:.1f} GB/s ceiling; "
                f"{dram_bw_util_raw * 100:.1f}% of 624 GB/s raw). "
                "Stop wave/LDS/occupancy micro-tuning — reduce DRAM byte volume "
                "(quantization, KV/state compression, weight pruning, or 64 MiB MALL fusion)."
            )
        else:
            policy_action = "INVESTIGATE_DRAM_EFFICIENCY_AND_CUT_BYTES"
            warning = (
                f"DRAM-dominated [{counters.stage}]: roofline floor is DRAM-bound "
                f"(t_dram={t_dram_us:.1f} us vs actual={dur_us:.1f} us, "
                f"{dram_bw_util_emp * 100:.1f}% emp BW). Fix coalescing/prefetch or "
                "reduce DRAM bytes; do not micro-tune ALU instructions."
            )
    elif classification == "MALL_BOUND":
        policy_action = "OPTIMIZE_MALL_REUSE_AND_TILING"
        warning = (
            f"MALL-bound [{counters.stage}]: MALL hit rate {mall_hit_rate * 100:.1f}% "
            f"({achieved_mall_bw_gbs:.1f} GB/s). Keep working set <= 64 MiB and "
            "improve register/LDS reuse; DRAM-only tuning will not move latency."
        )
    elif classification == "COMPUTE_BOUND":
        policy_action = "ALLOW_COMPUTE_OR_ALGORITHMIC_OPT"
        warning = (
            f"Compute-bound [{counters.stage}]: {achieved_fp16_tflops:.1f} TFLOP/s "
            f"({compute_util_emp * 100:.1f}% emp FP16, AI={arithmetic_intensity:.1f} FLOP/B). "
            "WMMA/MFMA tiling or algorithmic FLOP reduction is productive."
        )
    else:  # LAUNCH_BOUND
        policy_action = "FUSE_KERNELS_OR_CAPTURE_HIP_GRAPH"
        warning = (
            f"Launch-bound [{counters.stage}]: {counters.kernel_launches} launches "
            f"(~{launch_overhead_us:.1f} us, {launch_overhead_ratio * 100:.1f}% of stage). "
            "Fuse kernels, use persistent dispatch, or capture HIP Graph; "
            "inner-loop micro-tuning is wasted effort."
        )

    return StageAnalysis(
        stage=counters.stage,
        duration_us=dur_us,
        dram_bytes=counters.dram_bytes,
        mall_bytes=counters.mall_bytes,
        fp16_ops=counters.fp16_ops,
        kernel_launches=counters.kernel_launches,
        achieved_dram_bw_gbs=achieved_dram_bw_gbs,
        dram_bw_util_emp=dram_bw_util_emp,
        dram_bw_util_raw=dram_bw_util_raw,
        mall_hit_rate=mall_hit_rate,
        achieved_mall_bw_gbs=achieved_mall_bw_gbs,
        mall_bw_util_emp=mall_bw_util_emp,
        achieved_fp16_tflops=achieved_fp16_tflops,
        compute_util_emp=compute_util_emp,
        arithmetic_intensity=arithmetic_intensity,
        t_dram_us=t_dram_us,
        t_mall_us=t_mall_us,
        t_compute_us=t_compute_us,
        conditional_time_us=conditional_time_us,
        launch_overhead_us=launch_overhead_us,
        launch_overhead_ratio=launch_overhead_ratio,
        roofline_efficiency=roofline_efficiency,
        classification=classification,
        block_micro_tuning=block_micro_tuning,
        policy_action=policy_action,
        warning=warning,
        mall_spill_risk=mall_spill_risk,
    )


def invert_target_throughput(
    regime: str,
    target_tok_s: float,
    total_duration_us: float,
    total_dram_bytes: float,
    total_fp16_ops: float,
    tokens_per_step: float,
    calibration: CalibrationSpec,
) -> TargetInversion:
    """Invert a target tok/s goal into required byte-volume and FLOP budgets."""
    if target_tok_s <= 0:
        raise ValueError("target_tok_s must be > 0")
    if tokens_per_step <= 0:
        raise ValueError("tokens_per_step must be > 0")
    if total_duration_us <= 0:
        raise ValueError("total_duration_us must be > 0")

    target_time_per_tok_us = 1e6 / target_tok_s
    current_time_per_tok_us = total_duration_us / tokens_per_step
    current_tok_s = 1e6 / current_time_per_tok_us
    bytes_per_tok = total_dram_bytes / tokens_per_step
    ops_per_tok = total_fp16_ops / tokens_per_step

    # Max bytes transferable per token at empirical and raw DRAM BW ceilings
    emp_bw_max_bytes_per_tok = calibration.emp_dram_bw_gbs * 1e3 * target_time_per_tok_us
    raw_bw_max_bytes_per_tok = calibration.raw_dram_bw_gbs * 1e3 * target_time_per_tok_us
    emp_compute_max_ops_per_tok = calibration.emp_fp16_tflops * 1e6 * target_time_per_tok_us

    required_byte_cut_bytes = max(0.0, bytes_per_tok - emp_bw_max_bytes_per_tok)
    required_byte_cut_pct = (
        (required_byte_cut_bytes / bytes_per_tok) * 100.0 if bytes_per_tok > 0 else 0.0
    )

    if bytes_per_tok > 0:
        theo_max_tok_s_emp = (calibration.emp_dram_bw_gbs * 1e9) / bytes_per_tok
        theo_max_tok_s_raw = (calibration.raw_dram_bw_gbs * 1e9) / bytes_per_tok
    else:
        theo_max_tok_s_emp = math.inf
        theo_max_tok_s_raw = math.inf

    cond_per_tok_us, _, _ = compute_conditional_time_us(
        bytes_per_tok, ops_per_tok, calibration
    )
    theo_max_tok_s_roofline = (1e6 / cond_per_tok_us) if cond_per_tok_us > 0 else math.inf

    byte_reduction_mandatory = bytes_per_tok > emp_bw_max_bytes_per_tok
    if byte_reduction_mandatory:
        verdict = (
            f"BLOCK MICRO-TUNING for {regime} ({target_tok_s:.0f} tok/s): "
            f"current {bytes_per_tok / 1e6:.2f} MB/tok exceeds empirical DRAM ceiling "
            f"{emp_bw_max_bytes_per_tok / 1e6:.2f} MB/tok (max {theo_max_tok_s_emp:.1f} tok/s "
            f"even at 100% emp BW). Must cut >= {required_byte_cut_bytes / 1e6:.2f} MB/tok "
            f"({required_byte_cut_pct:.1f}%)."
        )
    elif current_tok_s < target_tok_s:
        verdict = (
            f"FEASIBLE AT CURRENT BYTE VOLUME for {regime} ({target_tok_s:.0f} tok/s): "
            f"current {bytes_per_tok / 1e6:.2f} MB/tok fits under empirical ceiling "
            f"{emp_bw_max_bytes_per_tok / 1e6:.2f} MB/tok "
            f"(roofline max {theo_max_tok_s_roofline:.1f} tok/s vs achieved {current_tok_s:.1f} tok/s). "
            "Close efficiency/launch gap."
        )
    else:
        verdict = (
            f"TARGET MET for {regime}: achieved {current_tok_s:.1f} tok/s >= "
            f"{target_tok_s:.0f} tok/s."
        )

    return TargetInversion(
        regime=regime,
        target_tok_s=target_tok_s,
        target_time_per_tok_us=target_time_per_tok_us,
        current_time_per_tok_us=current_time_per_tok_us,
        current_tok_s=current_tok_s,
        current_dram_bytes_per_tok=bytes_per_tok,
        current_fp16_ops_per_tok=ops_per_tok,
        emp_bw_max_bytes_per_tok=emp_bw_max_bytes_per_tok,
        raw_bw_max_bytes_per_tok=raw_bw_max_bytes_per_tok,
        emp_compute_max_ops_per_tok=emp_compute_max_ops_per_tok,
        required_byte_cut_bytes=required_byte_cut_bytes,
        required_byte_cut_pct=required_byte_cut_pct,
        theoretical_max_tok_s_current_bytes_emp=theo_max_tok_s_emp,
        theoretical_max_tok_s_current_bytes_raw=theo_max_tok_s_raw,
        theoretical_max_tok_s_roofline_emp=theo_max_tok_s_roofline,
        byte_reduction_mandatory=byte_reduction_mandatory,
        verdict=verdict,
    )


def merge_route_stats(
    rocprof_stages: Sequence[Mapping[str, Any]],
    route_stats: Mapping[str, Any] | None,
) -> tuple[list[StageCounters], str, float]:
    """Merge rocprofv3 stage entries with optional STRATA_ROUTE_STATS summary."""
    regime = "T1"
    tokens_per_step = 1.0
    route_stage_map: dict[str, Mapping[str, Any]] = {}

    if route_stats:
        regime = str(route_stats.get("regime", route_stats.get("mode", "T1"))).upper()
        tokens_per_step = float(
            route_stats.get(
                "tokens_per_step",
                route_stats.get("accepted_tokens", route_stats.get("batch_tokens", 1.0)),
            )
        )
        raw_rs_stages = route_stats.get("stages", {})
        if isinstance(raw_rs_stages, Mapping):
            route_stage_map = {str(k): v for k, v in raw_rs_stages.items() if isinstance(v, Mapping)}
        elif isinstance(raw_rs_stages, list):
            for entry in raw_rs_stages:
                if isinstance(entry, Mapping) and "stage" in entry:
                    route_stage_map[str(entry["stage"])] = entry

    merged: list[StageCounters] = []
    seen: set[str] = set()
    for raw in rocprof_stages:
        entry = dict(raw)
        name = str(entry["stage"])
        seen.add(name)
        if name in route_stage_map:
            rs = route_stage_map[name]
            # Fill missing counters from STRATA_ROUTE_STATS without overwriting rocprofv3
            for key in ("duration_us", "dram_bytes", "fp16_ops", "mall_bytes", "kernel_launches", "working_set_bytes", "route_notes"):
                if key not in entry and key in rs:
                    entry[key] = rs[key]
        merged.append(StageCounters.from_dict(entry))

    # Include any stages present only in STRATA_ROUTE_STATS
    for name, rs in route_stage_map.items():
        if name not in seen and "duration_us" in rs:
            entry = dict(rs)
            entry.setdefault("stage", name)
            merged.append(StageCounters.from_dict(entry))

    return merged, regime, tokens_per_step


def run_inversion(
    calibration: CalibrationSpec,
    profile_data: Mapping[str, Any],
    route_stats: Mapping[str, Any] | None = None,
    *,
    allow_calibration_mismatch: bool = False,
    regimes: Sequence[str] | None = None,
) -> InverterReport:
    """Execute full Roofline Counter Inversion pipeline."""
    profile_agent = str(profile_data.get("agent", "")).strip()
    profile_clock = str(profile_data.get("clock_profile", "")).strip()

    cal_warnings = validate_calibration_match(
        calibration,
        profile_agent,
        profile_clock,
        allow_mismatch=allow_calibration_mismatch,
    )

    raw_stages = profile_data.get("stages", [])
    if not isinstance(raw_stages, list) or not raw_stages:
        raise ValueError("profile_data must contain a non-empty 'stages' list.")

    effective_route_stats = route_stats if route_stats is not None else profile_data.get("route_stats")
    stage_counters, regime, tokens_per_step = merge_route_stats(
        raw_stages, effective_route_stats
    )
    if "regime" in profile_data and not effective_route_stats:
        regime = str(profile_data["regime"]).upper()
    if "tokens_per_step" in profile_data and not effective_route_stats:
        tokens_per_step = float(profile_data["tokens_per_step"])

    analyses = [analyze_stage(sc, calibration) for sc in stage_counters]

    total_duration_us = sum(a.duration_us for a in analyses)
    total_dram_bytes = sum(a.dram_bytes for a in analyses)
    total_mall_bytes = sum(a.mall_bytes for a in analyses)
    total_fp16_ops = sum(a.fp16_ops for a in analyses)
    total_launches = sum(a.kernel_launches for a in analyses)
    total_cond_us = sum(a.conditional_time_us for a in analyses)

    target_keys = list(regimes) if regimes else ([regime] if regime in TARGET_TOK_S else list(TARGET_TOK_S.keys()))
    inversions: list[TargetInversion] = []
    for rk in target_keys:
        rk_up = rk.upper()
        if rk_up not in TARGET_TOK_S:
            raise ValueError(f"Unknown target regime '{rk}'. Expected one of {sorted(TARGET_TOK_S)}.")
        inversions.append(
            invert_target_throughput(
                regime=rk_up,
                target_tok_s=TARGET_TOK_S[rk_up],
                total_duration_us=total_duration_us,
                total_dram_bytes=total_dram_bytes,
                total_fp16_ops=total_fp16_ops,
                tokens_per_step=tokens_per_step,
                calibration=calibration,
            )
        )

    blocked_stages = [a.stage for a in analyses if a.block_micro_tuning]
    global_blocked = bool(blocked_stages) or any(
        inv.byte_reduction_mandatory for inv in inversions if inv.regime == regime
    )

    overall_achieved_dram_bw = total_dram_bytes / (total_duration_us * 1e3)
    overall_achieved_tflops = total_fp16_ops / (total_duration_us * 1e6)

    summary = {
        "total_duration_us": total_duration_us,
        "total_dram_bytes": total_dram_bytes,
        "total_mall_bytes": total_mall_bytes,
        "total_fp16_ops": total_fp16_ops,
        "total_kernel_launches": total_launches,
        "sum_conditional_time_us": total_cond_us,
        "overall_achieved_dram_bw_gbs": overall_achieved_dram_bw,
        "overall_dram_bw_util_emp": overall_achieved_dram_bw / calibration.emp_dram_bw_gbs,
        "overall_achieved_fp16_tflops": overall_achieved_tflops,
        "overall_compute_util_emp": overall_achieved_tflops / calibration.emp_fp16_tflops,
        "emp_ridge_point_flops_per_byte": calibration.ridge_point_flops_per_byte,
    }

    return InverterReport(
        agent=profile_agent,
        clock_profile=profile_clock,
        regime=regime,
        tokens_per_step=tokens_per_step,
        calibration_guard_passed=len(cal_warnings) == 0,
        calibration_warnings=cal_warnings,
        stages=analyses,
        target_inversions=inversions,
        blocked_stages=blocked_stages,
        global_micro_tuning_blocked=global_blocked,
        summary=summary,
    )


def format_report_markdown(report: InverterReport) -> str:
    """Render a compact, readable Markdown report."""
    lines: list[str] = [
        f"# Roofline Counter Inverter Report ({report.agent} / {report.clock_profile})",
        "",
        f"- **Regime**: `{report.regime}` | **Tokens/step**: `{report.tokens_per_step:g}`",
        f"- **Calibration Guard**: `{'PASS' if report.calibration_guard_passed else 'WARN (override)'}`",
        f"- **Global Micro-Tuning Policy**: `{'BLOCKED — BYTE REDUCTION REQUIRED' if report.global_micro_tuning_blocked else 'ALLOWED (see per-stage policy)'}`",
        f"- **Aggregate**: `{report.summary['total_duration_us']:.1f} us` | "
        f"`{report.summary['total_dram_bytes'] / 1e6:.2f} MB` DRAM | "
        f"`{report.summary['overall_achieved_dram_bw_gbs']:.1f} GB/s` "
        f"({report.summary['overall_dram_bw_util_emp'] * 100:.1f}% emp) | "
        f"`{report.summary['overall_achieved_fp16_tflops']:.2f} TFLOP/s`",
        "",
    ]
    if report.calibration_warnings:
        lines.append("## Calibration Warnings")
        for w in report.calibration_warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.extend(
        [
            "## Per-Stage Roofline Classification",
            "",
            "| Stage | Dur (us) | Cond (us) | DRAM BW (GB/s) | Emp BW % | MALL Hit % | FP16 (TF/s) | Launches | Class | Block Micro-Tune |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for s in report.stages:
        lines.append(
            f"| {s.stage} | {s.duration_us:.1f} | {s.conditional_time_us:.1f} | "
            f"{s.achieved_dram_bw_gbs:.1f} | {s.dram_bw_util_emp * 100:.1f}% | "
            f"{s.mall_hit_rate * 100:.1f}% | {s.achieved_fp16_tflops:.2f} | "
            f"{s.kernel_launches} | `{s.classification}` | "
            f"{'YES' if s.block_micro_tuning else 'no'} |"
        )

    lines.extend(["", "## Target Throughput Inversion", ""])
    for inv in report.target_inversions:
        lines.append(
            f"- **{inv.regime} ({inv.target_tok_s:.0f} tok/s)**: "
            f"budget `{inv.target_time_per_tok_us:.1f} us/tok`, "
            f"current `{inv.current_dram_bytes_per_tok / 1e6:.2f} MB/tok` vs "
            f"emp ceiling `{inv.emp_bw_max_bytes_per_tok / 1e6:.2f} MB/tok` -> "
            f"required cut `{inv.required_byte_cut_bytes / 1e6:.2f} MB/tok` "
            f"(`{inv.required_byte_cut_pct:.1f}%`). {inv.verdict}"
        )

    lines.extend(["", "## Dead-End Detector Warnings", ""])
    for s in report.stages:
        lines.append(f"- {s.warning}")

    return "\n".join(lines) + "\n"


def _build_demo_payload() -> tuple[CalibrationSpec, dict[str, Any], dict[str, Any]]:
    """Built-in realistic RX 7800 XT Strata T1 demo payload covering all 6 stages."""
    cal = CalibrationSpec(
        agent="gfx1101",
        clock_profile="high",
        emp_dram_bw_gbs=540.0,
        emp_mall_bw_gbs=2200.0,
        emp_fp16_tflops=58.0,
        launch_overhead_us=3.5,
    )
    profile = {
        "agent": "gfx1101",
        "clock_profile": "high",
        "stages": [
            {
                "stage": "GDN",
                "duration_us": 680.0,
                "dram_bytes": 280_000_000,
                "mall_bytes": 120_000_000,
                "mall_hits": 300_000,
                "mall_misses": 700_000,
                "fp16_ops": 1.2e9,
                "kernel_launches": 18,
            },
            {
                "stage": "HC",
                "duration_us": 140.0,
                "dram_bytes": 18_000_000,
                "mall_bytes": 210_000_000,
                "mall_hits": 850_000,
                "mall_misses": 150_000,
                "fp16_ops": 0.4e9,
                "kernel_launches": 6,
            },
            {
                "stage": "QSA",
                "duration_us": 720.0,
                "dram_bytes": 320_000_000,
                "mall_bytes": 90_000_000,
                "mall_hits": 250_000,
                "mall_misses": 750_000,
                "fp16_ops": 2.4e9,
                "kernel_launches": 16,
            },
            {
                "stage": "MoE",
                "duration_us": 2650.0,
                "dram_bytes": 1_240_000_000,
                "mall_bytes": 180_000_000,
                "mall_hits": 150_000,
                "mall_misses": 850_000,
                "fp16_ops": 4.8e9,
                "kernel_launches": 28,
            },
            {
                "stage": "Target Head",
                "duration_us": 410.0,
                "dram_bytes": 195_000_000,
                "mall_bytes": 40_000_000,
                "mall_hits": 180_000,
                "mall_misses": 820_000,
                "fp16_ops": 0.8e9,
                "kernel_launches": 4,
            },
            {
                "stage": "MTP",
                "duration_us": 160.0,
                "dram_bytes": 14_000_000,
                "mall_bytes": 12_000_000,
                "mall_hits": 450_000,
                "mall_misses": 550_000,
                "fp16_ops": 0.15e9,
                "kernel_launches": 24,
            },
        ],
    }
    route_stats = {
        "regime": "T1",
        "tokens_per_step": 1.0,
    }
    return cal, profile, route_stats


def _load_json(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Empirical Roofline Counter Inverter & Dead-End Micro-Tuning Detector "
            "for Strata RX 7800 XT (gfx1101)."
        )
    )
    parser.add_argument(
        "--profile",
        help="Path to rocprofv3/stage counter JSON (may also embed 'calibration' and 'route_stats').",
    )
    parser.add_argument(
        "--calibration",
        help="Path to hardware calibration JSON (agent, clock_profile, emp_dram_bw_gbs, etc.).",
    )
    parser.add_argument(
        "--route-stats",
        help="Path to STRATA_ROUTE_STATS summary JSON.",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=sorted(TARGET_TOK_S.keys()),
        help="Override target regimes to invert (default: route_stats regime or all).",
    )
    parser.add_argument(
        "--allow-calibration-mismatch",
        action="store_true",
        help="Downgrade calibration agent/clock_profile mismatch from error to warning.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--fail-on-blocked",
        action="store_true",
        help="Exit with code 2 if dead-end micro-tuning is blocked.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with built-in RX 7800 XT T1 demo counters.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.demo:
            calibration, profile_data, route_stats = _build_demo_payload()
        else:
            if not args.profile:
                parser.error("Provide --profile <path> or --demo.")
            profile_data = _load_json(args.profile)
            if args.calibration:
                cal_dict = _load_json(args.calibration)
            elif isinstance(profile_data.get("calibration"), Mapping):
                cal_dict = profile_data["calibration"]
            else:
                parser.error(
                    "Calibration metadata required via --calibration or embedded 'calibration' key."
                )
            calibration = CalibrationSpec.from_dict(cal_dict)
            route_stats = _load_json(args.route_stats) if args.route_stats else None

        report = run_inversion(
            calibration=calibration,
            profile_data=profile_data,
            route_stats=route_stats,
            allow_calibration_mismatch=args.allow_calibration_mismatch,
            regimes=args.regimes,
        )
    except CalibrationMismatchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report_markdown(report))

    if args.fail_on_blocked and report.global_micro_tuning_blocked:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
