#!/usr/bin/env python3
"""Paired A/B Campaign & Critical-Path Evaluator for RX 7800 XT Decode 200 Redesign.

Implements Section 5 ("実行と受入") of
docs/research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md
and docs/ARCHITECTURE_EXPERIMENT_PROTOCOL.md.

Pure Python 3.11+ standard library; hardware-free for --dry-run and --evaluate-json.
Never fabricates GPU measurements.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

# Hard acceptance gate thresholds (Section 5 & ARCHITECTURE_EXPERIMENT_PROTOCOL.md)
KLD_LIMIT: float = 0.006
NEEDLE_REQUIRED_PASSED: int = 3
NEEDLE_REQUIRED_TOTAL: int = 3
MIN_REPEATS: int = 3
TARGET_DECODE_TOK_S: float = 200.0

# Canonical workloads separated per Section 3 & Section 5
WORKLOADS: tuple[str, ...] = ("ja", "code", "needle_32k", "ctx_128k")
WORKLOAD_LABELS: dict[str, str] = {
    "ja": "短文日本語 (JA)",
    "code": "短文コード (Code)",
    "needle_32k": "32K Needle",
    "ctx_128k": "128K Long Context",
}

# Section 3 200 tok/s budget curve reference points: accepted_tok_per_round -> max_ms_per_round
BUDGET_CURVE_ACCEPTED_POINTS: tuple[float, ...] = (1.0, 1.6, 2.0, 2.2, 2.5, 2.8, 3.0)

# Section 2 nine kernel groups (with ee5cd1799 historical reference ms/round for context only)
KERNEL_GROUPS: tuple[str, ...] = (
    "hc",
    "mmvq",
    "moe",
    "router_qsa",
    "target_lm_head",
    "gdn",
    "mtp_lm_head",
    "sync_commit",
    "moe_routing",
)
KERNEL_GROUP_LABELS: dict[str, str] = {
    "hc": "HC BF16 up/down",
    "mmvq": "密行列 MMVQ",
    "moe": "Routed MoE expert",
    "router_qsa": "Router/QSA 射影",
    "target_lm_head": "Target lm_head",
    "gdn": "GDN",
    "mtp_lm_head": "MTP lm_head",
    "sync_commit": "同期・commit 周辺",
    "moe_routing": "MoE routing",
}
HISTORICAL_EE5CD1799_KERNEL_MS: dict[str, float] = {
    "hc": 2.129,
    "mmvq": 2.016,
    "moe": 1.756,
    "router_qsa": 1.146,
    "target_lm_head": 0.914,
    "gdn": 0.770,
    "mtp_lm_head": 0.664,
    "sync_commit": 0.551,
    "moe_routing": 0.246,
}

# Lanes 1-9 runtime toggles for isolated paired A/B testing
LANE_TOGGLES: tuple[str, ...] = (
    "STRATA_GFX11_HC_SUPERFUSE",
    "STRATA_GFX11_MMVQ_SUPERFUSE",
    "STRATA_SPEC_ADAPTIVE_COST",
    "STRATA_GFX11_DEVICE_COMMIT_DAG",
    "STRATA_GFX11_QSA_FUSED_PIPE",
    "STRATA_GFX11_GDN_ZERO_COPY",
    "STRATA_GFX11_MOE_DEDUP_WAVE",
    "STRATA_GFX11_FUSED_ROUTER_GEMV",
    "STRATA_GFX11_LMHEAD_SPLIT_TOPK",
)

LANE_TOGGLE_INFO: dict[str, dict[str, Any]] = {
    "STRATA_GFX11_HC_SUPERFUSE": {
        "lane": 1,
        "kernel_group": "hc",
        "summary": "HC BF16 up/down super-fusion & Wave32 weight/activation reuse",
    },
    "STRATA_GFX11_MMVQ_SUPERFUSE": {
        "lane": 2,
        "kernel_group": "mmvq",
        "summary": "MMVQ multi-projection activation quant sharing & launch consolidation",
    },
    "STRATA_SPEC_ADAPTIVE_COST": {
        "lane": 3,
        "kernel_group": "mtp_lm_head",
        "summary": "Adaptive speculative depth/candidate verification cost co-optimization",
    },
    "STRATA_GFX11_DEVICE_COMMIT_DAG": {
        "lane": 4,
        "kernel_group": "sync_commit",
        "summary": "Device-resident verify->commit->draft DAG execution",
    },
    "STRATA_GFX11_QSA_FUSED_PIPE": {
        "lane": 5,
        "kernel_group": "router_qsa",
        "summary": "QSA selection->attention->output fused long-context pipeline",
    },
    "STRATA_GFX11_GDN_ZERO_COPY": {
        "lane": 6,
        "kernel_group": "gdn",
        "summary": "GDN zero-copy rollback/commit state management",
    },
    "STRATA_GFX11_MOE_DEDUP_WAVE": {
        "lane": 7,
        "kernel_group": "moe",
        "summary": "Routed MoE Wave32 deduplicated expert execution",
    },
    "STRATA_GFX11_FUSED_ROUTER_GEMV": {
        "lane": 8,
        "kernel_group": "moe_routing",
        "summary": "Fused Router GEMV + top-k gating",
    },
    "STRATA_GFX11_LMHEAD_SPLIT_TOPK": {
        "lane": 9,
        "kernel_group": "target_lm_head",
        "summary": "Target/MTP lm_head split-K with fused top-k reduction",
    },
}


@dataclass(frozen=True)
class SummaryStats:
    median: float
    min: float
    max: float
    span: float
    count: int


def _finite_number(value: Any, name: str, *, allow_zero: bool = True, strict_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strict_positive and val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val}")
    if not allow_zero and val == 0.0:
        raise ValueError(f"{name} must be non-zero")
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return val


def effective_decode_tok_s(accepted_tok_per_round: float, wall_ms_per_round: float) -> float:
    """Compute effective decode throughput = 1000 * accepted_tok_per_round / wall_ms_per_round."""
    accepted = _finite_number(accepted_tok_per_round, "accepted_tok_per_round", strict_positive=True)
    wall_ms = _finite_number(wall_ms_per_round, "wall_ms_per_round", strict_positive=True)
    return 1000.0 * accepted / wall_ms


def required_max_ms_per_round(
    accepted_tok_per_round: float,
    target_tok_s: float = TARGET_DECODE_TOK_S,
) -> float:
    """Compute max wall-clock ms/round permitted to achieve target_tok_s (default 200 tok/s)."""
    accepted = _finite_number(accepted_tok_per_round, "accepted_tok_per_round", strict_positive=True)
    target = _finite_number(target_tok_s, "target_tok_s", strict_positive=True)
    return 1000.0 * accepted / target


def build_budget_curve(
    points: Sequence[float] = BUDGET_CURVE_ACCEPTED_POINTS,
    target_tok_s: float = TARGET_DECODE_TOK_S,
) -> list[dict[str, float]]:
    """Return the Section 3 target budget curve mapping accepted tokens/round to max ms/round."""
    return [
        {
            "accepted_tok_per_round": float(pt),
            "target_tok_s": float(target_tok_s),
            "max_ms_per_round": round(required_max_ms_per_round(pt, target_tok_s), 6),
        }
        for pt in points
    ]


def summarize_series(values: Sequence[float]) -> SummaryStats:
    if not values:
        raise ValueError("Cannot summarize an empty series")
    cleaned = [float(v) for v in values]
    for v in cleaned:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite value in series: {v!r}")
    lo = min(cleaned)
    hi = max(cleaned)
    return SummaryStats(
        median=statistics.median(cleaned),
        min=lo,
        max=hi,
        span=hi - lo,
        count=len(cleaned),
    )


def build_toggle_envs(
    isolate_toggles: Sequence[str] | None = None,
    *,
    all_on: bool = False,
) -> dict[str, dict[str, str]]:
    """Construct Arm A (all 0) and Arm B (isolated toggle(s) = 1, others = 0) env dicts."""
    env_a = {toggle: "0" for toggle in LANE_TOGGLES}
    env_b = {toggle: "0" for toggle in LANE_TOGGLES}
    if all_on:
        for toggle in LANE_TOGGLES:
            env_b[toggle] = "1"
    elif isolate_toggles:
        for toggle in isolate_toggles:
            if toggle not in LANE_TOGGLE_INFO:
                raise ValueError(
                    f"Unknown lane toggle {toggle!r}. Valid toggles: {', '.join(LANE_TOGGLES)}"
                )
            env_b[toggle] = "1"
    else:
        raise ValueError("Specify at least one toggle via isolate_toggles or set all_on=True")
    return {"A": env_a, "B": env_b}


def alternating_pair_schedule(repeats: int) -> list[tuple[str, str]]:
    """Return alternating paired A/B execution order: AB, BA, AB, ..."""
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < MIN_REPEATS:
        raise ValueError(f"repeats must be an integer >= {MIN_REPEATS}, got {repeats!r}")
    return [("A", "B") if idx % 2 == 0 else ("B", "A") for idx in range(repeats)]


def compute_kernel_attribution(
    runs_a: Sequence[Mapping[str, Any]],
    runs_b: Sequence[Mapping[str, Any]],
    median_wall_a_ms: float,
    median_wall_b_ms: float,
) -> dict[str, Any]:
    """Compute per-group critical-path attribution across the 9 Section-2 kernel groups."""
    groups_report: dict[str, Any] = {}
    sum_a = 0.0
    sum_b = 0.0
    any_present = False

    for group in KERNEL_GROUPS:
        vals_a: list[float] = []
        vals_b: list[float] = []
        for run in runs_a:
            km = run.get("kernel_ms")
            if isinstance(km, Mapping) and group in km and km[group] is not None:
                vals_a.append(_finite_number(km[group], f"A.kernel_ms.{group}"))
        for run in runs_b:
            km = run.get("kernel_ms")
            if isinstance(km, Mapping) and group in km and km[group] is not None:
                vals_b.append(_finite_number(km[group], f"B.kernel_ms.{group}"))

        if vals_a or vals_b:
            any_present = True
            med_a = statistics.median(vals_a) if vals_a else 0.0
            med_b = statistics.median(vals_b) if vals_b else 0.0
            sum_a += med_a
            sum_b += med_b
            delta_ms = med_b - med_a
            delta_pct = (delta_ms / med_a * 100.0) if med_a > 0.0 else 0.0
            groups_report[group] = {
                "label": KERNEL_GROUP_LABELS[group],
                "a_median_ms": round(med_a, 6),
                "b_median_ms": round(med_b, 6),
                "delta_ms": round(delta_ms, 6),
                "delta_pct": round(delta_pct, 3),
                "historical_ee5cd1799_ms": HISTORICAL_EE5CD1799_KERNEL_MS[group],
            }
        else:
            groups_report[group] = {
                "label": KERNEL_GROUP_LABELS[group],
                "a_median_ms": None,
                "b_median_ms": None,
                "delta_ms": None,
                "delta_pct": None,
                "historical_ee5cd1799_ms": HISTORICAL_EE5CD1799_KERNEL_MS[group],
            }

    dominant_a: str | None = None
    dominant_b: str | None = None
    if any_present:
        for group, info in groups_report.items():
            if info["a_median_ms"] is not None:
                info["a_share_pct"] = round((info["a_median_ms"] / sum_a * 100.0) if sum_a > 0.0 else 0.0, 2)
                info["b_share_pct"] = round((info["b_median_ms"] / sum_b * 100.0) if sum_b > 0.0 else 0.0, 2)
        a_candidates = [(g, d["a_median_ms"]) for g, d in groups_report.items() if d["a_median_ms"] is not None]
        b_candidates = [(g, d["b_median_ms"]) for g, d in groups_report.items() if d["b_median_ms"] is not None]
        if a_candidates:
            dominant_a = max(a_candidates, key=lambda item: item[1])[0]
        if b_candidates:
            dominant_b = max(b_candidates, key=lambda item: item[1])[0]

    return {
        "available": any_present,
        "groups": groups_report,
        "sum_kernel_ms_a": round(sum_a, 6) if any_present else None,
        "sum_kernel_ms_b": round(sum_b, 6) if any_present else None,
        "overlap_or_host_gap_ms_a": round(median_wall_a_ms - sum_a, 6) if any_present else None,
        "overlap_or_host_gap_ms_b": round(median_wall_b_ms - sum_b, 6) if any_present else None,
        "dominant_group_a": dominant_a,
        "dominant_group_b": dominant_b,
        "note": (
            "Kernel times can overlap on GPU; sum_kernel_ms is not the critical path. "
            "Positive overlap_or_host_gap_ms indicates unaccounted host/launch/other time; "
            "negative indicates concurrent kernel overlap."
        ),
    }


def evaluate_gates(
    *,
    kld: Any,
    needle_passed: Any,
    needle_total: Any,
    unintended_spill_bytes: Any,
    swap_delta_bytes: Any,
    intentional_ple_io_bytes: Any = 0,
    require_needle: bool = True,
) -> dict[str, Any]:
    """Enforce hard acceptance gates (fail-closed on missing or invalid values)."""
    failures: list[str] = []

    # Gate 1: KLD <= 0.006
    kld_pass = False
    kld_val: float | None = None
    try:
        kld_val = _finite_number(kld, "kld")
        kld_pass = kld_val <= KLD_LIMIT
        if not kld_pass:
            failures.append(f"KLD {kld_val:.6f} exceeds hard limit {KLD_LIMIT:.6f}")
    except ValueError as exc:
        failures.append(f"KLD gate blocked: {exc}")

    # Gate 2: Needle == 3/3 (required on needle workload or campaign summary)
    needle_pass: bool | None = None
    if require_needle:
        if (
            isinstance(needle_passed, int)
            and not isinstance(needle_passed, bool)
            and isinstance(needle_total, int)
            and not isinstance(needle_total, bool)
            and needle_total == NEEDLE_REQUIRED_TOTAL
            and needle_passed == NEEDLE_REQUIRED_PASSED
        ):
            needle_pass = True
        else:
            needle_pass = False
            failures.append(
                f"Needle gate failed: got {needle_passed}/{needle_total}, "
                f"require {NEEDLE_REQUIRED_PASSED}/{NEEDLE_REQUIRED_TOTAL}"
            )
    else:
        if needle_passed is not None or needle_total is not None:
            if (
                isinstance(needle_passed, int)
                and not isinstance(needle_passed, bool)
                and isinstance(needle_total, int)
                and not isinstance(needle_total, bool)
                and needle_total == NEEDLE_REQUIRED_TOTAL
                and needle_passed == NEEDLE_REQUIRED_PASSED
            ):
                needle_pass = True
            else:
                needle_pass = False
                failures.append(
                    f"Needle gate failed: got {needle_passed}/{needle_total}, "
                    f"require {NEEDLE_REQUIRED_PASSED}/{NEEDLE_REQUIRED_TOTAL}"
                )

    # Gate 3: unintended_spill_bytes == 0 (separated from intentional PLE I/O)
    spill_pass = False
    spill_val: float | None = None
    try:
        spill_val = _finite_number(unintended_spill_bytes, "unintended_spill_bytes")
        spill_pass = spill_val == 0.0
        if not spill_pass:
            failures.append(f"Unintended SSD spill detected: {int(spill_val)} bytes (must be 0)")
    except ValueError as exc:
        failures.append(f"Unintended spill gate blocked: {exc}")

    # Gate 4: swap_delta_bytes == 0
    swap_pass = False
    swap_val: float | None = None
    try:
        if isinstance(swap_delta_bytes, bool) or not isinstance(swap_delta_bytes, (int, float)):
            raise ValueError(f"swap_delta_bytes must be numeric, got {type(swap_delta_bytes).__name__}")
        swap_val = float(swap_delta_bytes)
        if not math.isfinite(swap_val):
            raise ValueError("swap_delta_bytes must be finite")
        swap_pass = swap_val == 0.0
        if not swap_pass:
            failures.append(f"Swap delta non-zero: {int(swap_val)} bytes (must be 0)")
    except ValueError as exc:
        failures.append(f"Swap gate blocked: {exc}")

    # Track intentional PLE I/O separately (not a spill failure)
    ple_val: float | None = None
    try:
        ple_val = _finite_number(intentional_ple_io_bytes if intentional_ple_io_bytes is not None else 0, "intentional_ple_io_bytes")
    except ValueError:
        ple_val = None

    all_passed = len(failures) == 0
    return {
        "passed": all_passed,
        "kld": {"pass": kld_pass, "value": kld_val, "limit": KLD_LIMIT},
        "needle": {
            "pass": needle_pass,
            "passed": needle_passed,
            "total": needle_total,
            "required": f"{NEEDLE_REQUIRED_PASSED}/{NEEDLE_REQUIRED_TOTAL}",
        },
        "unintended_spill": {"pass": spill_pass, "bytes": spill_val, "limit_bytes": 0},
        "swap_delta": {"pass": swap_pass, "bytes": swap_val, "limit_bytes": 0},
        "intentional_ple_io_bytes": ple_val,
        "failures": failures,
    }


def evaluate_workload(workload_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate a single workload's paired alternating A/B runs and gates."""
    runs = payload.get("runs")
    if not isinstance(runs, list) or len(runs) < 2 * MIN_REPEATS or len(runs) % 2 != 0:
        raise ValueError(
            f"Workload {workload_name!r} requires an even number of runs >= {2 * MIN_REPEATS} "
            f"(>= {MIN_REPEATS} pairs), got {len(runs) if isinstance(runs, list) else type(runs).__name__}"
        )

    repeats = len(runs) // 2
    expected_pairs = alternating_pair_schedule(repeats)

    runs_a: list[Mapping[str, Any]] = []
    runs_b: list[Mapping[str, Any]] = []
    tok_s_a: list[float] = []
    tok_s_b: list[float] = []
    wall_a: list[float] = []
    wall_b: list[float] = []
    acc_a: list[float] = []
    acc_b: list[float] = []
    pair_speedups: list[float] = []

    max_spill = 0.0
    max_abs_swap = 0.0
    total_ple_io = 0.0

    for pair_idx, expected_order in enumerate(expected_pairs):
        pair = runs[2 * pair_idx : 2 * pair_idx + 2]
        actual_order = (pair[0].get("side"), pair[1].get("side"))
        if actual_order != expected_order:
            raise ValueError(
                f"Workload {workload_name!r} pair {pair_idx} broke alternating A/B order: "
                f"expected {expected_order}, got {actual_order}"
            )
        by_side = {r["side"]: r for r in pair}
        ra, rb = by_side["A"], by_side["B"]
        runs_a.append(ra)
        runs_b.append(rb)

        wa = _finite_number(ra["wall_ms_per_round"], f"{workload_name}.A.wall_ms_per_round", strict_positive=True)
        wb = _finite_number(rb["wall_ms_per_round"], f"{workload_name}.B.wall_ms_per_round", strict_positive=True)
        aa = _finite_number(ra["accepted_tok_per_round"], f"{workload_name}.A.accepted_tok_per_round", strict_positive=True)
        ab = _finite_number(rb["accepted_tok_per_round"], f"{workload_name}.B.accepted_tok_per_round", strict_positive=True)

        tsa = effective_decode_tok_s(aa, wa)
        tsb = effective_decode_tok_s(ab, wb)

        wall_a.append(wa)
        wall_b.append(wb)
        acc_a.append(aa)
        acc_b.append(ab)
        tok_s_a.append(tsa)
        tok_s_b.append(tsb)
        pair_speedups.append(tsb / tsa)

        for r in (ra, rb):
            spill_r = _finite_number(r.get("unintended_spill_bytes", 0), "run.unintended_spill_bytes")
            max_spill = max(max_spill, spill_r)
            swap_r = r.get("swap_delta_bytes", 0)
            if isinstance(swap_r, bool) or not isinstance(swap_r, (int, float)) or not math.isfinite(float(swap_r)):
                raise ValueError(f"Invalid swap_delta_bytes in {workload_name} run: {swap_r!r}")
            if abs(float(swap_r)) > abs(max_abs_swap):
                max_abs_swap = float(swap_r)
            ple_r = _finite_number(r.get("intentional_ple_io_bytes", 0), "run.intentional_ple_io_bytes")
            total_ple_io += ple_r

    stats_tok_a = summarize_series(tok_s_a)
    stats_tok_b = summarize_series(tok_s_b)
    stats_wall_a = summarize_series(wall_a)
    stats_wall_b = summarize_series(wall_b)
    stats_acc_a = summarize_series(acc_a)
    stats_acc_b = summarize_series(acc_b)
    stats_speedup = summarize_series(pair_speedups)

    req_ms_a = required_max_ms_per_round(stats_acc_a.median, TARGET_DECODE_TOK_S)
    req_ms_b = required_max_ms_per_round(stats_acc_b.median, TARGET_DECODE_TOK_S)

    gates_input = payload.get("gates", {})
    if not isinstance(gates_input, Mapping):
        raise ValueError(f"Workload {workload_name!r} gates must be a mapping")

    # Combine run-level spill/swap with workload-level gate fields (fail-closed)
    wl_spill = gates_input.get("unintended_spill_bytes", max_spill)
    if isinstance(wl_spill, (int, float)) and not isinstance(wl_spill, bool) and math.isfinite(float(wl_spill)):
        wl_spill = max(float(wl_spill), max_spill)

    wl_swap = gates_input.get("swap_delta_bytes", max_abs_swap)
    if isinstance(wl_swap, (int, float)) and not isinstance(wl_swap, bool) and math.isfinite(float(wl_swap)):
        if abs(max_abs_swap) > abs(float(wl_swap)):
            wl_swap = max_abs_swap

    require_needle = workload_name == "needle_32k"
    gates_result = evaluate_gates(
        kld=gates_input.get("kld"),
        needle_passed=gates_input.get("needle_passed"),
        needle_total=gates_input.get("needle_total"),
        unintended_spill_bytes=wl_spill,
        swap_delta_bytes=wl_swap,
        intentional_ple_io_bytes=gates_input.get("intentional_ple_io_bytes", total_ple_io),
        require_needle=require_needle,
    )

    attribution = compute_kernel_attribution(runs_a, runs_b, stats_wall_a.median, stats_wall_b.median)

    return {
        "workload": workload_name,
        "label": WORKLOAD_LABELS.get(workload_name, workload_name),
        "repeats": repeats,
        "arm_a": {
            "effective_decode_tok_s": asdict(stats_tok_a),
            "wall_ms_per_round": asdict(stats_wall_a),
            "accepted_tok_per_round": asdict(stats_acc_a),
            "required_max_ms_for_200_tok_s": round(req_ms_a, 6),
            "gap_to_200_ms": round(stats_wall_a.median - req_ms_a, 6),
        },
        "arm_b": {
            "effective_decode_tok_s": asdict(stats_tok_b),
            "wall_ms_per_round": asdict(stats_wall_b),
            "accepted_tok_per_round": asdict(stats_acc_b),
            "required_max_ms_for_200_tok_s": round(req_ms_b, 6),
            "gap_to_200_ms": round(stats_wall_b.median - req_ms_b, 6),
            "hits_200_tok_s": stats_tok_b.median >= TARGET_DECODE_TOK_S,
        },
        "paired_speedup_b_over_a": asdict(stats_speedup),
        "delta_tok_s_median": round(stats_tok_b.median - stats_tok_a.median, 4),
        "delta_pct_median": round((stats_speedup.median - 1.0) * 100.0, 3),
        "gates": gates_result,
        "critical_path_attribution": attribution,
    }


def evaluate_campaign(campaign: Mapping[str, Any], *, require_all_workloads: bool = False) -> dict[str, Any]:
    """Evaluate a full paired A/B campaign JSON across separated workloads."""
    try:
        workloads_data = campaign.get("workloads")
        if not isinstance(workloads_data, Mapping) or not workloads_data:
            raise ValueError("Campaign JSON must contain a non-empty 'workloads' mapping")

        if require_all_workloads:
            missing = [w for w in WORKLOADS if w not in workloads_data]
            if missing:
                raise ValueError(f"Missing required workloads: {', '.join(missing)}")

        evaluated_workloads: dict[str, Any] = {}
        all_gate_failures: list[str] = []

        for wl_name, wl_payload in workloads_data.items():
            if not isinstance(wl_payload, Mapping):
                raise ValueError(f"Workload {wl_name!r} entry must be a mapping")
            res = evaluate_workload(wl_name, wl_payload)
            evaluated_workloads[wl_name] = res
            for failure in res["gates"]["failures"]:
                all_gate_failures.append(f"[{wl_name}] {failure}")

        verdict = "pass" if not all_gate_failures else "fail"
        return {
            "verdict": verdict,
            "campaign_id": campaign.get("campaign_id", "unnamed"),
            "toggles": campaign.get("toggles", {}),
            "target_decode_tok_s": TARGET_DECODE_TOK_S,
            "budget_curve_200_tok_s": build_budget_curve(),
            "workloads": evaluated_workloads,
            "gate_failures": all_gate_failures,
            "summary": {
                "workloads_evaluated": list(evaluated_workloads.keys()),
                "all_gates_passed": len(all_gate_failures) == 0,
            },
        }
    except (ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        return {
            "verdict": "blocked",
            "reason": str(exc),
            "target_decode_tok_s": TARGET_DECODE_TOK_S,
            "budget_curve_200_tok_s": build_budget_curve(),
        }


def build_dry_run_plan(
    *,
    workloads: Sequence[str],
    repeats: int,
    isolate_toggles: Sequence[str] | None,
    all_on: bool,
    binary: str,
    model: str,
    extra_args: Sequence[str],
) -> dict[str, Any]:
    """Generate a deterministic, hardware-free dry-run execution plan."""
    schedule = alternating_pair_schedule(repeats)
    envs = build_toggle_envs(isolate_toggles, all_on=all_on)
    active_b = [k for k, v in envs["B"].items() if v == "1"]

    workload_plans: dict[str, Any] = {}
    for wl in workloads:
        if wl not in WORKLOAD_LABELS:
            raise ValueError(f"Unknown workload {wl!r}. Valid workloads: {', '.join(WORKLOADS)}")
        steps = []
        for pair_idx, (first, second) in enumerate(schedule):
            for side in (first, second):
                steps.append(
                    {
                        "pair_index": pair_idx,
                        "side": side,
                        "command": [binary, "--model", model, "--workload", wl, *extra_args],
                        "active_toggles": [] if side == "A" else active_b,
                    }
                )
        workload_plans[wl] = {
            "label": WORKLOAD_LABELS[wl],
            "repeats": repeats,
            "pair_schedule": [f"{a}{b}" for a, b in schedule],
            "steps": steps,
            "gates_enforced": {
                "kld_limit": KLD_LIMIT,
                "needle_required": f"{NEEDLE_REQUIRED_PASSED}/{NEEDLE_REQUIRED_TOTAL}" if wl == "needle_32k" else "optional",
                "unintended_spill_bytes": 0,
                "swap_delta_bytes": 0,
            },
        }

    return {
        "status": "UNMEASURED (dry-run)",
        "mode": "dry-run",
        "repeats": repeats,
        "isolated_toggles_arm_b": active_b,
        "env_arm_a": envs["A"],
        "env_arm_b": envs["B"],
        "kernel_groups_tracked": list(KERNEL_GROUPS),
        "target_decode_tok_s": TARGET_DECODE_TOK_S,
        "budget_curve_200_tok_s": build_budget_curve(),
        "workloads": workload_plans,
    }


def _read_swap_used_bytes() -> int:
    """Read current Linux SwapUsed in bytes from /proc/meminfo (0 if unavailable)."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 0
    total_kib = 0
    free_kib = 0
    for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("SwapTotal:"):
            parts = line.split()
            if len(parts) >= 2:
                total_kib = int(parts[1])
        elif line.startswith("SwapFree:"):
            parts = line.split()
            if len(parts) >= 2:
                free_kib = int(parts[1])
    return max(0, (total_kib - free_kib) * 1024)


_RE_METRIC_JSON = re.compile(r"\{.*\"wall_ms_per_round\".*\}")


def _parse_live_run_output(stdout: str, elapsed_ms: float) -> dict[str, Any]:
    """Parse structured metrics emitted by a live benchmark binary."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and _RE_METRIC_JSON.search(stripped):
            data = json.loads(stripped)
            if isinstance(data, dict):
                return data
    raise ValueError(
        f"Live benchmark output did not contain a JSON line with 'wall_ms_per_round' "
        f"(elapsed_ms={elapsed_ms:.2f})"
    )


def run_live_campaign(
    *,
    workloads: Sequence[str],
    repeats: int,
    isolate_toggles: Sequence[str] | None,
    all_on: bool,
    binary: str,
    model: str,
    extra_args: Sequence[str],
    timeout_s: int = 600,
) -> dict[str, Any]:
    """Execute live alternating A/B runs and evaluate them through hard gates."""
    schedule = alternating_pair_schedule(repeats)
    envs = build_toggle_envs(isolate_toggles, all_on=all_on)
    raw_workloads: dict[str, Any] = {}

    for wl in workloads:
        if wl not in WORKLOAD_LABELS:
            raise ValueError(f"Unknown workload {wl!r}. Valid workloads: {', '.join(WORKLOADS)}")
        runs: list[dict[str, Any]] = []
        wl_gates: dict[str, Any] = {}
        for pair_idx, (first, second) in enumerate(schedule):
            for side in (first, second):
                run_env = dict(os.environ)
                run_env.update(envs[side])
                cmd = [binary, "--model", model, "--workload", wl, *extra_args]
                swap_before = _read_swap_used_bytes()
                t0 = time.monotonic()
                proc = subprocess.run(
                    cmd,
                    env=run_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                swap_after = _read_swap_used_bytes()
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Live run failed (wl={wl}, pair={pair_idx}, side={side}, rc={proc.returncode}): "
                        f"{proc.stderr.strip()[:400]}"
                    )
                parsed = _parse_live_run_output(proc.stdout, elapsed_ms)
                parsed["side"] = side
                parsed["pair_index"] = pair_idx
                parsed.setdefault("swap_delta_bytes", swap_after - swap_before)
                parsed.setdefault("unintended_spill_bytes", 0)
                runs.append(parsed)
                if side == "B" and isinstance(parsed.get("gates"), Mapping):
                    wl_gates.update(parsed["gates"])
        raw_workloads[wl] = {"runs": runs, "gates": wl_gates}

    campaign = {
        "campaign_id": f"live-{int(time.time())}",
        "toggles": {"A": envs["A"], "B": envs["B"]},
        "workloads": raw_workloads,
    }
    return evaluate_campaign(campaign, require_all_workloads=(set(workloads) == set(WORKLOADS)))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="decode200_redesign_campaign.py",
        description="Paired A/B Campaign & Critical-Path Evaluator for RX 7800 XT Decode 200 Redesign.",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--dry-run", action="store_true", help="Emit paired A/B plan without running GPU binaries")
    mode_group.add_argument("--evaluate-json", type=Path, help="Evaluate an existing paired A/B campaign JSON file")
    mode_group.add_argument("--live", action="store_true", help="Run live paired alternating A/B benchmarks")

    parser.add_argument(
        "--workloads",
        nargs="+",
        default=list(WORKLOADS),
        choices=WORKLOADS,
        help="Workloads to include (default: ja code needle_32k ctx_128k)",
    )
    parser.add_argument("--repeats", type=int, default=MIN_REPEATS, help=f"Paired A/B repeats (must be >= {MIN_REPEATS})")
    parser.add_argument(
        "--isolate-toggle",
        action="append",
        dest="isolate_toggles",
        choices=LANE_TOGGLES,
        help="Isolate one or more architectural lane toggles in Arm B (Arm A keeps all toggles=0)",
    )
    parser.add_argument(
        "--all-toggles",
        action="store_true",
        help="Enable all 9 architectural lane toggles together in Arm B",
    )
    parser.add_argument("--binary", default="./build/strata-cli", help="Path to strata executable (dry-run/live)")
    parser.add_argument("--model", default="<SWIFT_GGUF_PATH>", help="Model artifact path (dry-run/live)")
    parser.add_argument("--extra-arg", action="append", default=[], help="Additional CLI arg passed to binary")
    parser.add_argument(
        "--require-all-workloads",
        action="store_true",
        help="In --evaluate-json mode, fail closed unless all 4 workloads are present",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON report")
    args = parser.parse_args(argv)

    if args.evaluate_json is not None:
        try:
            raw = (
                sys.stdin.read()
                if str(args.evaluate_json) == "-"
                else args.evaluate_json.read_text(encoding="utf-8")
            )
            payload = json.loads(raw)
        except (OSError, ValueError) as exc:
            result = {"verdict": "blocked", "reason": f"Failed to load campaign JSON: {exc}"}
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
            return 2
        result = evaluate_campaign(payload, require_all_workloads=args.require_all_workloads)
        output_text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if args.out_json is not None:
            args.out_json.write_text(output_text + "\n", encoding="utf-8")
        print(output_text)
        return 0 if result["verdict"] == "pass" else (1 if result["verdict"] == "fail" else 2)

    all_on = args.all_toggles or not args.isolate_toggles
    try:
        if args.dry_run:
            result = build_dry_run_plan(
                workloads=args.workloads,
                repeats=args.repeats,
                isolate_toggles=args.isolate_toggles,
                all_on=all_on,
                binary=args.binary,
                model=args.model,
                extra_args=args.extra_arg,
            )
            rc = 0
        else:
            result = run_live_campaign(
                workloads=args.workloads,
                repeats=args.repeats,
                isolate_toggles=args.isolate_toggles,
                all_on=all_on,
                binary=args.binary,
                model=args.model,
                extra_args=args.extra_arg,
            )
            rc = 0 if result["verdict"] == "pass" else (1 if result["verdict"] == "fail" else 2)
    except (ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result = {"verdict": "blocked", "reason": str(exc)}
        rc = 2

    output_text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out_json is not None:
        args.out_json.write_text(output_text + "\n", encoding="utf-8")
    print(output_text)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
