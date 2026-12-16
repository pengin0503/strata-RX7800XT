#!/usr/bin/env python3
"""RX 7800 XT (gfx1101) R19 9-Pillar Roofline Analyzer & Multi-Arm Triage Planner.

Implements Pillars #5 (fast measurement loop), #6 (Roofline re-analysis),
#7 (data-volume reduction ranking), and #9 (data-driven automated search triage)
for pengin0503/strata-RX7800XT (`rx7800xt-opt`).

Zero external dependencies (Python 3.10+ stdlib only).
No hardware side effects; outputs deterministic JSON/Markdown plans and
shell commands for `tools/bench_swift_q4lite.py` and `tools/swift_structural_search.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# RX 7800 XT (gfx1101) physical constants (AMD official specs, decimal GB/s)
RX7800XT_RAW_BW_GB_S = 624.0
RX7800XT_RAW_BW_B_S = RX7800XT_RAW_BW_GB_S * 1e9
RX7800XT_FP16_PEAK_TFLOPS = 74.6
RX7800XT_MALL_BYTES = 64 * 1024 * 1024  # 64 MiB Infinity Cache
RX7800XT_CUS = 60

# Swift-Qwen4-35B-A3B R8 verified single-pass logical projection inventory (bytes)
# Source: docs/research/SWIFT_ROOFLINE_R8_2026_12_16.md
PROJECTION_INVENTORY_R8: dict[str, int] = {
    "hc_attn_ffn_bf16": 676_331_520,
    "gdn_30l": 641_138_688,
    "target_head_and_final_hc": 425_566_208,
    "routed_moe_40l_top8": 378_404_864,
    "qsa_10l": 201_719_808,
    "shared_experts": 133_857_280,
    "router": 41_943_040,
    "ple_projections": 41_943_040,
}

# Exact Q8_0 HC compact payload (R10/R18)
HC_EXACT_Q8_BYTES = 359_301_120
TARGET_HEAD_Q6K_BYTES = 417_177_600
TARGET_VOCAB_SIZE = 248_320
MOE_NUM_EXPERTS = 256
MOE_TOP_K = 8


@dataclass(frozen=True)
class OptInArm:
    name: str
    pillar: str
    track: str  # "A_EXACT" (Delta-KLD=0.0) or "B_CODESIGN" (experimental)
    env_flag: str
    target_family: str  # "HC", "GDN", "HEAD", "MOE", "QSA", "MTP", "PLE"
    workload: str  # "decode_t1", "decode_t3", "prefill_8k", "long_32k"
    modeled_bytes_saved_per_tok: float
    risk_score: float  # 0.1 (low) to 1.0 (high VGPR/spill/divergence risk)
    requires_receipt: str
    notes: str


# Catalog of R8-R18 existing opt-in arms + R19 proposed arms for data-driven triage
ARM_CATALOG: tuple[OptInArm, ...] = (
    OptInArm(
        name="hc-up-compact-q8",
        pillar="P1+P3+P7",
        track="A_EXACT",
        env_flag="STRATA_HC_EXACT_Q8_COMPACT=1",
        target_family="HC",
        workload="decode_t1",
        modeled_bytes_saved_per_tok=157_286_400.0,  # 335.5M -> 178.3M Up
        risk_score=0.35,
        requires_receipt="hc_compact_q8",
        notes="Removes duplicate 320 MiB BF16 Up, 4 MiB scoped prefill view.",
    ),
    OptInArm(
        name="hc-input-down-q8",
        pillar="P1+P7",
        track="A_EXACT",
        env_flag="STRATA_HC_DOWN_EXACT_Q8=1",
        target_family="HC",
        workload="decode_t1",
        modeled_bytes_saved_per_tok=157_286_400.0,  # 320 MiB -> 170 MiB Down
        risk_score=0.40,
        requires_receipt="hc_down_q8",
        notes="Exact Q8_0 mirror for HC Down matrices; check VGPR tradeoff.",
    ),
    OptInArm(
        name="q6-head-reduce",
        pillar="P2+P7",
        track="A_EXACT",
        env_flag="STRATA_Q6_HEAD_REDUCE=1",
        target_family="HEAD",
        workload="decode_t1",
        modeled_bytes_saved_per_tok=1_862_400.0,
        risk_score=0.20,
        requires_receipt="q6_head_reduce",
        notes="Reduces Q6_K greedy logits before global store.",
    ),
    OptInArm(
        name="r19-head-block-norm-prune",
        pillar="P4+P7",
        track="A_EXACT",
        env_flag="STRATA_HEAD_EXACT_NORM_PRUNE=1",
        target_family="HEAD",
        workload="decode_t1",
        modeled_bytes_saved_per_tok=250_306_560.0,  # ~60% exact skip on peaked logits
        risk_score=0.30,
        requires_receipt="head_norm_prune",
        notes="Exact Cauchy-Schwarz block-norm pruning (Delta-KLD=0.0 greedy).",
    ),
    OptInArm(
        name="r19-adaptive-spec-depth",
        pillar="P4+P8",
        track="B_CODESIGN",
        env_flag="STRATA_SPEC_ADAPTIVE_ROOFLINE=1",
        target_family="MTP",
        workload="decode_t3",
        modeled_bytes_saved_per_tok=320_000_000.0,  # Effective bytes/commit savings
        risk_score=0.45,
        requires_receipt="spec_adaptive_t",
        notes="Dynamic T in {1,2,3,4,6} minimizing B(T)/E[commits(T,alpha)].",
    ),
    OptInArm(
        name="mtp-round-chain",
        pillar="P2+P8",
        track="A_EXACT",
        env_flag="STRATA_MTP_ROUND_CHAIN=1",
        target_family="MTP",
        workload="decode_t3",
        modeled_bytes_saved_per_tok=0.0,
        risk_score=0.25,
        requires_receipt="mtp_round_chain",
        notes="Joins two fixed greedy MTP steps into one captured HIP graph.",
    ),
    OptInArm(
        name="mtp-tail-relay",
        pillar="P4+P7",
        track="A_EXACT",
        env_flag="STRATA_MTP_TAIL_RELAY=1",
        target_family="MTP",
        workload="decode_t3",
        modeled_bytes_saved_per_tok=80_072_160.0,  # ~50% hit rate x 160 MB draft head
        risk_score=0.50,
        requires_receipt="mtp_tail_relay",
        notes="Conditional second-draft skip on witnessed anchor; workload-dependent.",
    ),
    OptInArm(
        name="mtp-fuse-qkv",
        pillar="P2",
        track="A_EXACT",
        env_flag="STRATA_MTP_FUSE_QKV=1",
        target_family="MTP",
        workload="decode_t3",
        modeled_bytes_saved_per_tok=0.0,
        risk_score=0.20,
        requires_receipt="mtp_fuse_qkv",
        notes="3 single-row MTP Q/K/V launches -> 1 launch.",
    ),
    OptInArm(
        name="fetch-rebase",
        pillar="P2+P8",
        track="A_EXACT",
        env_flag="STRATA_FETCH_REBASE_FUSE=1",
        target_family="MOE",
        workload="decode_t3",
        modeled_bytes_saved_per_tok=0.0,
        risk_score=0.20,
        requires_receipt="fetch_rebase",
        notes="Publishes resolved expert pointers during staged fetch.",
    ),
    OptInArm(
        name="gdn-commit-factors",
        pillar="P7+P8",
        track="A_EXACT",
        env_flag="STRATA_GDN_COMMIT_FACTORS=1",
        target_family="GDN",
        workload="decode_t3",
        modeled_bytes_saved_per_tok=12_000_000.0,
        risk_score=0.25,
        requires_receipt="gdn_commit_factors",
        notes="Commits GDN recurrent state from recorded multi-row factors.",
    ),
    OptInArm(
        name="gdn-direct-out",
        pillar="P1+P2",
        track="A_EXACT",
        env_flag="STRATA_PF_GDN_DIRECT_OUT=1",
        target_family="GDN",
        workload="prefill_8k",
        modeled_bytes_saved_per_tok=983_040.0,  # 7.5 GiB LDS / 8192 toks
        risk_score=0.30,
        requires_receipt="gdn_direct_out",
        notes="Removes GDN output LDS roundtrip; LDS 32,896 -> 24,704 B.",
    ),
    OptInArm(
        name="gdn-decay-once",
        pillar="P7",
        track="A_EXACT",
        env_flag="STRATA_PF_GDN_DECAY_ONCE=1",
        target_family="GDN",
        workload="prefill_8k",
        modeled_bytes_saved_per_tok=0.0,
        risk_score=0.20,
        requires_receipt="gdn_decay_once",
        notes="Eliminates 2.12B repeated exp evaluations at 8K prefill.",
    ),
    OptInArm(
        name="ple-q8-groups",
        pillar="P1+P7",
        track="A_EXACT",
        env_flag="STRATA_PLE_Q8_GROUPS=1",
        target_family="PLE",
        workload="prefill_8k",
        modeled_bytes_saved_per_tok=696.0,  # ~32% H2D byte cut on 2,176 B/tok
        risk_score=0.20,
        requires_receipt="ple_q8_groups",
        notes="Interns 8-head PLE groups before Direct reader & H2D transfer.",
    ),
    OptInArm(
        name="qsa-identity-rows",
        pillar="P1+P7",
        track="A_EXACT",
        env_flag="STRATA_QSA_IDENTITY_ROWS=1",
        target_family="QSA",
        workload="long_32k",
        modeled_bytes_saved_per_tok=160_000.0,
        risk_score=0.25,
        requires_receipt="qsa_identity_rows",
        notes="Uses identity page mapping on staged INT8 QSA path.",
    ),
    OptInArm(
        name="qsa-merge-owner",
        pillar="P7",
        track="A_EXACT",
        env_flag="STRATA_QSA_MERGE_OWNER=1",
        target_family="QSA",
        workload="long_32k",
        modeled_bytes_saved_per_tok=0.0,
        risk_score=0.20,
        requires_receipt="qsa_merge_owner",
        notes="Single Wave32 owner computes scalar denominator fold and broadcasts.",
    ),
)


def compute_t1_roofline(
    hc_compact_q8: bool = True,
    head_prune_ratio: float = 0.0,
    gdn_reduction_ratio: float = 0.0,
    moe_reduction_ratio: float = 0.0,
    mall_effective_hit_bytes: int = 0,
    target_tok_s: float = 260.0,
) -> dict[str, Any]:
    """Compute exact T=1 logical projection budget and Roofline ceiling on RX 7800 XT."""
    if not (0.0 <= head_prune_ratio <= 0.99):
        raise ValueError("head_prune_ratio must be in [0.0, 0.99]")
    if not (0.0 <= gdn_reduction_ratio <= 0.90):
        raise ValueError("gdn_reduction_ratio must be in [0.0, 0.90]")
    if not (0.0 <= moe_reduction_ratio <= 0.90):
        raise ValueError("moe_reduction_ratio must be in [0.0, 0.90]")
    if mall_effective_hit_bytes < 0 or mall_effective_hit_bytes > RX7800XT_MALL_BYTES:
        raise ValueError("mall_effective_hit_bytes out of RX 7800 XT 64 MiB MALL range")

    inv = dict(PROJECTION_INVENTORY_R8)
    if hc_compact_q8:
        inv["hc_attn_ffn_bf16"] = HC_EXACT_Q8_BYTES

    head_saved = int(round(TARGET_HEAD_Q6K_BYTES * head_prune_ratio))
    gdn_saved = int(round(inv["gdn_30l"] * gdn_reduction_ratio))
    moe_saved = int(round(inv["routed_moe_40l_top8"] * moe_reduction_ratio))

    inv["target_head_and_final_hc"] -= head_saved
    inv["gdn_30l"] -= gdn_saved
    inv["routed_moe_40l_top8"] -= moe_saved

    total_logical_bytes = sum(inv.values())
    effective_gddr_bytes = max(1, total_logical_bytes - mall_effective_hit_bytes)
    max_tok_s_raw_bw = RX7800XT_RAW_BW_B_S / effective_gddr_bytes
    budget_bytes_for_target = RX7800XT_RAW_BW_B_S / target_tok_s
    over_budget_bytes = effective_gddr_bytes - budget_bytes_for_target
    required_bw_gb_s = (effective_gddr_bytes * target_tok_s) / 1e9

    return {
        "breakdown_bytes": inv,
        "total_logical_bytes": total_logical_bytes,
        "effective_gddr_bytes": effective_gddr_bytes,
        "max_tok_s_at_624gbs": round(max_tok_s_raw_bw, 2),
        "target_tok_s": target_tok_s,
        "budget_bytes_for_target": int(budget_bytes_for_target),
        "over_budget_bytes": int(over_budget_bytes),
        "required_bw_gb_s": round(required_bw_gb_s, 2),
        "fits_raw_bw": effective_gddr_bytes <= budget_bytes_for_target,
    }


def speculative_window_bytes(
    width_t: int,
    hc_compact_q8: bool = True,
    head_prune_ratio: float = 0.0,
    gdn_reduction_ratio: float = 0.0,
    moe_overlap_factor: float = 1.0,
) -> float:
    """Expected distinct projection bytes for a speculative window of width T.

    Uses the R8 independent-routing formula:
        B(T) = C + 32 * R * (1 - (31/32)^T) * moe_overlap_factor
    where moe_overlap_factor < 1.0 models positive inter-token routing locality.
    """
    if width_t < 1:
        raise ValueError("width_t must be >= 1")
    r = PROJECTION_INVENTORY_R8["routed_moe_40l_top8"]
    t1 = compute_t1_roofline(
        hc_compact_q8=hc_compact_q8,
        head_prune_ratio=head_prune_ratio,
        gdn_reduction_ratio=gdn_reduction_ratio,
    )
    c = t1["total_logical_bytes"] - r
    expected_unique_ratio = (MOE_NUM_EXPERTS / MOE_TOP_K) * (
        1.0 - (1.0 - MOE_TOP_K / MOE_NUM_EXPERTS) ** width_t
    )
    routed_bytes = r * min(float(width_t), expected_unique_ratio * moe_overlap_factor)
    return float(c) + routed_bytes


def expected_commits(width_t: int, alpha: float) -> float:
    """Expected committed tokens for a speculative window of width T (1 bonus + T-1 drafts).

    Under geometric per-draft acceptance probability alpha in [0, 1]:
        E[commits] = 1 + alpha + alpha^2 + ... + alpha^(T-1)
    """
    if width_t < 1:
        raise ValueError("width_t must be >= 1")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0.0, 1.0]")
    if abs(1.0 - alpha) < 1e-12:
        return float(width_t)
    return (1.0 - (alpha**width_t)) / (1.0 - alpha)


def optimal_spec_width(
    alpha: float,
    candidate_widths: tuple[int, ...] = (1, 2, 3, 4, 6),
    hc_compact_q8: bool = True,
    head_prune_ratio: float = 0.0,
    gdn_reduction_ratio: float = 0.0,
    draft_overhead_bytes_per_step: float = 160_144_320.0,
) -> dict[str, Any]:
    """Select Roofline-optimal speculative width T minimizing bytes per committed token.

    Includes the Q6_K draft head overhead (~160.14 MB per draft step, T-1 steps)
    so the recommendation reflects real end-to-end GDDR traffic rather than
    target-only weights.
    """
    rows = []
    best_row = None
    for t in candidate_widths:
        target_b = speculative_window_bytes(
            width_t=t,
            hc_compact_q8=hc_compact_q8,
            head_prune_ratio=head_prune_ratio,
            gdn_reduction_ratio=gdn_reduction_ratio,
        )
        draft_b = max(0, t - 1) * draft_overhead_bytes_per_step
        total_b = target_b + draft_b
        commits = expected_commits(t, alpha)
        bytes_per_commit = total_b / commits
        ceiling_tok_s = RX7800XT_RAW_BW_B_S / bytes_per_commit
        row = {
            "T": t,
            "target_bytes": int(round(target_b)),
            "draft_bytes": int(round(draft_b)),
            "expected_commits": round(commits, 4),
            "bytes_per_commit": int(round(bytes_per_commit)),
            "roofline_tok_s": round(ceiling_tok_s, 2),
        }
        rows.append(row)
        if best_row is None or row["bytes_per_commit"] < best_row["bytes_per_commit"]:
            best_row = row
    return {"alpha": alpha, "best": best_row, "candidates": rows}


def rank_arms_for_triage(
    observations: dict[str, list[float]] | None = None,
    include_codesign: bool = True,
    max_arms: int = 10,
) -> list[dict[str, Any]]:
    """Rank opt-in arms by Roofline byte-reduction ROI + UCB1 exploration score.

    Args:
        observations: Optional map of arm_name -> list of observed B/A speedup ratios
                      (>1.0 means faster, <1.0 means slower).
        include_codesign: Include Track B algorithm co-design arms.
        max_arms: Maximum number of arms to return in the next screening slate.
    """
    obs = observations or {}
    total_trials = max(1, sum(len(v) for v in obs.values()))
    scored = []

    for arm in ARM_CATALOG:
        if arm.track == "B_CODESIGN" and not include_codesign:
            continue

        # Roofline prior: normalized MB saved per token penalized by risk
        mb_saved = arm.modeled_bytes_saved_per_tok / 1e6
        roofline_prior = (math.log1p(max(0.0, mb_saved)) + 0.5) * (1.0 - 0.4 * arm.risk_score)

        arm_obs = obs.get(arm.name, [])
        if arm_obs:
            mean_gain = sum(arm_obs) / len(arm_obs)
            # Early-rejection veto: if median observed ratio < 0.99, mark pruned
            sorted_obs = sorted(arm_obs)
            median_gain = sorted_obs[len(sorted_obs) // 2]
            if median_gain < 0.99:
                status = "PRUNED_SLOWER"
                ucb_score = -1.0
            else:
                status = "ACTIVE_MEASURED"
                ucb_score = mean_gain + 0.35 * math.sqrt(math.log(total_trials + 1) / len(arm_obs))
        else:
            status = "UNMEASURED_PRIORITY"
            ucb_score = roofline_prior

        scored.append(
            {
                "arm": arm.name,
                "pillar": arm.pillar,
                "track": arm.track,
                "target_family": arm.target_family,
                "workload": arm.workload,
                "env_flag": arm.env_flag,
                "modeled_mb_saved_per_tok": round(mb_saved, 2),
                "risk_score": arm.risk_score,
                "status": status,
                "priority_score": round(ucb_score, 4),
                "requires_receipt": arm.requires_receipt,
                "notes": arm.notes,
            }
        )

    scored.sort(key=lambda r: (r["status"] != "PRUNED_SLOWER", r["priority_score"]), reverse=True)
    return scored[:max_arms]


def build_report(include_codesign: bool = True, max_arms: int = 10) -> dict[str, Any]:
    """Build complete R19 Roofline + Adaptive-T + Triage JSON report."""
    scenarios = {
        "r8_baseline_bf16_hc": compute_t1_roofline(hc_compact_q8=False),
        "r18_post_hc_q8": compute_t1_roofline(hc_compact_q8=True),
        "r19_hc_plus_head_norm_60pct": compute_t1_roofline(
            hc_compact_q8=True, head_prune_ratio=0.60
        ),
        "r19_hc_head_60pct_gdn_35pct": compute_t1_roofline(
            hc_compact_q8=True, head_prune_ratio=0.60, gdn_reduction_ratio=0.35
        ),
        "r19_full_target_mall_32m": compute_t1_roofline(
            hc_compact_q8=True,
            head_prune_ratio=0.65,
            gdn_reduction_ratio=0.35,
            moe_reduction_ratio=0.15,
            mall_effective_hit_bytes=32 * 1024 * 1024,
        ),
    }
    adaptive_sweep = [
        optimal_spec_width(alpha=a, hc_compact_q8=True)
        for a in (0.25, 0.45, 0.65, 0.75, 0.85, 0.92)
    ]
    triage = rank_arms_for_triage(include_codesign=include_codesign, max_arms=max_arms)
    return {
        "hardware": {
            "gpu": "AMD Radeon RX 7800 XT (gfx1101)",
            "raw_gddr6_gb_s": RX7800XT_RAW_BW_GB_S,
            "mall_mib": RX7800XT_MALL_BYTES // (1024 * 1024),
            "cus": RX7800XT_CUS,
            "fp16_peak_tflops": RX7800XT_FP16_PEAK_TFLOPS,
        },
        "t1_roofline_scenarios": scenarios,
        "adaptive_spec_sweep": adaptive_sweep,
        "triage_slate": triage,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="RX 7800 XT R19 Roofline Analyzer & Multi-Arm Triage Planner"
    )
    parser.add_argument(
        "--mode",
        choices=("summary", "plan"),
        default="summary",
        help="Output human-readable summary or full JSON triage plan.",
    )
    parser.add_argument(
        "--exact-only",
        action="store_true",
        help="Exclude Track B algorithm co-design arms (keep Delta-KLD=0.0 Track A only).",
    )
    parser.add_argument("--max-arms", type=int, default=10, help="Max arms in triage slate.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    report = build_report(include_codesign=not args.exact_only, max_arms=args.max_arms)
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.mode == "plan":
        print(json.dumps(report, indent=2))
        return 0

    print("=== RX 7800 XT (gfx1101) R19 Roofline Scenarios (T=1, 624 GB/s raw) ===")
    for name, sc in report["t1_roofline_scenarios"].items():
        status = "FITS" if sc["fits_raw_bw"] else f"OVER by {sc['over_budget_bytes']/1e6:.1f} MB"
        print(
            f"  {name:30s} | {sc['effective_gddr_bytes']/1e6:7.1f} MB/tok | "
            f"max {sc['max_tok_s_at_624gbs']:6.1f} tok/s | {status}"
        )

    print("\n=== Adaptive Speculative Depth (Track B Roofline Crossover) ===")
    for item in report["adaptive_spec_sweep"]:
        b = item["best"]
        print(
            f"  alpha={item['alpha']:.2f} -> best T={b['T']} | "
            f"E[commits]={b['expected_commits']:.2f} | "
            f"{b['bytes_per_commit']/1e6:7.1f} MB/commit | "
            f"ceiling {b['roofline_tok_s']:6.1f} tok/s"
        )

    print("\n=== Top Prioritized Arms for Physical RX 7800 XT ABBA Screening ===")
    for idx, arm in enumerate(report["triage_slate"], 1):
        print(
            f"  {idx:2d}. [{arm['track']:10s}] {arm['arm']:26s} "
            f"({arm['pillar']:8s} | {arm['workload']:10s} | "
            f"-{arm['modeled_mb_saved_per_tok']:6.1f} MB/tok | score={arm['priority_score']:.3f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
