#!/usr/bin/env python3
"""
agy_kld_gate_ledger.py — PR #19 Lane 09 (Wave P + PR #19 Audit Sync):
AGY (Neon) JSON-First Fixed-Baseline KLD Gate, Hardware Safety & PR #19 Ledger.

Target repo path: tools/agy_kld_gate_ledger.py
Python 3.11+ stdlib-only.

Enforces pengin0503/Strata's Fixed-Baseline KLD Policy for stock-clocked
AMD Radeon RX 7800 XT (gfx1101, 16 GiB) + Ryzen 7 9700X on Windows 11:
  - Fixed-Baseline Non-Rebasing Rule:
      delta_kld = candidate_kld - fixed_baseline_kld
    NEVER rebases Wave N onto Wave N-1, preventing cumulative KLD drift.
  - Tier Classification:
      delta_kld <= 0.001               -> "GOLD_AUTO_ACCEPT"
      0.001 < delta_kld <= 0.005       -> "SILVER_ACCEPTABLE"
      delta_kld > 0.005                -> "REJECT"
      IQ2 quantization                 -> UNCONDITIONALLY BLOCKED
  - Hardware Safety Invariants:
      1. GPU_MAX_HW_QUEUES MUST be unset (setting it degrades 16K prefill by -38.1%).
      2. Peak VRAM MUST be <= 14848 MiB (14.50 GiB safe ceiling on 16 GiB RX 7800 XT).
      3. HIP Graphs remain strictly OFF (STRATA_HIP_GRAPH=0, STRATA_ENABLE_HIP_GRAPHS unset).
  - PR #19 Audit & CTest Aggregation:
      Aggregates per-lane pass/fail (lane01..lane10) and hardware-safety invariants
      (gpu_max_hw_queues_unset, hip_graphs_off, vram_safe_cap_mib: 14848,
      pr19_lanes_verified) into flat agy_summary.json while maintaining 100%
      backward compatibility with Quick / Qwen4_27B_Dense / Full presets.

Usage:
  python tools/agy_kld_gate_ledger.py --self-test
  python tools/agy_kld_gate_ledger.py \
      --baseline bench-results/fixed_baseline.json \
      --candidates bench-results/candidates.json \
      --ctest-json bench-results/ctest_PR19_Audit.json \
      --preset PR19_Audit \
      --out-json bench-results/agy_kld_ledger.json \
      --out-md bench-results/agy_kld_ledger.md \
      --out-agy-summary bench-results/agy_summary.json \
      --json-only
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Policy Constants
# ---------------------------------------------------------------------------

GOLD_MAX_DELTA_KLD: float = 0.001
SILVER_MAX_DELTA_KLD: float = 0.005
VRAM_SAFE_CAP_MIB: float = 14848.0  # 14.50 GiB (14.5 * 1024)
FORBIDDEN_ENV_VAR: str = "GPU_MAX_HW_QUEUES"
HIP_GRAPH_ENV_VAR: str = "STRATA_HIP_GRAPH"
HIP_GRAPH_ENABLE_ENV_VAR: str = "STRATA_ENABLE_HIP_GRAPHS"

BLOCKED_IQ2_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])IQ2(?:_[A-Za-z0-9]+)?(?:$|[^A-Za-z0-9])",
    re.IGNORECASE,
)

TIER_GOLD: str = "GOLD_AUTO_ACCEPT"
TIER_SILVER: str = "SILVER_ACCEPTABLE"
TIER_REJECT: str = "REJECT"
VERDICT_REJECT_HW_SAFETY: str = "REJECT_HW_SAFETY"

PR19_CANONICAL_LANES: Tuple[str, ...] = tuple(f"lane{i:02d}" for i in range(1, 11))

WAVE_O_FEATURES: Tuple[str, ...] = (
    "o1_dflash2",
    "o2_remoe",
    "o3_fused_gdn",
)

WAVE_O_FEATURE_ENV_MAP: Dict[str, str] = {
    "o1_dflash2": "STRATA_DFLASH2_BLOCK_DRAFT",
    "o2_remoe": "STRATA_REMOE_TRUSTKL_ROUTER",
    "o3_fused_gdn": "STRATA_FUSED_GDN_GFX1101",
}

# Unified STRATA_PR18_PACK -> Wave O feature coverage matrix
WAVE_O_PACK_MATRIX: Dict[str, Dict[str, bool]] = {
    "off": {"o1_dflash2": False, "o2_remoe": False, "o3_fused_gdn": False},
    "zero_kld": {"o1_dflash2": True, "o2_remoe": False, "o3_fused_gdn": True},
    "gold": {"o1_dflash2": True, "o2_remoe": True, "o3_fused_gdn": True},
    "silver": {"o1_dflash2": True, "o2_remoe": True, "o3_fused_gdn": True},
}

# Canonical PR #12-#19 optimization switch catalog (including Waves L, M, N2, O)
PR12_PR18_SWITCH_CATALOG: Tuple[Dict[str, str], ...] = (
    {"pr": "PR #12", "switch": "STRATA_GFX1101_V7", "category": "Baseline/RDNA3"},
    {"pr": "PR #12", "switch": "STRATA_RESIDENT_PIN", "category": "VRAM Residency"},
    {"pr": "PR #12", "switch": "STRATA_PARTIAL_PIN", "category": "VRAM Residency"},
    {"pr": "PR #13", "switch": "STRATA_HIP_SAFE_CAP_MIB", "category": "VRAM Safety Cap"},
    {"pr": "PR #14", "switch": "STRATA_RDNA_MMVQ_NT", "category": "RDNA3 Memory"},
    {"pr": "PR #15", "switch": "STRATA_GFX1101_MOE_VEC4", "category": "RDNA3 MoE"},
    {"pr": "PR #16", "switch": "STRATA_LAYER_KNAPSACK_CACHE", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_ZEN5_LARGE_PAGES", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_GFX11_PERSISTENT_LAYER", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_ZERO_SYNC_DECODE", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_MTP_EXPERT_PREFETCH", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_ZERO_COPY_MOE_MAILBOX", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_GFX11_GDDR6_MAXBW", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #17", "switch": "STRATA_RLHF_AB_ALL_TURNS", "category": "Desktop RLHF A/B"},
    {"pr": "PR #18", "switch": "STRATA_COLD_DYNAMIC_TOPK", "category": "KLD-Gated Speed Pack"},
    {"pr": "PR #18", "switch": "STRATA_MIXED_COLD_QUANT", "category": "KLD-Gated Speed Pack"},
    {"pr": "PR #18 (Wave L1)", "switch": "STRATA_ELASTIC_VRAM_REBALANCE", "category": "Elastic VRAM Rebalance"},
    {"pr": "PR #18 (Wave L2)", "switch": "STRATA_QWEN4_27B_DENSE_PLANNER", "category": "Qwen4-27B Dense Planner"},
    {"pr": "PR #18 (Wave M1)", "switch": "STRATA_RDNA3_MALL_PIN", "category": "RDNA3 64MB MALL Pin"},
    {"pr": "PR #18 (Wave M2)", "switch": "STRATA_ONLINE_HOTSET_TRACKER", "category": "Online Hot-Set Tracker"},
    {"pr": "PR #18 (Wave N2)", "switch": "STRATA_PR18_PACK", "category": "Unified Preset (off|zero_kld|gold|silver)"},
    {"pr": "PR #18 (Wave O1)", "switch": "STRATA_DFLASH2_BLOCK_DRAFT", "category": "Wave O1 DFlash-2 Block Draft (Zero-KLD)"},
    {"pr": "PR #18 (Wave O2)", "switch": "STRATA_REMOE_TRUSTKL_ROUTER", "category": "Wave O2 ReMoE Trust-KL Router"},
    {"pr": "PR #18 (Wave O3)", "switch": "STRATA_FUSED_GDN_GFX1101", "category": "Wave O3 Fused GDN gfx1101 (Zero-KLD)"},
)

PR12_PR18_SWITCH_NAMES: Tuple[str, ...] = tuple(
    item["switch"] for item in PR12_PR18_SWITCH_CATALOG
)

AGY_SUMMARY_REQUIRED_KEYS: Tuple[str, ...] = (
    "ok",
    "best_verdict",
    "best_profile",
    "best_gold_profile",
    "best_overall_passing_profile",
    "best_tok_per_s",
    "best_speedup_vs_fixed",
    "best_delta_kld",
    "recommended_env",
    "all_hardware_safe",
    "gpu_max_hw_queues_unset",
    "hip_graphs_off",
    "vram_safe_cap_mib",
    "pr19_lanes_verified",
    "failed_checks",
    "next_action",
    "next_command",
)


# ---------------------------------------------------------------------------
# Wave O Pack & PR #19 CTest Resolution Helpers
# ---------------------------------------------------------------------------

def _is_switch_active(val: Any) -> bool:
    return str(val).strip().lower() not in ("", "0", "false", "off")


def _is_switch_explicitly_off(val: Any) -> bool:
    return str(val).strip().lower() in ("0", "false", "off")


def normalize_pr18_pack(raw_pack: Any) -> str:
    val = str(raw_pack or "").strip().lower()
    if val in WAVE_O_PACK_MATRIX:
        return val
    return ""


def resolve_wave_o_coverage(
    switches: Mapping[str, Any],
    *,
    pr18_pack: str = "",
    explicit_coverage: Optional[Mapping[str, Any]] = None,
) -> Dict[str, bool]:
    """Resolve Wave O coverage (o1_dflash2, o2_remoe, o3_fused_gdn) from
    unified STRATA_PR18_PACK plus any explicit Wave O switch overrides."""
    pack = normalize_pr18_pack(pr18_pack or switches.get("STRATA_PR18_PACK", ""))
    cov: Dict[str, bool] = dict(
        WAVE_O_PACK_MATRIX.get(pack, WAVE_O_PACK_MATRIX["off"])
    )

    if explicit_coverage:
        for feat in WAVE_O_FEATURES:
            if feat in explicit_coverage:
                cov[feat] = bool(explicit_coverage[feat])

    for feat, env_name in WAVE_O_FEATURE_ENV_MAP.items():
        if env_name in switches and switches[env_name] is not None:
            raw_v = str(switches[env_name]).strip()
            if raw_v != "":
                if _is_switch_explicitly_off(raw_v):
                    cov[feat] = False
                elif _is_switch_active(raw_v):
                    cov[feat] = True

    return cov


def detect_blocked_iq2(
    *,
    name: str = "",
    quant: str = "",
    switches: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """Detect unconditionally blocked IQ2 quantization references."""
    violations: List[str] = []
    if quant and BLOCKED_IQ2_RE.search(str(quant)):
        violations.append(
            f"IQ2_BLOCKED: quant={str(quant)!r} is unconditionally blocked by Fixed-Baseline KLD policy"
        )
    if name and BLOCKED_IQ2_RE.search(str(name)):
        violations.append(
            f"IQ2_BLOCKED: profile name={str(name)!r} references blocked IQ2 quantization"
        )
    if switches:
        for k, v in switches.items():
            if v is not None and BLOCKED_IQ2_RE.search(str(v)):
                violations.append(
                    f"IQ2_BLOCKED: switch {k}={str(v)!r} references blocked IQ2 quantization"
                )
    return violations


_CTEST_LINE_RE = re.compile(
    r"Test\s+#\d+:\s+(?P<name>\S+)\s+.*?(?P<status>Passed|\*\*\*Failed|\*\*\*Timeout|\*\*\*Not Run)",
    re.IGNORECASE,
)
_LANE_NUM_RE = re.compile(r"(?:pr19[_-]?)?lane[_-]?0?(?P<num>10|[1-9])(?:[^0-9]|$)", re.IGNORECASE)


def parse_ctest_output(raw_text: str) -> Dict[str, Any]:
    """Parse standard CTest stdout into structured test and per-lane pass/fail records."""
    tests: List[Dict[str, Any]] = []
    lanes: Dict[str, bool] = {}
    failed_tests: List[str] = []

    for line in (raw_text or "").splitlines():
        m = _CTEST_LINE_RE.search(line)
        if not m:
            continue
        t_name = m.group("name").strip()
        passed = m.group("status").lower() == "passed"
        tests.append({"name": t_name, "passed": passed})
        if not passed:
            failed_tests.append(t_name)

        lane_m = _LANE_NUM_RE.search(t_name)
        if lane_m:
            lane_key = f"lane{int(lane_m.group('num')):02d}"
            # A lane passes only if all tests mapped to it pass
            lanes[lane_key] = lanes.get(lane_key, True) and passed

    passed_count = sum(1 for t in tests if t["passed"])
    failed_count = len(tests) - passed_count
    sorted_lanes = {k: lanes[k] for k in sorted(lanes)}

    return {
        "total": len(tests),
        "passed": passed_count,
        "failed": failed_count,
        "ok": len(tests) > 0 and failed_count == 0,
        "lanes": sorted_lanes,
        "failed_tests": failed_tests,
        "tests": tests,
    }


def normalize_ctest_results(
    raw: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Normalize structured CTest JSON (from PowerShell -RunCTest / PR19_Audit)."""
    if raw is None:
        return None

    parsed_from_text: Dict[str, Any] = {}
    if isinstance(raw.get("raw_output"), str) and raw["raw_output"].strip():
        parsed_from_text = parse_ctest_output(raw["raw_output"])

    lanes_raw = raw.get("pr19_lanes_verified")
    if not isinstance(lanes_raw, Mapping):
        lanes_raw = raw.get("lanes")

    lanes: Dict[str, bool] = {}
    if isinstance(lanes_raw, Mapping):
        for k, v in sorted(lanes_raw.items()):
            if isinstance(v, bool):
                lanes[str(k)] = v
            elif isinstance(v, str):
                lanes[str(k)] = v.strip().upper() in ("PASS", "PASSED", "TRUE", "OK", "1")
            else:
                lanes[str(k)] = bool(v)
    elif parsed_from_text:
        lanes = dict(parsed_from_text.get("lanes", {}))

    raw_exit = raw.get("exit_code")
    exit_code = int(raw_exit) if raw_exit is not None else (0 if raw.get("ok", True) else 1)
    raw_total = raw.get("total")
    total = int(raw_total) if raw_total is not None else int(parsed_from_text.get("total", len(lanes)))
    raw_passed = raw.get("passed")
    passed = (
        int(raw_passed)
        if raw_passed is not None
        else int(parsed_from_text.get("passed", sum(1 for v in lanes.values() if v)))
    )
    raw_failed = raw.get("failed")
    failed = (
        int(raw_failed)
        if raw_failed is not None
        else int(parsed_from_text.get("failed", max(0, total - passed)))
    )
    failed_tests_raw = raw.get("failed_tests", parsed_from_text.get("failed_tests", []))
    failed_tests = [str(x) for x in failed_tests_raw] if isinstance(failed_tests_raw, list) else []

    lanes_all_ok = all(lanes.values()) if lanes else True
    explicit_ok = raw.get("ok")
    if explicit_ok is None:
        ok = (exit_code == 0) and (failed == 0) and lanes_all_ok
    else:
        ok = bool(explicit_ok) and (exit_code == 0) and (failed == 0) and lanes_all_ok

    return {
        "ran": True,
        "ok": ok,
        "exit_code": exit_code,
        "total": total,
        "passed": passed,
        "failed": failed,
        "lanes": lanes,
        "failed_tests": failed_tests,
        "build_dir": str(raw.get("build_dir", "")),
        "dry_run": bool(raw.get("dry_run", False)),
    }


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunRecord:
    """Single benchmark / quality-gate measurement record."""

    name: str
    wave: int
    tok_per_s: float
    kld: float
    peak_vram_mib: float
    pr_tag: str = ""
    switches: Dict[str, str] = field(default_factory=dict)
    env: Dict[str, str] = field(default_factory=dict)
    notes: str = ""
    pr18_pack: str = ""
    wave_o_coverage: Dict[str, bool] = field(default_factory=dict)
    quant: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RunRecord":
        switches_raw = raw.get("switches") or {}
        switches_norm: Dict[str, str] = {
            str(k): str(v) for k, v in switches_raw.items() if v is not None
        }
        env_raw = raw.get("env") or {}
        env_norm: Dict[str, str] = {
            str(k): str(v) for k, v in env_raw.items() if v is not None
        }
        if "gpu_max_hw_queues" in raw and raw["gpu_max_hw_queues"] is not None:
            val = str(raw["gpu_max_hw_queues"]).strip()
            if val != "":
                env_norm[FORBIDDEN_ENV_VAR] = val
        pack = normalize_pr18_pack(
            raw.get("pr18_pack") or switches_norm.get("STRATA_PR18_PACK", "")
        )
        explicit_cov = raw.get("wave_o_coverage")
        cov = resolve_wave_o_coverage(
            switches_norm,
            pr18_pack=pack,
            explicit_coverage=explicit_cov if isinstance(explicit_cov, Mapping) else None,
        )
        quant_val = str(raw.get("quant", raw.get("quant_type", "")) or "").strip()
        return cls(
            name=str(raw["name"]),
            wave=int(raw.get("wave", 0)),
            tok_per_s=float(raw["tok_per_s"]),
            kld=float(raw["kld"]),
            peak_vram_mib=float(raw.get("peak_vram_mib", 0.0)),
            pr_tag=str(raw.get("pr_tag", "")),
            switches=switches_norm,
            env=env_norm,
            notes=str(raw.get("notes", "")),
            pr18_pack=pack,
            wave_o_coverage=cov,
            quant=quant_val,
        )


@dataclass(frozen=True)
class GateEvaluation:
    """Fixed-baseline KLD + hardware safety evaluation for one candidate."""

    name: str
    wave: int
    pr_tag: str
    fixed_baseline_name: str
    fixed_baseline_kld: float
    fixed_baseline_tok_per_s: float
    candidate_kld: float
    delta_kld: float
    tok_per_s: float
    speedup_vs_fixed_baseline: float
    speedup_pct_vs_fixed_baseline: float
    peak_vram_mib: float
    kld_tier: str
    safety_ok: bool
    safety_violations: Tuple[str, ...]
    verdict: str
    switches: Dict[str, str]
    notes: str = ""
    pr18_pack: str = ""
    wave_o_coverage: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["safety_violations"] = list(self.safety_violations)
        return d


# ---------------------------------------------------------------------------
# Core Policy Functions
# ---------------------------------------------------------------------------

def compute_fixed_baseline_delta_kld(
    candidate_kld: float, fixed_baseline_kld: float
) -> float:
    c = float(candidate_kld)
    b = float(fixed_baseline_kld)
    if not (math.isfinite(c) and math.isfinite(b)):
        raise ValueError(f"Non-finite KLD measurement: candidate={c!r}, baseline={b!r}")
    return round(c - b, 9)


def classify_kld_tier(delta_kld: float) -> str:
    val = float(delta_kld)
    if not math.isfinite(val):
        return TIER_REJECT
    d = round(val, 9)
    if d <= GOLD_MAX_DELTA_KLD:
        return TIER_GOLD
    if d <= SILVER_MAX_DELTA_KLD:
        return TIER_SILVER
    return TIER_REJECT


def validate_hardware_safety(
    peak_vram_mib: float,
    env: Optional[Mapping[str, Any]] = None,
    *,
    check_process_env: bool = False,
    switches: Optional[Mapping[str, Any]] = None,
    name: str = "",
    quant: str = "",
) -> Tuple[bool, List[str]]:
    violations: List[str] = []

    def _check_env_mapping(mapping: Mapping[str, Any], source_label: str) -> None:
        for k, v in mapping.items():
            if v is None:
                continue
            ku = k.upper()
            if ku == FORBIDDEN_ENV_VAR and str(v).strip() != "":
                violations.append(
                    f"{FORBIDDEN_ENV_VAR} is set to {str(v)!r} in {source_label} "
                    f"(MUST be unset)"
                )
            elif ku == HIP_GRAPH_ENV_VAR and _is_switch_active(v):
                violations.append(
                    f"{HIP_GRAPH_ENV_VAR} is set to {str(v)!r} in {source_label} "
                    f"(MUST be '0'; HIP Graphs OFF)"
                )
            elif ku == HIP_GRAPH_ENABLE_ENV_VAR and _is_switch_active(v):
                violations.append(
                    f"{HIP_GRAPH_ENABLE_ENV_VAR} is set to {str(v)!r} in {source_label} "
                    f"(MUST be unset; HIP Graphs OFF)"
                )

    if env:
        _check_env_mapping(env, "run environment")
    if switches:
        _check_env_mapping(switches, "profile switches")
    if check_process_env:
        _check_env_mapping(
            {
                k: os.environ[k]
                for k in (FORBIDDEN_ENV_VAR, HIP_GRAPH_ENV_VAR, HIP_GRAPH_ENABLE_ENV_VAR)
                if k in os.environ
            },
            "process environment",
        )

    vram = float(peak_vram_mib)
    if not math.isfinite(vram):
        violations.append(f"peak_vram_mib={vram!r} is non-finite (invalid measurement)")
    elif vram < 0.0:
        violations.append(f"peak_vram_mib={vram:.2f} MiB is negative (invalid measurement)")
    elif vram > VRAM_SAFE_CAP_MIB:
        violations.append(
            f"peak_vram_mib={vram:.2f} MiB exceeds safe cap of "
            f"{VRAM_SAFE_CAP_MIB:.0f} MiB (14.50 GiB)"
        )

    violations.extend(detect_blocked_iq2(name=name, quant=quant, switches=switches))

    return (len(violations) == 0), violations


def evaluate_against_fixed_baseline(
    fixed_baseline: RunRecord,
    candidates: Sequence[RunRecord],
    *,
    check_process_env: bool = False,
) -> Tuple[GateEvaluation, List[GateEvaluation]]:
    base_tok = float(fixed_baseline.tok_per_s)
    base_kld = float(fixed_baseline.kld)

    def _eval_one(rec: RunRecord) -> GateEvaluation:
        delta_kld = compute_fixed_baseline_delta_kld(rec.kld, base_kld)
        kld_tier = classify_kld_tier(delta_kld)
        safety_ok, violations = validate_hardware_safety(
            rec.peak_vram_mib,
            rec.env,
            check_process_env=check_process_env,
            switches=rec.switches,
            name=rec.name,
            quant=rec.quant,
        )
        verdict = kld_tier if safety_ok else VERDICT_REJECT_HW_SAFETY
        tok_ok = math.isfinite(base_tok) and base_tok > 0.0 and math.isfinite(rec.tok_per_s)
        speedup = (rec.tok_per_s / base_tok) if tok_ok else 0.0
        speedup_pct = (speedup - 1.0) * 100.0 if tok_ok else 0.0
        pack = normalize_pr18_pack(
            rec.pr18_pack or rec.switches.get("STRATA_PR18_PACK", "")
        )
        cov = resolve_wave_o_coverage(
            rec.switches,
            pr18_pack=pack,
            explicit_coverage=rec.wave_o_coverage or None,
        )
        safe_base_tok = base_tok if math.isfinite(base_tok) else 0.0
        safe_rec_tok = rec.tok_per_s if math.isfinite(rec.tok_per_s) else 0.0
        safe_vram = round(rec.peak_vram_mib, 2) if math.isfinite(rec.peak_vram_mib) else -1.0
        return GateEvaluation(
            name=rec.name,
            wave=rec.wave,
            pr_tag=rec.pr_tag,
            fixed_baseline_name=fixed_baseline.name,
            fixed_baseline_kld=base_kld,
            fixed_baseline_tok_per_s=safe_base_tok,
            candidate_kld=rec.kld,
            delta_kld=delta_kld,
            tok_per_s=safe_rec_tok,
            speedup_vs_fixed_baseline=round(speedup, 4),
            speedup_pct_vs_fixed_baseline=round(speedup_pct, 2),
            peak_vram_mib=safe_vram,
            kld_tier=kld_tier,
            safety_ok=safety_ok,
            safety_violations=tuple(violations),
            verdict=verdict,
            switches=dict(rec.switches),
            notes=rec.notes,
            pr18_pack=pack,
            wave_o_coverage=cov,
        )

    baseline_eval = _eval_one(fixed_baseline)
    candidate_evals = [_eval_one(c) for c in candidates]
    return baseline_eval, candidate_evals


# ---------------------------------------------------------------------------
# Ledger Rendering (JSON + Markdown + Compact AGY Summary)
# ---------------------------------------------------------------------------

def _build_wave_o_pack_metadata(
    all_evals: Sequence[GateEvaluation],
    best_overall: Optional[GateEvaluation],
) -> Dict[str, Any]:
    profiles_by_feature: Dict[str, List[str]] = {feat: [] for feat in WAVE_O_FEATURES}
    packs_seen: List[str] = []

    for ev in all_evals:
        pack = ev.pr18_pack or normalize_pr18_pack(ev.switches.get("STRATA_PR18_PACK", ""))
        if pack and pack not in packs_seen:
            packs_seen.append(pack)
        cov = resolve_wave_o_coverage(
            ev.switches,
            pr18_pack=pack,
            explicit_coverage=ev.wave_o_coverage or None,
        )
        for feat in WAVE_O_FEATURES:
            if cov.get(feat):
                profiles_by_feature[feat].append(ev.name)

    matrix_coverage: Dict[str, bool] = {
        feat: len(profiles_by_feature[feat]) > 0 for feat in WAVE_O_FEATURES
    }

    if best_overall is not None:
        best_pack = best_overall.pr18_pack or normalize_pr18_pack(
            best_overall.switches.get("STRATA_PR18_PACK", "")
        )
        best_cov = resolve_wave_o_coverage(
            best_overall.switches,
            pr18_pack=best_pack,
            explicit_coverage=best_overall.wave_o_coverage or None,
        )
    else:
        best_pack = "off"
        best_cov = dict(WAVE_O_PACK_MATRIX["off"])

    return {
        "unified_pack_env": "STRATA_PR18_PACK",
        "best_pr18_pack": best_pack or "custom",
        "best_profile_coverage": best_cov,
        "matrix_coverage": matrix_coverage,
        "profiles_by_feature": profiles_by_feature,
        "pack_modes_tested": packs_seen,
    }


def build_agy_summary(
    baseline_eval: GateEvaluation,
    candidate_evals: Sequence[GateEvaluation],
    *,
    generated_at: Optional[str] = None,
    ctest_results: Optional[Mapping[str, Any]] = None,
    preset: str = "",
) -> Dict[str, Any]:
    ts = generated_at or dt.datetime.now(dt.timezone.utc).isoformat()
    all_evals = [baseline_eval, *candidate_evals]
    all_hardware_safe = all(e.safety_ok for e in all_evals)

    gpu_max_hw_queues_unset = not any(
        FORBIDDEN_ENV_VAR in v for e in all_evals for v in e.safety_violations
    )
    hip_graphs_off = not any(
        (HIP_GRAPH_ENV_VAR in v or HIP_GRAPH_ENABLE_ENV_VAR in v)
        for e in all_evals
        for v in e.safety_violations
    )

    ctest_norm = normalize_ctest_results(ctest_results)
    pr19_lanes_verified: Dict[str, bool] = (
        dict(ctest_norm["lanes"]) if ctest_norm is not None else {}
    )
    ctest_ok: Optional[bool] = ctest_norm["ok"] if ctest_norm is not None else None

    failed_checks: List[str] = []
    for ev in all_evals:
        if not ev.safety_ok:
            for violation in ev.safety_violations:
                failed_checks.append(f"{ev.name}:HW_SAFETY:{violation}")
        elif ev.verdict == TIER_REJECT:
            failed_checks.append(
                f"{ev.name}:KLD_REJECT:delta_kld={ev.delta_kld:+.6f}>{SILVER_MAX_DELTA_KLD}"
            )

    if ctest_norm is not None and not ctest_norm["ok"]:
        for lane, lane_ok in sorted(pr19_lanes_verified.items()):
            if not lane_ok:
                failed_checks.append(f"PR19_LANE_FAILED:{lane}")
        if not any(fc.startswith("PR19_LANE_FAILED:") for fc in failed_checks):
            failed_checks.append(
                f"CTEST_FAILED:exit_code={ctest_norm['exit_code']}:failed={ctest_norm['failed']}"
            )

    gold_candidates = [e for e in candidate_evals if e.verdict == TIER_GOLD]
    passing_candidates = [
        e for e in candidate_evals if e.verdict in (TIER_GOLD, TIER_SILVER)
    ]

    best_gold: Optional[GateEvaluation] = (
        max(gold_candidates, key=lambda e: (e.tok_per_s, -e.delta_kld))
        if gold_candidates
        else None
    )
    best_overall: Optional[GateEvaluation] = (
        max(passing_candidates, key=lambda e: (e.tok_per_s, -e.delta_kld))
        if passing_candidates
        else None
    )

    if best_overall is not None:
        rec_env: Dict[str, str] = {
            "STRATA_HIP_SAFE_CAP_MIB": str(int(VRAM_SAFE_CAP_MIB)),
            "STRATA_HIP_GRAPH": "0",
        }
        for k, v in best_overall.switches.items():
            if k.upper() not in (FORBIDDEN_ENV_VAR, HIP_GRAPH_ENABLE_ENV_VAR) and _is_switch_active(v):
                rec_env[k] = str(v)
        best_tok_per_s = best_overall.tok_per_s
        best_speedup_vs_fixed = best_overall.speedup_vs_fixed_baseline
        best_delta_kld = best_overall.delta_kld
        best_verdict = best_overall.verdict
    else:
        rec_env = {
            "STRATA_HIP_SAFE_CAP_MIB": str(int(VRAM_SAFE_CAP_MIB)),
            "STRATA_HIP_GRAPH": "0",
        }
        best_tok_per_s = baseline_eval.tok_per_s
        best_speedup_vs_fixed = 1.0
        best_delta_kld = 0.0
        best_verdict = (
            VERDICT_REJECT_HW_SAFETY if not all_hardware_safe else TIER_REJECT
        )

    ok = bool(
        all_hardware_safe
        and best_overall is not None
        and (ctest_ok is not False)
    )

    if not all_hardware_safe:
        next_action = (
            f"FIX HARDWARE SAFETY FIRST (unset {FORBIDDEN_ENV_VAR}, keep {HIP_GRAPH_ENV_VAR}=0, "
            f"block IQ2, and keep peak VRAM <= {int(VRAM_SAFE_CAP_MIB)} MiB), then re-run benchmark."
        )
        next_command = (
            "Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue; "
            "$env:STRATA_HIP_SAFE_CAP_MIB='14848'; $env:STRATA_HIP_GRAPH='0'; "
            ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Quick -JsonOnly"
        )
    elif ctest_ok is False:
        failed_lanes = [k for k, v in sorted(pr19_lanes_verified.items()) if not v]
        lane_desc = ", ".join(failed_lanes) if failed_lanes else f"exit_code={ctest_norm['exit_code']}"
        next_action = f"FIX PR19 CTEST FAILURES ({lane_desc}) before promoting benchmark profile."
        next_command = (
            ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset PR19_Audit -JsonOnly"
        )
    elif best_gold is not None and best_overall is not None and best_gold.name == best_overall.name:
        next_action = (
            f"SHIP {best_gold.name} ({best_gold.tok_per_s:.2f} tok/s, "
            f"{best_gold.speedup_vs_fixed_baseline:.3f}x vs fixed, "
            f"delta_kld={best_gold.delta_kld:+.6f} {TIER_GOLD})."
        )
        next_command = (
            ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Full -JsonOnly"
        )
    elif best_overall is not None and best_gold is not None:
        next_action = (
            f"PROMOTE {best_overall.name} ({best_overall.verdict}, "
            f"{best_overall.tok_per_s:.2f} tok/s, {best_overall.speedup_vs_fixed_baseline:.3f}x) "
            f"or keep strict GOLD {best_gold.name} ({best_gold.tok_per_s:.2f} tok/s)."
        )
        next_command = (
            ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Full -JsonOnly"
        )
    elif best_overall is not None:
        next_action = (
            f"ACCEPT {best_overall.name} ({best_overall.verdict}, "
            f"{best_overall.tok_per_s:.2f} tok/s, {best_overall.speedup_vs_fixed_baseline:.3f}x, "
            f"delta_kld={best_overall.delta_kld:+.6f}); tune for GOLD (<=0.001)."
        )
        next_command = (
            ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Full -JsonOnly"
        )
    else:
        next_action = (
            "HOLD: All candidates rejected vs Fixed Baseline; keep Fixed Baseline OFF "
            "and reduce KLD drift."
        )
        next_command = (
            ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Quick -JsonOnly"
        )

    best_profile_name = best_overall.name if best_overall else None
    wave_o_meta = _build_wave_o_pack_metadata(all_evals, best_overall)

    summary: Dict[str, Any] = {
        "schema_version": "strata.agy_summary.v1",
        "generated_at_utc": ts,
        "ok": ok,
        "best_verdict": best_verdict,
        "best_profile": best_profile_name,
        "best_gold_profile": best_gold.name if best_gold else None,
        "best_overall_passing_profile": best_profile_name,
        "best_tok_per_s": best_tok_per_s,
        "best_speedup_vs_fixed": best_speedup_vs_fixed,
        "best_delta_kld": best_delta_kld,
        "recommended_env": rec_env,
        "all_hardware_safe": all_hardware_safe,
        "gpu_max_hw_queues_unset": gpu_max_hw_queues_unset,
        "hip_graphs_off": hip_graphs_off,
        "vram_safe_cap_mib": int(VRAM_SAFE_CAP_MIB),
        "pr19_lanes_verified": pr19_lanes_verified,
        "pr19_lanes_passed_count": sum(1 for v in pr19_lanes_verified.values() if v),
        "pr19_lanes_total_count": len(pr19_lanes_verified),
        "ctest_ok": ctest_ok,
        "ctest_summary": ctest_norm,
        "wave_o_pack": wave_o_meta,
        "failed_checks": failed_checks,
        "next_action": next_action,
        "next_command": next_command,
    }
    if preset:
        summary["preset"] = preset
    return summary


def build_ledger_payload(
    fixed_baseline: RunRecord,
    baseline_eval: GateEvaluation,
    candidate_evals: Sequence[GateEvaluation],
    *,
    generated_at: Optional[str] = None,
    ctest_results: Optional[Mapping[str, Any]] = None,
    preset: str = "",
) -> Dict[str, Any]:
    ts = generated_at or dt.datetime.now(dt.timezone.utc).isoformat()
    all_evals = [baseline_eval, *candidate_evals]
    ctest_norm = normalize_ctest_results(ctest_results)

    switch_summary: List[Dict[str, Any]] = []
    seen_switches = set()
    for entry in PR12_PR18_SWITCH_CATALOG:
        sw = entry["switch"]
        seen_switches.add(sw)
        enabled_in: List[str] = []
        best_ev: Optional[GateEvaluation] = None
        for ev in candidate_evals:
            active_directly = _is_switch_active(ev.switches.get(sw, ""))
            active_via_pack = any(
                sw == env_name and ev.wave_o_coverage.get(feat)
                for feat, env_name in WAVE_O_FEATURE_ENV_MAP.items()
            )
            if active_directly or active_via_pack:
                enabled_in.append(ev.name)
                if ev.verdict in (TIER_GOLD, TIER_SILVER):
                    if best_ev is None or ev.tok_per_s > best_ev.tok_per_s:
                        best_ev = ev
        switch_summary.append(
            {
                "pr": entry["pr"],
                "switch": sw,
                "category": entry["category"],
                "enabled_in_profiles": enabled_in,
                "best_passing_profile": best_ev.name if best_ev else None,
                "best_tok_per_s": best_ev.tok_per_s if best_ev else None,
                "best_speedup_vs_fixed_baseline": (
                    best_ev.speedup_vs_fixed_baseline if best_ev else None
                ),
                "best_fixed_baseline_delta_kld": (
                    best_ev.delta_kld if best_ev else None
                ),
                "best_tier_verdict": best_ev.verdict if best_ev else "NOT_TESTED",
            }
        )

    extra_switches: Dict[str, List[GateEvaluation]] = {}
    for ev in candidate_evals:
        for sw, val in ev.switches.items():
            if sw not in seen_switches and _is_switch_active(val):
                extra_switches.setdefault(sw, []).append(ev)

    for sw, ev_list in extra_switches.items():
        seen_switches.add(sw)
        passing = [e for e in ev_list if e.verdict in (TIER_GOLD, TIER_SILVER)]
        best_ev = max(passing, key=lambda e: e.tok_per_s) if passing else None
        first_ev = ev_list[0]
        switch_summary.append(
            {
                "pr": (best_ev or first_ev).pr_tag or "Custom",
                "switch": sw,
                "category": "Additional Switch",
                "enabled_in_profiles": [e.name for e in ev_list],
                "best_passing_profile": best_ev.name if best_ev else None,
                "best_tok_per_s": best_ev.tok_per_s if best_ev else first_ev.tok_per_s,
                "best_speedup_vs_fixed_baseline": (
                    best_ev.speedup_vs_fixed_baseline
                    if best_ev
                    else first_ev.speedup_vs_fixed_baseline
                ),
                "best_fixed_baseline_delta_kld": (
                    best_ev.delta_kld if best_ev else first_ev.delta_kld
                ),
                "best_tier_verdict": best_ev.verdict if best_ev else first_ev.verdict,
            }
        )

    counts = {
        TIER_GOLD: sum(1 for e in candidate_evals if e.verdict == TIER_GOLD),
        TIER_SILVER: sum(1 for e in candidate_evals if e.verdict == TIER_SILVER),
        TIER_REJECT: sum(1 for e in candidate_evals if e.verdict == TIER_REJECT),
        VERDICT_REJECT_HW_SAFETY: sum(
            1 for e in candidate_evals if e.verdict == VERDICT_REJECT_HW_SAFETY
        ),
    }

    passing_candidates = [
        e for e in candidate_evals if e.verdict in (TIER_GOLD, TIER_SILVER)
    ]
    best_overall: Optional[GateEvaluation] = (
        max(passing_candidates, key=lambda e: (e.tok_per_s, -e.delta_kld))
        if passing_candidates
        else None
    )

    payload: Dict[str, Any] = {
        "schema_version": "strata.agy_kld_gate_ledger.v1",
        "generated_at_utc": ts,
        "policy": {
            "fixed_baseline_non_rebasing": True,
            "formula": "delta_kld = candidate_kld - fixed_baseline_kld",
            "tiers": {
                TIER_GOLD: f"delta_kld <= {GOLD_MAX_DELTA_KLD}",
                TIER_SILVER: f"{GOLD_MAX_DELTA_KLD} < delta_kld <= {SILVER_MAX_DELTA_KLD}",
                TIER_REJECT: f"delta_kld > {SILVER_MAX_DELTA_KLD}",
            },
            "hardware_safety": {
                "forbidden_env": FORBIDDEN_ENV_VAR,
                "max_vram_mib": VRAM_SAFE_CAP_MIB,
                "max_vram_gib": 14.50,
                "hip_graphs_off": True,
                "iq2_blocked": True,
            },
        },
        "fixed_baseline": baseline_eval.to_dict(),
        "candidates": [e.to_dict() for e in candidate_evals],
        "wave_o_pack": _build_wave_o_pack_metadata(all_evals, best_overall),
        "pr12_pr18_switch_ledger": switch_summary,
        "pr19_audit": ctest_norm,
        "summary": {
            "total_profiles": len(all_evals),
            "total_candidates": len(candidate_evals),
            "verdict_counts": counts,
            "all_hardware_safe": all(e.safety_ok for e in all_evals),
            "ctest_ok": ctest_norm["ok"] if ctest_norm is not None else None,
        },
    }
    if preset:
        payload["preset"] = preset
    return payload


def render_markdown_ledger(payload: Mapping[str, Any]) -> str:
    base = payload["fixed_baseline"]
    candidates = payload["candidates"]
    switches = payload["pr12_pr18_switch_ledger"]
    summary = payload["summary"]
    pr19_audit = payload.get("pr19_audit")

    lines: List[str] = [
        "# Strata PR #12-#19 Fixed-Baseline KLD Gate Ledger (Windows 11 RX 7800 XT)",
        "",
        f"- **Generated (UTC):** `{payload['generated_at_utc']}`",
        f"- **Fixed Baseline:** `{base['name']}` "
        f"(Speed: `{base['tok_per_s']:.2f} tok/s`, KLD: `{base['candidate_kld']:.6f}`, "
        f"Peak VRAM: `{base['peak_vram_mib']:.1f} MiB`)",
        "- **Policy:** `delta_kld = candidate_kld - fixed_baseline_kld` (NEVER rebased onto Wave N-1; IQ2 blocked)",
        f"- **Tiers:** `{TIER_GOLD}` (<= {GOLD_MAX_DELTA_KLD}) | "
        f"`{TIER_SILVER}` (<= {SILVER_MAX_DELTA_KLD}) | `{TIER_REJECT}` (> {SILVER_MAX_DELTA_KLD})",
        f"- **Hardware Safety:** `{FORBIDDEN_ENV_VAR}` MUST be unset | "
        f"Peak VRAM <= `{VRAM_SAFE_CAP_MIB:.0f} MiB` (`14.50 GiB`) | HIP Graphs OFF (`{HIP_GRAPH_ENV_VAR}=0`)",
        "",
        "## Wave / Profile Evaluation (vs Fixed Baseline)",
        "",
        "| Wave | Profile | PR | Pack | Speed (tok/s) | Speedup vs Fixed | Fixed-Baseline delta_kld | Peak VRAM (MiB) | HW Safety | Verdict |",
        "| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    all_rows = [base, *candidates]
    for row in all_rows:
        safety_str = "PASS" if row["safety_ok"] else "FAIL: " + "; ".join(row["safety_violations"])
        speedup_str = (
            "1.000x (+0.00%)"
            if row["name"] == base["name"] and row["wave"] == base["wave"]
            else f"{row['speedup_vs_fixed_baseline']:.3f}x ({row['speedup_pct_vs_fixed_baseline']:+.2f}%)"
        )
        pack_str = row.get("pr18_pack") or "-"
        lines.append(
            f"| {row['wave']} | `{row['name']}` | {row['pr_tag'] or '-'} | `{pack_str}` "
            f"| {row['tok_per_s']:.2f} | {speedup_str} "
            f"| {row['delta_kld']:+.6f} | {row['peak_vram_mib']:.1f} "
            f"| {safety_str} | **{row['verdict']}** |"
        )

    if isinstance(pr19_audit, Mapping):
        lines.extend(
            [
                "",
                "## PR #19 CTest & Per-Lane Verification",
                "",
                f"- **CTest Status:** `{'PASS' if pr19_audit.get('ok') else 'FAIL'}` "
                f"(Passed: `{pr19_audit.get('passed', 0)}/{pr19_audit.get('total', 0)}`, "
                f"Exit Code: `{pr19_audit.get('exit_code', 0)}`)",
            ]
        )
        lanes = pr19_audit.get("lanes") or {}
        if lanes:
            lines.extend(["", "| Lane | Status |", "| :--- | :--- |"])
            for lane_name, lane_ok in sorted(lanes.items()):
                lines.append(f"| `{lane_name}` | **{'PASS' if lane_ok else 'FAIL'}** |")

    lines.extend(
        [
            "",
            "## PR #12-#19 Switch Summary",
            "",
            "| PR | Switch | Category | Best Passing Profile | Speed (tok/s) | Speedup vs Fixed | Fixed-Baseline delta_kld | Tier Verdict |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
    )

    for sw in switches:
        prof = f"`{sw['best_passing_profile']}`" if sw["best_passing_profile"] else "-"
        tok = f"{sw['best_tok_per_s']:.2f}" if sw["best_tok_per_s"] is not None else "-"
        spd = (
            f"{sw['best_speedup_vs_fixed_baseline']:.3f}x"
            if sw["best_speedup_vs_fixed_baseline"] is not None
            else "-"
        )
        dkld = (
            f"{sw['best_fixed_baseline_delta_kld']:+.6f}"
            if sw["best_fixed_baseline_delta_kld"] is not None
            else "-"
        )
        lines.append(
            f"| {sw['pr']} | `{sw['switch']}` | {sw['category']} | {prof} "
            f"| {tok} | {spd} | {dkld} | `{sw['best_tier_verdict']}` |"
        )

    vc = summary["verdict_counts"]
    lines.extend(
        [
            "",
            "## Summary Counts",
            "",
            f"- Candidates evaluated: **{summary['total_candidates']}**",
            f"- `{TIER_GOLD}`: **{vc[TIER_GOLD]}**",
            f"- `{TIER_SILVER}`: **{vc[TIER_SILVER]}**",
            f"- `{TIER_REJECT}`: **{vc[TIER_REJECT]}**",
            f"- `{VERDICT_REJECT_HW_SAFETY}`: **{vc[VERDICT_REJECT_HW_SAFETY]}**",
            f"- All hardware safety invariants passed: **{summary['all_hardware_safe']}**",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# I/O Helpers
# ---------------------------------------------------------------------------

def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        fh = os.fdopen(fd, "w", encoding="utf-8")
        fd_owned = False
        with fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_run_record(path: Path) -> RunRecord:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(data, dict) and "fixed_baseline" in data and isinstance(data["fixed_baseline"], dict):
        data = data["fixed_baseline"]
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return RunRecord.from_dict(data)


def load_candidate_records(paths: Iterable[Path]) -> List[RunRecord]:
    records: List[RunRecord] = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if not isinstance(item, dict):
                    raise ValueError(f"Expected JSON object at {p}[{idx}], got {type(item).__name__}")
                records.append(RunRecord.from_dict(item))
        elif isinstance(data, dict):
            if "candidates" in data and isinstance(data["candidates"], list):
                for idx, item in enumerate(data["candidates"]):
                    if not isinstance(item, dict):
                        raise ValueError(f"Expected JSON object at {p}.candidates[{idx}], got {type(item).__name__}")
                    records.append(RunRecord.from_dict(item))
            else:
                records.append(RunRecord.from_dict(data))
        else:
            raise ValueError(f"Unsupported candidate JSON structure in {p}")
    return records


def load_ctest_results(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    checks_passed = 0

    def _assert(cond: bool, msg: str) -> None:
        nonlocal checks_passed
        if not cond:
            raise AssertionError(msg)
        checks_passed += 1

    boundary_cases = [
        (-0.0005, TIER_GOLD),
        (0.0, TIER_GOLD),
        (0.001, TIER_GOLD),
        (0.001001, TIER_SILVER),
        (0.005, TIER_SILVER),
        (0.005001, TIER_REJECT),
    ]
    for delta, expected in boundary_cases:
        got = classify_kld_tier(delta)
        _assert(
            got == expected,
            f"Boundary mismatch for delta_kld={delta}: expected {expected}, got {got}",
        )
    for base_kld, cand_kld, expected in [
        (0.010, 0.011, TIER_GOLD),
        (0.010, 0.011001, TIER_SILVER),
        (0.010, 0.015, TIER_SILVER),
        (0.010, 0.015001, TIER_REJECT),
    ]:
        dk = compute_fixed_baseline_delta_kld(cand_kld, base_kld)
        got = classify_kld_tier(dk)
        _assert(
            got == expected,
            f"Subtraction boundary mismatch ({cand_kld} - {base_kld} = {dk}): "
            f"expected {expected}, got {got}",
        )

    fixed_base = RunRecord(
        name="Fixed_Baseline_OFF",
        wave=0,
        pr_tag="Baseline",
        tok_per_s=40.0,
        kld=0.010000,
        peak_vram_mib=13800.0,
        switches={"STRATA_PR18_PACK": "off"},
        env={},
        pr18_pack="off",
    )
    five_waves = [
        RunRecord(
            name="Wave1_PR16_Knapsack",
            wave=1,
            pr_tag="PR #16",
            tok_per_s=42.0,
            kld=0.010900,
            peak_vram_mib=13950.0,
            switches={"STRATA_LAYER_KNAPSACK_CACHE": "1", "STRATA_ZEN5_LARGE_PAGES": "1"},
        ),
        RunRecord(
            name="Wave2_PR16_ZeroSync",
            wave=2,
            pr_tag="PR #16",
            tok_per_s=44.0,
            kld=0.011800,
            peak_vram_mib=14100.0,
            switches={"STRATA_GFX11_PERSISTENT_LAYER": "1", "STRATA_ZERO_SYNC_DECODE": "1"},
        ),
        RunRecord(
            name="Wave3_PR16_FullAttack",
            wave=3,
            pr_tag="PR #16",
            tok_per_s=46.0,
            kld=0.012700,
            peak_vram_mib=14300.0,
            switches={
                "STRATA_MTP_EXPERT_PREFETCH": "1",
                "STRATA_ZERO_COPY_MOE_MAILBOX": "1",
                "STRATA_GFX11_GDDR6_MAXBW": "1",
            },
        ),
        RunRecord(
            name="Wave4_PR18_ColdTopK",
            wave=4,
            pr_tag="PR #18",
            tok_per_s=48.0,
            kld=0.014900,
            peak_vram_mib=14600.0,
            switches={"STRATA_COLD_DYNAMIC_TOPK": "1"},
        ),
        RunRecord(
            name="Wave5_PR18_MixedColdQuant",
            wave=5,
            pr_tag="PR #18",
            tok_per_s=50.0,
            kld=0.015600,
            peak_vram_mib=14848.0,
            switches={"STRATA_COLD_DYNAMIC_TOPK": "1", "STRATA_MIXED_COLD_QUANT": "1"},
        ),
    ]
    base_ev, wave_evals = evaluate_against_fixed_baseline(fixed_base, five_waves)
    _assert(base_ev.delta_kld == 0.0 and base_ev.verdict == TIER_GOLD, "Baseline must be GOLD")
    expected_wave_tiers = [
        (0.0009, TIER_GOLD),
        (0.0018, TIER_SILVER),
        (0.0027, TIER_SILVER),
        (0.0049, TIER_SILVER),
        (0.0056, TIER_REJECT),
    ]
    for idx, (ev, (exp_dk, exp_tier)) in enumerate(zip(wave_evals, expected_wave_tiers), start=1):
        _assert(
            ev.fixed_baseline_kld == fixed_base.kld,
            f"Wave {idx} rebased baseline KLD unexpectedly",
        )
        _assert(
            ev.delta_kld == exp_dk,
            f"Wave {idx} delta_kld expected {exp_dk}, got {ev.delta_kld}",
        )
        _assert(
            ev.verdict == exp_tier,
            f"Wave {idx} verdict expected {exp_tier}, got {ev.verdict}",
        )

    ok_unset, v_unset = validate_hardware_safety(14000.0, env={})
    _assert(ok_unset and not v_unset, "Unset GPU_MAX_HW_QUEUES should pass")

    ok_set, v_set = validate_hardware_safety(14000.0, env={"GPU_MAX_HW_QUEUES": "1"})
    _assert(not ok_set and any(FORBIDDEN_ENV_VAR in m for m in v_set), "Set GPU_MAX_HW_QUEUES must fail")

    ok_hg, v_hg = validate_hardware_safety(14000.0, env={"STRATA_HIP_GRAPH": "1"})
    _assert(not ok_hg and any(HIP_GRAPH_ENV_VAR in m for m in v_hg), "STRATA_HIP_GRAPH=1 must fail")

    ok_iq2, v_iq2 = validate_hardware_safety(
        14000.0, env={}, switches={"STRATA_MIXED_COLD_QUANT": "IQ2_XS"}
    )
    _assert(not ok_iq2 and any("IQ2_BLOCKED" in m for m in v_iq2), "IQ2_XS must be blocked")

    saved_env = os.environ.get(FORBIDDEN_ENV_VAR)
    try:
        os.environ[FORBIDDEN_ENV_VAR] = "1"
        ok_proc, v_proc = validate_hardware_safety(14000.0, env={}, check_process_env=True)
        _assert(
            not ok_proc and any("process environment" in m for m in v_proc),
            "Process-level GPU_MAX_HW_QUEUES must fail when check_process_env=True",
        )
    finally:
        if saved_env is None:
            os.environ.pop(FORBIDDEN_ENV_VAR, None)
        else:
            os.environ[FORBIDDEN_ENV_VAR] = saved_env

    ok_vram_exact, _ = validate_hardware_safety(14848.0, env={})
    _assert(ok_vram_exact, "Exact 14848.0 MiB VRAM cap must pass")

    ok_vram_over, v_over = validate_hardware_safety(14848.1, env={})
    _assert(
        not ok_vram_over and any("14848" in m for m in v_over),
        "14848.1 MiB VRAM must fail cap guard",
    )

    unsafe_cand = RunRecord(
        name="Unsafe_HW_Cand",
        wave=6,
        pr_tag="PR #18",
        tok_per_s=52.0,
        kld=0.010000,
        peak_vram_mib=15000.0,
        env={"GPU_MAX_HW_QUEUES": "1"},
    )
    _, [unsafe_ev] = evaluate_against_fixed_baseline(fixed_base, [unsafe_cand])
    _assert(unsafe_ev.kld_tier == TIER_GOLD, "KLD tier should still record GOLD")
    _assert(not unsafe_ev.safety_ok, "Unsafe candidate must fail safety_ok")
    _assert(len(unsafe_ev.safety_violations) == 2, "Should record both VRAM and GPU_MAX_HW_QUEUES violations")
    _assert(
        unsafe_ev.verdict == VERDICT_REJECT_HW_SAFETY,
        f"Expected {VERDICT_REJECT_HW_SAFETY}, got {unsafe_ev.verdict}",
    )

    payload = build_ledger_payload(fixed_base, base_ev, wave_evals)
    md = render_markdown_ledger(payload)
    _assert("Wave5_PR18_MixedColdQuant" in md and TIER_REJECT in md, "Markdown missing Wave5 REJECT")
    _assert("STRATA_LAYER_KNAPSACK_CACHE" in md and "STRATA_MIXED_COLD_QUANT" in md, "Markdown missing PR16/PR18 switches")
    with tempfile.TemporaryDirectory() as tmpdir:
        jpath = Path(tmpdir) / "ledger.json"
        mpath = Path(tmpdir) / "ledger.md"
        jpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        mpath.write_text(md, encoding="utf-8")
        reloaded = json.loads(jpath.read_text(encoding="utf-8"))
        _assert(reloaded["summary"]["total_candidates"] == 5, "Reloaded JSON candidate count mismatch")

    required_wave_lmno_switches = (
        "STRATA_ELASTIC_VRAM_REBALANCE",
        "STRATA_QWEN4_27B_DENSE_PLANNER",
        "STRATA_RDNA3_MALL_PIN",
        "STRATA_ONLINE_HOTSET_TRACKER",
        "STRATA_PR18_PACK",
        "STRATA_DFLASH2_BLOCK_DRAFT",
        "STRATA_REMOE_TRUSTKL_ROUTER",
        "STRATA_FUSED_GDN_GFX1101",
    )
    for sw in required_wave_lmno_switches:
        _assert(
            sw in PR12_PR18_SWITCH_NAMES,
            f"Missing Wave L/M/N2/O switch in PR12_PR18_SWITCH_CATALOG: {sw}",
        )

    _assert(
        resolve_wave_o_coverage({"STRATA_PR18_PACK": "off"})
        == {"o1_dflash2": False, "o2_remoe": False, "o3_fused_gdn": False},
        "off pack must disable all Wave O features",
    )
    _assert(
        resolve_wave_o_coverage({"STRATA_PR18_PACK": "zero_kld"})
        == {"o1_dflash2": True, "o2_remoe": False, "o3_fused_gdn": True},
        "zero_kld pack must enable o1_dflash2 + o3_fused_gdn only",
    )
    _assert(
        resolve_wave_o_coverage({"STRATA_PR18_PACK": "gold"})
        == {"o1_dflash2": True, "o2_remoe": True, "o3_fused_gdn": True},
        "gold pack must enable all Wave O features",
    )
    _assert(
        resolve_wave_o_coverage(
            {"STRATA_PR18_PACK": "gold", "STRATA_REMOE_TRUSTKL_ROUTER": "0"}
        )
        == {"o1_dflash2": True, "o2_remoe": False, "o3_fused_gdn": True},
        "Explicit switch override must disable o2_remoe under gold pack",
    )

    wave_o_zero_cand = RunRecord(
        name="WaveO_ZeroKldPack",
        wave=1,
        pr_tag="PR #18 (Wave O)",
        tok_per_s=48.0,
        kld=0.010200,
        peak_vram_mib=14120.0,
        switches={"STRATA_PR18_PACK": "zero_kld"},
        pr18_pack="zero_kld",
    )
    wave_o_gold_cand = RunRecord(
        name="WaveO_GoldPack",
        wave=2,
        pr_tag="PR #18 (Wave O)",
        tok_per_s=51.5,
        kld=0.010800,
        peak_vram_mib=14380.0,
        switches={"STRATA_PR18_PACK": "gold"},
        pr18_pack="gold",
    )
    lmno_base_ev, lmno_evals = evaluate_against_fixed_baseline(
        fixed_base, [wave_o_zero_cand, wave_o_gold_cand, *five_waves]
    )
    summary_obj = build_agy_summary(lmno_base_ev, lmno_evals)
    for req_key in AGY_SUMMARY_REQUIRED_KEYS:
        _assert(
            req_key in summary_obj,
            f"build_agy_summary missing required key: {req_key}",
        )
    _assert(
        summary_obj["ok"] is True
        and summary_obj["best_profile"] == "WaveO_GoldPack"
        and summary_obj["best_gold_profile"] == "WaveO_GoldPack"
        and summary_obj["best_overall_passing_profile"] == "WaveO_GoldPack"
        and summary_obj["best_verdict"] == TIER_GOLD
        and summary_obj["best_tok_per_s"] == 51.5
        and summary_obj["all_hardware_safe"] is True
        and summary_obj["gpu_max_hw_queues_unset"] is True
        and summary_obj["hip_graphs_off"] is True
        and summary_obj["vram_safe_cap_mib"] == 14848
        and summary_obj["pr19_lanes_verified"] == {},
        f"Unexpected summary metrics: {summary_obj}",
    )
    _assert(
        summary_obj["wave_o_pack"]["best_pr18_pack"] == "gold"
        and summary_obj["wave_o_pack"]["best_profile_coverage"]
        == {"o1_dflash2": True, "o2_remoe": True, "o3_fused_gdn": True}
        and summary_obj["wave_o_pack"]["matrix_coverage"]
        == {"o1_dflash2": True, "o2_remoe": True, "o3_fused_gdn": True}
        and set(summary_obj["wave_o_pack"]["pack_modes_tested"]) >= {"off", "zero_kld", "gold"},
        f"Unexpected wave_o_pack metadata: {summary_obj['wave_o_pack']}",
    )
    _assert(
        isinstance(summary_obj["failed_checks"], list)
        and len(summary_obj["failed_checks"]) == 1
        and "Wave5_PR18_MixedColdQuant:KLD_REJECT" in summary_obj["failed_checks"][0],
        f"Expected Wave5 KLD_REJECT in failed_checks, got {summary_obj['failed_checks']}",
    )
    _assert(
        summary_obj["recommended_env"].get("STRATA_PR18_PACK") == "gold"
        and FORBIDDEN_ENV_VAR not in summary_obj["recommended_env"],
        f"Unexpected recommended_env: {summary_obj['recommended_env']}",
    )
    _assert(
        isinstance(summary_obj["next_action"], str)
        and len(summary_obj["next_action"].strip()) > 0
        and "\n" not in summary_obj["next_action"]
        and isinstance(summary_obj["next_command"], str)
        and len(summary_obj["next_command"].strip()) > 0
        and "\n" not in summary_obj["next_command"],
        "next_action and next_command must be non-empty 1-line strings",
    )

    # PR #19 Audit CTest aggregation checks (passing & failing lanes)
    pr19_ctest_pass = {
        "exit_code": 0,
        "ok": True,
        "total": 10,
        "passed": 10,
        "failed": 0,
        "lanes": {lane: True for lane in PR19_CANONICAL_LANES},
        "build_dir": "engine/build/hip-win11-gfx1101-zen5",
    }
    pr19_summary = build_agy_summary(
        lmno_base_ev,
        [lmno_evals[0], lmno_evals[1]],
        ctest_results=pr19_ctest_pass,
        preset="PR19_Audit",
    )
    _assert(
        pr19_summary["ok"] is True
        and pr19_summary["ctest_ok"] is True
        and pr19_summary["pr19_lanes_passed_count"] == 10
        and pr19_summary["pr19_lanes_total_count"] == 10
        and pr19_summary["pr19_lanes_verified"]["lane09"] is True
        and pr19_summary["vram_safe_cap_mib"] == 14848
        and pr19_summary["preset"] == "PR19_Audit",
        f"Unexpected PR19_Audit passing summary: {pr19_summary}",
    )

    pr19_ctest_fail = {
        "exit_code": 1,
        "ok": False,
        "total": 10,
        "passed": 9,
        "failed": 1,
        "lanes": {lane: (lane != "lane04") for lane in PR19_CANONICAL_LANES},
    }
    pr19_fail_summary = build_agy_summary(
        lmno_base_ev,
        [lmno_evals[0], lmno_evals[1]],
        ctest_results=pr19_ctest_fail,
        preset="PR19_Audit",
    )
    _assert(
        pr19_fail_summary["ok"] is False
        and pr19_fail_summary["ctest_ok"] is False
        and "PR19_LANE_FAILED:lane04" in pr19_fail_summary["failed_checks"],
        f"Expected PR19_LANE_FAILED:lane04 in failed_checks: {pr19_fail_summary}",
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        b_path = tmp / "baseline.json"
        c_path = tmp / "candidates.json"
        ct_path = tmp / "ctest.json"
        s_path = tmp / "agy_summary.json"
        b_path.write_text(json.dumps(asdict(fixed_base)), encoding="utf-8")
        c_path.write_text(json.dumps([asdict(wave_o_zero_cand), asdict(wave_o_gold_cand)]), encoding="utf-8")
        ct_path.write_text(json.dumps(pr19_ctest_pass), encoding="utf-8")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(
                [
                    "--baseline",
                    str(b_path),
                    "--candidates",
                    str(c_path),
                    "--ctest-json",
                    str(ct_path),
                    "--preset",
                    "PR19_Audit",
                    "--out-agy-summary",
                    str(s_path),
                    "--json-only",
                ]
            )
        raw_out = buf.getvalue()
        lines_out = [ln for ln in raw_out.splitlines() if ln.strip() != ""]
        _assert(rc == 0, f"CLI --json-only exited with code {rc}")
        _assert(
            len(lines_out) == 1 and not lines_out[0].startswith("#"),
            f"--json-only must emit exactly 1 compact JSON line without Markdown, got {len(lines_out)} lines",
        )
        parsed_stdout = json.loads(lines_out[0])
        for req_key in AGY_SUMMARY_REQUIRED_KEYS:
            _assert(
                req_key in parsed_stdout,
                f"--json-only stdout missing required key: {req_key}",
            )
        _assert(
            parsed_stdout["ok"] is True
            and parsed_stdout["best_profile"] == "WaveO_GoldPack"
            and parsed_stdout["best_verdict"] == TIER_GOLD
            and parsed_stdout["failed_checks"] == []
            and parsed_stdout["gpu_max_hw_queues_unset"] is True
            and parsed_stdout["hip_graphs_off"] is True
            and parsed_stdout["vram_safe_cap_mib"] == 14848
            and parsed_stdout["pr19_lanes_passed_count"] == 10
            and parsed_stdout["wave_o_pack"]["best_pr18_pack"] == "gold",
            f"--json-only stdout values mismatch: {parsed_stdout}",
        )
        _assert(s_path.exists(), "--out-agy-summary did not create output file")
        reloaded_summary = json.loads(s_path.read_text(encoding="utf-8"))
        _assert(
            reloaded_summary["best_profile"] == "WaveO_GoldPack"
            and reloaded_summary["best_speedup_vs_fixed"] == 1.2875
            and reloaded_summary["best_delta_kld"] == 0.0008
            and reloaded_summary["vram_safe_cap_mib"] == 14848
            and reloaded_summary["pr19_lanes_verified"]["lane09"] is True
            and reloaded_summary["wave_o_pack"]["best_profile_coverage"]["o1_dflash2"] is True
            and reloaded_summary["wave_o_pack"]["best_profile_coverage"]["o2_remoe"] is True
            and reloaded_summary["wave_o_pack"]["best_profile_coverage"]["o3_fused_gdn"] is True,
            f"Reloaded agy_summary.json mismatch: {reloaded_summary}",
        )

    unsafe_summary = build_agy_summary(base_ev, [unsafe_ev])
    _assert(
        unsafe_summary["ok"] is False
        and unsafe_summary["all_hardware_safe"] is False
        and unsafe_summary["gpu_max_hw_queues_unset"] is False
        and unsafe_summary["best_verdict"] == VERDICT_REJECT_HW_SAFETY
        and len(unsafe_summary["failed_checks"]) == 2
        and "GPU_MAX_HW_QUEUES" in unsafe_summary["next_command"],
        f"Unsafe summary should flag hardware safety violation: {unsafe_summary}",
    )

    print(
        f"[SELF-TEST PASS] All {checks_passed} checks passed: "
        "5-wave fixed-baseline non-rebasing, exact Gold/Silver/Reject boundaries "
        "(0.001 / 0.001001 / 0.005 / 0.005001), GPU_MAX_HW_QUEUES guard, "
        "STRATA_HIP_GRAPH=0 guard, IQ2 quantization block, 14848 MiB VRAM cap guard, "
        "Wave L/M/N2/O switch catalog, Wave O pack metadata, PR19_Audit CTest lane "
        "aggregation (pr19_lanes_verified), --out-agy-summary full schema contract, "
        "--json-only 1-line stdout emission, and Markdown/JSON ledger emission."
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Strata PR #19 Lane 09: AGY (Neon) JSON-First Fixed-Baseline KLD Gate & PR19 Audit Ledger"
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in policy, boundary, safety guard, Wave O pack, PR19 CTest, and AGY JSON-only self-tests.",
    )
    ap.add_argument(
        "--baseline",
        type=Path,
        help="Path to the immutable Fixed Baseline JSON record.",
    )
    ap.add_argument(
        "--candidates",
        type=Path,
        nargs="+",
        help="One or more JSON files containing candidate run records (object or list).",
    )
    ap.add_argument(
        "--ctest-json",
        type=Path,
        help="Optional path to structured CTest / PR #19 per-lane verification JSON.",
    )
    ap.add_argument(
        "--preset",
        type=str,
        default="",
        help="Optional benchmark preset name (e.g., Quick, Qwen4_27B_Dense, Full, PR19_Audit).",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        help="Output path for structured JSON ledger.",
    )
    ap.add_argument(
        "--out-md",
        type=Path,
        help="Output path for Markdown ledger.",
    )
    ap.add_argument(
        "--out-agy-summary",
        type=Path,
        help="Output path for deterministic AI/AGY-friendly JSON summary (agy_summary.json).",
    )
    ap.add_argument(
        "--json-only",
        action="store_true",
        help="Suppress Markdown stdout and emit ONLY a single-line compact agy_summary JSON to stdout.",
    )
    ap.add_argument(
        "--check-live-env",
        action="store_true",
        help="Also verify GPU_MAX_HW_QUEUES is unset and HIP Graphs are OFF in the current process environment.",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 if any candidate is REJECT / REJECT_HW_SAFETY or if PR #19 CTest fails.",
    )
    ap.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress printing the full Markdown ledger to stdout.",
    )
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.baseline or not args.candidates:
        ap.error("--baseline and --candidates are required unless --self-test is specified.")

    fixed_baseline = load_run_record(args.baseline)
    candidates = load_candidate_records(args.candidates)
    ctest_results = load_ctest_results(args.ctest_json) if args.ctest_json else None

    baseline_eval, candidate_evals = evaluate_against_fixed_baseline(
        fixed_baseline,
        candidates,
        check_process_env=args.check_live_env,
    )
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    payload = build_ledger_payload(
        fixed_baseline,
        baseline_eval,
        candidate_evals,
        generated_at=ts,
        ctest_results=ctest_results,
        preset=args.preset,
    )
    agy_summary = build_agy_summary(
        baseline_eval,
        candidate_evals,
        generated_at=ts,
        ctest_results=ctest_results,
        preset=args.preset,
    )

    if args.out_json:
        _atomic_write_text(
            args.out_json,
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        )
    if args.out_md:
        md = render_markdown_ledger(payload)
        _atomic_write_text(args.out_md, md)
    if args.out_agy_summary:
        _atomic_write_text(
            args.out_agy_summary,
            json.dumps(agy_summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        )

    if args.json_only:
        print(json.dumps(agy_summary, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    elif not args.quiet:
        print(render_markdown_ledger(payload))

    if args.strict:
        any_reject = any(
            ev.verdict in (TIER_REJECT, VERDICT_REJECT_HW_SAFETY)
            for ev in (baseline_eval, *candidate_evals)
        )
        if any_reject or (agy_summary.get("ctest_ok") is False):
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
