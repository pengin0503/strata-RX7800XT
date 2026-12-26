#!/usr/bin/env python3
"""agy_kld_gate_ledger.py — PR #19 Lane 09 (Wave P + PR #19 Audit Sync):
AGY (Neon) JSON-First Fixed-Baseline KLD Gate, Hardware Safety & PR #19 Ledger.

Enforces pengin0503/Strata's Fixed-Baseline KLD Policy for AMD Radeon RX 7800 XT (gfx1101):
  - Fixed-Baseline Non-Rebasing Rule: delta_kld = candidate_kld - fixed_baseline_kld
  - Tiers: GOLD_AUTO_ACCEPT (<= 0.001) | SILVER_ACCEPTABLE (<= 0.005) | REJECT (> 0.005) | IQ2 BLOCKED
  - Hardware Safety: GPU_MAX_HW_QUEUES unset, Peak VRAM <= 15872 MiB, HIP Graphs OFF (STRATA_HIP_GRAPH=0)
  - PR #19 Audit & CTest Aggregation into flat agy_summary.json.

Python 3.11+ stdlib-only.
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

GOLD_MAX_DELTA_KLD: float = 0.001
SILVER_MAX_DELTA_KLD: float = 0.005
VRAM_SAFE_CAP_MIB: float = 15872.0  # 15.50 GiB (15.5 * 1024) headless ROCm 10.2
FORBIDDEN_ENV_VAR: str = "GPU_MAX_HW_QUEUES"
HIP_GRAPH_ENV_VAR: str = "STRATA_HIP_GRAPH"
HIP_GRAPH_ENABLE_ENV_VAR: str = "STRATA_ENABLE_HIP_GRAPHS"

BLOCKED_IQ2_RE = re.compile(r"(?:^|[^A-Za-z0-9])IQ2(?:_[A-Za-z0-9]+)?(?:$|[^A-Za-z0-9])", re.IGNORECASE)
_CTEST_LINE_RE = re.compile(r"Test\s+#\d+:\s+(?P<name>\S+)\s+.*?(?P<status>Passed|\*\*\*Failed|\*\*\*Timeout|\*\*\*Not Run)", re.IGNORECASE)
_LANE_NUM_RE = re.compile(r"(?:pr19[_-]?)?lane[_-]?0?(?P<num>10|[1-9])(?:[^0-9]|$)", re.IGNORECASE)

TIER_GOLD: str = "GOLD_AUTO_ACCEPT"
TIER_SILVER: str = "SILVER_ACCEPTABLE"
TIER_REJECT: str = "REJECT"
VERDICT_REJECT_HW_SAFETY: str = "REJECT_HW_SAFETY"

PR19_CANONICAL_LANES: Tuple[str, ...] = tuple(f"lane{i:02d}" for i in range(1, 11))
WAVE_O_FEATURES: Tuple[str, ...] = ("o1_dflash2", "o2_remoe", "o3_fused_gdn")
WAVE_O_FEATURE_ENV_MAP: Dict[str, str] = {
    "o1_dflash2": "STRATA_DFLASH2_BLOCK_DRAFT",
    "o2_remoe": "STRATA_REMOE_TRUSTKL_ROUTER",
    "o3_fused_gdn": "STRATA_FUSED_GDN_GFX1101",
}
_WAVE_O_ENV_TO_FEATURE: Dict[str, str] = {v: k for k, v in WAVE_O_FEATURE_ENV_MAP.items()}

WAVE_O_PACK_MATRIX: Dict[str, Dict[str, bool]] = {
    "off": {"o1_dflash2": False, "o2_remoe": False, "o3_fused_gdn": False},
    "zero_kld": {"o1_dflash2": True, "o2_remoe": False, "o3_fused_gdn": True},
    "gold": {"o1_dflash2": True, "o2_remoe": True, "o3_fused_gdn": True},
    "silver": {"o1_dflash2": True, "o2_remoe": True, "o3_fused_gdn": True},
}

PR12_PR18_SWITCH_CATALOG: Tuple[Dict[str, str], ...] = tuple(
    {"pr": pr, "switch": sw, "category": cat}
    for pr, sw, cat in (
        ("PR #12", "STRATA_GFX1101_V7", "Baseline/RDNA3"),
        ("PR #12", "STRATA_RESIDENT_PIN", "VRAM Residency"),
        ("PR #12", "STRATA_PARTIAL_PIN", "VRAM Residency"),
        ("PR #13", "STRATA_HIP_SAFE_CAP_MIB", "VRAM Safety Cap"),
        ("PR #14", "STRATA_RDNA_MMVQ_NT", "RDNA3 Memory"),
        ("PR #15", "STRATA_GFX1101_MOE_VEC4", "RDNA3 MoE"),
        ("PR #16", "STRATA_LAYER_KNAPSACK_CACHE", "Zero-KLD Attack Pack"),
        ("PR #16", "STRATA_ZEN5_LARGE_PAGES", "Zero-KLD Attack Pack"),
        ("PR #16", "STRATA_GFX11_PERSISTENT_LAYER", "Zero-KLD Attack Pack"),
        ("PR #16", "STRATA_ZERO_SYNC_DECODE", "Zero-KLD Attack Pack"),
        ("PR #16", "STRATA_MTP_EXPERT_PREFETCH", "Zero-KLD Attack Pack"),
        ("PR #16", "STRATA_ZERO_COPY_MOE_MAILBOX", "Zero-KLD Attack Pack"),
        ("PR #16", "STRATA_GFX11_GDDR6_MAXBW", "Zero-KLD Attack Pack"),
        ("PR #17", "STRATA_RLHF_AB_ALL_TURNS", "Desktop RLHF A/B"),
        ("PR #18", "STRATA_COLD_DYNAMIC_TOPK", "KLD-Gated Speed Pack"),
        ("PR #18", "STRATA_MIXED_COLD_QUANT", "KLD-Gated Speed Pack"),
        ("PR #18 (Wave L1)", "STRATA_ELASTIC_VRAM_REBALANCE", "Elastic VRAM Rebalance"),
        ("PR #18 (Wave L2)", "STRATA_QWEN4_27B_DENSE_PLANNER", "Qwen4-27B Dense Planner"),
        ("PR #18 (Wave M1)", "STRATA_RDNA3_MALL_PIN", "RDNA3 64MB MALL Pin"),
        ("PR #18 (Wave M2)", "STRATA_ONLINE_HOTSET_TRACKER", "Online Hot-Set Tracker"),
        ("PR #18 (Wave N2)", "STRATA_PR18_PACK", "Unified Preset (off|zero_kld|gold|silver)"),
        ("PR #18 (Wave O1)", "STRATA_DFLASH2_BLOCK_DRAFT", "Wave O1 DFlash-2 Block Draft (Zero-KLD)"),
        ("PR #18 (Wave O2)", "STRATA_REMOE_TRUSTKL_ROUTER", "Wave O2 ReMoE Trust-KL Router"),
        ("PR #18 (Wave O3)", "STRATA_FUSED_GDN_GFX1101", "Wave O3 Fused GDN gfx1101 (Zero-KLD)"),
    )
)
PR12_PR18_SWITCH_NAMES: Tuple[str, ...] = tuple(item["switch"] for item in PR12_PR18_SWITCH_CATALOG)

AGY_SUMMARY_REQUIRED_KEYS: Tuple[str, ...] = (
    "ok", "best_verdict", "best_profile", "best_gold_profile", "best_overall_passing_profile",
    "best_tok_per_s", "best_speedup_vs_fixed", "best_delta_kld", "recommended_env",
    "all_hardware_safe", "gpu_max_hw_queues_unset", "hip_graphs_off", "vram_safe_cap_mib",
    "pr19_lanes_verified", "failed_checks", "next_action", "next_command",
)


def _is_switch_active(val: Any) -> bool:
    return str(val).strip().lower() not in ("", "0", "false", "off")


def _is_switch_explicitly_off(val: Any) -> bool:
    return str(val).strip().lower() in ("0", "false", "off")


def normalize_pr18_pack(raw_pack: Any) -> str:
    val = str(raw_pack or "").strip().lower()
    return val if val in WAVE_O_PACK_MATRIX else ""


def resolve_wave_o_coverage(
    switches: Mapping[str, Any],
    *,
    pr18_pack: str = "",
    explicit_coverage: Optional[Mapping[str, Any]] = None,
) -> Dict[str, bool]:
    """Resolve Wave O coverage (o1_dflash2, o2_remoe, o3_fused_gdn) from pack + overrides."""
    pack = normalize_pr18_pack(pr18_pack or switches.get("STRATA_PR18_PACK", ""))
    cov: Dict[str, bool] = dict(WAVE_O_PACK_MATRIX.get(pack, WAVE_O_PACK_MATRIX["off"]))
    if explicit_coverage:
        for feat in WAVE_O_FEATURES:
            if feat in explicit_coverage:
                cov[feat] = bool(explicit_coverage[feat])
    for feat, env_name in WAVE_O_FEATURE_ENV_MAP.items():
        if env_name in switches and switches[env_name] is not None:
            raw_v = str(switches[env_name]).strip()
            if raw_v:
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
        violations.append(f"IQ2_BLOCKED: quant={str(quant)!r} is unconditionally blocked by Fixed-Baseline KLD policy")
    if name and BLOCKED_IQ2_RE.search(str(name)):
        violations.append(f"IQ2_BLOCKED: profile name={str(name)!r} references blocked IQ2 quantization")
    if switches:
        for k, v in switches.items():
            if v is not None and BLOCKED_IQ2_RE.search(str(v)):
                violations.append(f"IQ2_BLOCKED: switch {k}={str(v)!r} references blocked IQ2 quantization")
    return violations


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
            lk = f"lane{int(lane_m.group('num')):02d}"
            lanes[lk] = lanes.get(lk, True) and passed
    passed_count = len(tests) - len(failed_tests)
    return {
        "total": len(tests), "passed": passed_count, "failed": len(failed_tests),
        "ok": bool(tests) and not failed_tests,
        "lanes": {k: lanes[k] for k in sorted(lanes)},
        "failed_tests": failed_tests, "tests": tests,
    }


def normalize_ctest_results(raw: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Normalize structured CTest JSON (from PowerShell -RunCTest / PR19_Audit)."""
    if raw is None:
        return None
    parsed = parse_ctest_output(raw["raw_output"]) if isinstance(raw.get("raw_output"), str) and raw["raw_output"].strip() else {}
    lanes_raw = raw.get("pr19_lanes_verified")
    if not isinstance(lanes_raw, Mapping):
        lanes_raw = raw.get("lanes")

    lanes: Dict[str, bool] = {}
    if isinstance(lanes_raw, Mapping):
        for k, v in sorted(lanes_raw.items()):
            lanes[str(k)] = v if isinstance(v, bool) else (
                v.strip().upper() in ("PASS", "PASSED", "TRUE", "OK", "1") if isinstance(v, str) else bool(v)
            )
    elif parsed:
        lanes = dict(parsed.get("lanes", {}))

    exit_code = int(raw["exit_code"]) if raw.get("exit_code") is not None else (0 if raw.get("ok", True) else 1)
    total = int(raw["total"]) if raw.get("total") is not None else int(parsed.get("total", len(lanes)))
    passed = int(raw["passed"]) if raw.get("passed") is not None else int(parsed.get("passed", sum(1 for v in lanes.values() if v)))
    failed = int(raw["failed"]) if raw.get("failed") is not None else int(parsed.get("failed", max(0, total - passed)))
    ft_raw = raw.get("failed_tests", parsed.get("failed_tests", []))
    failed_tests = [str(x) for x in ft_raw] if isinstance(ft_raw, list) else []
    lanes_all_ok = all(lanes.values()) if lanes else True
    explicit_ok = raw.get("ok")
    ok = (exit_code == 0) and (failed == 0) and lanes_all_ok and (True if explicit_ok is None else bool(explicit_ok))

    return {
        "ran": True, "ok": ok, "exit_code": exit_code, "total": total,
        "passed": passed, "failed": failed, "lanes": lanes, "failed_tests": failed_tests,
        "build_dir": str(raw.get("build_dir", "")), "dry_run": bool(raw.get("dry_run", False)),
    }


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
        raw_switches = raw.get("switches")
        raw_env = raw.get("env")
        switches_norm = {str(k): str(v) for k, v in raw_switches.items() if v is not None} if isinstance(raw_switches, Mapping) else {}
        env_norm = {str(k): str(v) for k, v in raw_env.items() if v is not None} if isinstance(raw_env, Mapping) else {}
        if raw.get("gpu_max_hw_queues") is not None:
            val = str(raw["gpu_max_hw_queues"]).strip()
            if val:
                env_norm[FORBIDDEN_ENV_VAR] = val
        pack = normalize_pr18_pack(raw.get("pr18_pack") or switches_norm.get("STRATA_PR18_PACK", ""))
        explicit_cov = raw.get("wave_o_coverage")
        cov = resolve_wave_o_coverage(
            switches_norm, pr18_pack=pack,
            explicit_coverage=explicit_cov if isinstance(explicit_cov, Mapping) else None,
        )
        return cls(
            name=str(raw["name"]), wave=int(raw.get("wave", 0)),
            tok_per_s=float(raw["tok_per_s"]), kld=float(raw["kld"]),
            peak_vram_mib=float(raw.get("peak_vram_mib", 0.0)),
            pr_tag=str(raw.get("pr_tag", "")), switches=switches_norm, env=env_norm,
            notes=str(raw.get("notes", "")), pr18_pack=pack, wave_o_coverage=cov,
            quant=str(raw.get("quant", raw.get("quant_type", "")) or "").strip(),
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


def compute_fixed_baseline_delta_kld(candidate_kld: float, fixed_baseline_kld: float) -> float:
    c, b = float(candidate_kld), float(fixed_baseline_kld)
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
    return TIER_SILVER if d <= SILVER_MAX_DELTA_KLD else TIER_REJECT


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

    def _check_env_mapping(mapping: Mapping[str, Any], src: str) -> None:
        for k, v in mapping.items():
            if v is None:
                continue
            ku = k.upper()
            if ku == FORBIDDEN_ENV_VAR and str(v).strip():
                violations.append(f"{FORBIDDEN_ENV_VAR} is set to {str(v)!r} in {src} (MUST be unset)")
            elif ku == HIP_GRAPH_ENV_VAR and _is_switch_active(v):
                violations.append(f"{HIP_GRAPH_ENV_VAR} is set to {str(v)!r} in {src} (MUST be '0'; HIP Graphs OFF)")
            elif ku == HIP_GRAPH_ENABLE_ENV_VAR and _is_switch_active(v):
                violations.append(f"{HIP_GRAPH_ENABLE_ENV_VAR} is set to {str(v)!r} in {src} (MUST be unset; HIP Graphs OFF)")

    if env:
        _check_env_mapping(env, "run environment")
    if switches:
        _check_env_mapping(switches, "profile switches")
    if check_process_env:
        _check_env_mapping(
            {k: os.environ[k] for k in (FORBIDDEN_ENV_VAR, HIP_GRAPH_ENV_VAR, HIP_GRAPH_ENABLE_ENV_VAR) if k in os.environ},
            "process environment",
        )

    vram = float(peak_vram_mib)
    if not math.isfinite(vram):
        violations.append(f"peak_vram_mib={vram!r} is non-finite (invalid measurement)")
    elif vram < 0.0:
        violations.append(f"peak_vram_mib={vram:.2f} MiB is negative (invalid measurement)")
    elif vram > VRAM_SAFE_CAP_MIB:
        violations.append(f"peak_vram_mib={vram:.2f} MiB exceeds safe cap of {VRAM_SAFE_CAP_MIB:.0f} MiB (15.50 GiB)")

    violations.extend(detect_blocked_iq2(name=name, quant=quant, switches=switches))
    return (not violations), violations


def evaluate_against_fixed_baseline(
    fixed_baseline: RunRecord,
    candidates: Sequence[RunRecord],
    *,
    check_process_env: bool = False,
) -> Tuple[GateEvaluation, List[GateEvaluation]]:
    base_tok, base_kld = float(fixed_baseline.tok_per_s), float(fixed_baseline.kld)
    safe_base_tok = base_tok if (math.isfinite(base_tok) and base_tok >= 0.0) else 0.0

    def _eval_one(rec: RunRecord) -> GateEvaluation:
        delta_kld = compute_fixed_baseline_delta_kld(rec.kld, base_kld)
        kld_tier = classify_kld_tier(delta_kld)
        safety_ok, violations = validate_hardware_safety(
            rec.peak_vram_mib, rec.env, check_process_env=check_process_env,
            switches=rec.switches, name=rec.name, quant=rec.quant,
        )
        tok_ok = math.isfinite(base_tok) and base_tok > 0.0 and math.isfinite(rec.tok_per_s) and rec.tok_per_s >= 0.0
        speedup = (rec.tok_per_s / base_tok) if tok_ok else 0.0
        pack = normalize_pr18_pack(rec.pr18_pack or rec.switches.get("STRATA_PR18_PACK", ""))
        cov = resolve_wave_o_coverage(rec.switches, pr18_pack=pack, explicit_coverage=rec.wave_o_coverage or None)
        return GateEvaluation(
            name=rec.name, wave=rec.wave, pr_tag=rec.pr_tag,
            fixed_baseline_name=fixed_baseline.name, fixed_baseline_kld=base_kld,
            fixed_baseline_tok_per_s=safe_base_tok, candidate_kld=rec.kld, delta_kld=delta_kld,
            tok_per_s=rec.tok_per_s if (math.isfinite(rec.tok_per_s) and rec.tok_per_s >= 0.0) else 0.0,
            speedup_vs_fixed_baseline=round(speedup, 4),
            speedup_pct_vs_fixed_baseline=round((speedup - 1.0) * 100.0 if tok_ok else 0.0, 2),
            peak_vram_mib=round(rec.peak_vram_mib, 2) if math.isfinite(rec.peak_vram_mib) else -1.0,
            kld_tier=kld_tier, safety_ok=safety_ok, safety_violations=tuple(violations),
            verdict=kld_tier if safety_ok else VERDICT_REJECT_HW_SAFETY,
            switches=dict(rec.switches), notes=rec.notes, pr18_pack=pack, wave_o_coverage=cov,
        )

    return _eval_one(fixed_baseline), [_eval_one(c) for c in candidates]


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
        cov = resolve_wave_o_coverage(ev.switches, pr18_pack=pack, explicit_coverage=ev.wave_o_coverage or None)
        for feat in WAVE_O_FEATURES:
            if cov.get(feat):
                profiles_by_feature[feat].append(ev.name)

    if best_overall is not None:
        best_pack = best_overall.pr18_pack or normalize_pr18_pack(best_overall.switches.get("STRATA_PR18_PACK", ""))
        best_cov = resolve_wave_o_coverage(best_overall.switches, pr18_pack=best_pack, explicit_coverage=best_overall.wave_o_coverage or None)
    else:
        best_pack, best_cov = "off", dict(WAVE_O_PACK_MATRIX["off"])

    return {
        "unified_pack_env": "STRATA_PR18_PACK",
        "best_pr18_pack": best_pack or "custom",
        "best_profile_coverage": best_cov,
        "matrix_coverage": {feat: bool(profiles_by_feature[feat]) for feat in WAVE_O_FEATURES},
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
    gpu_max_hw_queues_unset = not any(FORBIDDEN_ENV_VAR in v for e in all_evals for v in e.safety_violations)
    hip_graphs_off = not any((HIP_GRAPH_ENV_VAR in v or HIP_GRAPH_ENABLE_ENV_VAR in v) for e in all_evals for v in e.safety_violations)

    ctest_norm = normalize_ctest_results(ctest_results)
    pr19_lanes_verified: Dict[str, bool] = dict(ctest_norm["lanes"]) if ctest_norm is not None else {}
    ctest_ok: Optional[bool] = ctest_norm["ok"] if ctest_norm is not None else None

    failed_checks: List[str] = []
    for ev in all_evals:
        if not ev.safety_ok:
            failed_checks.extend(f"{ev.name}:HW_SAFETY:{v}" for v in ev.safety_violations)
        elif ev.verdict == TIER_REJECT:
            failed_checks.append(f"{ev.name}:KLD_REJECT:delta_kld={ev.delta_kld:+.6f}>{SILVER_MAX_DELTA_KLD}")

    if ctest_norm is not None and not ctest_norm["ok"]:
        lane_fails = [f"PR19_LANE_FAILED:{lane}" for lane, ok_v in sorted(pr19_lanes_verified.items()) if not ok_v]
        failed_checks.extend(lane_fails or [f"CTEST_FAILED:exit_code={ctest_norm['exit_code']}:failed={ctest_norm['failed']}"])

    gold_cands = [e for e in candidate_evals if e.verdict == TIER_GOLD]
    pass_cands = [e for e in candidate_evals if e.verdict in (TIER_GOLD, TIER_SILVER)]
    best_gold = max(gold_cands, key=lambda e: (e.tok_per_s, -e.delta_kld)) if gold_cands else None
    best_overall = max(pass_cands, key=lambda e: (e.tok_per_s, -e.delta_kld)) if pass_cands else None

    rec_env: Dict[str, str] = {"STRATA_HIP_SAFE_CAP_MIB": str(int(VRAM_SAFE_CAP_MIB)), "STRATA_HIP_GRAPH": "0"}
    if best_overall is not None:
        for k, v in best_overall.switches.items():
            if k.upper() not in (FORBIDDEN_ENV_VAR, HIP_GRAPH_ENABLE_ENV_VAR) and _is_switch_active(v):
                rec_env[k] = str(v)
        best_tok, best_spd, best_dkld, best_verdict = best_overall.tok_per_s, best_overall.speedup_vs_fixed_baseline, best_overall.delta_kld, best_overall.verdict
    else:
        best_tok, best_spd, best_dkld = baseline_eval.tok_per_s, 1.0, 0.0
        best_verdict = VERDICT_REJECT_HW_SAFETY if not all_hardware_safe else TIER_REJECT

    ok = bool(all_hardware_safe and best_overall is not None and (ctest_ok is not False))

    if not all_hardware_safe:
        next_action = f"FIX HARDWARE SAFETY FIRST (unset {FORBIDDEN_ENV_VAR}, keep {HIP_GRAPH_ENV_VAR}=0, block IQ2, and keep peak VRAM <= {int(VRAM_SAFE_CAP_MIB)} MiB), then re-run benchmark."
        next_command = "Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue; $env:STRATA_HIP_SAFE_CAP_MIB='14848'; $env:STRATA_HIP_GRAPH='0'; .\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Quick -JsonOnly"
    elif ctest_ok is False:
        failed_lanes = [k for k, v in sorted(pr19_lanes_verified.items()) if not v]
        lane_desc = ", ".join(failed_lanes) if failed_lanes else f"exit_code={ctest_norm['exit_code']}"
        next_action = f"FIX PR19 CTEST FAILURES ({lane_desc}) before promoting benchmark profile."
        next_command = ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset PR19_Audit -JsonOnly"
    elif best_gold is not None and best_overall is not None and best_gold.name == best_overall.name:
        next_action = f"SHIP {best_gold.name} ({best_gold.tok_per_s:.2f} tok/s, {best_gold.speedup_vs_fixed_baseline:.3f}x vs fixed, delta_kld={best_gold.delta_kld:+.6f} {TIER_GOLD})."
        next_command = ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Full -JsonOnly"
    elif best_overall is not None and best_gold is not None:
        next_action = f"PROMOTE {best_overall.name} ({best_overall.verdict}, {best_overall.tok_per_s:.2f} tok/s, {best_overall.speedup_vs_fixed_baseline:.3f}x) or keep strict GOLD {best_gold.name} ({best_gold.tok_per_s:.2f} tok/s)."
        next_command = ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Full -JsonOnly"
    elif best_overall is not None:
        next_action = f"ACCEPT {best_overall.name} ({best_overall.verdict}, {best_overall.tok_per_s:.2f} tok/s, {best_overall.speedup_vs_fixed_baseline:.3f}x, delta_kld={best_overall.delta_kld:+.6f}); tune for GOLD (<=0.001)."
        next_command = ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Full -JsonOnly"
    else:
        next_action = "HOLD: All candidates rejected vs Fixed Baseline; keep Fixed Baseline OFF and reduce KLD drift."
        next_command = ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Quick -JsonOnly"

    best_name = best_overall.name if best_overall else None
    summary: Dict[str, Any] = {
        "schema_version": "strata.agy_summary.v1", "generated_at_utc": ts, "ok": ok,
        "best_verdict": best_verdict, "best_profile": best_name,
        "best_gold_profile": best_gold.name if best_gold else None,
        "best_overall_passing_profile": best_name,
        "best_tok_per_s": best_tok, "best_speedup_vs_fixed": best_spd, "best_delta_kld": best_dkld,
        "recommended_env": rec_env, "all_hardware_safe": all_hardware_safe,
        "gpu_max_hw_queues_unset": gpu_max_hw_queues_unset, "hip_graphs_off": hip_graphs_off,
        "vram_safe_cap_mib": int(VRAM_SAFE_CAP_MIB),
        "pr19_lanes_verified": pr19_lanes_verified,
        "pr19_lanes_passed_count": sum(1 for v in pr19_lanes_verified.values() if v),
        "pr19_lanes_total_count": len(pr19_lanes_verified),
        "ctest_ok": ctest_ok, "ctest_summary": ctest_norm,
        "wave_o_pack": _build_wave_o_pack_metadata(all_evals, best_overall),
        "failed_checks": failed_checks, "next_action": next_action, "next_command": next_command,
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
        wave_o_feat = _WAVE_O_ENV_TO_FEATURE.get(sw)
        enabled_in: List[str] = []
        best_ev: Optional[GateEvaluation] = None
        for ev in candidate_evals:
            if _is_switch_active(ev.switches.get(sw, "")) or (wave_o_feat and ev.wave_o_coverage.get(wave_o_feat)):
                enabled_in.append(ev.name)
                if ev.verdict in (TIER_GOLD, TIER_SILVER) and (best_ev is None or ev.tok_per_s > best_ev.tok_per_s):
                    best_ev = ev
        switch_summary.append({
            "pr": entry["pr"], "switch": sw, "category": entry["category"],
            "enabled_in_profiles": enabled_in,
            "best_passing_profile": best_ev.name if best_ev else None,
            "best_tok_per_s": best_ev.tok_per_s if best_ev else None,
            "best_speedup_vs_fixed_baseline": best_ev.speedup_vs_fixed_baseline if best_ev else None,
            "best_fixed_baseline_delta_kld": best_ev.delta_kld if best_ev else None,
            "best_tier_verdict": best_ev.verdict if best_ev else "NOT_TESTED",
        })

    extra_switches: Dict[str, List[GateEvaluation]] = {}
    for ev in candidate_evals:
        for sw, val in ev.switches.items():
            if sw not in seen_switches and _is_switch_active(val):
                extra_switches.setdefault(sw, []).append(ev)

    for sw, ev_list in extra_switches.items():
        passing = [e for e in ev_list if e.verdict in (TIER_GOLD, TIER_SILVER)]
        best_ev = max(passing, key=lambda e: e.tok_per_s) if passing else None
        ref = best_ev or ev_list[0]
        switch_summary.append({
            "pr": ref.pr_tag or "Custom", "switch": sw, "category": "Additional Switch",
            "enabled_in_profiles": [e.name for e in ev_list],
            "best_passing_profile": best_ev.name if best_ev else None,
            "best_tok_per_s": ref.tok_per_s,
            "best_speedup_vs_fixed_baseline": ref.speedup_vs_fixed_baseline,
            "best_fixed_baseline_delta_kld": ref.delta_kld,
            "best_tier_verdict": ref.verdict,
        })

    counts = {TIER_GOLD: 0, TIER_SILVER: 0, TIER_REJECT: 0, VERDICT_REJECT_HW_SAFETY: 0}
    passing_candidates: List[GateEvaluation] = []
    for ev in candidate_evals:
        if ev.verdict in counts:
            counts[ev.verdict] += 1
        if ev.verdict in (TIER_GOLD, TIER_SILVER):
            passing_candidates.append(ev)
    best_overall = max(passing_candidates, key=lambda e: (e.tok_per_s, -e.delta_kld)) if passing_candidates else None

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
                "forbidden_env": FORBIDDEN_ENV_VAR, "max_vram_mib": VRAM_SAFE_CAP_MIB,
                "max_vram_gib": 15.50, "hip_graphs_off": True, "iq2_blocked": True,
            },
        },
        "fixed_baseline": baseline_eval.to_dict(),
        "candidates": [e.to_dict() for e in candidate_evals],
        "wave_o_pack": _build_wave_o_pack_metadata(all_evals, best_overall),
        "pr12_pr18_switch_ledger": switch_summary,
        "pr19_audit": ctest_norm,
        "summary": {
            "total_profiles": len(all_evals), "total_candidates": len(candidate_evals),
            "verdict_counts": counts, "all_hardware_safe": all(e.safety_ok for e in all_evals),
            "ctest_ok": ctest_norm["ok"] if ctest_norm is not None else None,
        },
    }
    if preset:
        payload["preset"] = preset
    return payload


def render_markdown_ledger(payload: Mapping[str, Any]) -> str:
    base, candidates, switches, summary = payload["fixed_baseline"], payload["candidates"], payload["pr12_pr18_switch_ledger"], payload["summary"]
    pr19_audit = payload.get("pr19_audit")
    lines: List[str] = [
        "# Strata PR #12-#19 Fixed-Baseline KLD Gate Ledger (Windows 11 RX 7800 XT)", "",
        f"- **Generated (UTC):** `{payload['generated_at_utc']}`",
        f"- **Fixed Baseline:** `{base['name']}` (Speed: `{base['tok_per_s']:.2f} tok/s`, KLD: `{base['candidate_kld']:.6f}`, Peak VRAM: `{base['peak_vram_mib']:.1f} MiB`)",
        "- **Policy:** `delta_kld = candidate_kld - fixed_baseline_kld` (NEVER rebased onto Wave N-1; IQ2 blocked)",
        f"- **Tiers:** `{TIER_GOLD}` (<= {GOLD_MAX_DELTA_KLD}) | `{TIER_SILVER}` (<= {SILVER_MAX_DELTA_KLD}) | `{TIER_REJECT}` (> {SILVER_MAX_DELTA_KLD})",
        f"- **Hardware Safety:** `{FORBIDDEN_ENV_VAR}` MUST be unset | Peak VRAM <= `{VRAM_SAFE_CAP_MIB:.0f} MiB` (`15.50 GiB`) | HIP Graphs OFF (`{HIP_GRAPH_ENV_VAR}=0`)",
        "", "## Wave / Profile Evaluation (vs Fixed Baseline)", "",
        "| Wave | Profile | PR | Pack | Speed (tok/s) | Speedup vs Fixed | Fixed-Baseline delta_kld | Peak VRAM (MiB) | HW Safety | Verdict |",
        "| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for row in (base, *candidates):
        safety_str = "PASS" if row["safety_ok"] else "FAIL: " + "; ".join(row["safety_violations"])
        speedup_str = (
            "1.000x (+0.00%)" if (row["name"] == base["name"] and row["wave"] == base["wave"])
            else f"{row['speedup_vs_fixed_baseline']:.3f}x ({row['speedup_pct_vs_fixed_baseline']:+.2f}%)"
        )
        lines.append(
            f"| {row['wave']} | `{row['name']}` | {row['pr_tag'] or '-'} | `{row.get('pr18_pack') or '-'}` "
            f"| {row['tok_per_s']:.2f} | {speedup_str} | {row['delta_kld']:+.6f} | {row['peak_vram_mib']:.1f} "
            f"| {safety_str} | **{row['verdict']}** |"
        )

    if isinstance(pr19_audit, Mapping):
        lines.extend([
            "", "## PR #19 CTest & Per-Lane Verification", "",
            f"- **CTest Status:** `{'PASS' if pr19_audit.get('ok') else 'FAIL'}` (Passed: `{pr19_audit.get('passed', 0)}/{pr19_audit.get('total', 0)}`, Exit Code: `{pr19_audit.get('exit_code', 0)}`)",
        ])
        lanes = pr19_audit.get("lanes") or {}
        if lanes:
            lines.extend(["", "| Lane | Status |", "| :--- | :--- |", *(f"| `{k}` | **{'PASS' if v else 'FAIL'}** |" for k, v in sorted(lanes.items()))])

    lines.extend([
        "", "## PR #12-#19 Switch Summary", "",
        "| PR | Switch | Category | Best Passing Profile | Speed (tok/s) | Speedup vs Fixed | Fixed-Baseline delta_kld | Tier Verdict |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
    ])
    for sw in switches:
        prof = f"`{sw['best_passing_profile']}`" if sw["best_passing_profile"] else "-"
        tok = f"{sw['best_tok_per_s']:.2f}" if sw["best_tok_per_s"] is not None else "-"
        spd = f"{sw['best_speedup_vs_fixed_baseline']:.3f}x" if sw["best_speedup_vs_fixed_baseline"] is not None else "-"
        dkld = f"{sw['best_fixed_baseline_delta_kld']:+.6f}" if sw["best_fixed_baseline_delta_kld"] is not None else "-"
        lines.append(f"| {sw['pr']} | `{sw['switch']}` | {sw['category']} | {prof} | {tok} | {spd} | {dkld} | `{sw['best_tier_verdict']}` |")

    vc = summary["verdict_counts"]
    lines.extend([
        "", "## Summary Counts", "",
        f"- Candidates evaluated: **{summary['total_candidates']}**",
        f"- `{TIER_GOLD}`: **{vc[TIER_GOLD]}**",
        f"- `{TIER_SILVER}`: **{vc[TIER_SILVER]}**",
        f"- `{TIER_REJECT}`: **{vc[TIER_REJECT]}**",
        f"- `{VERDICT_REJECT_HW_SAFETY}`: **{vc[VERDICT_REJECT_HW_SAFETY]}**",
        f"- All hardware safety invariants passed: **{summary['all_hardware_safe']}**", "",
    ])
    return "\n".join(lines)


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
        tmp_path.unlink(missing_ok=True)
        raise


def load_run_record(path: Path) -> RunRecord:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(data, dict) and isinstance(data.get("fixed_baseline"), dict):
        data = data["fixed_baseline"]
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return RunRecord.from_dict(data)


def load_candidate_records(paths: Iterable[Path]) -> List[RunRecord]:
    records: List[RunRecord] = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, list):
            items, label = data, str(p)
        elif isinstance(data, dict) and isinstance(data.get("candidates"), list):
            items, label = data["candidates"], f"{p}.candidates"
        elif isinstance(data, dict):
            records.append(RunRecord.from_dict(data))
            continue
        else:
            raise ValueError(f"Unsupported candidate JSON structure in {p}")
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at {label}[{idx}], got {type(item).__name__}")
            records.append(RunRecord.from_dict(item))
    return records


def load_ctest_results(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def run_self_test() -> int:
    checks_passed = 0

    def _assert(cond: bool, msg: str) -> None:
        nonlocal checks_passed
        if not cond:
            raise AssertionError(msg)
        checks_passed += 1

    for delta, expected in ((-0.0005, TIER_GOLD), (0.0, TIER_GOLD), (0.001, TIER_GOLD), (0.001001, TIER_SILVER), (0.005, TIER_SILVER), (0.005001, TIER_REJECT)):
        got = classify_kld_tier(delta)
        _assert(got == expected, f"Boundary mismatch for {delta}: expected {expected}, got {got}")
    for b_kld, c_kld, expected in ((0.010, 0.011, TIER_GOLD), (0.010, 0.011001, TIER_SILVER), (0.010, 0.015, TIER_SILVER), (0.010, 0.015001, TIER_REJECT)):
        dk = compute_fixed_baseline_delta_kld(c_kld, b_kld)
        _assert(classify_kld_tier(dk) == expected, f"Subtraction mismatch ({c_kld}-{b_kld}={dk})")

    fixed_base = RunRecord("Fixed_Baseline_OFF", 0, 40.0, 0.010000, 13800.0, "Baseline", {"STRATA_PR18_PACK": "off"}, {}, "", "off")
    five_waves = [
        RunRecord("Wave1_PR16_Knapsack", 1, 42.0, 0.010900, 13950.0, "PR #16", {"STRATA_LAYER_KNAPSACK_CACHE": "1", "STRATA_ZEN5_LARGE_PAGES": "1"}),
        RunRecord("Wave2_PR16_ZeroSync", 2, 44.0, 0.011800, 14100.0, "PR #16", {"STRATA_GFX11_PERSISTENT_LAYER": "1", "STRATA_ZERO_SYNC_DECODE": "1"}),
        RunRecord("Wave3_PR16_FullAttack", 3, 46.0, 0.012700, 14300.0, "PR #16", {"STRATA_MTP_EXPERT_PREFETCH": "1", "STRATA_ZERO_COPY_MOE_MAILBOX": "1", "STRATA_GFX11_GDDR6_MAXBW": "1"}),
        RunRecord("Wave4_PR18_ColdTopK", 4, 48.0, 0.014900, 14600.0, "PR #18", {"STRATA_COLD_DYNAMIC_TOPK": "1"}),
        RunRecord("Wave5_PR18_MixedColdQuant", 5, 50.0, 0.015600, 14848.0, "PR #18", {"STRATA_COLD_DYNAMIC_TOPK": "1", "STRATA_MIXED_COLD_QUANT": "1"}),
    ]
    base_ev, wave_evals = evaluate_against_fixed_baseline(fixed_base, five_waves)
    _assert(base_ev.delta_kld == 0.0 and base_ev.verdict == TIER_GOLD, "Baseline must be GOLD")
    for idx, (ev, (exp_dk, exp_tier)) in enumerate(zip(wave_evals, [(0.0009, TIER_GOLD), (0.0018, TIER_SILVER), (0.0027, TIER_SILVER), (0.0049, TIER_SILVER), (0.0056, TIER_REJECT)]), start=1):
        _assert(ev.fixed_baseline_kld == fixed_base.kld and ev.delta_kld == exp_dk and ev.verdict == exp_tier, f"Wave {idx} mismatch")

    _assert(validate_hardware_safety(14000.0, env={}) == (True, []), "Unset GPU_MAX_HW_QUEUES should pass")
    ok_set, v_set = validate_hardware_safety(14000.0, env={"GPU_MAX_HW_QUEUES": "1"})
    _assert(not ok_set and any(FORBIDDEN_ENV_VAR in m for m in v_set), "Set GPU_MAX_HW_QUEUES must fail")
    ok_hg, v_hg = validate_hardware_safety(14000.0, env={"STRATA_HIP_GRAPH": "1"})
    _assert(not ok_hg and any(HIP_GRAPH_ENV_VAR in m for m in v_hg), "STRATA_HIP_GRAPH=1 must fail")
    ok_iq2, v_iq2 = validate_hardware_safety(14000.0, env={}, switches={"STRATA_MIXED_COLD_QUANT": "IQ2_XS"})
    _assert(not ok_iq2 and any("IQ2_BLOCKED" in m for m in v_iq2), "IQ2_XS must be blocked")

    saved_env = os.environ.get(FORBIDDEN_ENV_VAR)
    try:
        os.environ[FORBIDDEN_ENV_VAR] = "1"
        ok_proc, v_proc = validate_hardware_safety(14000.0, env={}, check_process_env=True)
        _assert(not ok_proc and any("process environment" in m for m in v_proc), "Process-level GPU_MAX_HW_QUEUES must fail")
    finally:
        if saved_env is None:
            os.environ.pop(FORBIDDEN_ENV_VAR, None)
        else:
            os.environ[FORBIDDEN_ENV_VAR] = saved_env

    _assert(validate_hardware_safety(15872.0, env={})[0], "Exact 15872.0 MiB VRAM cap must pass")
    ok_over, v_over = validate_hardware_safety(15872.1, env={})
    _assert(not ok_over and any("15872" in m for m in v_over), "15872.1 MiB VRAM must fail")

    unsafe_cand = RunRecord("Unsafe_HW_Cand", 6, 52.0, 0.010000, 16000.0, "PR #18", {}, {"GPU_MAX_HW_QUEUES": "1"})
    _, [unsafe_ev] = evaluate_against_fixed_baseline(fixed_base, [unsafe_cand])
    _assert(unsafe_ev.kld_tier == TIER_GOLD and not unsafe_ev.safety_ok and len(unsafe_ev.safety_violations) == 2 and unsafe_ev.verdict == VERDICT_REJECT_HW_SAFETY, "Unsafe candidate mismatch")

    payload = build_ledger_payload(fixed_base, base_ev, wave_evals)
    md = render_markdown_ledger(payload)
    _assert("Wave5_PR18_MixedColdQuant" in md and TIER_REJECT in md and "STRATA_LAYER_KNAPSACK_CACHE" in md, "Markdown content check failed")

    for sw in ("STRATA_ELASTIC_VRAM_REBALANCE", "STRATA_QWEN4_27B_DENSE_PLANNER", "STRATA_RDNA3_MALL_PIN", "STRATA_ONLINE_HOTSET_TRACKER", "STRATA_PR18_PACK", "STRATA_DFLASH2_BLOCK_DRAFT", "STRATA_REMOE_TRUSTKL_ROUTER", "STRATA_FUSED_GDN_GFX1101"):
        _assert(sw in PR12_PR18_SWITCH_NAMES, f"Missing switch {sw}")

    _assert(resolve_wave_o_coverage({"STRATA_PR18_PACK": "off"}) == {"o1_dflash2": False, "o2_remoe": False, "o3_fused_gdn": False}, "off pack")
    _assert(resolve_wave_o_coverage({"STRATA_PR18_PACK": "zero_kld"}) == {"o1_dflash2": True, "o2_remoe": False, "o3_fused_gdn": True}, "zero_kld pack")
    _assert(resolve_wave_o_coverage({"STRATA_PR18_PACK": "gold"}) == {"o1_dflash2": True, "o2_remoe": True, "o3_fused_gdn": True}, "gold pack")
    _assert(resolve_wave_o_coverage({"STRATA_PR18_PACK": "gold", "STRATA_REMOE_TRUSTKL_ROUTER": "0"}) == {"o1_dflash2": True, "o2_remoe": False, "o3_fused_gdn": True}, "gold override")

    wave_o_zero = RunRecord("WaveO_ZeroKldPack", 1, 48.0, 0.010200, 14120.0, "PR #18 (Wave O)", {"STRATA_PR18_PACK": "zero_kld"}, {}, "", "zero_kld")
    wave_o_gold = RunRecord("WaveO_GoldPack", 2, 51.5, 0.010800, 14380.0, "PR #18 (Wave O)", {"STRATA_PR18_PACK": "gold"}, {}, "", "gold")
    lmno_base_ev, lmno_evals = evaluate_against_fixed_baseline(fixed_base, [wave_o_zero, wave_o_gold, *five_waves])
    summary_obj = build_agy_summary(lmno_base_ev, lmno_evals)
    for req_key in AGY_SUMMARY_REQUIRED_KEYS:
        _assert(req_key in summary_obj, f"Missing key {req_key}")
    _assert(summary_obj["ok"] and summary_obj["best_profile"] == "WaveO_GoldPack" and summary_obj["vram_safe_cap_mib"] == 15872, "Summary values mismatch")

    pr19_pass = {"exit_code": 0, "ok": True, "total": 10, "passed": 10, "failed": 0, "lanes": {l: True for l in PR19_CANONICAL_LANES}, "build_dir": "engine/build/hip-win11-gfx1101-zen5"}
    pr19_fail = {"exit_code": 1, "ok": False, "total": 10, "passed": 9, "failed": 1, "lanes": {l: (l != "lane04") for l in PR19_CANONICAL_LANES}}
    s_pass = build_agy_summary(lmno_base_ev, [lmno_evals[0], lmno_evals[1]], ctest_results=pr19_pass, preset="PR19_Audit")
    s_fail = build_agy_summary(lmno_base_ev, [lmno_evals[0], lmno_evals[1]], ctest_results=pr19_fail, preset="PR19_Audit")
    _assert(s_pass["ok"] and s_pass["pr19_lanes_passed_count"] == 10, "PR19 pass summary mismatch")
    _assert((not s_fail["ok"]) and "PR19_LANE_FAILED:lane04" in s_fail["failed_checks"], "PR19 fail summary mismatch")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        b_path, c_path, ct_path, s_path = tmp / "baseline.json", tmp / "candidates.json", tmp / "ctest.json", tmp / "agy_summary.json"
        b_path.write_text(json.dumps(asdict(fixed_base)), encoding="utf-8")
        c_path.write_text(json.dumps([asdict(wave_o_zero), asdict(wave_o_gold)]), encoding="utf-8")
        ct_path.write_text(json.dumps(pr19_pass), encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--baseline", str(b_path), "--candidates", str(c_path), "--ctest-json", str(ct_path), "--preset", "PR19_Audit", "--out-agy-summary", str(s_path), "--json-only"])
        lines_out = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        _assert(rc == 0 and len(lines_out) == 1, f"CLI --json-only failed: rc={rc}, lines={len(lines_out)}")
        parsed_out = json.loads(lines_out[0])
        _assert(parsed_out["ok"] and parsed_out["best_profile"] == "WaveO_GoldPack" and s_path.exists(), "CLI JSON output mismatch")

    unsafe_summary = build_agy_summary(base_ev, [unsafe_ev])
    _assert((not unsafe_summary["ok"]) and (not unsafe_summary["gpu_max_hw_queues_unset"]) and unsafe_summary["best_verdict"] == VERDICT_REJECT_HW_SAFETY, "Unsafe summary check failed")
    print(f"[SELF-TEST PASS] All {checks_passed} checks passed.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Strata PR #19 Lane 09: AGY (Neon) JSON-First Fixed-Baseline KLD Gate & PR19 Audit Ledger")
    ap.add_argument("--self-test", action="store_true", help="Run built-in policy, boundary, safety guard, Wave O pack, PR19 CTest, and AGY JSON-only self-tests.")
    ap.add_argument("--baseline", type=Path, help="Path to the immutable Fixed Baseline JSON record.")
    ap.add_argument("--candidates", type=Path, nargs="+", help="One or more JSON files containing candidate run records (object or list).")
    ap.add_argument("--ctest-json", type=Path, help="Optional path to structured CTest / PR #19 per-lane verification JSON.")
    ap.add_argument("--preset", type=str, default="", help="Optional benchmark preset name (e.g., Quick, Qwen4_27B_Dense, Full, PR19_Audit).")
    ap.add_argument("--out-json", type=Path, help="Output path for structured JSON ledger.")
    ap.add_argument("--out-md", type=Path, help="Output path for Markdown ledger.")
    ap.add_argument("--out-agy-summary", type=Path, help="Output path for deterministic AI/AGY-friendly JSON summary (agy_summary.json).")
    ap.add_argument("--json-only", action="store_true", help="Suppress Markdown stdout and emit ONLY a single-line compact agy_summary JSON to stdout.")
    ap.add_argument("--check-live-env", action="store_true", help="Also verify GPU_MAX_HW_QUEUES is unset and HIP Graphs are OFF in the current process environment.")
    ap.add_argument("--strict", action="store_true", help="Exit with code 2 if any candidate is REJECT / REJECT_HW_SAFETY or if PR #19 CTest fails.")
    ap.add_argument("--quiet", action="store_true", help="Suppress printing the full Markdown ledger to stdout.")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.baseline or not args.candidates:
        ap.error("--baseline and --candidates are required unless --self-test is specified.")

    try:
        fixed_baseline = load_run_record(args.baseline)
        candidates = load_candidate_records(args.candidates)
        ctest_results = load_ctest_results(args.ctest_json) if args.ctest_json else None
        baseline_eval, candidate_evals = evaluate_against_fixed_baseline(fixed_baseline, candidates, check_process_env=args.check_live_env)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        sys.stderr.write(f"error: failed to load/evaluate ledger inputs: {exc}\n")
        return 2

    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    payload = build_ledger_payload(fixed_baseline, baseline_eval, candidate_evals, generated_at=ts, ctest_results=ctest_results, preset=args.preset)
    agy_summary = build_agy_summary(baseline_eval, candidate_evals, generated_at=ts, ctest_results=ctest_results, preset=args.preset)

    if args.out_json:
        _atomic_write_text(args.out_json, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    md_cache: Optional[str] = None
    if args.out_md:
        md_cache = render_markdown_ledger(payload)
        _atomic_write_text(args.out_md, md_cache)
    if args.out_agy_summary:
        _atomic_write_text(args.out_agy_summary, json.dumps(agy_summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

    if args.json_only:
        print(json.dumps(agy_summary, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    elif not args.quiet:
        print(md_cache if md_cache is not None else render_markdown_ledger(payload))

    if args.strict:
        any_reject = any(ev.verdict in (TIER_REJECT, VERDICT_REJECT_HW_SAFETY) for ev in (baseline_eval, *candidate_evals))
        if any_reject or (agy_summary.get("ctest_ok") is False):
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
