#!/usr/bin/env python3
"""Static HTML & Markdown Benchmark / KLD Regression Report Generator for Strata (RX 7800 XT).

Ingests Day-0 JSON summaries (`tools/day0_universal_eval_harness.py`) and emits:
  1. GitHub-flavored Markdown reports (`.md`)
  2. Self-contained static HTML reports (`.html`, zero external CSS/JS/CDN dependencies)

Covers fixed-baseline KLD badges vs `base_w9` (GOLD <= 0.001, SILVER <= 0.005, REJECT > 0.005),
RX 7800 XT (gfx1101) roofline efficiency (624 GB/s VRAM, 55 GB/s DDR5-5600, 74.6 TFLOPS FP16 WMMA),
Win11 WDDM 0-SSD compliance, and Win11 vs Native Linux ROCm deltas. Pure Python 3.10+ stdlib only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

GENERATOR_VERSION = "1.0.0"
DEFAULT_BASELINE_NAME = "base_w9"
DEFAULT_TITLE = "RX 7800 XT (gfx1101) Benchmark & KLD Regression Report"

KLD_GOLD_MAX: float = 0.001
KLD_SILVER_MAX: float = 0.005

RX7800XT_VRAM_PEAK_GB_S: float = 624.0
RX7800XT_VRAM_SUSTAINED_GB_S: float = 510.0
DDR5_5600_PEAK_GB_S: float = 55.0
RX7800XT_FP16_WMMA_PEAK_TFLOPS: float = 74.6
RX7800XT_FP16_WMMA_212W_TFLOPS: float = 67.1

WIN11_MAX_VRAM_GIB: float = 14.50
WIN11_MAX_RAM_GIB: float = 25.50

GRADE_GOLD = "GOLD"
GRADE_SILVER = "SILVER"
GRADE_REJECT = "REJECT"
GRADE_SKIPPED = "SKIPPED"
_VALID_GRADES = (GRADE_GOLD, GRADE_SILVER, GRADE_REJECT, GRADE_SKIPPED)

PLATFORM_WIN11 = "win11"
PLATFORM_LINUX_ROCM = "linux_rocm"
PLATFORM_UNKNOWN = "unknown"

_PLATFORM_LABELS: Dict[str, str] = {
    PLATFORM_WIN11: "Win11 (WDDM)",
    PLATFORM_LINUX_ROCM: "Linux (Native ROCm)",
}
_HTML_KLD_CLS: Dict[str, str] = {
    GRADE_GOLD: "badge-gold",
    GRADE_SILVER: "badge-silver",
    GRADE_REJECT: "badge-reject",
    GRADE_SKIPPED: "badge-muted",
}

_HTML_CSS = """\
:root{--bg:#0b1120;--card:#111827;--border:#1f2937;--text:#e5e7eb;--muted:#9ca3af;--gold-bg:#422006;--gold-fg:#facc15;--gold-bd:#854d0e;--silver-bg:#1e293b;--silver-fg:#cbd5e1;--silver-bd:#475569;--pass-bg:#052e16;--pass-fg:#4ade80;--pass-bd:#166534;--fail-bg:#450a0a;--fail-fg:#f87171;--fail-bd:#991b1b}
*{box-sizing:border-box}
body{margin:0;padding:24px;background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1320px;margin:0 auto}
header{margin-bottom:20px}
h1{margin:0 0 6px;font-size:22px;font-weight:700;color:#f8fafc}
h2{margin:0 0 12px;font-size:16px;font-weight:600;color:#f1f5f9}
.sub{color:var(--muted);font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;margin:16px 0 20px}
.kpi{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.kpi .lbl{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}
.kpi .val{font-size:20px;font-weight:700;margin-top:4px;color:#f8fafc}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px;margin-bottom:18px}
.card-fail{border-color:var(--fail-bd)}
.tbl-scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:8px 10px;border-bottom:1px solid var(--border);text-align:left;white-space:nowrap}
th{color:var(--muted);font-weight:600;font-size:12px;background:#0f172a}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;border:1px solid transparent}
.badge-gold{background:var(--gold-bg);color:var(--gold-fg);border-color:var(--gold-bd)}
.badge-silver{background:var(--silver-bg);color:var(--silver-fg);border-color:var(--silver-bd)}
.badge-pass{background:var(--pass-bg);color:var(--pass-fg);border-color:var(--pass-bd)}
.badge-reject{background:var(--fail-bg);color:var(--fail-fg);border-color:var(--fail-bd)}
.badge-muted{background:#1f2937;color:var(--muted);border-color:#374151}
.bar-wrap{display:inline-flex;align-items:center;gap:6px}
.bar-pct{font-variant-numeric:tabular-nums;font-size:12px;color:var(--text);min-width:42px;text-align:right}
.delta-pos{color:#4ade80;font-weight:600}
.delta-neg{color:#f87171;font-weight:600}
.muted{color:var(--muted)}
footer{margin-top:12px;color:var(--muted);font-size:12px;text-align:right}"""


@dataclass(frozen=True)
class NormalizedRun:
    """Normalized benchmark + KLD + roofline + 0-SSD record extracted from a Day-0 JSON."""

    run_id: str
    source_path: str
    platform: str
    generated_at: str
    model_name: str
    model_arch: str
    ctx_len: int
    weight_bpw: float
    active_params_b: float
    baseline_name: str
    verdict_status: str
    gate_passed: bool
    kld_status: str
    kld_grade: str
    kld_max: Optional[float]
    kld_gold_max: float
    kld_silver_max: float
    kld_gate_passed: bool
    decode_tok_s: float
    prefill_tok_s: float
    vram_achieved_bw_gb_s: float
    vram_peak_util_pct: float
    vram_sustained_util_pct: float
    ddr5_achieved_bw_gb_s: Optional[float]
    ddr5_peak_util_pct: Optional[float]
    wmma_achieved_tflops: float
    wmma_peak_util_pct: float
    wmma_212w_util_pct: float
    decode_regime: str
    yen_per_kwh: float
    gpu_tok_per_j: float
    sys_ac_tok_per_j: float
    gpu_yen_per_1m_out: float
    sys_ac_yen_per_1m_out: float
    zero_ssd_passed: bool
    wddm_passed: bool
    peak_vram_gib: Optional[float]
    max_vram_gib: float
    peak_ram_gib: Optional[float]
    max_ram_gib: float
    shared_vram_spill_mib: float
    ssd_read_mb_decode: float
    hard_page_faults: int
    pagefile_delta_pct: Optional[float]
    violations: Tuple[str, ...]
    failure_reasons: Tuple[str, ...]


@dataclass(frozen=True)
class OsComparisonDelta:
    """Win11 vs Native Linux ROCm delta for a matched (model_name, ctx_len) pair."""

    model_name: str
    ctx_len: int
    win11: NormalizedRun
    linux_rocm: NormalizedRun
    decode_delta_tok_s: float
    decode_delta_pct: Optional[float]
    prefill_delta_tok_s: float
    prefill_delta_pct: Optional[float]
    vram_bw_delta_gb_s: float
    vram_bw_util_delta_pct: float
    peak_vram_delta_gib: Optional[float]
    sys_tok_per_j_delta: float
    sys_yen_per_1m_delta: float
    kld_max_delta: Optional[float]


def _mapping(obj: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    val = obj.get(key)
    return val if isinstance(val, Mapping) else {}


def _as_str_tuple(val: Any) -> Tuple[str, ...]:
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return tuple(str(x) for x in val)
    return ()


def _as_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or val == "" or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _as_int(val: Any, default: int = 0) -> int:
    if val is None or val == "" or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return default


def _bounded_float(val: Any, default: float, *, strict_positive: bool = False) -> float:
    parsed = _as_float(val)
    if parsed is None or (parsed <= 0.0 if strict_positive else parsed < 0.0):
        return default
    return parsed


def _finite_diff(a: Optional[float], b: Optional[float], digits: int) -> Optional[float]:
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        return None
    return round(a - b, digits)


def _delta_and_pct(lin_val: float, win_val: float) -> Tuple[float, Optional[float]]:
    if not (math.isfinite(lin_val) and math.isfinite(win_val)):
        return 0.0, None
    delta = lin_val - win_val
    pct = (delta / win_val) * 100.0 if win_val > 0.0 else None
    return round(delta, 2), (round(pct, 2) if pct is not None else None)


def _extract_gib(wobs: Mapping[str, Any], meas: Mapping[str, Any], name: str) -> Optional[float]:
    gib = _as_float(wobs.get(f"peak_{name}_gib"))
    if gib is not None:
        return gib
    mib = _as_float(wobs.get(f"peak_{name}_mib"), _as_float(meas.get(f"peak_{name}_mib")))
    return mib / 1024.0 if mib is not None else None


def classify_kld_grade(
    kl_max: Optional[float],
    *,
    gold_max: float = KLD_GOLD_MAX,
    silver_max: float = KLD_SILVER_MAX,
    fallback_grade: Optional[str] = None,
) -> str:
    """Classify KL_max into GOLD (<=0.001), SILVER (<=0.005), REJECT (>0.005), or SKIPPED."""
    if kl_max is None or not math.isfinite(kl_max):
        if fallback_grade:
            g = fallback_grade.strip().upper()
            if g in _VALID_GRADES:
                return g
        return GRADE_SKIPPED
    if kl_max <= gold_max + 1e-12:
        return GRADE_GOLD
    if kl_max <= silver_max + 1e-12:
        return GRADE_SILVER
    return GRADE_REJECT


def normalize_platform(raw_hint: Optional[str], data: Mapping[str, Any], source_path: str) -> str:
    """Normalize OS/runtime platform to 'win11', 'linux_rocm', or 'unknown'."""
    env = _mapping(data, "environment")
    candidates: List[str] = [
        *([] if not raw_hint else [str(raw_hint)]),
        *(str(data[k]) for k in ("platform", "os", "runtime_os", "target_os") if data.get(k)),
        *(str(env[k]) for k in ("os", "platform", "runtime") if env.get(k)),
        *(str(v) for v in (_mapping(data, "wddm_compliance").get("probe_source"), _mapping(data, "power_telemetry").get("source")) if v),
        source_path,
    ]
    for cand in candidates:
        low = cand.lower()
        if any(tok in low for tok in ("linux", "rocm", "ubuntu", "native_linux")):
            return PLATFORM_LINUX_ROCM
        if any(tok in low for tok in ("win11", "windows", "win32", "wddm", "hwinfo", "adlx")):
            return PLATFORM_WIN11
    return PLATFORM_UNKNOWN


def _extract_kld_max(kld_gate: Mapping[str, Any]) -> Optional[float]:
    summary = _mapping(kld_gate, "summary")
    for key in ("kl_max", "worst_kl_max", "max_kl"):
        v = _as_float(summary.get(key))
        if v is not None:
            return v
    arms = kld_gate.get("arms")
    if isinstance(arms, Sequence) and not isinstance(arms, (str, bytes)):
        arm_vals = [
            v
            for arm in arms
            if isinstance(arm, Mapping)
            for v in (next((_as_float(arm.get(k)) for k in ("kl_max", "worst_kl", "max_kl") if _as_float(arm.get(k)) is not None), None),)
            if v is not None
        ]
        if arm_vals:
            return max(arm_vals)
    return _as_float(kld_gate.get("kl_max"))


def _extract_ddr5_bw_gb_s(data: Mapping[str, Any]) -> Optional[float]:
    roofline = _mapping(data, "roofline")
    base_keys = ("ddr5_achieved_bw_gb_s", "ddr5_bw_gb_s", "ram_bw_gb_s", "offload_bw_gb_s")
    for section_key in ("ddr5", "ram", "offload", "decode"):
        sec = _mapping(roofline, section_key)
        if not sec:
            continue
        keys = base_keys if section_key == "decode" else (*base_keys, "achieved_bw_gb_s")
        for k in keys:
            v = _as_float(sec.get(k))
            if v is not None:
                return v
    meas = _mapping(data, "measurement")
    for k in base_keys[1:]:
        v = _as_float(meas.get(k))
        if v is not None:
            return v
    return None


def parse_day0_report(
    data: Mapping[str, Any],
    *,
    source_path: str = "<memory>",
    platform_override: Optional[str] = None,
    baseline_name: str = DEFAULT_BASELINE_NAME,
) -> NormalizedRun:
    """Parse a Day-0 harness JSON dictionary into a NormalizedRun."""
    verdict = _mapping(data, "verdict")
    model = _mapping(data, "model")
    meas = _mapping(data, "measurement")
    kld = _mapping(data, "kld_gate")
    roof = _mapping(data, "roofline")
    roof_dec, roof_pf, roof_wk = _mapping(roof, "decode"), _mapping(roof, "prefill"), _mapping(roof, "model_workload")
    power = _mapping(data, "power_telemetry")
    peff = _mapping(power, "efficiency")
    wddm = _mapping(data, "wddm_compliance")
    wobs, wlim, wchk = _mapping(wddm, "observed"), _mapping(wddm, "limits"), _mapping(wddm, "checks")

    thresholds = _mapping(kld, "thresholds")
    gold_max = _bounded_float(thresholds.get("gold_max_kl"), KLD_GOLD_MAX)
    silver_max = _bounded_float(thresholds.get("silver_max_kl"), KLD_SILVER_MAX)
    kl_max = _extract_kld_max(kld)
    raw_kld_grade = str(kld.get("grade") or verdict.get("kld_grade") or GRADE_SKIPPED)
    kld_grade = classify_kld_grade(kl_max, gold_max=gold_max, silver_max=silver_max, fallback_grade=raw_kld_grade)
    kld_gate_passed = bool(kld.get("gate_passed", kld_grade != GRADE_REJECT))
    kld_status = str(kld.get("status") or ("SKIPPED" if kld_grade == GRADE_SKIPPED else "EVALUATED"))

    decode_tok_s = _as_float(roof_dec.get("measured_tok_s"), _as_float(meas.get("decode_tok_s"), 0.0)) or 0.0
    prefill_tok_s = _as_float(roof_pf.get("measured_tok_s"), _as_float(meas.get("prefill_tok_s"), 0.0)) or 0.0
    vram_bw = _as_float(roof_dec.get("achieved_bw_gb_s"), 0.0) or 0.0
    ddr5_bw = _extract_ddr5_bw_gb_s(data)
    ddr5_pct = ((ddr5_bw / DDR5_5600_PEAK_GB_S) * 100.0) if ddr5_bw is not None else None
    wmma_tflops = _as_float(roof_pf.get("achieved_tflops"), 0.0) or 0.0

    max_vram_gib = _bounded_float(wlim.get("max_vram_gib"), WIN11_MAX_VRAM_GIB, strict_positive=True)
    max_ram_gib = _bounded_float(wlim.get("max_ram_gib"), WIN11_MAX_RAM_GIB, strict_positive=True)
    peak_vram_gib = _extract_gib(wobs, meas, "vram")
    peak_ram_gib = _extract_gib(wobs, meas, "ram")

    shared_spill = _as_float(wobs.get("shared_vram_spill_mib"), 0.0) or 0.0
    ssd_read = _as_float(wobs.get("ssd_read_mb_decode"), 0.0) or 0.0
    hard_faults = _as_int(wobs.get("hard_page_faults"), 0)
    pf_delta = _as_float(wobs.get("pagefile_delta_pct"), 0.0)

    if "zero_ssd_compliant" in wchk:
        zero_ssd_ok = bool(wchk["zero_ssd_compliant"])
    else:
        zero_ssd_ok = (
            shared_spill <= 1e-6
            and ssd_read <= 1e-6
            and hard_faults <= 0
            and (pf_delta is None or pf_delta <= 0.5 + 1e-6)
        )

    vram_ok = peak_vram_gib is None or peak_vram_gib <= max_vram_gib + 1e-6
    ram_ok = peak_ram_gib is None or peak_ram_gib <= max_ram_gib + 1e-6
    wddm_passed = bool(wddm.get("passed", zero_ssd_ok and vram_ok and ram_ok))
    stem = Path(source_path).stem

    return NormalizedRun(
        run_id=str(data.get("run_id") or stem),
        source_path=source_path,
        platform=normalize_platform(platform_override, data, source_path),
        generated_at=str(data.get("generated_at") or ""),
        model_name=str(model.get("name") or roof_wk.get("name") or stem),
        model_arch=str(model.get("arch") or roof_wk.get("arch") or "generic"),
        ctx_len=_as_int(model.get("ctx_len", roof_wk.get("ctx_len")), 0),
        weight_bpw=_as_float(model.get("weight_bpw"), 0.0) or 0.0,
        active_params_b=_as_float(model.get("active_params_b"), 0.0) or 0.0,
        baseline_name=str(data.get("kld_baseline") or kld.get("baseline_name") or baseline_name),
        verdict_status=str(verdict.get("status") or ("PASS_GOLD" if kld_gate_passed and wddm_passed else "FAIL")),
        gate_passed=bool(verdict.get("gate_passed", kld_gate_passed and wddm_passed)),
        kld_status=kld_status,
        kld_grade=kld_grade,
        kld_max=kl_max,
        kld_gold_max=gold_max,
        kld_silver_max=silver_max,
        kld_gate_passed=kld_gate_passed,
        decode_tok_s=decode_tok_s,
        prefill_tok_s=prefill_tok_s,
        vram_achieved_bw_gb_s=round(vram_bw, 2),
        vram_peak_util_pct=round((vram_bw / RX7800XT_VRAM_PEAK_GB_S) * 100.0, 2),
        vram_sustained_util_pct=round((vram_bw / RX7800XT_VRAM_SUSTAINED_GB_S) * 100.0, 2),
        ddr5_achieved_bw_gb_s=round(ddr5_bw, 2) if ddr5_bw is not None else None,
        ddr5_peak_util_pct=round(ddr5_pct, 2) if ddr5_pct is not None else None,
        wmma_achieved_tflops=round(wmma_tflops, 2),
        wmma_peak_util_pct=round((wmma_tflops / RX7800XT_FP16_WMMA_PEAK_TFLOPS) * 100.0, 2),
        wmma_212w_util_pct=round((wmma_tflops / RX7800XT_FP16_WMMA_212W_TFLOPS) * 100.0, 2),
        decode_regime=str(roof_wk.get("decode_regime") or "memory_bandwidth_bound"),
        yen_per_kwh=_bounded_float(power.get("yen_per_kwh"), 31.0),
        gpu_tok_per_j=_as_float(peff.get("gpu_tok_per_j"), 0.0) or 0.0,
        sys_ac_tok_per_j=_as_float(peff.get("sys_ac_tok_per_j"), 0.0) or 0.0,
        gpu_yen_per_1m_out=_as_float(peff.get("gpu_yen_per_1m_out_tok"), 0.0) or 0.0,
        sys_ac_yen_per_1m_out=_as_float(peff.get("sys_ac_yen_per_1m_out_tok"), 0.0) or 0.0,
        zero_ssd_passed=zero_ssd_ok,
        wddm_passed=wddm_passed,
        peak_vram_gib=round(peak_vram_gib, 3) if peak_vram_gib is not None else None,
        max_vram_gib=max_vram_gib,
        peak_ram_gib=round(peak_ram_gib, 3) if peak_ram_gib is not None else None,
        max_ram_gib=max_ram_gib,
        shared_vram_spill_mib=round(shared_spill, 3),
        ssd_read_mb_decode=round(ssd_read, 3),
        hard_page_faults=hard_faults,
        pagefile_delta_pct=round(pf_delta, 3) if pf_delta is not None else None,
        violations=_as_str_tuple(wddm.get("violations")),
        failure_reasons=_as_str_tuple(verdict.get("failure_reasons")),
    )


def load_day0_json_file(
    path: Path,
    *,
    platform_override: Optional[str] = None,
    baseline_name: str = DEFAULT_BASELINE_NAME,
) -> List[NormalizedRun]:
    """Load one Day-0 harness JSON file (single dict or list/bundle of runs)."""
    raw = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    if isinstance(raw, Mapping) and not isinstance(raw.get("runs"), list):
        return [parse_day0_report(raw, source_path=path.name, platform_override=platform_override, baseline_name=baseline_name)]
    items = raw["runs"] if isinstance(raw, Mapping) else (raw if isinstance(raw, list) else None)
    if items is None:
        raise ValueError(f"Unsupported JSON root in {path}: expected object or array")
    return [
        parse_day0_report(item, source_path=f"{path.name}#{idx}", platform_override=platform_override, baseline_name=baseline_name)
        for idx, item in enumerate(items)
        if isinstance(item, Mapping)
    ]


def compute_os_deltas(runs: Sequence[NormalizedRun]) -> List[OsComparisonDelta]:
    """Pair Win11 and Native Linux ROCm runs by (model_name, ctx_len) and compute deltas."""
    by_plat: Dict[str, Dict[Tuple[str, int], NormalizedRun]] = {PLATFORM_WIN11: {}, PLATFORM_LINUX_ROCM: {}}
    for run in runs:
        if run.platform in by_plat:
            by_plat[run.platform].setdefault((run.model_name, run.ctx_len), run)

    win_map, lin_map = by_plat[PLATFORM_WIN11], by_plat[PLATFORM_LINUX_ROCM]
    deltas: List[OsComparisonDelta] = []
    for key in sorted(win_map.keys() & lin_map.keys()):
        w, l = win_map[key], lin_map[key]
        dec_delta, dec_pct = _delta_and_pct(l.decode_tok_s, w.decode_tok_s)
        pf_delta, pf_pct = _delta_and_pct(l.prefill_tok_s, w.prefill_tok_s)
        deltas.append(
            OsComparisonDelta(
                model_name=key[0],
                ctx_len=key[1],
                win11=w,
                linux_rocm=l,
                decode_delta_tok_s=dec_delta,
                decode_delta_pct=dec_pct,
                prefill_delta_tok_s=pf_delta,
                prefill_delta_pct=pf_pct,
                vram_bw_delta_gb_s=_finite_diff(l.vram_achieved_bw_gb_s, w.vram_achieved_bw_gb_s, 2) or 0.0,
                vram_bw_util_delta_pct=_finite_diff(l.vram_peak_util_pct, w.vram_peak_util_pct, 2) or 0.0,
                peak_vram_delta_gib=_finite_diff(l.peak_vram_gib, w.peak_vram_gib, 3),
                sys_tok_per_j_delta=_finite_diff(l.sys_ac_tok_per_j, w.sys_ac_tok_per_j, 4) or 0.0,
                sys_yen_per_1m_delta=_finite_diff(l.sys_ac_yen_per_1m_out, w.sys_ac_yen_per_1m_out, 2) or 0.0,
                kld_max_delta=_finite_diff(l.kld_max, w.kld_max, 6),
            )
        )
    return deltas


def _fmt_kld(kl: Optional[float]) -> str:
    return f"{kl:.6f}" if (kl is not None and math.isfinite(kl)) else "N/A"


def _fmt_signed(val: Optional[float], suffix: str = "", digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{'+' if val > 0 else ''}{val:.{digits}f}{suffix}"


def _fmt_ratio(val: Optional[float], limit: float) -> str:
    return f"{val:.3f} / {limit:.2f}" if val is not None else "N/A"


def _platform_label(platform: str) -> str:
    return _PLATFORM_LABELS.get(platform, "Unspecified")


def _kld_threshold_expr(run: NormalizedRun, *, html_entities: bool = False) -> Optional[str]:
    le, gt = ("&le;", "&gt;") if html_entities else ("<=", ">")
    if run.kld_grade == GRADE_GOLD:
        return f"{le} {run.kld_gold_max:g}"
    if run.kld_grade == GRADE_SILVER:
        return f"{le} {run.kld_silver_max:g}"
    if run.kld_grade == GRADE_REJECT:
        return f"{gt} {run.kld_silver_max:g}"
    return None


def _kld_md_badge(run: NormalizedRun) -> str:
    expr = _kld_threshold_expr(run)
    if expr is None:
        return f"SKIPPED (vs `{run.baseline_name}`)"
    return f"**{run.kld_grade}** (`{expr}` vs `{run.baseline_name}`)"


def _html_kld_badge(run: NormalizedRun) -> str:
    cls = _HTML_KLD_CLS.get(run.kld_grade, "badge-muted")
    detail = _kld_threshold_expr(run, html_entities=True) or "skipped"
    return f'<span class="badge {cls}">{html.escape(run.kld_grade)} ({detail} vs {html.escape(run.baseline_name)})</span>'


def _html_pass_badge(passed: bool, pass_label: str = "PASS", fail_label: str = "FAIL") -> str:
    return f'<span class="badge {"badge-pass" if passed else "badge-reject"}">{html.escape(pass_label if passed else fail_label)}</span>'


def _svg_bar(pct: Optional[float], color: str) -> str:
    if pct is None or not math.isfinite(pct):
        return '<span class="muted">N/A</span>'
    clamped = max(0.0, min(100.0, pct))
    return (
        f'<div class="bar-wrap" title="{pct:.1f}%">'
        f'<svg width="96" height="10" viewBox="0 0 96 10" role="img" aria-label="{pct:.1f}%">'
        f'<rect x="0" y="0" width="96" height="10" rx="5" fill="#1e293b"/>'
        f'<rect x="0" y="0" width="{clamped * 0.96:.1f}" height="10" rx="5" fill="{color}"/></svg>'
        f'<span class="bar-pct">{pct:.1f}%</span></div>'
    )


def _summarize_runs(runs: Sequence[NormalizedRun]) -> Tuple[int, int, int, int, int, List[Tuple[str, str]]]:
    n_pass = sum(r.gate_passed for r in runs)
    n_gold = sum(r.kld_grade == GRADE_GOLD for r in runs)
    n_silver = sum(r.kld_grade == GRADE_SILVER for r in runs)
    n_reject = sum(r.kld_grade == GRADE_REJECT for r in runs)
    n_zero_ssd = sum(r.zero_ssd_passed and r.wddm_passed for r in runs)
    all_failures = [(r.run_id, reason) for r in runs for reason in (r.failure_reasons or r.violations)]
    return n_pass, n_gold, n_silver, n_reject, n_zero_ssd, all_failures


def _md_table(heading: str, headers: Sequence[str], aligns: Sequence[str], rows: Iterable[Sequence[str]]) -> List[str]:
    out = ["", heading, "", f"| {' | '.join(headers)} |", f"|{'|'.join(aligns)}|"]
    out.extend(f"| {' | '.join(row)} |" for row in rows)
    return out


def _html_table_card(heading_html: str, cols: Sequence[Tuple[str, bool]], rows: Sequence[str]) -> str:
    thead = "".join((f'<th class="num">{label}</th>' if is_num else f"<th>{label}</th>") for label, is_num in cols)
    return (
        f'<section class="card"><h2>{heading_html}</h2><div class="tbl-scroll">'
        f'<table><thead><tr>{thead}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>'
    )


def render_markdown_report(
    runs: Sequence[NormalizedRun],
    *,
    title: str = DEFAULT_TITLE,
    deltas: Optional[Sequence[OsComparisonDelta]] = None,
) -> str:
    """Render a clean GitHub-flavored Markdown benchmark & KLD regression report."""
    if not runs:
        raise ValueError("Cannot render report with zero runs")

    os_deltas = list(deltas) if deltas is not None else compute_os_deltas(runs)
    n_pass, n_gold, n_silver, n_reject, n_zero_ssd, all_failures = _summarize_runs(runs)
    code_or_na = lambda s: f"`{s}`" if s != "N/A" else "N/A"

    lines: List[str] = [
        f"# {title}",
        "",
        f"- **Hardware Ceilings**: VRAM `{RX7800XT_VRAM_PEAK_GB_S:.1f} GB/s` (sustained `{RX7800XT_VRAM_SUSTAINED_GB_S:.1f} GB/s`) | "
        f"DDR5-5600 `{DDR5_5600_PEAK_GB_S:.1f} GB/s` | FP16 WMMA `{RX7800XT_FP16_WMMA_PEAK_TFLOPS:.1f} TFLOPS` (`{RX7800XT_FP16_WMMA_212W_TFLOPS:.1f}` @ 212W)",
        f"- **KLD Gate (vs `{runs[0].baseline_name}`)**: `GOLD <= {KLD_GOLD_MAX:g}` | `SILVER <= {KLD_SILVER_MAX:g}` | `REJECT > {KLD_SILVER_MAX:g}`",
        f"- **Summary**: `{len(runs)}` runs | Gate PASS `{n_pass}/{len(runs)}` | KLD GOLD `{n_gold}`, SILVER `{n_silver}`, REJECT `{n_reject}` | 0-SSD PASS `{n_zero_ssd}/{len(runs)}`",
    ]
    lines.extend(_md_table(
        "## 1. Benchmark, KLD Gate & 0-SSD Summary",
        ("Run", "Platform", "Model", "Ctx", "KLD Badge (vs `base_w9`)", "`KL_max`", "Decode (`tok/s`)", "Prefill (`tok/s`)", "0-SSD / WDDM", "Verdict"),
        ("---", "---", "---", "---:", "---", "---:", "---:", "---:", ":---:", ":---:"),
        (
            (
                f"`{r.run_id}`", _platform_label(r.platform), r.model_name, f"`{r.ctx_len}`",
                _kld_md_badge(r), f"`{_fmt_kld(r.kld_max)}`", f"`{r.decode_tok_s:.2f}`", f"`{r.prefill_tok_s:.1f}`",
                "**PASS**" if (r.zero_ssd_passed and r.wddm_passed) else "**FAIL**", f"**{r.verdict_status}**",
            )
            for r in runs
        ),
    ))
    lines.extend(_md_table(
        "## 2. RX 7800 XT Roofline Efficiency (`624 GB/s` VRAM / `55 GB/s` DDR5-5600 / `74.6 TFLOPS`)",
        ("Run", "Platform", "VRAM BW (`GB/s`)", "VRAM Eff (`% of 624 GB/s`)", "DDR5-5600 BW (`GB/s`)", "DDR5 Eff (`% of 55 GB/s`)", "FP16 WMMA (`TFLOPS`)", "WMMA Eff (`% of 74.6 TFLOPS`)", "Sys `tok/J`", "`JPY / 1M out`"),
        ("---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"),
        (
            (
                f"`{r.run_id}`", _platform_label(r.platform), f"`{r.vram_achieved_bw_gb_s:.2f}`", f"`{r.vram_peak_util_pct:.1f}%`",
                f"`{r.ddr5_achieved_bw_gb_s:.2f}`" if r.ddr5_achieved_bw_gb_s is not None else "N/A",
                f"`{r.ddr5_peak_util_pct:.1f}%`" if r.ddr5_peak_util_pct is not None else "N/A",
                f"`{r.wmma_achieved_tflops:.2f}`", f"`{r.wmma_peak_util_pct:.1f}%`",
                f"`{r.sys_ac_tok_per_j:.3f}`", f"`{r.sys_ac_yen_per_1m_out:.2f}`",
            )
            for r in runs
        ),
    ))
    lines.extend(_md_table(
        "## 3. 0-SSD & WDDM Memory Invariants (`<= 14.50 GiB` VRAM / `<= 25.50 GiB` RAM)",
        ("Run", "Platform", "Peak VRAM (`GiB`)", "Peak RAM (`GiB`)", "Shared Spill (`MiB`)", "SSD Decode Read (`MB`)", "Hard Page Faults", "Pagefile Delta (`%`)", "0-SSD Status"),
        ("---", "---", "---:", "---:", "---:", "---:", "---:", "---:", ":---:"),
        (
            (
                f"`{r.run_id}`", _platform_label(r.platform),
                code_or_na(_fmt_ratio(r.peak_vram_gib, r.max_vram_gib)),
                code_or_na(_fmt_ratio(r.peak_ram_gib, r.max_ram_gib)),
                f"`{r.shared_vram_spill_mib:.2f}`", f"`{r.ssd_read_mb_decode:.2f}`", f"`{r.hard_page_faults}`",
                f"`{r.pagefile_delta_pct:.3f}%`" if r.pagefile_delta_pct is not None else "N/A",
                "**PASS**" if (r.zero_ssd_passed and r.wddm_passed) else "**FAIL**",
            )
            for r in runs
        ),
    ))
    if os_deltas:
        lines.extend(_md_table(
            "## 4. Win11 vs Native Linux ROCm Deltas (Linux ROCm - Win11)",
            ("Model", "Ctx", "Decode Delta (`tok/s`, `%`)", "Prefill Delta (`tok/s`, `%`)", "VRAM BW Delta (`GB/s`, `pp`)", "Peak VRAM Delta (`GiB`)", "Sys `tok/J` Delta", "`JPY / 1M` Delta", "`KL_max` Delta"),
            ("---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"),
            (
                (
                    d.model_name, f"`{d.ctx_len}`",
                    f"`{_fmt_signed(d.decode_delta_tok_s)}` (`{_fmt_signed(d.decode_delta_pct, '%', 1)}`)",
                    f"`{_fmt_signed(d.prefill_delta_tok_s, '', 1)}` (`{_fmt_signed(d.prefill_delta_pct, '%', 1)}`)",
                    f"`{_fmt_signed(d.vram_bw_delta_gb_s)}` (`{_fmt_signed(d.vram_bw_util_delta_pct, 'pp', 1)}`)",
                    code_or_na(_fmt_signed(d.peak_vram_delta_gib, " GiB", 3)),
                    f"`{_fmt_signed(d.sys_tok_per_j_delta, '', 4)}`",
                    f"`{_fmt_signed(d.sys_yen_per_1m_delta, ' JPY', 2)}`",
                    code_or_na(_fmt_signed(d.kld_max_delta, "", 6)),
                )
                for d in os_deltas
            ),
        ))
    if all_failures:
        lines.extend(["", "## Violations & Failure Reasons", *(f"- `{rid}`: `{reason}`" for rid, reason in all_failures)])
    return "\n".join(lines) + "\n"


def render_html_report(
    runs: Sequence[NormalizedRun],
    *,
    title: str = DEFAULT_TITLE,
    deltas: Optional[Sequence[OsComparisonDelta]] = None,
) -> str:
    """Render a self-contained static HTML dashboard report (zero JS, zero external assets)."""
    if not runs:
        raise ValueError("Cannot render HTML report with zero runs")

    os_deltas = list(deltas) if deltas is not None else compute_os_deltas(runs)
    n_pass, n_gold, n_silver, n_reject, n_zero_ssd, all_failures = _summarize_runs(runs)
    gen_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    esc = html.escape

    summary_rows, roofline_rows, ssd_rows = [], [], []
    for r in runs:
        ssd_ok = r.zero_ssd_passed and r.wddm_passed
        lead = f"<td><code>{esc(r.run_id)}</code></td><td>{esc(_platform_label(r.platform))}</td>"
        summary_rows.append(
            f"<tr>{lead}<td>{esc(r.model_name)}</td><td class=\"num\">{r.ctx_len:,}</td>"
            f"<td>{_html_kld_badge(r)}</td><td class=\"num\"><code>{esc(_fmt_kld(r.kld_max))}</code></td>"
            f"<td class=\"num\">{r.decode_tok_s:.2f}</td><td class=\"num\">{r.prefill_tok_s:.1f}</td>"
            f"<td>{_html_pass_badge(ssd_ok, '0-SSD PASS', '0-SSD FAIL')}</td>"
            f"<td>{_html_pass_badge(r.gate_passed, r.verdict_status, r.verdict_status)}</td></tr>"
        )
        ddr5_cell = f"{r.ddr5_achieved_bw_gb_s:.2f}" if r.ddr5_achieved_bw_gb_s is not None else "N/A"
        roofline_rows.append(
            f"<tr>{lead}<td class=\"num\">{r.vram_achieved_bw_gb_s:.2f}</td><td>{_svg_bar(r.vram_peak_util_pct, '#38bdf8')}</td>"
            f"<td class=\"num\">{ddr5_cell}</td><td>{_svg_bar(r.ddr5_peak_util_pct, '#a78bfa')}</td>"
            f"<td class=\"num\">{r.wmma_achieved_tflops:.2f}</td><td>{_svg_bar(r.wmma_peak_util_pct, '#34d399')}</td>"
            f"<td class=\"num\">{r.sys_ac_tok_per_j:.3f}</td><td class=\"num\">{r.sys_ac_yen_per_1m_out:.2f}</td></tr>"
        )
        pf_s = f"{r.pagefile_delta_pct:.3f}%" if r.pagefile_delta_pct is not None else "N/A"
        ssd_rows.append(
            f"<tr>{lead}<td class=\"num\">{_fmt_ratio(r.peak_vram_gib, r.max_vram_gib)}</td>"
            f"<td class=\"num\">{_fmt_ratio(r.peak_ram_gib, r.max_ram_gib)}</td>"
            f"<td class=\"num\">{r.shared_vram_spill_mib:.2f}</td><td class=\"num\">{r.ssd_read_mb_decode:.2f}</td>"
            f"<td class=\"num\">{r.hard_page_faults}</td><td class=\"num\">{pf_s}</td>"
            f"<td>{_html_pass_badge(ssd_ok, '0-SSD PASS', '0-SSD FAIL')}</td></tr>"
        )

    cards = [
        _html_table_card(
            "1. Benchmark, KLD Gate &amp; 0-SSD Summary",
            (("Run", False), ("Platform", False), ("Model", False), ("Ctx", True), ("KLD Badge (vs base_w9)", False),
             ("KL_max", True), ("Decode (tok/s)", True), ("Prefill (tok/s)", True), ("0-SSD / WDDM", False), ("Verdict", False)),
            summary_rows,
        ),
        _html_table_card(
            "2. RX 7800 XT Roofline Efficiency (624 GB/s VRAM / 55 GB/s DDR5-5600 / 74.6 TFLOPS)",
            (("Run", False), ("Platform", False), ("VRAM BW (GB/s)", True), ("VRAM Eff (624 GB/s)", False),
             ("DDR5-5600 (GB/s)", True), ("DDR5 Eff (55 GB/s)", False), ("WMMA (TFLOPS)", True),
             ("WMMA Eff (74.6 TFLOPS)", False), ("Sys tok/J", True), ("JPY / 1M out", True)),
            roofline_rows,
        ),
        _html_table_card(
            "3. 0-SSD &amp; WDDM Memory Invariants (&le; 14.50 GiB VRAM / &le; 25.50 GiB RAM)",
            (("Run", False), ("Platform", False), ("Peak VRAM (GiB)", True), ("Peak RAM (GiB)", True),
             ("Shared Spill (MiB)", True), ("SSD Decode Read (MB)", True), ("Hard Faults", True),
             ("Pagefile Delta", True), ("0-SSD Status", False)),
            ssd_rows,
        ),
    ]
    if os_deltas:
        delta_rows = [
            f"<tr><td>{esc(d.model_name)}</td><td class=\"num\">{d.ctx_len:,}</td>"
            f"<td class=\"num {'delta-pos' if d.decode_delta_tok_s >= 0 else 'delta-neg'}\">{esc(_fmt_signed(d.decode_delta_tok_s))} ({esc(_fmt_signed(d.decode_delta_pct, '%', 1))})</td>"
            f"<td class=\"num {'delta-pos' if d.prefill_delta_tok_s >= 0 else 'delta-neg'}\">{esc(_fmt_signed(d.prefill_delta_tok_s, '', 1))} ({esc(_fmt_signed(d.prefill_delta_pct, '%', 1))})</td>"
            f"<td class=\"num\">{esc(_fmt_signed(d.vram_bw_delta_gb_s))} ({esc(_fmt_signed(d.vram_bw_util_delta_pct, 'pp', 1))})</td>"
            f"<td class=\"num\">{esc(_fmt_signed(d.peak_vram_delta_gib, ' GiB', 3))}</td>"
            f"<td class=\"num\">{esc(_fmt_signed(d.sys_tok_per_j_delta, '', 4))}</td>"
            f"<td class=\"num {'delta-pos' if d.sys_yen_per_1m_delta <= 0 else 'delta-neg'}\">{esc(_fmt_signed(d.sys_yen_per_1m_delta, ' JPY', 2))}</td>"
            f"<td class=\"num\"><code>{esc(_fmt_signed(d.kld_max_delta, '', 6))}</code></td></tr>"
            for d in os_deltas
        ]
        cards.append(_html_table_card(
            "4. Win11 vs Native Linux ROCm Deltas (Linux ROCm &minus; Win11)",
            (("Model", False), ("Ctx", True), ("Decode Delta (tok/s)", True), ("Prefill Delta (tok/s)", True),
             ("VRAM BW Delta (GB/s)", True), ("Peak VRAM Delta", True), ("Sys tok/J Delta", True),
             ("JPY / 1M Delta", True), ("KL_max Delta", True)),
            delta_rows,
        ))
    if all_failures:
        items = "".join(f"<li><code>{esc(rid)}</code>: <code>{esc(reason)}</code></li>" for rid, reason in all_failures)
        cards.append(f'<section class="card card-fail"><h2>Violations &amp; Failure Reasons</h2><ul>{items}</ul></section>')

    kpis = "".join(
        f'<div class="kpi"><div class="lbl">{lbl}</div><div class="val">{val}</div></div>'
        for lbl, val in (
            ("Runs Evaluated", f"{len(runs)}"),
            ("Gate PASS", f"{n_pass} / {len(runs)}"),
            ("KLD Gold / Silver / Reject", f"{n_gold} / {n_silver} / {n_reject}"),
            ("0-SSD Compliant", f"{n_zero_ssd} / {len(runs)}"),
            ("Win11 vs Linux Pairs", f"{len(os_deltas)}"),
        )
    )
    return (
        f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{esc(title)}</title>\n<style>\n{_HTML_CSS}\n</style>\n</head>\n<body>\n"
        f'<div class="wrap">\n  <header>\n    <h1>{esc(title)}</h1>\n    <div class="sub">'
        f"RX 7800 XT (gfx1101) Ceilings: VRAM {RX7800XT_VRAM_PEAK_GB_S:.1f} GB/s ({RX7800XT_VRAM_SUSTAINED_GB_S:.1f} sustained) &bull; "
        f"DDR5-5600 {DDR5_5600_PEAK_GB_S:.1f} GB/s &bull; FP16 WMMA {RX7800XT_FP16_WMMA_PEAK_TFLOPS:.1f} TFLOPS &bull; "
        f"KLD Gate vs {esc(runs[0].baseline_name)}: GOLD &le; {KLD_GOLD_MAX:g}, SILVER &le; {KLD_SILVER_MAX:g}"
        f'</div>\n  </header>\n  <section class="kpis">{kpis}</section>\n  '
        f'{"".join(cards)}\n  '
        f"<footer>Generated by rx7800xt_bench_report_generator.py v{GENERATOR_VERSION} &bull; {gen_ts}</footer>\n"
        f"</div>\n</body>\n</html>\n"
    )


def _atomic_write_text(dest: Path, content: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp", delete=False
        ) as fh:
            tmp_path = fh.name
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _expand_inputs(paths: Sequence[Path]) -> List[Path]:
    return [sub for p in paths for sub in (sorted(p.glob("*.json")) if p.is_dir() else (p,))]


def run_self_test() -> int:
    """Run offline self-test verifying Markdown & static HTML generation + Win11/Linux deltas."""
    sample_win11 = {
        "schema_version": "1.0.0",
        "run_id": "qwen4_35b_win11",
        "platform": "win11",
        "model": {"name": "Qwen4-35B-A3B (IQ3_XXS + k8v4)", "arch": "hybrid_gdn_moe", "ctx_len": 262144, "weight_bpw": 3.06, "active_params_b": 3.0},
        "measurement": {"decode_tok_s": 148.5, "prefill_tok_s": 5400.0, "tokens_out": 512, "ddr5_bw_gb_s": 38.5},
        "verdict": {"status": "PASS_GOLD", "gate_passed": True, "kld_grade": "GOLD", "wddm_compliant": True, "failure_reasons": []},
        "kld_gate": {"status": "EVALUATED", "grade": "GOLD", "gate_passed": True, "thresholds": {"gold_max_kl": 0.001, "silver_max_kl": 0.005}, "summary": {"kl_max": 0.00042}},
        "roofline": {
            "decode": {"measured_tok_s": 148.5, "achieved_bw_gb_s": 341.28, "peak_bw_util_pct": 54.69, "sustained_bw_util_pct": 66.92},
            "prefill": {"measured_tok_s": 5400.0, "achieved_tflops": 30.83, "peak_tflops_util_pct": 41.33, "sustained_212w_util_pct": 45.95},
            "model_workload": {"decode_regime": "memory_bandwidth_bound"},
        },
        "power_telemetry": {"source": "hwinfo64_sm2_live", "yen_per_kwh": 31.0, "efficiency": {"gpu_tok_per_j": 0.70, "sys_ac_tok_per_j": 0.46, "gpu_yen_per_1m_out_tok": 12.3, "sys_ac_yen_per_1m_out_tok": 18.7}},
        "wddm_compliance": {
            "passed": True,
            "limits": {"max_vram_gib": 14.5, "max_ram_gib": 25.5},
            "observed": {"peak_vram_gib": 13.85, "peak_ram_gib": 19.2, "shared_vram_spill_mib": 0.0, "ssd_read_mb_decode": 0.0, "hard_page_faults": 0, "pagefile_delta_pct": 0.1},
            "checks": {"zero_ssd_compliant": True},
            "violations": [],
        },
    }
    sample_linux = json.loads(json.dumps(sample_win11))
    sample_linux.update({"run_id": "qwen4_35b_linux_rocm", "platform": "linux_rocm"})
    sample_linux["measurement"].update({"decode_tok_s": 162.0, "prefill_tok_s": 5850.0})
    sample_linux["roofline"]["decode"].update({"measured_tok_s": 162.0, "achieved_bw_gb_s": 372.31})
    sample_linux["roofline"]["prefill"].update({"measured_tok_s": 5850.0, "achieved_tflops": 33.40})
    sample_linux["power_telemetry"]["efficiency"].update({"sys_ac_tok_per_j": 0.51, "sys_ac_yen_per_1m_out_tok": 16.9})
    sample_linux["wddm_compliance"]["observed"]["peak_vram_gib"] = 13.60

    with tempfile.TemporaryDirectory(prefix="rx7800xt_report_selftest_") as tmp:
        root = Path(tmp)
        w_path, l_path, out_md, out_html = root / "win11.json", root / "linux_rocm.json", root / "report.md", root / "report.html"
        w_path.write_text(json.dumps(sample_win11), encoding="utf-8")
        l_path.write_text(json.dumps(sample_linux), encoding="utf-8")
        rc = main(["--win11", str(w_path), "--linux", str(l_path), "--out-md", str(out_md), "--out-html", str(out_html), "--quiet"])
        assert rc == 0, f"Expected rc=0, got {rc}"
        md_txt, html_txt = out_md.read_text(encoding="utf-8"), out_html.read_text(encoding="utf-8")
        assert all(tok in md_txt for tok in ("GOLD", "base_w9", "624 GB/s", "55 GB/s", "74.6 TFLOPS", "Win11 vs Native Linux ROCm"))
        assert "<!DOCTYPE html>" in html_txt and "<script" not in html_txt.lower()
    print("[self-test] PASS: rx7800xt_bench_report_generator verified (Markdown + Static HTML + Win11/Linux deltas).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rx7800xt_bench_report_generator.py",
        description="Generate static HTML and Markdown KLD/Roofline/0-SSD regression reports from Day-0 harness JSON summaries.",
    )
    p.add_argument("--self-test", action="store_true", help="Run built-in self-test and exit.")
    p.add_argument("--input", "-i", action="append", type=Path, default=[], help="Day-0 JSON file or directory of JSON files.")
    p.add_argument("--win11", action="append", type=Path, default=[], help="Day-0 JSON file(s) tagged explicitly as Win11.")
    p.add_argument("--linux", action="append", type=Path, default=[], help="Day-0 JSON file(s) tagged explicitly as Native Linux ROCm.")
    p.add_argument("--baseline", type=str, default=DEFAULT_BASELINE_NAME, help="Fixed KLD baseline label (default: base_w9).")
    p.add_argument("--title", type=str, default=DEFAULT_TITLE)
    p.add_argument("--out-md", type=Path, help="Output Markdown report path.")
    p.add_argument("--out-html", type=Path, help="Output self-contained static HTML report path.")
    p.add_argument("--fail-on-reject", action="store_true", help="Exit 1 if any ingested run failed gate or 0-SSD check.")
    p.add_argument("--quiet", action="store_true", help="Suppress stdout Markdown output.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    runs: List[NormalizedRun] = []
    try:
        for paths, plat in ((args.input, None), (args.win11, PLATFORM_WIN11), (args.linux, PLATFORM_LINUX_ROCM)):
            for p in _expand_inputs(paths):
                runs.extend(load_day0_json_file(p, platform_override=plat, baseline_name=args.baseline))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not runs:
        parser.error("Provide at least one Day-0 JSON via --input, --win11, or --linux.")

    deltas = compute_os_deltas(runs)
    if args.out_md is not None or not args.quiet:
        md_text = render_markdown_report(runs, title=args.title, deltas=deltas)
        if args.out_md is not None:
            _atomic_write_text(args.out_md, md_text)
        if not args.quiet:
            sys.stdout.write(md_text)

    if args.out_html is not None:
        _atomic_write_text(args.out_html, render_html_report(runs, title=args.title, deltas=deltas))

    if args.fail_on_reject and any(not (r.gate_passed and r.zero_ssd_passed and r.wddm_passed) for r in runs):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
