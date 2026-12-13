#!/usr/bin/env python3
"""Static HTML & Markdown Benchmark / KLD Regression Report Generator for Strata (RX 7800 XT).

Ingests one or more JSON summary files produced by `tools/day0_universal_eval_harness.py`
and emits:
  1. Clean GitHub-flavored Markdown reports (`.md`)
  2. Self-contained static HTML reports (`.html`, zero external CSS/JS/CDN dependencies)

Highlights:
  - Fixed-baseline KLD badges vs `base_w9`:
      GOLD   (KL_max <= 0.001)
      SILVER (0.001 < KL_max <= 0.005)
      REJECT (KL_max > 0.005)
  - RX 7800 XT (gfx1101) Roofline Efficiency:
      VRAM GDDR6 Peak:  624.0 GB/s (510.0 GB/s sustained)
      DDR5-5600 Peak:    55.0 GB/s (CPU/MoE offload ceiling)
      FP16 WMMA Peak:    74.6 TFLOPS (67.1 TFLOPS @ 212W)
  - Win11 WDDM 0-SSD Compliance PASS/FAIL status (<=14.50 GiB VRAM, <=25.50 GiB RAM,
      0 MiB shared VRAM spill, 0 MB decode SSD read, 0 hard page faults, <=0.5% pagefile delta)
  - Win11 vs Native Linux ROCm delta comparison table

Pure Python 3.10+ standard library only.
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants (RX 7800 XT gfx1101 + DDR5-5600 + Fixed-Baseline KLD Gate)
# ---------------------------------------------------------------------------

GENERATOR_VERSION = "1.0.0"
DEFAULT_BASELINE_NAME = "base_w9"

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

PLATFORM_WIN11 = "win11"
PLATFORM_LINUX_ROCM = "linux_rocm"
PLATFORM_UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Normalized Run Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizedRun:
    """Normalized benchmark + KLD + roofline + 0-SSD record extracted from a Day-0 JSON."""

    run_id: str
    source_path: str
    platform: str                          # "win11" | "linux_rocm" | "unknown"
    generated_at: str
    model_name: str
    model_arch: str
    ctx_len: int
    weight_bpw: float
    active_params_b: float
    baseline_name: str

    # Verdict & KLD
    verdict_status: str
    gate_passed: bool
    kld_status: str
    kld_grade: str
    kld_max: Optional[float]
    kld_gold_max: float
    kld_silver_max: float
    kld_gate_passed: bool

    # Roofline (624 GB/s VRAM, 55 GB/s DDR5-5600, 74.6 TFLOPS FP16 WMMA)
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

    # Power telemetry (31 JPY/kWh)
    yen_per_kwh: float
    gpu_tok_per_j: float
    sys_ac_tok_per_j: float
    gpu_yen_per_1m_out: float
    sys_ac_yen_per_1m_out: float

    # 0-SSD & WDDM Compliance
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


# ---------------------------------------------------------------------------
# Helpers & Classification
# ---------------------------------------------------------------------------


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
            if g in (GRADE_GOLD, GRADE_SILVER, GRADE_REJECT, GRADE_SKIPPED):
                return g
        return GRADE_SKIPPED
    if kl_max <= gold_max + 1e-12:
        return GRADE_GOLD
    if kl_max <= silver_max + 1e-12:
        return GRADE_SILVER
    return GRADE_REJECT


def normalize_platform(raw_hint: Optional[str], data: Mapping[str, Any], source_path: str) -> str:
    """Normalize OS/runtime platform to 'win11', 'linux_rocm', or 'unknown'."""
    candidates: List[str] = []
    if raw_hint:
        candidates.append(str(raw_hint))
    for key in ("platform", "os", "runtime_os", "target_os"):
        if data.get(key):
            candidates.append(str(data[key]))
    env = data.get("environment")
    if isinstance(env, Mapping):
        for key in ("os", "platform", "runtime"):
            if env.get(key):
                candidates.append(str(env[key]))
    wddm = data.get("wddm_compliance")
    if isinstance(wddm, Mapping) and wddm.get("probe_source"):
        candidates.append(str(wddm["probe_source"]))
    power = data.get("power_telemetry")
    if isinstance(power, Mapping) and power.get("source"):
        candidates.append(str(power["source"]))
    candidates.append(source_path)

    for cand in candidates:
        low = cand.lower()
        if any(tok in low for tok in ("linux", "rocm", "ubuntu", "native_linux")):
            return PLATFORM_LINUX_ROCM
        if any(tok in low for tok in ("win11", "windows", "win32", "wddm", "hwinfo", "adlx")):
            return PLATFORM_WIN11
    return PLATFORM_UNKNOWN


def _extract_kld_max(kld_gate: Mapping[str, Any]) -> Optional[float]:
    summary = kld_gate.get("summary")
    if isinstance(summary, Mapping):
        for key in ("kl_max", "worst_kl_max", "max_kl"):
            v = _as_float(summary.get(key))
            if v is not None:
                return v
    arms = kld_gate.get("arms")
    if isinstance(arms, Sequence) and not isinstance(arms, (str, bytes)):
        arm_vals: List[float] = []
        for arm in arms:
            if not isinstance(arm, Mapping):
                continue
            for key in ("kl_max", "worst_kl", "max_kl"):
                v = _as_float(arm.get(key))
                if v is not None:
                    arm_vals.append(v)
                    break
        if arm_vals:
            return max(arm_vals)
    return _as_float(kld_gate.get("kl_max"))


def _extract_ddr5_bw_gb_s(data: Mapping[str, Any]) -> Optional[float]:
    roofline = data.get("roofline")
    if isinstance(roofline, Mapping):
        for section_key in ("ddr5", "ram", "offload", "decode"):
            sec = roofline.get(section_key)
            if isinstance(sec, Mapping):
                for k in ("ddr5_achieved_bw_gb_s", "ddr5_bw_gb_s", "ram_bw_gb_s", "offload_bw_gb_s"):
                    v = _as_float(sec.get(k))
                    if v is not None:
                        return v
                if section_key in ("ddr5", "ram", "offload"):
                    v = _as_float(sec.get("achieved_bw_gb_s"))
                    if v is not None:
                        return v
    meas = data.get("measurement")
    if isinstance(meas, Mapping):
        for k in ("ddr5_bw_gb_s", "ram_bw_gb_s", "offload_bw_gb_s"):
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
    verdict = data.get("verdict") if isinstance(data.get("verdict"), Mapping) else {}
    model = data.get("model") if isinstance(data.get("model"), Mapping) else {}
    meas = data.get("measurement") if isinstance(data.get("measurement"), Mapping) else {}
    kld = data.get("kld_gate") if isinstance(data.get("kld_gate"), Mapping) else {}
    roof = data.get("roofline") if isinstance(data.get("roofline"), Mapping) else {}
    roof_dec = roof.get("decode") if isinstance(roof.get("decode"), Mapping) else {}
    roof_pf = roof.get("prefill") if isinstance(roof.get("prefill"), Mapping) else {}
    roof_wk = roof.get("model_workload") if isinstance(roof.get("model_workload"), Mapping) else {}
    power = data.get("power_telemetry") if isinstance(data.get("power_telemetry"), Mapping) else {}
    peff = power.get("efficiency") if isinstance(power.get("efficiency"), Mapping) else {}
    wddm = data.get("wddm_compliance") if isinstance(data.get("wddm_compliance"), Mapping) else {}
    wobs = wddm.get("observed") if isinstance(wddm.get("observed"), Mapping) else {}
    wlim = wddm.get("limits") if isinstance(wddm.get("limits"), Mapping) else {}
    wchk = wddm.get("checks") if isinstance(wddm.get("checks"), Mapping) else {}

    thresholds = kld.get("thresholds") if isinstance(kld.get("thresholds"), Mapping) else {}
    raw_gold = _as_float(thresholds.get("gold_max_kl"))
    gold_max = raw_gold if (raw_gold is not None and raw_gold >= 0.0) else KLD_GOLD_MAX
    raw_silver = _as_float(thresholds.get("silver_max_kl"))
    silver_max = raw_silver if (raw_silver is not None and raw_silver >= 0.0) else KLD_SILVER_MAX
    kl_max = _extract_kld_max(kld)
    raw_kld_grade = str(kld.get("grade") or verdict.get("kld_grade") or GRADE_SKIPPED)
    kld_grade = classify_kld_grade(
        kl_max,
        gold_max=gold_max,
        silver_max=silver_max,
        fallback_grade=raw_kld_grade,
    )
    kld_gate_passed = bool(kld.get("gate_passed", kld_grade != GRADE_REJECT))
    kld_status = str(kld.get("status") or ("SKIPPED" if kld_grade == GRADE_SKIPPED else "EVALUATED"))

    # Roofline numbers (normalized against RX 7800 XT 624 GB/s, DDR5-5600 55 GB/s, 74.6 TFLOPS)
    decode_tok_s = _as_float(roof_dec.get("measured_tok_s"), _as_float(meas.get("decode_tok_s"), 0.0)) or 0.0
    prefill_tok_s = _as_float(roof_pf.get("measured_tok_s"), _as_float(meas.get("prefill_tok_s"), 0.0)) or 0.0

    vram_bw = _as_float(roof_dec.get("achieved_bw_gb_s"), 0.0) or 0.0
    vram_peak_pct = (vram_bw / RX7800XT_VRAM_PEAK_GB_S) * 100.0
    vram_sust_pct = (vram_bw / RX7800XT_VRAM_SUSTAINED_GB_S) * 100.0

    ddr5_bw = _extract_ddr5_bw_gb_s(data)
    ddr5_pct = ((ddr5_bw / DDR5_5600_PEAK_GB_S) * 100.0) if ddr5_bw is not None else None

    wmma_tflops = _as_float(roof_pf.get("achieved_tflops"), 0.0) or 0.0
    wmma_peak_pct = (wmma_tflops / RX7800XT_FP16_WMMA_PEAK_TFLOPS) * 100.0
    wmma_212w_pct = (wmma_tflops / RX7800XT_FP16_WMMA_212W_TFLOPS) * 100.0

    # WDDM & 0-SSD compliance
    max_vram_gib = _as_float(wlim.get("max_vram_gib"), WIN11_MAX_VRAM_GIB) or WIN11_MAX_VRAM_GIB
    max_ram_gib = _as_float(wlim.get("max_ram_gib"), WIN11_MAX_RAM_GIB) or WIN11_MAX_RAM_GIB
    peak_vram_gib = _as_float(wobs.get("peak_vram_gib"))
    if peak_vram_gib is None:
        v_mib = _as_float(wobs.get("peak_vram_mib"), _as_float(meas.get("peak_vram_mib")))
        if v_mib is not None:
            peak_vram_gib = v_mib / 1024.0
    peak_ram_gib = _as_float(wobs.get("peak_ram_gib"))
    if peak_ram_gib is None:
        r_mib = _as_float(wobs.get("peak_ram_mib"), _as_float(meas.get("peak_ram_mib")))
        if r_mib is not None:
            peak_ram_gib = r_mib / 1024.0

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

    violations = tuple(str(x) for x in (wddm.get("violations") or ()))
    failure_reasons = tuple(str(x) for x in (verdict.get("failure_reasons") or ()))

    platform = normalize_platform(platform_override, data, source_path)
    model_name = str(model.get("name") or roof_wk.get("name") or Path(source_path).stem)
    ctx_len = _as_int(model.get("ctx_len", roof_wk.get("ctx_len")), 0)
    run_id = str(data.get("run_id") or f"{Path(source_path).stem}")
    resolved_baseline = str(data.get("kld_baseline") or kld.get("baseline_name") or baseline_name)

    return NormalizedRun(
        run_id=run_id,
        source_path=source_path,
        platform=platform,
        generated_at=str(data.get("generated_at") or ""),
        model_name=model_name,
        model_arch=str(model.get("arch") or roof_wk.get("arch") or "generic"),
        ctx_len=ctx_len,
        weight_bpw=_as_float(model.get("weight_bpw"), 0.0) or 0.0,
        active_params_b=_as_float(model.get("active_params_b"), 0.0) or 0.0,
        baseline_name=resolved_baseline,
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
        vram_peak_util_pct=round(vram_peak_pct, 2),
        vram_sustained_util_pct=round(vram_sust_pct, 2),
        ddr5_achieved_bw_gb_s=round(ddr5_bw, 2) if ddr5_bw is not None else None,
        ddr5_peak_util_pct=round(ddr5_pct, 2) if ddr5_pct is not None else None,
        wmma_achieved_tflops=round(wmma_tflops, 2),
        wmma_peak_util_pct=round(wmma_peak_pct, 2),
        wmma_212w_util_pct=round(wmma_212w_pct, 2),
        decode_regime=str(roof_wk.get("decode_regime") or "memory_bandwidth_bound"),
        yen_per_kwh=raw_yen if (raw_yen := _as_float(power.get("yen_per_kwh"))) is not None and raw_yen >= 0.0 else 31.0,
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
        violations=violations,
        failure_reasons=failure_reasons,
    )


def load_day0_json_file(
    path: Path,
    *,
    platform_override: Optional[str] = None,
    baseline_name: str = DEFAULT_BASELINE_NAME,
) -> List[NormalizedRun]:
    """Load one Day-0 harness JSON file (single dict or list/bundle of runs)."""
    raw = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    if isinstance(raw, Mapping):
        if isinstance(raw.get("runs"), list):
            return [
                parse_day0_report(
                    item,
                    source_path=f"{path.name}#{idx}",
                    platform_override=platform_override,
                    baseline_name=baseline_name,
                )
                for idx, item in enumerate(raw["runs"])
                if isinstance(item, Mapping)
            ]
        return [
            parse_day0_report(
                raw,
                source_path=path.name,
                platform_override=platform_override,
                baseline_name=baseline_name,
            )
        ]
    if isinstance(raw, list):
        return [
            parse_day0_report(
                item,
                source_path=f"{path.name}#{idx}",
                platform_override=platform_override,
                baseline_name=baseline_name,
            )
            for idx, item in enumerate(raw)
            if isinstance(item, Mapping)
        ]
    raise ValueError(f"Unsupported JSON root in {path}: expected object or array")


def compute_os_deltas(runs: Sequence[NormalizedRun]) -> List[OsComparisonDelta]:
    """Pair Win11 and Native Linux ROCm runs by (model_name, ctx_len) and compute deltas."""
    win_map: Dict[Tuple[str, int], NormalizedRun] = {}
    lin_map: Dict[Tuple[str, int], NormalizedRun] = {}
    for run in runs:
        key = (run.model_name, run.ctx_len)
        if run.platform == PLATFORM_WIN11 and key not in win_map:
            win_map[key] = run
        elif run.platform == PLATFORM_LINUX_ROCM and key not in lin_map:
            lin_map[key] = run

    deltas: List[OsComparisonDelta] = []
    for key in sorted(set(win_map.keys()) & set(lin_map.keys())):
        w = win_map[key]
        l = lin_map[key]
        dec_ok = math.isfinite(l.decode_tok_s) and math.isfinite(w.decode_tok_s)
        dec_delta = (l.decode_tok_s - w.decode_tok_s) if dec_ok else 0.0
        dec_pct = ((dec_delta / w.decode_tok_s) * 100.0) if (dec_ok and w.decode_tok_s > 0) else None
        pf_ok = math.isfinite(l.prefill_tok_s) and math.isfinite(w.prefill_tok_s)
        pf_delta = (l.prefill_tok_s - w.prefill_tok_s) if pf_ok else 0.0
        pf_pct = ((pf_delta / w.prefill_tok_s) * 100.0) if (pf_ok and w.prefill_tok_s > 0) else None
        vram_delta = (
            round(l.peak_vram_gib - w.peak_vram_gib, 3)
            if (
                l.peak_vram_gib is not None
                and w.peak_vram_gib is not None
                and math.isfinite(l.peak_vram_gib)
                and math.isfinite(w.peak_vram_gib)
            )
            else None
        )
        kld_delta = (
            round(l.kld_max - w.kld_max, 6)
            if (
                l.kld_max is not None
                and w.kld_max is not None
                and math.isfinite(l.kld_max)
                and math.isfinite(w.kld_max)
            )
            else None
        )
        deltas.append(
            OsComparisonDelta(
                model_name=key[0],
                ctx_len=key[1],
                win11=w,
                linux_rocm=l,
                decode_delta_tok_s=round(dec_delta, 2),
                decode_delta_pct=round(dec_pct, 2) if dec_pct is not None else None,
                prefill_delta_tok_s=round(pf_delta, 2),
                prefill_delta_pct=round(pf_pct, 2) if pf_pct is not None else None,
                vram_bw_delta_gb_s=round(l.vram_achieved_bw_gb_s - w.vram_achieved_bw_gb_s, 2) if (math.isfinite(l.vram_achieved_bw_gb_s) and math.isfinite(w.vram_achieved_bw_gb_s)) else 0.0,
                vram_bw_util_delta_pct=round(l.vram_peak_util_pct - w.vram_peak_util_pct, 2) if (math.isfinite(l.vram_peak_util_pct) and math.isfinite(w.vram_peak_util_pct)) else 0.0,
                peak_vram_delta_gib=vram_delta,
                sys_tok_per_j_delta=round(l.sys_ac_tok_per_j - w.sys_ac_tok_per_j, 4) if (math.isfinite(l.sys_ac_tok_per_j) and math.isfinite(w.sys_ac_tok_per_j)) else 0.0,
                sys_yen_per_1m_delta=round(l.sys_ac_yen_per_1m_out - w.sys_ac_yen_per_1m_out, 2) if (math.isfinite(l.sys_ac_yen_per_1m_out) and math.isfinite(w.sys_ac_yen_per_1m_out)) else 0.0,
                kld_max_delta=kld_delta,
            )
        )
    return deltas


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------


def _fmt_kld(kl: Optional[float]) -> str:
    return f"{kl:.6f}" if (kl is not None and math.isfinite(kl)) else "N/A"


def _fmt_signed(val: Optional[float], suffix: str = "", digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.{digits}f}{suffix}"


def _kld_md_badge(run: NormalizedRun) -> str:
    if run.kld_grade == GRADE_GOLD:
        return f"**GOLD** (`<= {run.kld_gold_max:g}` vs `{run.baseline_name}`)"
    if run.kld_grade == GRADE_SILVER:
        return f"**SILVER** (`<= {run.kld_silver_max:g}` vs `{run.baseline_name}`)"
    if run.kld_grade == GRADE_REJECT:
        return f"**REJECT** (`> {run.kld_silver_max:g}` vs `{run.baseline_name}`)"
    return f"SKIPPED (vs `{run.baseline_name}`)"


def _platform_label(platform: str) -> str:
    if platform == PLATFORM_WIN11:
        return "Win11 (WDDM)"
    if platform == PLATFORM_LINUX_ROCM:
        return "Linux (Native ROCm)"
    return "Unspecified"


# ---------------------------------------------------------------------------
# Markdown Renderer
# ---------------------------------------------------------------------------


def render_markdown_report(
    runs: Sequence[NormalizedRun],
    *,
    title: str = "RX 7800 XT (gfx1101) Benchmark & KLD Regression Report",
    deltas: Optional[Sequence[OsComparisonDelta]] = None,
) -> str:
    """Render a clean GitHub-flavored Markdown benchmark & KLD regression report."""
    if not runs:
        raise ValueError("Cannot render report with zero runs")

    os_deltas = list(deltas) if deltas is not None else compute_os_deltas(runs)
    n_pass = sum(1 for r in runs if r.gate_passed)
    n_gold = sum(1 for r in runs if r.kld_grade == GRADE_GOLD)
    n_silver = sum(1 for r in runs if r.kld_grade == GRADE_SILVER)
    n_reject = sum(1 for r in runs if r.kld_grade == GRADE_REJECT)
    n_zero_ssd = sum(1 for r in runs if r.zero_ssd_passed and r.wddm_passed)

    lines: List[str] = [
        f"# {title}",
        "",
        f"- **Hardware Ceilings**: VRAM `{RX7800XT_VRAM_PEAK_GB_S:.1f} GB/s` (sustained `{RX7800XT_VRAM_SUSTAINED_GB_S:.1f} GB/s`) | "
        f"DDR5-5600 `{DDR5_5600_PEAK_GB_S:.1f} GB/s` | FP16 WMMA `{RX7800XT_FP16_WMMA_PEAK_TFLOPS:.1f} TFLOPS` (`{RX7800XT_FP16_WMMA_212W_TFLOPS:.1f}` @ 212W)",
        f"- **KLD Gate (vs `{runs[0].baseline_name}`)**: `GOLD <= {KLD_GOLD_MAX:g}` | `SILVER <= {KLD_SILVER_MAX:g}` | `REJECT > {KLD_SILVER_MAX:g}`",
        f"- **Summary**: `{len(runs)}` runs | Gate PASS `{n_pass}/{len(runs)}` | KLD GOLD `{n_gold}`, SILVER `{n_silver}`, REJECT `{n_reject}` | 0-SSD PASS `{n_zero_ssd}/{len(runs)}`",
        "",
        "## 1. Benchmark, KLD Gate & 0-SSD Summary",
        "",
        "| Run | Platform | Model | Ctx | KLD Badge (vs `base_w9`) | `KL_max` | Decode (`tok/s`) | Prefill (`tok/s`) | 0-SSD / WDDM | Verdict |",
        "|---|---|---|---:|---|---:|---:|---:|:---:|:---:|",
    ]

    for r in runs:
        ssd_badge = "**PASS**" if (r.zero_ssd_passed and r.wddm_passed) else "**FAIL**"
        lines.append(
            f"| `{r.run_id}` | {_platform_label(r.platform)} | {r.model_name} | `{r.ctx_len}` | "
            f"{_kld_md_badge(r)} | `{_fmt_kld(r.kld_max)}` | `{r.decode_tok_s:.2f}` | `{r.prefill_tok_s:.1f}` | "
            f"{ssd_badge} | **{r.verdict_status}** |"
        )

    lines.extend(
        [
            "",
            "## 2. RX 7800 XT Roofline Efficiency (`624 GB/s` VRAM / `55 GB/s` DDR5-5600 / `74.6 TFLOPS`)",
            "",
            "| Run | Platform | VRAM BW (`GB/s`) | VRAM Eff (`% of 624 GB/s`) | DDR5-5600 BW (`GB/s`) | DDR5 Eff (`% of 55 GB/s`) | FP16 WMMA (`TFLOPS`) | WMMA Eff (`% of 74.6 TFLOPS`) | Sys `tok/J` | `JPY / 1M out` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for r in runs:
        ddr5_bw_str = f"`{r.ddr5_achieved_bw_gb_s:.2f}`" if r.ddr5_achieved_bw_gb_s is not None else "N/A"
        ddr5_pct_str = f"`{r.ddr5_peak_util_pct:.1f}%`" if r.ddr5_peak_util_pct is not None else "N/A"
        lines.append(
            f"| `{r.run_id}` | {_platform_label(r.platform)} | `{r.vram_achieved_bw_gb_s:.2f}` | `{r.vram_peak_util_pct:.1f}%` | "
            f"{ddr5_bw_str} | {ddr5_pct_str} | `{r.wmma_achieved_tflops:.2f}` | `{r.wmma_peak_util_pct:.1f}%` | "
            f"`{r.sys_ac_tok_per_j:.3f}` | `{r.sys_ac_yen_per_1m_out:.2f}` |"
        )

    lines.extend(
        [
            "",
            "## 3. 0-SSD & WDDM Memory Invariants (`<= 14.50 GiB` VRAM / `<= 25.50 GiB` RAM)",
            "",
            "| Run | Platform | Peak VRAM (`GiB`) | Peak RAM (`GiB`) | Shared Spill (`MiB`) | SSD Decode Read (`MB`) | Hard Page Faults | Pagefile Delta (`%`) | 0-SSD Status |",
            "|---|---|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )

    for r in runs:
        vram_s = f"`{r.peak_vram_gib:.3f} / {r.max_vram_gib:.2f}`" if r.peak_vram_gib is not None else "N/A"
        ram_s = f"`{r.peak_ram_gib:.3f} / {r.max_ram_gib:.2f}`" if r.peak_ram_gib is not None else "N/A"
        pf_s = f"`{r.pagefile_delta_pct:.3f}%`" if r.pagefile_delta_pct is not None else "N/A"
        status = "**PASS**" if (r.zero_ssd_passed and r.wddm_passed) else "**FAIL**"
        lines.append(
            f"| `{r.run_id}` | {_platform_label(r.platform)} | {vram_s} | {ram_s} | "
            f"`{r.shared_vram_spill_mib:.2f}` | `{r.ssd_read_mb_decode:.2f}` | `{r.hard_page_faults}` | {pf_s} | {status} |"
        )

    if os_deltas:
        lines.extend(
            [
                "",
                "## 4. Win11 vs Native Linux ROCm Deltas (Linux ROCm - Win11)",
                "",
                "| Model | Ctx | Decode Delta (`tok/s`, `%`) | Prefill Delta (`tok/s`, `%`) | VRAM BW Delta (`GB/s`, `pp`) | Peak VRAM Delta (`GiB`) | Sys `tok/J` Delta | `JPY / 1M` Delta | `KL_max` Delta |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for d in os_deltas:
            dec_s = f"`{_fmt_signed(d.decode_delta_tok_s)}` (`{_fmt_signed(d.decode_delta_pct, '%', 1)}`)"
            pf_s = f"`{_fmt_signed(d.prefill_delta_tok_s, '', 1)}` (`{_fmt_signed(d.prefill_delta_pct, '%', 1)}`)"
            bw_s = f"`{_fmt_signed(d.vram_bw_delta_gb_s)}` (`{_fmt_signed(d.vram_bw_util_delta_pct, 'pp', 1)}`)"
            vram_s = f"`{_fmt_signed(d.peak_vram_delta_gib, ' GiB', 3)}`" if d.peak_vram_delta_gib is not None else "N/A"
            kld_s = f"`{_fmt_signed(d.kld_max_delta, '', 6)}`" if d.kld_max_delta is not None else "N/A"
            lines.append(
                f"| {d.model_name} | `{d.ctx_len}` | {dec_s} | {pf_s} | {bw_s} | {vram_s} | "
                f"`{_fmt_signed(d.sys_tok_per_j_delta, '', 4)}` | `{_fmt_signed(d.sys_yen_per_1m_delta, ' JPY', 2)}` | {kld_s} |"
            )

    all_failures = [(r.run_id, reason) for r in runs for reason in (r.failure_reasons or r.violations)]
    if all_failures:
        lines.extend(["", "## Violations & Failure Reasons", ""])
        for run_id, reason in all_failures:
            lines.append(f"- `{run_id}`: `{reason}`")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Self-Contained Static HTML Renderer (Zero External Dependencies, Zero JS)
# ---------------------------------------------------------------------------


def _svg_bar(pct: Optional[float], color: str) -> str:
    if pct is None or not math.isfinite(pct):
        return '<span class="muted">N/A</span>'
    clamped = max(0.0, min(100.0, pct))
    return (
        f'<div class="bar-wrap" title="{pct:.1f}%">'
        f'<svg width="96" height="10" viewBox="0 0 96 10" role="img" aria-label="{pct:.1f}%">'
        f'<rect x="0" y="0" width="96" height="10" rx="5" fill="#1e293b"/>'
        f'<rect x="0" y="0" width="{clamped * 0.96:.1f}" height="10" rx="5" fill="{color}"/>'
        f"</svg>"
        f'<span class="bar-pct">{pct:.1f}%</span>'
        f"</div>"
    )


def _html_kld_badge(run: NormalizedRun) -> str:
    cls_map = {
        GRADE_GOLD: "badge-gold",
        GRADE_SILVER: "badge-silver",
        GRADE_REJECT: "badge-reject",
        GRADE_SKIPPED: "badge-muted",
    }
    cls = cls_map.get(run.kld_grade, "badge-muted")
    base = html.escape(run.baseline_name)
    if run.kld_grade == GRADE_GOLD:
        detail = f"&le; {run.kld_gold_max:g}"
    elif run.kld_grade == GRADE_SILVER:
        detail = f"&le; {run.kld_silver_max:g}"
    elif run.kld_grade == GRADE_REJECT:
        detail = f"&gt; {run.kld_silver_max:g}"
    else:
        detail = "skipped"
    return f'<span class="badge {cls}">{html.escape(run.kld_grade)} ({detail} vs {base})</span>'


def _html_pass_badge(passed: bool, pass_label: str = "PASS", fail_label: str = "FAIL") -> str:
    cls = "badge-pass" if passed else "badge-reject"
    lbl = pass_label if passed else fail_label
    return f'<span class="badge {cls}">{html.escape(lbl)}</span>'


def render_html_report(
    runs: Sequence[NormalizedRun],
    *,
    title: str = "RX 7800 XT (gfx1101) Benchmark & KLD Regression Report",
    deltas: Optional[Sequence[OsComparisonDelta]] = None,
) -> str:
    """Render a self-contained static HTML dashboard report (zero JS, zero external assets)."""
    if not runs:
        raise ValueError("Cannot render HTML report with zero runs")

    os_deltas = list(deltas) if deltas is not None else compute_os_deltas(runs)
    n_pass = sum(1 for r in runs if r.gate_passed)
    n_gold = sum(1 for r in runs if r.kld_grade == GRADE_GOLD)
    n_silver = sum(1 for r in runs if r.kld_grade == GRADE_SILVER)
    n_reject = sum(1 for r in runs if r.kld_grade == GRADE_REJECT)
    n_zero_ssd = sum(1 for r in runs if r.zero_ssd_passed and r.wddm_passed)
    gen_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")

    summary_rows: List[str] = []
    roofline_rows: List[str] = []
    ssd_rows: List[str] = []

    for r in runs:
        ssd_ok = r.zero_ssd_passed and r.wddm_passed
        summary_rows.append(
            "<tr>"
            f"<td><code>{html.escape(r.run_id)}</code></td>"
            f"<td>{html.escape(_platform_label(r.platform))}</td>"
            f"<td>{html.escape(r.model_name)}</td>"
            f"<td class=\"num\">{r.ctx_len:,}</td>"
            f"<td>{_html_kld_badge(r)}</td>"
            f"<td class=\"num\"><code>{html.escape(_fmt_kld(r.kld_max))}</code></td>"
            f"<td class=\"num\">{r.decode_tok_s:.2f}</td>"
            f"<td class=\"num\">{r.prefill_tok_s:.1f}</td>"
            f"<td>{_html_pass_badge(ssd_ok, '0-SSD PASS', '0-SSD FAIL')}</td>"
            f"<td>{_html_pass_badge(r.gate_passed, r.verdict_status, r.verdict_status)}</td>"
            "</tr>"
        )

        ddr5_cell = f"{r.ddr5_achieved_bw_gb_s:.2f}" if r.ddr5_achieved_bw_gb_s is not None else "N/A"
        roofline_rows.append(
            "<tr>"
            f"<td><code>{html.escape(r.run_id)}</code></td>"
            f"<td>{html.escape(_platform_label(r.platform))}</td>"
            f"<td class=\"num\">{r.vram_achieved_bw_gb_s:.2f}</td>"
            f"<td>{_svg_bar(r.vram_peak_util_pct, '#38bdf8')}</td>"
            f"<td class=\"num\">{ddr5_cell}</td>"
            f"<td>{_svg_bar(r.ddr5_peak_util_pct, '#a78bfa')}</td>"
            f"<td class=\"num\">{r.wmma_achieved_tflops:.2f}</td>"
            f"<td>{_svg_bar(r.wmma_peak_util_pct, '#34d399')}</td>"
            f"<td class=\"num\">{r.sys_ac_tok_per_j:.3f}</td>"
            f"<td class=\"num\">{r.sys_ac_yen_per_1m_out:.2f}</td>"
            "</tr>"
        )

        vram_s = f"{r.peak_vram_gib:.3f} / {r.max_vram_gib:.2f}" if r.peak_vram_gib is not None else "N/A"
        ram_s = f"{r.peak_ram_gib:.3f} / {r.max_ram_gib:.2f}" if r.peak_ram_gib is not None else "N/A"
        pf_s = f"{r.pagefile_delta_pct:.3f}%" if r.pagefile_delta_pct is not None else "N/A"
        ssd_rows.append(
            "<tr>"
            f"<td><code>{html.escape(r.run_id)}</code></td>"
            f"<td>{html.escape(_platform_label(r.platform))}</td>"
            f"<td class=\"num\">{vram_s}</td>"
            f"<td class=\"num\">{ram_s}</td>"
            f"<td class=\"num\">{r.shared_vram_spill_mib:.2f}</td>"
            f"<td class=\"num\">{r.ssd_read_mb_decode:.2f}</td>"
            f"<td class=\"num\">{r.hard_page_faults}</td>"
            f"<td class=\"num\">{pf_s}</td>"
            f"<td>{_html_pass_badge(ssd_ok, '0-SSD PASS', '0-SSD FAIL')}</td>"
            "</tr>"
        )

    delta_section = ""
    if os_deltas:
        delta_rows: List[str] = []
        for d in os_deltas:
            dec_cls = "delta-pos" if d.decode_delta_tok_s >= 0 else "delta-neg"
            pf_cls = "delta-pos" if d.prefill_delta_tok_s >= 0 else "delta-neg"
            yen_cls = "delta-pos" if d.sys_yen_per_1m_delta <= 0 else "delta-neg"
            vram_s = html.escape(_fmt_signed(d.peak_vram_delta_gib, " GiB", 3)) if d.peak_vram_delta_gib is not None else "N/A"
            kld_s = html.escape(_fmt_signed(d.kld_max_delta, "", 6)) if d.kld_max_delta is not None else "N/A"
            delta_rows.append(
                "<tr>"
                f"<td>{html.escape(d.model_name)}</td>"
                f"<td class=\"num\">{d.ctx_len:,}</td>"
                f"<td class=\"num {dec_cls}\">{html.escape(_fmt_signed(d.decode_delta_tok_s))} ({html.escape(_fmt_signed(d.decode_delta_pct, '%', 1))})</td>"
                f"<td class=\"num {pf_cls}\">{html.escape(_fmt_signed(d.prefill_delta_tok_s, '', 1))} ({html.escape(_fmt_signed(d.prefill_delta_pct, '%', 1))})</td>"
                f"<td class=\"num\">{html.escape(_fmt_signed(d.vram_bw_delta_gb_s))} ({html.escape(_fmt_signed(d.vram_bw_util_delta_pct, 'pp', 1))})</td>"
                f"<td class=\"num\">{vram_s}</td>"
                f"<td class=\"num\">{html.escape(_fmt_signed(d.sys_tok_per_j_delta, '', 4))}</td>"
                f"<td class=\"num {yen_cls}\">{html.escape(_fmt_signed(d.sys_yen_per_1m_delta, ' JPY', 2))}</td>"
                f"<td class=\"num\"><code>{kld_s}</code></td>"
                "</tr>"
            )
        delta_section = (
            "<section class=\"card\">"
            "<h2>4. Win11 vs Native Linux ROCm Deltas (Linux ROCm &minus; Win11)</h2>"
            "<div class=\"tbl-scroll\"><table><thead><tr>"
            "<th>Model</th><th class=\"num\">Ctx</th><th class=\"num\">Decode Delta (tok/s)</th>"
            "<th class=\"num\">Prefill Delta (tok/s)</th><th class=\"num\">VRAM BW Delta (GB/s)</th>"
            "<th class=\"num\">Peak VRAM Delta</th><th class=\"num\">Sys tok/J Delta</th>"
            "<th class=\"num\">JPY / 1M Delta</th><th class=\"num\">KL_max Delta</th>"
            "</tr></thead><tbody>"
            + "".join(delta_rows)
            + "</tbody></table></div></section>"
        )

    all_failures = [(r.run_id, reason) for r in runs for reason in (r.failure_reasons or r.violations)]
    failure_section = ""
    if all_failures:
        items = "".join(
            f"<li><code>{html.escape(rid)}</code>: <code>{html.escape(reason)}</code></li>"
            for rid, reason in all_failures
        )
        failure_section = (
            '<section class="card card-fail">'
            "<h2>Violations &amp; Failure Reasons</h2>"
            f"<ul>{items}</ul>"
            "</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --border: #1f2937; --text: #e5e7eb; --muted: #9ca3af;
    --gold-bg: #422006; --gold-fg: #facc15; --gold-bd: #854d0e;
    --silver-bg: #1e293b; --silver-fg: #cbd5e1; --silver-bd: #475569;
    --pass-bg: #052e16; --pass-fg: #4ade80; --pass-bd: #166534;
    --fail-bg: #450a0a; --fail-fg: #f87171; --fail-bd: #991b1b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 24px; background: var(--bg); color: var(--text);
         font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  .wrap {{ max-width: 1320px; margin: 0 auto; }}
  header {{ margin-bottom: 20px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; font-weight: 700; color: #f8fafc; }}
  h2 {{ margin: 0 0 12px; font-size: 16px; font-weight: 600; color: #f1f5f9; }}
  .sub {{ color: var(--muted); font-size: 13px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin: 16px 0 20px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .card-fail {{ border-color: var(--fail-bd); }}
  .tbl-scroll {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; background: #0f172a; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; border: 1px solid transparent; }}
  .badge-gold {{ background: var(--gold-bg); color: var(--gold-fg); border-color: var(--gold-bd); }}
  .badge-silver {{ background: var(--silver-bg); color: var(--silver-fg); border-color: var(--silver-bd); }}
  .badge-pass {{ background: var(--pass-bg); color: var(--pass-fg); border-color: var(--pass-bd); }}
  .badge-reject {{ background: var(--fail-bg); color: var(--fail-fg); border-color: var(--fail-bd); }}
  .badge-muted {{ background: #1f2937; color: var(--muted); border-color: #374151; }}
  .bar-wrap {{ display: inline-flex; align-items: center; gap: 6px; }}
  .bar-pct {{ font-variant-numeric: tabular-nums; font-size: 12px; color: var(--text); min-width: 42px; text-align: right; }}
  .delta-pos {{ color: #4ade80; font-weight: 600; }}
  .delta-neg {{ color: #f87171; font-weight: 600; }}
  .muted {{ color: var(--muted); }}
  footer {{ margin-top: 12px; color: var(--muted); font-size: 12px; text-align: right; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{html.escape(title)}</h1>
    <div class="sub">
      RX 7800 XT (gfx1101) Ceilings: VRAM {RX7800XT_VRAM_PEAK_GB_S:.1f} GB/s ({RX7800XT_VRAM_SUSTAINED_GB_S:.1f} sustained) &bull;
      DDR5-5600 {DDR5_5600_PEAK_GB_S:.1f} GB/s &bull;
      FP16 WMMA {RX7800XT_FP16_WMMA_PEAK_TFLOPS:.1f} TFLOPS &bull;
      KLD Gate vs {html.escape(runs[0].baseline_name)}: GOLD &le; {KLD_GOLD_MAX:g}, SILVER &le; {KLD_SILVER_MAX:g}
    </div>
  </header>

  <section class="kpis">
    <div class="kpi"><div class="lbl">Runs Evaluated</div><div class="val">{len(runs)}</div></div>
    <div class="kpi"><div class="lbl">Gate PASS</div><div class="val">{n_pass} / {len(runs)}</div></div>
    <div class="kpi"><div class="lbl">KLD Gold / Silver / Reject</div><div class="val">{n_gold} / {n_silver} / {n_reject}</div></div>
    <div class="kpi"><div class="lbl">0-SSD Compliant</div><div class="val">{n_zero_ssd} / {len(runs)}</div></div>
    <div class="kpi"><div class="lbl">Win11 vs Linux Pairs</div><div class="val">{len(os_deltas)}</div></div>
  </section>

  <section class="card">
    <h2>1. Benchmark, KLD Gate &amp; 0-SSD Summary</h2>
    <div class="tbl-scroll">
      <table>
        <thead><tr>
          <th>Run</th><th>Platform</th><th>Model</th><th class="num">Ctx</th><th>KLD Badge (vs base_w9)</th>
          <th class="num">KL_max</th><th class="num">Decode (tok/s)</th><th class="num">Prefill (tok/s)</th>
          <th>0-SSD / WDDM</th><th>Verdict</th>
        </tr></thead>
        <tbody>{"".join(summary_rows)}</tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>2. RX 7800 XT Roofline Efficiency (624 GB/s VRAM / 55 GB/s DDR5-5600 / 74.6 TFLOPS)</h2>
    <div class="tbl-scroll">
      <table>
        <thead><tr>
          <th>Run</th><th>Platform</th><th class="num">VRAM BW (GB/s)</th><th>VRAM Eff (624 GB/s)</th>
          <th class="num">DDR5-5600 (GB/s)</th><th>DDR5 Eff (55 GB/s)</th>
          <th class="num">WMMA (TFLOPS)</th><th>WMMA Eff (74.6 TFLOPS)</th>
          <th class="num">Sys tok/J</th><th class="num">JPY / 1M out</th>
        </tr></thead>
        <tbody>{"".join(roofline_rows)}</tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>3. 0-SSD &amp; WDDM Memory Invariants (&le; 14.50 GiB VRAM / &le; 25.50 GiB RAM)</h2>
    <div class="tbl-scroll">
      <table>
        <thead><tr>
          <th>Run</th><th>Platform</th><th class="num">Peak VRAM (GiB)</th><th class="num">Peak RAM (GiB)</th>
          <th class="num">Shared Spill (MiB)</th><th class="num">SSD Decode Read (MB)</th>
          <th class="num">Hard Faults</th><th class="num">Pagefile Delta</th><th>0-SSD Status</th>
        </tr></thead>
        <tbody>{"".join(ssd_rows)}</tbody>
      </table>
    </div>
  </section>

  {delta_section}
  {failure_section}

  <footer>Generated by rx7800xt_bench_report_generator.py v{GENERATOR_VERSION} &bull; {gen_ts}</footer>
</div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI & Self-Test
# ---------------------------------------------------------------------------


def _atomic_write_text(dest: Path, content: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        fh = os.fdopen(fd, "w", encoding="utf-8")
        fd_owned = False
        with fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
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


def _expand_inputs(paths: Sequence[Path]) -> List[Path]:
    resolved: List[Path] = []
    for p in paths:
        if p.is_dir():
            resolved.extend(sorted(p.glob("*.json")))
        else:
            resolved.append(p)
    return resolved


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
    sample_linux["run_id"] = "qwen4_35b_linux_rocm"
    sample_linux["platform"] = "linux_rocm"
    sample_linux["measurement"]["decode_tok_s"] = 162.0
    sample_linux["measurement"]["prefill_tok_s"] = 5850.0
    sample_linux["roofline"]["decode"]["measured_tok_s"] = 162.0
    sample_linux["roofline"]["decode"]["achieved_bw_gb_s"] = 372.31
    sample_linux["roofline"]["prefill"]["measured_tok_s"] = 5850.0
    sample_linux["roofline"]["prefill"]["achieved_tflops"] = 33.40
    sample_linux["power_telemetry"]["efficiency"]["sys_ac_tok_per_j"] = 0.51
    sample_linux["power_telemetry"]["efficiency"]["sys_ac_yen_per_1m_out_tok"] = 16.9
    sample_linux["wddm_compliance"]["observed"]["peak_vram_gib"] = 13.60

    with tempfile.TemporaryDirectory(prefix="rx7800xt_report_selftest_") as tmp:
        root = Path(tmp)
        w_path = root / "win11.json"
        l_path = root / "linux_rocm.json"
        out_md = root / "report.md"
        out_html = root / "report.html"
        w_path.write_text(json.dumps(sample_win11), encoding="utf-8")
        l_path.write_text(json.dumps(sample_linux), encoding="utf-8")
        rc = main(["--win11", str(w_path), "--linux", str(l_path), "--out-md", str(out_md), "--out-html", str(out_html), "--quiet"])
        assert rc == 0, f"Expected rc=0, got {rc}"
        md_txt = out_md.read_text(encoding="utf-8")
        html_txt = out_html.read_text(encoding="utf-8")
        assert "GOLD" in md_txt and "base_w9" in md_txt and "624 GB/s" in md_txt and "55 GB/s" in md_txt and "74.6 TFLOPS" in md_txt
        assert "Win11 vs Native Linux ROCm" in md_txt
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
    p.add_argument("--title", type=str, default="RX 7800 XT (gfx1101) Benchmark & KLD Regression Report")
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
        for p in _expand_inputs(args.input):
            runs.extend(load_day0_json_file(p, baseline_name=args.baseline))
        for p in _expand_inputs(args.win11):
            runs.extend(load_day0_json_file(p, platform_override=PLATFORM_WIN11, baseline_name=args.baseline))
        for p in _expand_inputs(args.linux):
            runs.extend(load_day0_json_file(p, platform_override=PLATFORM_LINUX_ROCM, baseline_name=args.baseline))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not runs:
        parser.error("Provide at least one Day-0 JSON via --input, --win11, or --linux.")

    deltas = compute_os_deltas(runs)
    md_text = render_markdown_report(runs, title=args.title, deltas=deltas)
    html_text = render_html_report(runs, title=args.title, deltas=deltas)

    if args.out_md is not None:
        _atomic_write_text(args.out_md, md_text)
    if args.out_html is not None:
        _atomic_write_text(args.out_html, html_text)

    if not args.quiet:
        sys.stdout.write(md_text)

    if args.fail_on_reject and any(not (r.gate_passed and r.zero_ssd_passed and r.wddm_passed) for r in runs):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
