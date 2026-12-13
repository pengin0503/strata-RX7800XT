#!/usr/bin/env python3
"""Day-0 Model-Agnostic Evaluation Harness for Strata on AMD RX 7800 XT (Windows 11).

Unified single-command orchestrator for Day-0 evaluation of any new model drop
(Qwen4 updates, Gemma 5, Llama 4, dense or MoE, any quantization) combining:

  1. Fixed-Baseline KLD Gate (`tools/verify_kld_gate.py`):
       GOLD <= 0.001 | SILVER <= 0.005 | REJECT > 0.005 (worst-row KL_max)
  2. Model-Agnostic RX 7800 XT Physical Roofline (`tools/audit_rdna3_roofline.py`):
       Decode tok/s vs 624.0 GB/s peak (510.0 GB/s sustained) GDDR6 bandwidth
       Prefill tok/s vs 74.6 TFLOPS peak (67.1 TFLOPS @ 212W) FP16 WMMA
  3. HWiNFO64 / ADLX Power Telemetry (`tools/win11_hwinfo_telemetry.py`):
       Trapezoid energy integration, 31 JPY/kWh, tok/J, JPY / 1M output tokens
  4. Win11 WDDM 0-SSD & Memory Compliance:
       Peak VRAM <= 14.50 GiB (14,848 MiB)
       Peak RAM  <= 25.50 GiB (26,112 MiB)
       Shared VRAM spill == 0 MiB, SSD decode read == 0 MB,
       Hard page faults == 0, Pagefile delta <= 0.5%

Pure Python 3.11+ standard library only; Windows 11 native compatible;
fully mockable for cross-platform CI unit tests.

Examples:
  python tools/day0_universal_eval_harness.py --self-test
  python tools/day0_universal_eval_harness.py \
      --preset gemma5-27b-q4km \
      --kld-baseline bench/base_fp16 --kld-candidate cand=bench/cand_q4km \
      --decode-tok-s 34.5 --prefill-tok-s 1180 --tokens-out 1024 \
      --adlx-json bench/adlx_run.json --peak-vram-mib 14120 --peak-ram-mib 18400 \
      --fail-on-reject --out-json bench/day0_report.json --out-md bench/day0_report.md
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import datetime as dt
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# Ensure sibling modules in `tools/` are importable regardless of working directory.
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import audit_rdna3_roofline as roofline_mod
import verify_kld_gate as kld_mod
import win11_hwinfo_telemetry as telem_mod

# ---------------------------------------------------------------------------
# Constants & Invariant Caps
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# Fixed-baseline KLD thresholds (mirrored from verify_kld_gate)
DEFAULT_GOLD_MAX_KL: float = kld_mod.DEFAULT_GOLD_MAX_KL      # 0.001
DEFAULT_SILVER_MAX_KL: float = kld_mod.DEFAULT_SILVER_MAX_KL  # 0.005

# RX 7800 XT (gfx1101) physical roofline ceilings (from audit_rdna3_roofline)
RX7800XT_SPEC: roofline_mod.Gfx1101HardwareSpec = roofline_mod.GFX1101
RX7800XT_PEAK_BW_GB_S: float = RX7800XT_SPEC.peak_bw_gb_s            # 624.0 GB/s
RX7800XT_SUSTAINED_BW_GB_S: float = RX7800XT_SPEC.sustained_bw_gb_s  # 510.0 GB/s
RX7800XT_PEAK_TFLOPS: float = RX7800XT_SPEC.fp16_wmma_peak_tflops    # 74.6 TFLOPS
RX7800XT_212W_TFLOPS: float = RX7800XT_SPEC.fp16_wmma_212w_tflops    # 67.1 TFLOPS

# Power & electricity defaults (from win11_hwinfo_telemetry)
DEFAULT_YEN_PER_KWH: float = 31.0

# Win11 WDDM 0-SSD & memory compliance caps
WIN11_MAX_VRAM_GIB: float = 14.50
WIN11_MAX_VRAM_MIB: float = WIN11_MAX_VRAM_GIB * 1024.0  # 14,848.0 MiB
WIN11_MAX_RAM_GIB: float = 25.50
WIN11_MAX_RAM_MIB: float = WIN11_MAX_RAM_GIB * 1024.0    # 26,112.0 MiB
WIN11_MAX_SHARED_VRAM_SPILL_MIB: float = 0.0
WIN11_MAX_SSD_READ_MB_DECODE: float = 0.0
WIN11_MAX_HARD_PAGE_FAULTS: int = 0
WIN11_MAX_PAGEFILE_DELTA_PCT: float = 0.5

VERDICT_PASS_GOLD = "PASS_GOLD"
VERDICT_PASS_SILVER = "PASS_SILVER"
VERDICT_FAIL = "FAIL"


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Model-agnostic workload parameters for Day-0 roofline evaluation."""

    name: str
    arch: str = "generic"                 # e.g. "moe", "dense", "hybrid_gdn_moe"
    total_params_b: float = 0.0           # Total parameters in billions
    active_params_b: float = 3.0          # Active parameters per token in billions
    weight_bpw: float = 4.5               # Effective bits-per-weight (e.g. 3.06, 4.5, 8.0)
    ctx_len: int = 32768                  # Context length in tokens
    kv_bytes_per_tok: float = 0.0         # Active KV bytes read per context token (0 if included in override)
    sparse_kv_ratio: float = 1.0          # Fraction of context KV read per decode step (1.0 for dense attn)
    extra_traffic_mb: float = 0.0         # Non-weight traffic per token (lm_head, GDN state, router, activations)
    decode_traffic_mb_override: Optional[float] = None  # Explicit MB/tok override if analytically known
    prefill_gflops_override: Optional[float] = None     # Explicit GFLOPs/tok override if analytically known
    mtp_accepted_length: float = 1.0      # Speculative/MTP mean accepted tokens/step (1.0 = AR T=1)
    mtp_efficiency: float = 0.80          # Draft+verify amortization factor for MTP roofline ceiling

    def decode_traffic_mb_per_tok(self) -> float:
        """Compute total DRAM bytes read/written per T=1 decode token (in SI MB = 1e6 B)."""
        if self.decode_traffic_mb_override is not None:
            if self.decode_traffic_mb_override <= 0:
                raise ValueError("decode_traffic_mb_override must be > 0")
            return float(self.decode_traffic_mb_override)
        weight_mb = (self.active_params_b * 1e9 * (self.weight_bpw / 8.0)) / 1e6
        kv_mb = (self.ctx_len * self.kv_bytes_per_tok * self.sparse_kv_ratio) / 1e6
        total = weight_mb + kv_mb + self.extra_traffic_mb
        if total <= 0:
            raise ValueError("Computed decode traffic per token must be > 0 MB")
        return total

    def prefill_gflops_per_tok(self) -> float:
        """Compute effective prefill GFLOPs/tok (default 2 * active_params_b)."""
        if self.prefill_gflops_override is not None:
            if self.prefill_gflops_override <= 0:
                raise ValueError("prefill_gflops_override must be > 0")
            return float(self.prefill_gflops_override)
        gflops = 2.0 * self.active_params_b
        if gflops <= 0:
            raise ValueError("Computed prefill GFLOPs/tok must be > 0")
        return gflops


# Built-in Day-0 quick presets (extensible via --model-profile JSON)
MODEL_PRESETS: Dict[str, ModelSpec] = {
    "qwen4-35b-a3b-iq3xxs": ModelSpec(
        name="Qwen4-35B-A3B (IQ3_XXS + k8v4)",
        arch="hybrid_gdn_moe",
        total_params_b=35.0,
        active_params_b=3.0,
        weight_bpw=3.06,
        ctx_len=32768,
        decode_traffic_mb_override=2298.2,
        prefill_gflops_override=5.71,
        mtp_accepted_length=2.05,
        mtp_efficiency=0.80,
    ),
    "gemma5-27b-q4km": ModelSpec(
        name="Gemma-5-27B (Q4_K_M)",
        arch="dense",
        total_params_b=27.0,
        active_params_b=27.0,
        weight_bpw=4.85,
        ctx_len=32768,
        kv_bytes_per_tok=131072.0,  # ~128 KiB/tok (GQA + k8v4 estimate)
        sparse_kv_ratio=0.25,       # Sliding window / local-global attention mix
        extra_traffic_mb=120.0,
        mtp_accepted_length=1.0,
    ),
    "dense-14b-q4km": ModelSpec(
        name="Generic-14B-Dense (Q4_K_M)",
        arch="dense",
        total_params_b=14.0,
        active_params_b=14.0,
        weight_bpw=4.85,
        ctx_len=32768,
        kv_bytes_per_tok=65536.0,
        sparse_kv_ratio=1.0,
        extra_traffic_mb=80.0,
        mtp_accepted_length=1.0,
    ),
    "custom": ModelSpec(
        name="Custom-Day0-Model",
        arch="generic",
        total_params_b=8.0,
        active_params_b=8.0,
        weight_bpw=4.5,
        ctx_len=32768,
        kv_bytes_per_tok=32768.0,
        sparse_kv_ratio=1.0,
        extra_traffic_mb=40.0,
        mtp_accepted_length=1.0,
    ),
}


@dataclass(frozen=True)
class BenchmarkMeasurement:
    """Measured inference metrics from a benchmark run or direct CLI/JSON input."""

    decode_tok_s: float
    prefill_tok_s: float
    tokens_out: int
    tokens_in_uncached: int = 0
    tokens_in_cached: int = 0
    duration_s: float = 0.0
    ttft_ms: Optional[float] = None
    peak_vram_mib: Optional[float] = None
    peak_ram_mib: Optional[float] = None
    shared_vram_spill_mib: Optional[float] = None
    ssd_read_mb_decode: Optional[float] = None
    hard_page_faults: Optional[int] = None
    raw_source: str = "direct"


@dataclass(frozen=True)
class WddmComplianceLimits:
    """Win11 WDDM 0-SSD & VRAM/RAM hard compliance thresholds."""

    max_vram_gib: float = WIN11_MAX_VRAM_GIB
    max_ram_gib: float = WIN11_MAX_RAM_GIB
    max_shared_vram_spill_mib: float = WIN11_MAX_SHARED_VRAM_SPILL_MIB
    max_ssd_read_mb_decode: float = WIN11_MAX_SSD_READ_MB_DECODE
    max_hard_page_faults: int = WIN11_MAX_HARD_PAGE_FAULTS
    max_pagefile_delta_pct: float = WIN11_MAX_PAGEFILE_DELTA_PCT

    @property
    def max_vram_mib(self) -> float:
        return self.max_vram_gib * 1024.0

    @property
    def max_ram_mib(self) -> float:
        return self.max_ram_gib * 1024.0


@dataclass(frozen=True)
class WddmMemorySnapshot:
    """Observed Windows 11 memory, WDDM spill, and SSD paging metrics."""

    peak_vram_mib: Optional[float] = None
    peak_ram_mib: Optional[float] = None
    shared_vram_spill_mib: float = 0.0
    ssd_read_mb_decode: float = 0.0
    hard_page_faults: int = 0
    pagefile_start_pct: Optional[float] = None
    pagefile_peak_pct: Optional[float] = None
    pagefile_delta_pct: Optional[float] = None
    probe_source: str = "manual"


# ---------------------------------------------------------------------------
# 1. Model-Agnostic RX 7800 XT Roofline Evaluator
# ---------------------------------------------------------------------------


def evaluate_roofline(
    model: ModelSpec,
    meas: BenchmarkMeasurement,
    *,
    hw: roofline_mod.Gfx1101HardwareSpec = RX7800XT_SPEC,
) -> Dict[str, Any]:
    """Evaluate measured decode/prefill tok/s against RX 7800 XT physical roofline."""
    if (
        not math.isfinite(meas.decode_tok_s)
        or not math.isfinite(meas.prefill_tok_s)
        or meas.decode_tok_s < 0
        or meas.prefill_tok_s < 0
    ):
        raise ValueError("Measured decode_tok_s and prefill_tok_s must be finite and >= 0")

    decode_mb = model.decode_traffic_mb_per_tok()
    prefill_gflops = model.prefill_gflops_per_tok()
    if not math.isfinite(decode_mb) or decode_mb <= 0.0:
        raise ValueError(f"decode_traffic_mb_per_tok must be finite and > 0, got {decode_mb}")
    if not math.isfinite(prefill_gflops) or prefill_gflops <= 0.0:
        raise ValueError(f"prefill_gflops_per_tok must be finite and > 0, got {prefill_gflops}")
    for _hw_name, _hw_val in (
        ("peak_bw_gb_s", hw.peak_bw_gb_s),
        ("sustained_bw_gb_s", hw.sustained_bw_gb_s),
        ("fp16_wmma_peak_tflops", hw.fp16_wmma_peak_tflops),
        ("fp16_wmma_212w_tflops", hw.fp16_wmma_212w_tflops),
    ):
        if not math.isfinite(_hw_val) or _hw_val <= 0.0:
            raise ValueError(f"Hardware spec {_hw_name} must be finite and > 0, got {_hw_val}")

    # Physical ceilings
    decode_ar_peak_ceiling = (hw.peak_bw_gb_s * 1000.0) / decode_mb
    decode_ar_sustained_ceiling = (hw.sustained_bw_gb_s * 1000.0) / decode_mb

    mtp_factor = 1.0
    if model.mtp_accepted_length > 1.0:
        mtp_factor = model.mtp_accepted_length * model.mtp_efficiency
        if not math.isfinite(mtp_factor) or mtp_factor <= 0.0:
            raise ValueError(f"Invalid MTP factor: {mtp_factor}")
        decode_eff_peak_ceiling = decode_ar_peak_ceiling * mtp_factor
        decode_eff_sustained_ceiling = decode_ar_sustained_ceiling * mtp_factor
    else:
        decode_eff_peak_ceiling = decode_ar_peak_ceiling
        decode_eff_sustained_ceiling = decode_ar_sustained_ceiling

    prefill_peak_ceiling = (hw.fp16_wmma_peak_tflops * 1000.0) / prefill_gflops
    prefill_212w_ceiling = (hw.fp16_wmma_212w_tflops * 1000.0) / prefill_gflops

    # Achieved hardware utilization
    effective_mb_per_tok = decode_mb / mtp_factor
    achieved_decode_bw_gb_s = (meas.decode_tok_s * effective_mb_per_tok) / 1000.0
    decode_peak_bw_util_pct = (achieved_decode_bw_gb_s / hw.peak_bw_gb_s) * 100.0
    decode_sustained_bw_util_pct = (achieved_decode_bw_gb_s / hw.sustained_bw_gb_s) * 100.0

    achieved_prefill_tflops = (meas.prefill_tok_s * prefill_gflops) / 1000.0
    prefill_peak_tflops_util_pct = (achieved_prefill_tflops / hw.fp16_wmma_peak_tflops) * 100.0
    prefill_212w_tflops_util_pct = (achieved_prefill_tflops / hw.fp16_wmma_212w_tflops) * 100.0

    # Operational intensity (FLOPs/Byte) vs ridge point
    decode_oi = (prefill_gflops * 1e9) / (decode_mb * 1e6)
    ridge_peak = hw.ridge_point_peak_wmma
    ridge_sustained = hw.ridge_point_sustained_wmma
    decode_regime = "memory_bandwidth_bound" if decode_oi < ridge_peak else "wmma_compute_bound"

    return {
        "hardware": {
            "gpu_name": hw.gpu_name,
            "arch": hw.arch,
            "peak_bw_gb_s": hw.peak_bw_gb_s,
            "sustained_bw_gb_s": hw.sustained_bw_gb_s,
            "fp16_wmma_peak_tflops": hw.fp16_wmma_peak_tflops,
            "fp16_wmma_212w_tflops": hw.fp16_wmma_212w_tflops,
            "ridge_point_peak_flops_per_byte": round(ridge_peak, 2),
            "ridge_point_212w_flops_per_byte": round(ridge_sustained, 2),
        },
        "model_workload": {
            "name": model.name,
            "arch": model.arch,
            "total_params_b": model.total_params_b,
            "active_params_b": model.active_params_b,
            "weight_bpw": model.weight_bpw,
            "ctx_len": model.ctx_len,
            "decode_traffic_mb_per_tok": round(decode_mb, 2),
            "prefill_gflops_per_tok": round(prefill_gflops, 3),
            "mtp_accepted_length": model.mtp_accepted_length,
            "decode_oi_flops_per_byte": round(decode_oi, 2),
            "decode_regime": decode_regime,
        },
        "decode": {
            "measured_tok_s": round(meas.decode_tok_s, 2),
            "ar_peak_ceiling_tok_s": round(decode_ar_peak_ceiling, 2),
            "ar_sustained_ceiling_tok_s": round(decode_ar_sustained_ceiling, 2),
            "effective_peak_ceiling_tok_s": round(decode_eff_peak_ceiling, 2),
            "effective_sustained_ceiling_tok_s": round(decode_eff_sustained_ceiling, 2),
            "achieved_bw_gb_s": round(achieved_decode_bw_gb_s, 2),
            "peak_bw_util_pct": round(decode_peak_bw_util_pct, 2),
            "sustained_bw_util_pct": round(decode_sustained_bw_util_pct, 2),
        },
        "prefill": {
            "measured_tok_s": round(meas.prefill_tok_s, 2),
            "peak_wmma_ceiling_tok_s": round(prefill_peak_ceiling, 2),
            "sustained_212w_ceiling_tok_s": round(prefill_212w_ceiling, 2),
            "achieved_tflops": round(achieved_prefill_tflops, 2),
            "peak_tflops_util_pct": round(prefill_peak_tflops_util_pct, 2),
            "sustained_212w_util_pct": round(prefill_212w_tflops_util_pct, 2),
        },
    }


# ---------------------------------------------------------------------------
# 2. HWiNFO64 & ADLX Power Telemetry Adapters (31 JPY/kWh, tok/J, JPY/1M tok)
# ---------------------------------------------------------------------------


def _parse_float_or_none(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def load_adlx_json(json_path: Path) -> List[telem_mod.PowerSample]:
    """Load AMD ADLX JSON telemetry samples into win11_hwinfo_telemetry.PowerSample list."""
    raw = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(raw, dict):
        rows = raw.get("samples") or raw.get("telemetry") or raw.get("metrics") or []
    elif isinstance(raw, list):
        rows = raw
    else:
        raise ValueError(f"Unsupported ADLX JSON root type in {json_path}")

    samples: List[telem_mod.PowerSample] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        t_val = _parse_float_or_none(
            row.get("t_mono", row.get("timestamp_s", row.get("time_s", row.get("t"))))
        )
        if t_val is None:
            t_val = float(idx)
        tbp = _parse_float_or_none(
            row.get("tbp_w", row.get("gpu_total_board_power_w", row.get("gpu_power_w", row.get("total_board_power_w"))))
        )
        ppt = _parse_float_or_none(row.get("ppt_w", row.get("gpu_ppt_w", row.get("asic_power_w"))))
        vram_mib = _parse_float_or_none(row.get("vram_used_mib", row.get("gpu_vram_mib")))
        if vram_mib is None:
            vram_mb = _parse_float_or_none(row.get("gpu_vram_mb"))
            if vram_mb is not None:
                vram_mib = vram_mb
            else:
                vram_gib = _parse_float_or_none(row.get("vram_used_gib", row.get("gpu_vram_gib")))
                if vram_gib is not None:
                    vram_mib = vram_gib * 1024.0

        samples.append(
            telem_mod.PowerSample(
                t_mono=t_val,
                poll_time=int(row["poll_time"]) if row.get("poll_time") is not None else (idx + 1),
                sclk_mhz=_parse_float_or_none(row.get("sclk_mhz", row.get("gpu_clock_mhz"))),
                mclk_mhz=_parse_float_or_none(row.get("mclk_mhz", row.get("vram_clock_mhz"))),
                temp_hotspot_c=_parse_float_or_none(row.get("temp_hotspot_c", row.get("gpu_hotspot_temp_c"))),
                temp_edge_c=_parse_float_or_none(row.get("temp_edge_c", row.get("gpu_temp_c"))),
                temp_mem_c=_parse_float_or_none(row.get("temp_mem_c", row.get("gpu_mem_temp_c"))),
                tbp_w=tbp,
                ppt_w=ppt,
                voltage_mv=_parse_float_or_none(row.get("voltage_mv", row.get("gpu_voltage_mv"))),
                fan_rpm=_parse_float_or_none(row.get("fan_rpm", row.get("gpu_fan_rpm"))),
                vram_used_mib=vram_mib,
                cpu_pkg_w=_parse_float_or_none(row.get("cpu_pkg_w", row.get("cpu_power_w"))),
                pagefile_pct=_parse_float_or_none(row.get("pagefile_pct")),
            )
        )
    return samples


def load_adlx_csv(csv_path: Path) -> List[telem_mod.PowerSample]:
    """Load AMD ADLX / Adrenalin Performance Logging CSV into PowerSample list."""
    samples: List[telem_mod.PowerSample] = []
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []

        def _find_col(*patterns: str) -> Optional[str]:
            for pat in patterns:
                rx = re.compile(pat, re.I)
                for c in cols:
                    if rx.search(c):
                        return c
            return None

        c_time = _find_col(r"^t_mono$", r"^timestamp", r"^time")
        c_tbp = _find_col(r"total\s*board\s*power", r"gpu\s*pwr", r"gpu\s*power", r"^tbp_w$")
        c_ppt = _find_col(r"gpu\s*ppt", r"^ppt_w$")
        c_cpu = _find_col(r"cpu\s*pkg", r"cpu\s*power", r"^cpu_pkg_w$")
        c_sclk = _find_col(r"gpu\s*sclk", r"gpu\s*clock", r"^sclk_mhz$")
        c_mclk = _find_col(r"gpu\s*mclk", r"mem.*clock", r"^mclk_mhz$")
        c_hot = _find_col(r"hotspot", r"junc.*temp", r"^temp_hotspot_c$")
        c_edge = _find_col(r"gpu\s*temp", r"edge\s*temp", r"^temp_edge_c$")
        c_vram = _find_col(r"vram\s*util", r"vram.*mib", r"vram.*mb", r"^vram_used_mib$")
        c_pf = _find_col(r"pagefile", r"^pagefile_pct$")

        for idx, row in enumerate(reader):
            t_val = _parse_float_or_none(row.get(c_time)) if c_time else None
            if t_val is None and c_time and row.get(c_time):
                raw_t = row[c_time].strip()
                for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%H:%M:%S.%f", "%H:%M:%S"):
                    try:
                        parsed_dt = dt.datetime.strptime(raw_t, fmt)
                        if fmt.startswith("%H:"):
                            t_val = (
                                parsed_dt.hour * 3600.0
                                + parsed_dt.minute * 60.0
                                + parsed_dt.second
                                + parsed_dt.microsecond / 1e6
                            )
                        else:
                            t_val = parsed_dt.timestamp()
                        break
                    except (ValueError, OSError):
                        continue
            if t_val is None:
                t_val = float(idx)

            samples.append(
                telem_mod.PowerSample(
                    t_mono=t_val,
                    poll_time=idx + 1,
                    sclk_mhz=_parse_float_or_none(row.get(c_sclk)) if c_sclk else None,
                    mclk_mhz=_parse_float_or_none(row.get(c_mclk)) if c_mclk else None,
                    temp_hotspot_c=_parse_float_or_none(row.get(c_hot)) if c_hot else None,
                    temp_edge_c=_parse_float_or_none(row.get(c_edge)) if c_edge else None,
                    tbp_w=_parse_float_or_none(row.get(c_tbp)) if c_tbp else None,
                    ppt_w=_parse_float_or_none(row.get(c_ppt)) if c_ppt else None,
                    vram_used_mib=_parse_float_or_none(row.get(c_vram)) if c_vram else None,
                    cpu_pkg_w=_parse_float_or_none(row.get(c_cpu)) if c_cpu else None,
                    pagefile_pct=_parse_float_or_none(row.get(c_pf)) if c_pf else None,
                )
            )
    return samples


def build_synthetic_samples(
    gpu_w: float,
    duration_s: float,
    *,
    cpu_pkg_w: float = 45.0,
    vram_used_mib: Optional[float] = None,
    pagefile_pct: Optional[float] = None,
) -> List[telem_mod.PowerSample]:
    """Create a 2-point constant-power PowerSample pair for synthetic/mock evaluation."""
    if not (math.isfinite(gpu_w) and math.isfinite(cpu_pkg_w) and math.isfinite(duration_s)):
        raise ValueError("Synthetic power sample parameters must be finite")
    dur = max(0.001, duration_s)
    return [
        telem_mod.PowerSample(
            t_mono=0.0,
            poll_time=1,
            tbp_w=gpu_w,
            cpu_pkg_w=cpu_pkg_w,
            vram_used_mib=vram_used_mib,
            pagefile_pct=pagefile_pct,
        ),
        telem_mod.PowerSample(
            t_mono=dur,
            poll_time=2,
            tbp_w=gpu_w,
            cpu_pkg_w=cpu_pkg_w,
            vram_used_mib=vram_used_mib,
            pagefile_pct=pagefile_pct,
        ),
    ]


def evaluate_power_telemetry(
    samples: List[telem_mod.PowerSample],
    meas: BenchmarkMeasurement,
    *,
    telemetry_source: str,
    yen_per_kwh: float = DEFAULT_YEN_PER_KWH,
    sys_base_w: float = 35.0,
    psu_efficiency: float = 0.90,
    idle_sys_ac_w: float = 0.0,
) -> Dict[str, Any]:
    """Summarize HWiNFO64/ADLX samples into tok/J and JPY / 1M output tokens."""
    cfg = telem_mod.CostConfig(
        yen_per_kwh=yen_per_kwh,
        sys_base_w=sys_base_w,
        psu_efficiency=psu_efficiency,
    )
    base_summary = telem_mod.summarize_telemetry_and_cost(
        samples,
        tokens_out=meas.tokens_out,
        tokens_in_uncached=meas.tokens_in_uncached,
        tokens_in_cached=meas.tokens_in_cached,
        idle_sys_ac_w=idle_sys_ac_w,
        cfg=cfg,
    )

    ec = base_summary["energy_and_cost"]
    gpu_energy_j = ec["gpu_energy_wh"] * 3600.0
    sys_ac_energy_j = ec["sys_ac_energy_wh"] * 3600.0

    gpu_tok_per_j = (
        (meas.tokens_out / gpu_energy_j)
        if (math.isfinite(gpu_energy_j) and gpu_energy_j > 0.0)
        else 0.0
    )
    sys_ac_tok_per_j = (
        (meas.tokens_out / sys_ac_energy_j)
        if (math.isfinite(sys_ac_energy_j) and sys_ac_energy_j > 0.0)
        else 0.0
    )

    return {
        "source": telemetry_source,
        "samples": base_summary["samples"],
        "duration_s": base_summary["duration_s"],
        "yen_per_kwh": yen_per_kwh,
        "tokens_out": meas.tokens_out,
        "sensors": base_summary["sensors"],
        "efficiency": {
            "gpu_energy_j": round(gpu_energy_j, 3),
            "sys_ac_energy_j": round(sys_ac_energy_j, 3),
            "gpu_tok_per_j": round(gpu_tok_per_j, 4),
            "sys_ac_tok_per_j": round(sys_ac_tok_per_j, 4),
            "gpu_j_per_tok": ec["gpu_j_per_tok"],
            "sys_ac_j_per_tok": ec["sys_ac_j_per_tok"],
            "gpu_kwh_per_1m_out_tok": ec["gpu_kwh_per_1m_tok"],
            "sys_ac_kwh_per_1m_out_tok": ec["sys_ac_kwh_per_1m_tok"],
            "gpu_yen_per_1m_out_tok": ec["gpu_yen_per_1m_tok"],
            "sys_ac_yen_per_1m_out_tok": ec["sys_ac_yen_per_1m_tok"],
            "sys_net_yen_per_1m_out_tok": ec["sys_net_yen_per_1m_tok"],
            "session_local_gpu_yen": ec["session_local_gpu_yen"],
            "session_local_sys_yen": ec["session_local_sys_yen"],
            "session_neon_api_yen": ec["session_neon_api_yen"],
            "neon_vs_local_sys_ratio": ec["neon_vs_local_sys_ratio"],
        },
    }


# ---------------------------------------------------------------------------
# 3. Win11 WDDM 0-SSD & 14.50 GiB VRAM / 25.50 GiB RAM Compliance Probe
# ---------------------------------------------------------------------------


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class Win11SystemMemoryProbe:
    """Windows 11 native stdlib ctypes probe for RAM & pagefile telemetry.

    Designed to be subclassed or mocked in CI unit tests on non-Windows hosts.
    """

    def sample_ram_and_pagefile(self) -> Tuple[Optional[float], Optional[float]]:
        """Return (used_ram_mib, pagefile_used_pct) via Win32 GlobalMemoryStatusEx."""
        if sys.platform != "win32":
            return None, None
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        if not ok:
            return None, None
        used_ram_mib = (stat.ullTotalPhys - stat.ullAvailPhys) / (1024.0 * 1024.0)
        if stat.ullTotalPageFile > 0:
            pf_used_pct = ((stat.ullTotalPageFile - stat.ullAvailPageFile) / stat.ullTotalPageFile) * 100.0
        else:
            pf_used_pct = 0.0
        return round(used_ram_mib, 2), round(pf_used_pct, 3)


def build_wddm_snapshot(
    meas: BenchmarkMeasurement,
    samples: Sequence[telem_mod.PowerSample],
    *,
    override_vram_mib: Optional[float] = None,
    override_ram_mib: Optional[float] = None,
    override_shared_vram_spill_mib: Optional[float] = None,
    override_ssd_read_mb: Optional[float] = None,
    override_hard_page_faults: Optional[int] = None,
    override_pagefile_delta_pct: Optional[float] = None,
    system_probe: Optional[Win11SystemMemoryProbe] = None,
) -> WddmMemorySnapshot:
    """Assemble a WddmMemorySnapshot from overrides, telemetry samples, and OS probe."""
    vram_candidates: List[float] = []
    if override_vram_mib is not None and math.isfinite(override_vram_mib):
        vram_candidates.append(override_vram_mib)
    if meas.peak_vram_mib is not None and math.isfinite(meas.peak_vram_mib):
        vram_candidates.append(meas.peak_vram_mib)
    sample_vrams = [s.vram_used_mib for s in samples if s.vram_used_mib is not None and math.isfinite(s.vram_used_mib)]
    if sample_vrams:
        vram_candidates.append(max(sample_vrams))
    peak_vram_mib = max(vram_candidates) if vram_candidates else None

    probe_ram_mib: Optional[float] = None
    probe_pf_pct: Optional[float] = None
    probe_src = "telemetry_and_args"
    if system_probe is not None:
        probe_ram_mib, probe_pf_pct = system_probe.sample_ram_and_pagefile()
        if probe_ram_mib is not None:
            probe_src = "win32_global_memory_status_ex"

    ram_candidates: List[float] = []
    if override_ram_mib is not None and math.isfinite(override_ram_mib):
        ram_candidates.append(override_ram_mib)
    if meas.peak_ram_mib is not None and math.isfinite(meas.peak_ram_mib):
        ram_candidates.append(meas.peak_ram_mib)
    if probe_ram_mib is not None and math.isfinite(probe_ram_mib):
        ram_candidates.append(probe_ram_mib)
    peak_ram_mib = max(ram_candidates) if ram_candidates else None

    shared_spill = (
        override_shared_vram_spill_mib
        if override_shared_vram_spill_mib is not None
        else (meas.shared_vram_spill_mib if meas.shared_vram_spill_mib is not None else 0.0)
    )
    ssd_read = (
        override_ssd_read_mb
        if override_ssd_read_mb is not None
        else (meas.ssd_read_mb_decode if meas.ssd_read_mb_decode is not None else 0.0)
    )
    hard_faults = (
        override_hard_page_faults
        if override_hard_page_faults is not None
        else (meas.hard_page_faults if meas.hard_page_faults is not None else 0)
    )

    pf_series = [s.pagefile_pct for s in samples if s.pagefile_pct is not None]
    pf_start = pf_series[0] if pf_series else probe_pf_pct
    pf_peak = max(pf_series) if pf_series else probe_pf_pct
    if override_pagefile_delta_pct is not None:
        pf_delta: Optional[float] = override_pagefile_delta_pct
    elif pf_series:
        pf_delta = round(max(0.0, pf_peak - pf_start), 3)
    else:
        pf_delta = 0.0

    return WddmMemorySnapshot(
        peak_vram_mib=round(peak_vram_mib, 2) if peak_vram_mib is not None else None,
        peak_ram_mib=round(peak_ram_mib, 2) if peak_ram_mib is not None else None,
        shared_vram_spill_mib=round(shared_spill, 3),
        ssd_read_mb_decode=round(ssd_read, 3),
        hard_page_faults=int(hard_faults),
        pagefile_start_pct=pf_start,
        pagefile_peak_pct=pf_peak,
        pagefile_delta_pct=pf_delta,
        probe_source=probe_src,
    )


def evaluate_wddm_compliance(
    snap: WddmMemorySnapshot,
    limits: WddmComplianceLimits = WddmComplianceLimits(),
) -> Dict[str, Any]:
    """Validate Win11 WDDM 0-SSD & 14.50 GiB VRAM / 25.50 GiB RAM invariants."""
    violations: List[str] = []

    peak_vram_gib = (snap.peak_vram_mib / 1024.0) if snap.peak_vram_mib is not None else None
    peak_ram_gib = (snap.peak_ram_mib / 1024.0) if snap.peak_ram_mib is not None else None

    vram_ok = True
    if snap.peak_vram_mib is not None:
        if not math.isfinite(snap.peak_vram_mib):
            vram_ok = False
            violations.append(f"VRAM_INVALID: non-finite peak_vram_mib={snap.peak_vram_mib!r}")
        elif snap.peak_vram_mib > limits.max_vram_mib + 1e-6:
            vram_ok = False
            violations.append(
                f"VRAM_EXCEEDED: {peak_vram_gib:.3f} GiB ({snap.peak_vram_mib:.1f} MiB) > "
                f"{limits.max_vram_gib:.2f} GiB ({limits.max_vram_mib:.0f} MiB)"
            )

    ram_ok = True
    if snap.peak_ram_mib is not None:
        if not math.isfinite(snap.peak_ram_mib):
            ram_ok = False
            violations.append(f"RAM_INVALID: non-finite peak_ram_mib={snap.peak_ram_mib!r}")
        elif snap.peak_ram_mib > limits.max_ram_mib + 1e-6:
            ram_ok = False
            violations.append(
                f"RAM_EXCEEDED: {peak_ram_gib:.3f} GiB ({snap.peak_ram_mib:.1f} MiB) > "
                f"{limits.max_ram_gib:.2f} GiB ({limits.max_ram_mib:.0f} MiB)"
            )

    shared_spill_ok = (
        math.isfinite(snap.shared_vram_spill_mib)
        and snap.shared_vram_spill_mib <= limits.max_shared_vram_spill_mib + 1e-6
    )
    if not shared_spill_ok:
        violations.append(
            f"WDDM_SHARED_VRAM_SPILL: {snap.shared_vram_spill_mib:.2f} MiB > "
            f"{limits.max_shared_vram_spill_mib:.2f} MiB"
        )

    ssd_read_ok = (
        math.isfinite(snap.ssd_read_mb_decode)
        and snap.ssd_read_mb_decode <= limits.max_ssd_read_mb_decode + 1e-6
    )
    if not ssd_read_ok:
        violations.append(
            f"WDDM_SSD_DECODE_READ: {snap.ssd_read_mb_decode:.2f} MB > "
            f"{limits.max_ssd_read_mb_decode:.2f} MB"
        )

    hard_faults_ok = snap.hard_page_faults <= limits.max_hard_page_faults
    if not hard_faults_ok:
        violations.append(
            f"WDDM_HARD_PAGE_FAULTS: {snap.hard_page_faults} > {limits.max_hard_page_faults}"
        )

    pf_delta_ok = True
    if snap.pagefile_delta_pct is not None:
        if not math.isfinite(snap.pagefile_delta_pct):
            pf_delta_ok = False
            violations.append(f"WDDM_PAGEFILE_DELTA_INVALID: non-finite {snap.pagefile_delta_pct!r}")
        elif snap.pagefile_delta_pct > limits.max_pagefile_delta_pct + 1e-6:
            pf_delta_ok = False
            violations.append(
                f"WDDM_PAGEFILE_DELTA: +{snap.pagefile_delta_pct:.3f}% > +{limits.max_pagefile_delta_pct:.2f}%"
            )

    zero_ssd_ok = shared_spill_ok and ssd_read_ok and hard_faults_ok and pf_delta_ok
    passed = vram_ok and ram_ok and zero_ssd_ok

    return {
        "passed": passed,
        "probe_source": snap.probe_source,
        "limits": {
            "max_vram_gib": limits.max_vram_gib,
            "max_vram_mib": limits.max_vram_mib,
            "max_ram_gib": limits.max_ram_gib,
            "max_ram_mib": limits.max_ram_mib,
            "max_shared_vram_spill_mib": limits.max_shared_vram_spill_mib,
            "max_ssd_read_mb_decode": limits.max_ssd_read_mb_decode,
            "max_hard_page_faults": limits.max_hard_page_faults,
            "max_pagefile_delta_pct": limits.max_pagefile_delta_pct,
        },
        "observed": {
            "peak_vram_mib": snap.peak_vram_mib,
            "peak_vram_gib": round(peak_vram_gib, 3) if peak_vram_gib is not None else None,
            "peak_ram_mib": snap.peak_ram_mib,
            "peak_ram_gib": round(peak_ram_gib, 3) if peak_ram_gib is not None else None,
            "shared_vram_spill_mib": snap.shared_vram_spill_mib,
            "ssd_read_mb_decode": snap.ssd_read_mb_decode,
            "hard_page_faults": snap.hard_page_faults,
            "pagefile_delta_pct": snap.pagefile_delta_pct,
        },
        "checks": {
            "vram_under_14_50_gib": vram_ok,
            "ram_under_25_50_gib": ram_ok,
            "zero_shared_vram_spill": shared_spill_ok,
            "zero_ssd_decode_read": ssd_read_ok,
            "zero_hard_page_faults": hard_faults_ok,
            "pagefile_stable": pf_delta_ok,
            "zero_ssd_compliant": zero_ssd_ok,
        },
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# 4. Benchmark Runner & Stdout/JSON Parser (Mockable for CI)
# ---------------------------------------------------------------------------

_RE_DECODE_TOKS = re.compile(r"(?:decode|tg\d*|eval)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*tok(?:/s|s/s)", re.I)
_RE_PREFILL_TOKS = re.compile(r"(?:prefill|pp\d*|prompt\s*eval)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*tok(?:/s|s/s)", re.I)
_RE_TOKENS_OUT = re.compile(r"tokens_out\s*[:=]\s*(\d+)", re.I)


def parse_benchmark_output(stdout_text: str, *, fallback_tokens_out: int = 512, elapsed_s: float = 0.0) -> BenchmarkMeasurement:
    """Parse JSON or human-readable stdout from an inference benchmark command."""
    stripped = stdout_text.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in benchmark output, got {type(data).__name__}")
        dec_val = _parse_float_or_none(data.get("decode_tok_s", data.get("tg_tok_s", 0.0)))
        pf_val = _parse_float_or_none(data.get("prefill_tok_s", data.get("pp_tok_s", 0.0)))
        dur_val = _parse_float_or_none(data.get("duration_s", elapsed_s))
        if dec_val is None or pf_val is None or dur_val is None:
            raise ValueError("Benchmark JSON contains non-finite decode_tok_s, prefill_tok_s, or duration_s")
        return BenchmarkMeasurement(
            decode_tok_s=dec_val,
            prefill_tok_s=pf_val,
            tokens_out=int(data.get("tokens_out", fallback_tokens_out)),
            tokens_in_uncached=int(data.get("tokens_in_uncached", data.get("tokens_in", 0))),
            tokens_in_cached=int(data.get("tokens_in_cached", 0)),
            duration_s=dur_val,
            ttft_ms=_parse_float_or_none(data.get("ttft_ms")),
            peak_vram_mib=_parse_float_or_none(data.get("peak_vram_mib")),
            peak_ram_mib=_parse_float_or_none(data.get("peak_ram_mib")),
            shared_vram_spill_mib=_parse_float_or_none(data.get("shared_vram_spill_mib")),
            ssd_read_mb_decode=_parse_float_or_none(data.get("ssd_read_mb_decode")),
            hard_page_faults=int(data["hard_page_faults"]) if data.get("hard_page_faults") is not None else None,
            raw_source="bench_cmd_json",
        )

    m_dec = _RE_DECODE_TOKS.search(stdout_text)
    m_pf = _RE_PREFILL_TOKS.search(stdout_text)
    m_out = _RE_TOKENS_OUT.search(stdout_text)
    if not m_dec and not m_pf:
        raise ValueError("Could not parse decode_tok_s or prefill_tok_s from benchmark command output")
    return BenchmarkMeasurement(
        decode_tok_s=float(m_dec.group(1)) if m_dec else 0.0,
        prefill_tok_s=float(m_pf.group(1)) if m_pf else 0.0,
        tokens_out=int(m_out.group(1)) if m_out else fallback_tokens_out,
        duration_s=elapsed_s,
        raw_source="bench_cmd_text",
    )


MAX_BENCH_OUTPUT_BYTES: int = 4 * 1024 * 1024


def _read_pipe_bounded(stream: Any, limit: int, out_buf: List[bytes]) -> None:
    if stream is None:
        return
    collected = bytearray()
    truncated = False
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            if len(collected) < limit:
                rem = limit - len(collected)
                collected.extend(chunk[:rem])
                if len(chunk) > rem:
                    truncated = True
            else:
                truncated = True
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
    if truncated:
        collected.extend(b"\n...[truncated]...\n")
    out_buf.append(bytes(collected))


def _kill_proc_group(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            proc.wait(timeout=3.0)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
    else:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
            return
        except (OSError, subprocess.TimeoutExpired):
            pass
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        pass


DEFAULT_BENCH_TIMEOUT_S = 1800.0


def _run_bounded_shell(
    cmd: str,
    *,
    timeout_s: Optional[float] = DEFAULT_BENCH_TIMEOUT_S,
    max_output_bytes: int = MAX_BENCH_OUTPUT_BYTES,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.Popen(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=(os.name != "nt"),
    )
    out_chunks: List[bytes] = []
    err_chunks: List[bytes] = []
    t_out = threading.Thread(
        target=_read_pipe_bounded, args=(proc.stdout, max_output_bytes, out_chunks), daemon=True
    )
    t_err = threading.Thread(
        target=_read_pipe_bounded, args=(proc.stderr, max_output_bytes, err_chunks), daemon=True
    )
    t_out.start()
    t_err.start()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Benchmark command timed out after {timeout_s}s") from None
    finally:
        if proc.poll() is None:
            _kill_proc_group(proc)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    stdout_text = (out_chunks[0] if out_chunks else b"").decode("utf-8", errors="replace")
    stderr_text = (err_chunks[0] if err_chunks else b"").decode("utf-8", errors="replace")
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout_text, stderr_text)


def run_benchmark_command(
    cmd: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    fallback_tokens_out: int = 512,
    timeout_s: Optional[float] = DEFAULT_BENCH_TIMEOUT_S,
) -> BenchmarkMeasurement:
    """Execute a benchmark command (injectable `runner` for CI mocking) and parse metrics."""
    t0 = time.perf_counter()
    if runner is subprocess.run:
        proc = _run_bounded_shell(cmd, timeout_s=timeout_s)
    else:
        proc = runner(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark command exited with code {proc.returncode}: {(proc.stderr or proc.stdout).strip()}"
        )
    return parse_benchmark_output(proc.stdout, fallback_tokens_out=fallback_tokens_out, elapsed_s=elapsed_s)


# ---------------------------------------------------------------------------
# 5. Unified Day-0 Orchestrator
# ---------------------------------------------------------------------------


def evaluate_kld_pillar(
    *,
    baseline: Optional[Path] = None,
    candidate_specs: Sequence[Tuple[str, Path]] = (),
    candidates_dir: Optional[Path] = None,
    fmt: str = "auto",
    vocab_size: Optional[int] = None,
    gold_max: float = DEFAULT_GOLD_MAX_KL,
    silver_max: float = DEFAULT_SILVER_MAX_KL,
    precomputed_kl: Optional[float] = None,
) -> Dict[str, Any]:
    """Run Fixed-Baseline KLD Gate via verify_kld_gate or evaluate a direct KL value."""
    if baseline is not None:
        specs = list(candidate_specs)
        if candidates_dir is not None:
            if not candidates_dir.is_dir():
                raise FileNotFoundError(f"--kld-candidates-dir is not a directory: {candidates_dir}")
            base_res = baseline.resolve()
            for entry in sorted(candidates_dir.iterdir()):
                if entry.is_dir() and entry.resolve() != base_res and entry.name != "base_w9":
                    if kld_mod._list_logit_files(entry):
                        specs.append((entry.name, entry))
        if not specs:
            raise ValueError("Provide --kld-candidate or --kld-candidates-dir when --kld-baseline is set")

        arms = kld_mod.evaluate_arms(
            baseline=baseline,
            candidate_specs=specs,
            fmt=fmt,
            vocab_size=vocab_size,
            gold_max=gold_max,
            silver_max=silver_max,
        )
        rep = kld_mod.build_report(baseline=baseline, arms=arms, gold_max=gold_max, silver_max=silver_max)
        return {
            "status": "EVALUATED",
            "grade": rep["summary"]["overall_grade"],
            "gate_passed": rep["summary"]["gate_passed"],
            "thresholds": rep["thresholds"],
            "summary": rep["summary"],
            "arms": rep["arms"],
        }

    if precomputed_kl is not None:
        if not math.isfinite(precomputed_kl) or precomputed_kl < 0.0:
            raise ValueError(f"precomputed_kl must be finite and >= 0, got {precomputed_kl}")
        if not (math.isfinite(gold_max) and math.isfinite(silver_max)):
            raise ValueError("KLD thresholds must be finite")
        grade = kld_mod.grade_kld(precomputed_kl, gold_max=gold_max, silver_max=silver_max)
        return {
            "status": "PRECOMPUTED",
            "grade": grade,
            "gate_passed": grade != kld_mod.GRADE_REJECT,
            "thresholds": {"gold_max_kl": gold_max, "silver_max_kl": silver_max},
            "summary": {
                "total_arms": 1,
                "total_cases": 1,
                "kl_max": precomputed_kl,
                "overall_grade": grade,
                "gate_passed": grade != kld_mod.GRADE_REJECT,
            },
            "arms": [],
        }

    return {
        "status": "SKIPPED",
        "grade": "SKIPPED",
        "gate_passed": True,
        "thresholds": {"gold_max_kl": gold_max, "silver_max_kl": silver_max},
        "summary": {"total_arms": 0, "total_cases": 0, "overall_grade": "SKIPPED", "gate_passed": True},
        "arms": [],
    }


def run_day0_evaluation(
    *,
    model: ModelSpec,
    measurement: BenchmarkMeasurement,
    kld_result: Dict[str, Any],
    power_samples: List[telem_mod.PowerSample],
    telemetry_source: str,
    wddm_snapshot: WddmMemorySnapshot,
    wddm_limits: WddmComplianceLimits = WddmComplianceLimits(),
    yen_per_kwh: float = DEFAULT_YEN_PER_KWH,
    sys_base_w: float = 35.0,
    psu_efficiency: float = 0.90,
    idle_sys_ac_w: float = 0.0,
    min_decode_bw_pct: Optional[float] = None,
    max_yen_per_1m_out_tok: Optional[float] = None,
    hw: roofline_mod.Gfx1101HardwareSpec = RX7800XT_SPEC,
) -> Dict[str, Any]:
    """Assemble all 4 Day-0 evaluation pillars and compute the unified gate verdict."""
    roofline = evaluate_roofline(model, measurement, hw=hw)
    power = evaluate_power_telemetry(
        power_samples,
        measurement,
        telemetry_source=telemetry_source,
        yen_per_kwh=yen_per_kwh,
        sys_base_w=sys_base_w,
        psu_efficiency=psu_efficiency,
        idle_sys_ac_w=idle_sys_ac_w,
    )
    wddm = evaluate_wddm_compliance(wddm_snapshot, limits=wddm_limits)

    failure_reasons: List[str] = []

    if not kld_result["gate_passed"]:
        failure_reasons.append(f"KLD_GATE_REJECTED (grade={kld_result['grade']})")
    if not wddm["passed"]:
        failure_reasons.extend(wddm["violations"])

    if min_decode_bw_pct is not None:
        if not math.isfinite(min_decode_bw_pct):
            raise ValueError(f"min_decode_bw_pct must be finite, got {min_decode_bw_pct}")
        achieved_pct = roofline["decode"]["peak_bw_util_pct"]
        if achieved_pct < min_decode_bw_pct:
            failure_reasons.append(
                f"ROOFLINE_DECODE_BW_LOW: {achieved_pct:.2f}% < {min_decode_bw_pct:.2f}% of 624 GB/s"
            )

    if max_yen_per_1m_out_tok is not None:
        if not math.isfinite(max_yen_per_1m_out_tok):
            raise ValueError(f"max_yen_per_1m_out_tok must be finite, got {max_yen_per_1m_out_tok}")
        yen_1m = power["efficiency"]["sys_ac_yen_per_1m_out_tok"]
        if yen_1m > max_yen_per_1m_out_tok:
            failure_reasons.append(
                f"COST_EXCEEDED: {yen_1m:.2f} JPY/1M tok > {max_yen_per_1m_out_tok:.2f} JPY/1M tok"
            )

    if failure_reasons:
        verdict = VERDICT_FAIL
        gate_passed = False
    elif kld_result["grade"] == kld_mod.GRADE_SILVER:
        verdict = VERDICT_PASS_SILVER
        gate_passed = True
    else:
        verdict = VERDICT_PASS_GOLD
        gate_passed = True

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "verdict": {
            "status": verdict,
            "gate_passed": gate_passed,
            "kld_grade": kld_result["grade"],
            "wddm_compliant": wddm["passed"],
            "failure_reasons": failure_reasons,
        },
        "model": asdict(model),
        "measurement": asdict(measurement),
        "kld_gate": kld_result,
        "roofline": roofline,
        "power_telemetry": power,
        "wddm_compliance": wddm,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a compact, PR-ready Markdown Day-0 evaluation report."""
    v = report["verdict"]
    m = report["model"]
    r = report["roofline"]
    p = report["power_telemetry"]
    pe = p["efficiency"]
    w = report["wddm_compliance"]
    wo = w["observed"]
    wl = w["limits"]
    k = report["kld_gate"]

    vram_str = f"{wo['peak_vram_gib']:.2f} / {wl['max_vram_gib']:.2f} GiB" if wo["peak_vram_gib"] is not None else "N/A"
    ram_str = f"{wo['peak_ram_gib']:.2f} / {wl['max_ram_gib']:.2f} GiB" if wo["peak_ram_gib"] is not None else "N/A"

    lines = [
        f"# Day-0 Universal Evaluation Report: {m['name']}",
        "",
        f"- **Verdict**: **{v['status']}** (`gate_passed={v['gate_passed']}`)",
        f"- **Model**: `{m['name']}` (`arch={m['arch']}`, active `{m['active_params_b']}B`, `{m['weight_bpw']} bpw`, ctx `{m['ctx_len']}`)",
        f"- **Target GPU**: `{r['hardware']['gpu_name']}` (`{r['hardware']['arch']}`, `{r['hardware']['peak_bw_gb_s']:.0f} GB/s`, `{r['hardware']['fp16_wmma_peak_tflops']:.1f} TFLOPS`)",
        "",
        "| Pillar | Key Metric | Measured / Observed | Ceiling / Limit | Status |",
        "|---|---|---:|---:|:---:|",
        f"| **KLD Gate** | Overall Grade (`KL_max`) | `{k['grade']}` | `GOLD<=0.001 / SILVER<=0.005` | **{'PASS' if k['gate_passed'] else 'FAIL'}** |",
        f"| **Decode Roofline** | Throughput / Peak BW | `{r['decode']['measured_tok_s']:.2f} tok/s` (`{r['decode']['achieved_bw_gb_s']:.1f} GB/s`, `{r['decode']['peak_bw_util_pct']:.1f}%`) | `{r['decode']['effective_peak_ceiling_tok_s']:.1f} tok/s` (`624 GB/s`) | `{r['model_workload']['decode_regime']}` |",
        f"| **Prefill Roofline** | Throughput / Peak WMMA | `{r['prefill']['measured_tok_s']:.1f} tok/s` (`{r['prefill']['achieved_tflops']:.2f} TFLOPS`, `{r['prefill']['peak_tflops_util_pct']:.1f}%`) | `{r['prefill']['peak_wmma_ceiling_tok_s']:.1f} tok/s` (`74.6 TFLOPS`) | `wmma` |",
        f"| **Power ({p['yen_per_kwh']:.0f} JPY/kWh)** | `tok/J` & `JPY / 1M out` | GPU `{pe['gpu_tok_per_j']:.3f} tok/J` (`{pe['gpu_yen_per_1m_out_tok']:.2f} JPY`) / Sys `{pe['sys_ac_tok_per_j']:.3f} tok/J` (`{pe['sys_ac_yen_per_1m_out_tok']:.2f} JPY`) | Source: `{p['source']}` | `OK` |",
        f"| **Win11 WDDM 0-SSD** | VRAM / RAM / Spill / SSD | VRAM `{vram_str}`, RAM `{ram_str}`, Spill `{wo['shared_vram_spill_mib']:.1f} MiB`, SSD `{wo['ssd_read_mb_decode']:.1f} MB` | `<=14.50 GiB / <=25.50 GiB / 0-SSD` | **{'PASS' if w['passed'] else 'FAIL'}** |",
    ]

    if v["failure_reasons"]:
        lines.append("")
        lines.append("## Failure Reasons")
        for reason in v["failure_reasons"]:
            lines.append(f"- `{reason}`")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 6. CLI & Self-Test
# ---------------------------------------------------------------------------


def load_model_spec(args: argparse.Namespace) -> ModelSpec:
    """Resolve ModelSpec from --model-profile JSON, --preset, and explicit CLI overrides."""
    if args.model_profile is not None:
        raw = json.loads(args.model_profile.read_text(encoding="utf-8", errors="replace"))
        if not isinstance(raw, dict):
            raise ValueError(f"Model profile JSON must be an object in {args.model_profile}")
        try:
            base = ModelSpec(**raw)
        except TypeError as exc:
            raise ValueError(f"Invalid model profile fields in {args.model_profile}: {exc}") from exc
    else:
        base = MODEL_PRESETS[args.preset]

    d = asdict(base)
    if args.model_name is not None:
        d["name"] = args.model_name
    if args.model_arch is not None:
        d["arch"] = args.model_arch
    if args.total_params_b is not None:
        d["total_params_b"] = args.total_params_b
    if args.active_params_b is not None:
        d["active_params_b"] = args.active_params_b
    if args.weight_bpw is not None:
        d["weight_bpw"] = args.weight_bpw
    if args.ctx_len is not None:
        d["ctx_len"] = args.ctx_len
    if args.kv_bytes_per_tok is not None:
        d["kv_bytes_per_tok"] = args.kv_bytes_per_tok
    if args.sparse_kv_ratio is not None:
        d["sparse_kv_ratio"] = args.sparse_kv_ratio
    if args.extra_traffic_mb is not None:
        d["extra_traffic_mb"] = args.extra_traffic_mb
    if args.decode_traffic_mb is not None:
        d["decode_traffic_mb_override"] = args.decode_traffic_mb
    if args.prefill_gflops is not None:
        d["prefill_gflops_override"] = args.prefill_gflops
    if args.mtp_al is not None:
        d["mtp_accepted_length"] = args.mtp_al
    return ModelSpec(**d)


def run_self_test() -> int:
    """Run offline self-test exercising all 4 pillars (KLD, Roofline, Power, WDDM)."""
    with tempfile.TemporaryDirectory(prefix="day0_harness_selftest_") as tmp:
        root = Path(tmp)
        base_f = root / "base.logits"
        cand_f = root / "cand.logits"
        logits = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0]
        kld_mod._write_headered_f32(base_f, 1, 8, logits)
        kld_mod._write_headered_f32(cand_f, 1, 8, [x + 0.005 for x in logits])

        adlx_f = root / "adlx.json"
        adlx_f.write_text(
            json.dumps(
                {
                    "samples": [
                        {"t_mono": 0.0, "tbp_w": 212.0, "cpu_pkg_w": 45.0, "vram_used_mib": 13800.0, "pagefile_pct": 1.2},
                        {"t_mono": 10.0, "tbp_w": 212.0, "cpu_pkg_w": 45.0, "vram_used_mib": 14100.0, "pagefile_pct": 1.3},
                    ]
                }
            ),
            encoding="utf-8",
        )

        out_json = root / "day0.json"
        out_md = root / "day0.md"
        rc = main(
            [
                "--preset", "gemma5-27b-q4km",
                "--kld-baseline", str(base_f),
                "--kld-candidate", f"q4km={cand_f}",
                "--decode-tok-s", "32.0",
                "--prefill-tok-s", "1100.0",
                "--tokens-out", "320",
                "--adlx-json", str(adlx_f),
                "--peak-ram-mib", "18432",
                "--fail-on-reject",
                "--out-json", str(out_json),
                "--out-md", str(out_md),
                "--quiet",
            ]
        )
        assert rc == 0, f"Expected rc=0, got {rc}"
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        assert rep["verdict"]["status"] == VERDICT_PASS_GOLD
        assert rep["kld_gate"]["grade"] == kld_mod.GRADE_GOLD
        assert rep["wddm_compliance"]["passed"] is True
        assert rep["power_telemetry"]["efficiency"]["gpu_tok_per_j"] > 0.0
        assert rep["power_telemetry"]["efficiency"]["gpu_yen_per_1m_out_tok"] > 0.0
        assert "# Day-0 Universal Evaluation Report" in out_md.read_text(encoding="utf-8")
    print("[self-test] PASS: Day-0 universal evaluation harness verified across all 4 pillars.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="day0_universal_eval_harness.py",
        description="Unified model-agnostic Day-0 KLD + RX 7800 XT Roofline + 31 JPY/kWh Telemetry + Win11 WDDM 0-SSD Harness.",
    )
    p.add_argument("--self-test", action="store_true", help="Run built-in 4-pillar self-test and exit.")

    # Model-agnostic profile
    mg = p.add_argument_group("Model Profile (Model-Agnostic)")
    mg.add_argument("--preset", choices=sorted(MODEL_PRESETS.keys()), default="custom")
    mg.add_argument("--model-profile", type=Path, help="Path to JSON ModelSpec file.")
    mg.add_argument("--model-name", type=str)
    mg.add_argument("--model-arch", type=str)
    mg.add_argument("--total-params-b", type=float)
    mg.add_argument("--active-params-b", type=float)
    mg.add_argument("--weight-bpw", type=float)
    mg.add_argument("--ctx-len", type=int)
    mg.add_argument("--kv-bytes-per-tok", type=float)
    mg.add_argument("--sparse-kv-ratio", type=float)
    mg.add_argument("--extra-traffic-mb", type=float)
    mg.add_argument("--decode-traffic-mb", type=float, help="Override T=1 decode traffic in MB/tok.")
    mg.add_argument("--prefill-gflops", type=float, help="Override prefill GFLOPs/tok.")
    mg.add_argument("--mtp-al", type=float, help="Mean accepted length for MTP/speculative decode (default 1.0).")

    # Pillar 1: KLD Gate
    kg = p.add_argument_group("Pillar 1: Fixed-Baseline KLD Gate")
    kg.add_argument("--kld-baseline", type=Path, help="Baseline logit dump file or directory.")
    kg.add_argument("--kld-candidate", action="append", default=[], metavar="[NAME=]PATH")
    kg.add_argument("--kld-candidates-dir", type=Path)
    kg.add_argument("--kld-format", choices=("auto", "headered", "raw"), default="auto")
    kg.add_argument("--kld-vocab-size", type=int, default=None)
    kg.add_argument("--kld-gold-max", type=float, default=DEFAULT_GOLD_MAX_KL)
    kg.add_argument("--kld-silver-max", type=float, default=DEFAULT_SILVER_MAX_KL)
    kg.add_argument("--kld-value", type=float, default=None, help="Precomputed KL_max value (CI/dry-run).")

    # Pillar 2: Benchmark / Roofline
    bg = p.add_argument_group("Pillar 2: Benchmark & RX 7800 XT Roofline")
    bg.add_argument("--bench-cmd", type=str, help="Command to execute and parse tok/s metrics from.")
    bg.add_argument(
        "--bench-timeout-s",
        type=float,
        default=DEFAULT_BENCH_TIMEOUT_S,
        help="Timeout in seconds for --bench-cmd (default 1800s; <= 0 disables).",
    )
    bg.add_argument("--bench-json", type=Path, help="Pre-recorded benchmark JSON file.")
    bg.add_argument("--decode-tok-s", type=float, default=None)
    bg.add_argument("--prefill-tok-s", type=float, default=None)
    bg.add_argument("--tokens-out", type=int, default=512)
    bg.add_argument("--tokens-in-uncached", type=int, default=0)
    bg.add_argument("--tokens-in-cached", type=int, default=0)
    bg.add_argument("--duration-s", type=float, default=None)
    bg.add_argument("--min-decode-bw-pct", type=float, default=None, help="Optional gate floor (% of 624 GB/s).")

    # Pillar 3: Power Telemetry
    pg = p.add_argument_group("Pillar 3: HWiNFO64 / ADLX Power Telemetry")
    pg.add_argument("--hwinfo-csv", type=Path, help="HWiNFO64 CSV log file.")
    pg.add_argument("--adlx-json", type=Path, help="AMD ADLX JSON telemetry log file.")
    pg.add_argument("--adlx-csv", type=Path, help="AMD ADLX / Adrenalin CSV telemetry log file.")
    pg.add_argument("--live-hwinfo-sm2", action="store_true", help="Sample live HWiNFO64 SM2 during --bench-cmd on Win11.")
    pg.add_argument("--interval-ms", type=int, default=200)
    pg.add_argument("--fallback-gpu-w", type=float, default=212.0, help="Fallback GPU power [W] if no log/SM2 provided.")
    pg.add_argument("--fallback-cpu-w", type=float, default=45.0)
    pg.add_argument("--yen-per-kwh", type=float, default=DEFAULT_YEN_PER_KWH)
    pg.add_argument("--sys-base-w", type=float, default=35.0)
    pg.add_argument("--psu-efficiency", type=float, default=0.90)
    pg.add_argument("--max-yen-per-1m-tok", type=float, default=None)

    # Pillar 4: Win11 WDDM 0-SSD & Memory Compliance
    wg = p.add_argument_group("Pillar 4: Win11 WDDM 0-SSD & 14.50 GiB VRAM / 25.50 GiB RAM")
    wg.add_argument("--peak-vram-mib", type=float, default=None)
    wg.add_argument("--peak-ram-mib", type=float, default=None)
    wg.add_argument("--shared-vram-spill-mib", type=float, default=None)
    wg.add_argument("--ssd-read-mb-decode", type=float, default=None)
    wg.add_argument("--hard-page-faults", type=int, default=None)
    wg.add_argument("--pagefile-delta-pct", type=float, default=None)
    wg.add_argument("--max-vram-gib", type=float, default=WIN11_MAX_VRAM_GIB)
    wg.add_argument("--max-ram-gib", type=float, default=WIN11_MAX_RAM_GIB)
    wg.add_argument("--no-os-memory-probe", action="store_true", help="Disable live Win32 GlobalMemoryStatusEx probe.")

    # Output & Gate Control
    og = p.add_argument_group("Output & Gate Control")
    og.add_argument("--fail-on-reject", action="store_true", help="Exit 1 if unified Day-0 gate fails.")
    og.add_argument("--out-json", type=Path)
    og.add_argument("--out-md", type=Path)
    og.add_argument("--json", action="store_true", help="Print JSON report to stdout instead of Markdown.")
    og.add_argument("--quiet", action="store_true")
    return p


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


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    bench_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    hwinfo_reader_factory: Callable[[], Any] = telem_mod.HWiNFOSharedMemoryReader,
    memory_probe: Optional[Win11SystemMemoryProbe] = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    try:
        model = load_model_spec(args)

        # Optional live HWiNFO64 SM2 sampler wrapping --bench-cmd
        live_samples: List[telem_mod.PowerSample] = []
        sampler: Optional[telem_mod.PowerSamplerThread] = None
        reader: Optional[Any] = None
        try:
            if args.live_hwinfo_sm2 and args.bench_cmd:
                reader = hwinfo_reader_factory()
                sampler = telem_mod.PowerSamplerThread(reader, interval_s=max(0.05, args.interval_ms / 1000.0))
                sampler.start()
            if args.bench_cmd:
                bench_timeout = (
                    args.bench_timeout_s
                    if args.bench_timeout_s is not None and math.isfinite(args.bench_timeout_s) and args.bench_timeout_s > 0
                    else None
                )
                meas = run_benchmark_command(
                    args.bench_cmd,
                    runner=bench_runner,
                    fallback_tokens_out=args.tokens_out,
                    timeout_s=bench_timeout,
                )
            elif args.bench_json is not None:
                meas = parse_benchmark_output(
                    args.bench_json.read_text(encoding="utf-8", errors="replace"),
                    fallback_tokens_out=args.tokens_out,
                )
            else:
                if args.decode_tok_s is None and args.prefill_tok_s is None:
                    parser.error("Provide --bench-cmd, --bench-json, or --decode-tok-s / --prefill-tok-s.")
                dec = args.decode_tok_s or 0.0
                pf = args.prefill_tok_s or 0.0
                dur = args.duration_s if args.duration_s is not None else ((args.tokens_out / dec) if dec > 0 else 1.0)
                meas = BenchmarkMeasurement(
                    decode_tok_s=dec,
                    prefill_tok_s=pf,
                    tokens_out=args.tokens_out,
                    tokens_in_uncached=args.tokens_in_uncached,
                    tokens_in_cached=args.tokens_in_cached,
                    duration_s=dur,
                    raw_source="direct_cli",
                )
        finally:
            if sampler is not None:
                live_samples = sampler.stop()
            if reader is not None:
                reader.close()

        # Pillar 1: KLD Gate
        cand_specs = [kld_mod.parse_candidate_spec(s) for s in args.kld_candidate]
        kld_result = evaluate_kld_pillar(
            baseline=args.kld_baseline,
            candidate_specs=cand_specs,
            candidates_dir=args.kld_candidates_dir,
            fmt=args.kld_format,
            vocab_size=args.kld_vocab_size,
            gold_max=args.kld_gold_max,
            silver_max=args.kld_silver_max,
            precomputed_kl=args.kld_value,
        )

        # Pillar 3: Power Telemetry
        est_dur = meas.duration_s if meas.duration_s > 0 else ((meas.tokens_out / meas.decode_tok_s) if meas.decode_tok_s > 0 else 1.0)
        if live_samples:
            if len(live_samples) == 1:
                s0 = live_samples[0]
                live_samples = [s0, replace(s0, t_mono=s0.t_mono + est_dur, poll_time=s0.poll_time + 1)]
            power_samples = live_samples
            telem_source = "hwinfo64_sm2_live"
        elif args.hwinfo_csv is not None:
            power_samples = telem_mod.load_hwinfo_csv(args.hwinfo_csv)
            telem_source = f"hwinfo64_csv:{args.hwinfo_csv.name}"
        elif args.adlx_json is not None:
            power_samples = load_adlx_json(args.adlx_json)
            telem_source = f"adlx_json:{args.adlx_json.name}"
        elif args.adlx_csv is not None:
            power_samples = load_adlx_csv(args.adlx_csv)
            telem_source = f"adlx_csv:{args.adlx_csv.name}"
        else:
            power_samples = build_synthetic_samples(
                gpu_w=args.fallback_gpu_w,
                duration_s=est_dur,
                cpu_pkg_w=args.fallback_cpu_w,
                vram_used_mib=args.peak_vram_mib,
            )
            telem_source = "synthetic_fallback"

        # Pillar 4: Win11 WDDM 0-SSD & Memory Compliance
        probe = None if args.no_os_memory_probe else (memory_probe or Win11SystemMemoryProbe())
        wddm_snap = build_wddm_snapshot(
            meas,
            power_samples,
            override_vram_mib=args.peak_vram_mib,
            override_ram_mib=args.peak_ram_mib,
            override_shared_vram_spill_mib=args.shared_vram_spill_mib,
            override_ssd_read_mb=args.ssd_read_mb_decode,
            override_hard_page_faults=args.hard_page_faults,
            override_pagefile_delta_pct=args.pagefile_delta_pct,
            system_probe=probe,
        )
        wddm_limits = WddmComplianceLimits(
            max_vram_gib=args.max_vram_gib,
            max_ram_gib=args.max_ram_gib,
        )

        report = run_day0_evaluation(
            model=model,
            measurement=meas,
            kld_result=kld_result,
            power_samples=power_samples,
            telemetry_source=telem_source,
            wddm_snapshot=wddm_snap,
            wddm_limits=wddm_limits,
            yen_per_kwh=args.yen_per_kwh,
            sys_base_w=args.sys_base_w,
            psu_efficiency=args.psu_efficiency,
            min_decode_bw_pct=args.min_decode_bw_pct,
            max_yen_per_1m_out_tok=args.max_yen_per_1m_tok,
        )
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    md_text = render_markdown_report(report)
    json_text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    try:
        if args.out_json is not None:
            _atomic_write_text(args.out_json, json_text)
        if args.out_md is not None:
            _atomic_write_text(args.out_md, md_text)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not args.quiet:
        sys.stdout.write(json_text if args.json else md_text)

    if args.fail_on_reject and not report["verdict"]["gate_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
