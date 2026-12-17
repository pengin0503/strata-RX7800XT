"""Portable power-trace structures, offline CSV loading and energy accounting.

These calculations are also used for historical HWiNFO logs; live Windows
Shared Memory bindings are intentionally not part of the current branch.
"""
from __future__ import annotations

import csv
import datetime as dt
import itertools
import math
import re
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple


METRIC_PATTERNS: Dict[str, List[re.Pattern[str]]] = {
    "sclk_mhz":       [re.compile(r"^GPU Clock$", re.I), re.compile(r"GPU Effective Clock", re.I), re.compile(r"GPU Core Clock", re.I)],
    "mclk_mhz":       [re.compile(r"^GPU Memory Clock$", re.I)],
    "temp_hotspot_c": [re.compile(r"GPU Hot\s*Spot Temperature", re.I), re.compile(r"GPU Junction Temperature", re.I)],
    "temp_edge_c":    [re.compile(r"^GPU Temperature$", re.I), re.compile(r"^GPU Edge Temperature$", re.I)],
    "temp_mem_c":     [re.compile(r"GPU Memory Junction Temperature", re.I), re.compile(r"GPU Memory Temperature", re.I)],
    "tbp_w":          [re.compile(r"GPU Total Board Power", re.I), re.compile(r"GPU TBP", re.I)],
    "ppt_w":          [re.compile(r"GPU PPT", re.I), re.compile(r"GPU Total Power", re.I), re.compile(r"GPU ASIC Power", re.I), re.compile(r"GPU Core Power", re.I)],
    "voltage_mv":     [re.compile(r"GPU Core Voltage.*VDDCR_GFX", re.I), re.compile(r"^GPU Core Voltage$", re.I)],
    "fan_rpm":        [re.compile(r"^GPU Fan\s*1?$", re.I), re.compile(r"GPU Fan.*RPM", re.I)],
    "vram_used_mib":  [re.compile(r"GPU D3D Memory Dedicated", re.I), re.compile(r"GPU Memory Allocated", re.I)],
}

CPU_PKG_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"CPU Package Power\s*\(SMU\)", re.I),
    re.compile(r"^CPU Package Power$", re.I),
    re.compile(r"^CPU PPT$", re.I),
]

_UNIT_STRIP_RE = re.compile(r"\s*\[[^\]]*\]\s*$")
_UNIT_EXTRACT_RE = re.compile(r"\[([^\]]*)\]")
_ALL_CSV_PATTERNS: Dict[str, List[re.Pattern[str]]] = {
    **METRIC_PATTERNS,
    "cpu_pkg_w": CPU_PKG_PATTERNS,
    "pagefile_pct": [re.compile(r"Page File Usage", re.I)],
}
_HWINFO_TS_FORMATS: Tuple[str, ...] = (
    "%d.%m.%Y %H:%M:%S.%f",
    "%d.%m.%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
)


def _parse_hwinfo_ts(d_s: str, t_s: str) -> Optional[float]:
    """Fast timestamp parser for HWiNFO64 Date/Time columns."""
    if len(d_s) == 10 and d_s[4] == "-" and d_s[7] == "-":
        try:
            return dt.datetime.fromisoformat(f"{d_s} {t_s}").timestamp()
        except ValueError:
            pass
    elif len(d_s) == 10 and d_s[2] == "." and d_s[5] == ".":
        # Convert DD.MM.YYYY -> YYYY-MM-DD for C-level fromisoformat
        try:
            return dt.datetime.fromisoformat(f"{d_s[6:10]}-{d_s[3:5]}-{d_s[0:2]} {t_s}").timestamp()
        except ValueError:
            pass
    dt_str = f"{d_s} {t_s}"
    for fmt in _HWINFO_TS_FORMATS:
        try:
            return dt.datetime.strptime(dt_str, fmt).timestamp()
        except ValueError:
            continue
    return None


@dataclass
class PowerSample:
    t_mono: float
    poll_time: int
    sclk_mhz: Optional[float] = None
    mclk_mhz: Optional[float] = None
    temp_hotspot_c: Optional[float] = None
    temp_edge_c: Optional[float] = None
    temp_mem_c: Optional[float] = None
    tbp_w: Optional[float] = None
    ppt_w: Optional[float] = None
    voltage_mv: Optional[float] = None
    fan_rpm: Optional[float] = None
    vram_used_mib: Optional[float] = None
    cpu_pkg_w: Optional[float] = None
    pagefile_pct: Optional[float] = None

    @property
    def gpu_effective_w(self) -> float:
        if self.tbp_w is not None and math.isfinite(self.tbp_w) and self.tbp_w > 0:
            return self.tbp_w
        if self.ppt_w is not None and math.isfinite(self.ppt_w) and self.ppt_w > 0:
            return self.ppt_w
        return 0.0


@dataclass
class CostConfig:
    yen_per_kwh: float = 31.0        # Default 31 JPY/kWh
    sys_base_w: float = 35.0         # DDR5 + MB + NVMe + Fan DC estimate [W]
    psu_efficiency: float = 0.90     # 80+ Gold PSU efficiency
    usd_jpy: float = 150.0           # FX rate for Neon API comparison
    neon_in_usd_1m: float = 3.00     # Standard input $/1M tok
    neon_cache_usd_1m: float = 0.15  # Cached input $/1M tok
    neon_out_usd_1m: float = 15.00   # Output (incl. thinking) $/1M tok


def _normalize_unit(metric: str, val: float, unit: str) -> Optional[float]:
    if not math.isfinite(val):
        return None
    u = unit.strip().lower()
    if metric == "voltage_mv" and u == "v":
        return round(val * 1000.0, 2)
    if metric == "vram_used_mib" and u in ("gb", "gib"):
        return round(val * 1024.0, 2)
    return round(val, 3)


class PowerSampleReader(Protocol):
    def read_once(self) -> PowerSample: ...


class PowerSamplerThread:
    """Background sampler for an injected power trace reader."""

    def __init__(self, reader: PowerSampleReader, interval_s: float = 0.2) -> None:
        self.reader = reader
        self.interval_s = interval_s
        self.samples: List[PowerSample] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="hwinfo-sampler", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        next_t = time.perf_counter()
        while not self._stop.is_set():
            try:
                self.samples.append(self.reader.read_once())
            except Exception as exc:
                self.error = str(exc)
                break
            next_t += self.interval_s
            wait_s = next_t - time.perf_counter()
            if wait_s > 0:
                self._stop.wait(wait_s)

    def stop(self) -> List[PowerSample]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        return self.samples


def load_hwinfo_csv(csv_path: Path, start_epoch: Optional[float] = None, end_epoch: Optional[float] = None) -> List[PowerSample]:
    """Fallback parser for HWiNFO64 CSV logs."""
    samples: List[PowerSample] = []
    with csv_path.open("r", encoding="cp1252", errors="replace", newline="") as f:
        reader = csv.reader(f)
        cols = next(reader, None)
        if not cols:
            return samples
        date_idx: Optional[int] = None
        time_idx: Optional[int] = None
        parsed_cols: List[Tuple[int, str, str]] = []
        for idx, col in enumerate(cols):
            if col == "Date" and date_idx is None:
                date_idx = idx
            elif col == "Time" and time_idx is None:
                time_idx = idx
            lbl = _UNIT_STRIP_RE.sub("", col).strip()
            um = _UNIT_EXTRACT_RE.search(col)
            parsed_cols.append((idx, lbl, um.group(1) if um else ""))
        if date_idx is None or time_idx is None:
            return samples

        col_specs: List[Tuple[str, int, str]] = []
        for key, pats in _ALL_CSV_PATTERNS.items():
            matched = False
            for pat in pats:
                for idx, lbl, unit in parsed_cols:
                    if pat.search(lbl):
                        col_specs.append((key, idx, unit))
                        matched = True
                        break
                if matched:
                    break

        min_dt_idx = max(date_idx, time_idx)
        for row in reader:
            n_cols = len(row)
            if n_cols <= min_dt_idx:
                continue
            d_s = row[date_idx].strip()
            t_s = row[time_idx].strip()
            if not d_s or not t_s or d_s.lower() == "date":
                continue
            ts = _parse_hwinfo_ts(d_s, t_s)
            if ts is None:
                continue
            if start_epoch is not None and ts < start_epoch:
                continue
            if end_epoch is not None and ts > end_epoch:
                continue
            vals: Dict[str, Optional[float]] = {}
            for k, idx, unit in col_specs:
                if idx >= n_cols:
                    vals[k] = None
                    continue
                raw = row[idx].strip()
                if not raw:
                    vals[k] = None
                    continue
                try:
                    vals[k] = _normalize_unit(k, float(raw), unit)
                except ValueError:
                    vals[k] = None
            samples.append(PowerSample(t_mono=ts, poll_time=int(ts), **vals))
    return samples


def integrate_trapezoid_j(samples: List[PowerSample], power_fn: Callable[[PowerSample], float]) -> float:
    if len(samples) < 2:
        return 0.0
    total_j = 0.0
    isfinite = math.isfinite
    for a, b in itertools.pairwise(samples):
        delta = b.t_mono - a.t_mono
        if isfinite(delta) and delta > 0.0:
            pa = power_fn(a)
            pb = power_fn(b)
            if isfinite(pa) and isfinite(pb):
                total_j += 0.5 * (pa + pb) * delta
    return total_j


def summarize_telemetry_and_cost(
    samples: List[PowerSample],
    tokens_out: int,
    tokens_in_uncached: int = 0,
    tokens_in_cached: int = 0,
    idle_sys_ac_w: float = 0.0,
    cfg: CostConfig = CostConfig(),
) -> Dict[str, Any]:
    psu_eff = cfg.psu_efficiency if (math.isfinite(cfg.psu_efficiency) and cfg.psu_efficiency > 0) else 0.90
    sys_base_w = cfg.sys_base_w if (math.isfinite(cfg.sys_base_w) and cfg.sys_base_w >= 0) else 35.0
    idle_w = idle_sys_ac_w if (math.isfinite(idle_sys_ac_w) and idle_sys_ac_w >= 0) else 0.0

    def sys_ac_w(s: PowerSample) -> float:
        cpu_w = s.cpu_pkg_w if (s.cpu_pkg_w is not None and math.isfinite(s.cpu_pkg_w) and s.cpu_pkg_w > 0) else 45.0
        return (s.gpu_effective_w + cpu_w + sys_base_w) / psu_eff

    e_gpu_j = integrate_trapezoid_j(samples, lambda s: s.gpu_effective_w)
    e_sys_j = integrate_trapezoid_j(samples, sys_ac_w)
    e_net_j = integrate_trapezoid_j(samples, lambda s: max(0.0, sys_ac_w(s) - idle_w))

    e_gpu_wh = e_gpu_j / 3600.0
    e_sys_wh = e_sys_j / 3600.0
    e_net_wh = e_net_j / 3600.0

    denom = max(1, tokens_out)
    gpu_j_tok = e_gpu_j / denom
    sys_j_tok = e_sys_j / denom
    gpu_kwh_1m = gpu_j_tok / 3.6
    sys_kwh_1m = sys_j_tok / 3.6
    net_kwh_1m = (e_net_j / denom) / 3.6

    local_gpu_yen = (e_gpu_wh / 1000.0) * cfg.yen_per_kwh
    local_sys_yen = (e_sys_wh / 1000.0) * cfg.yen_per_kwh
    neon_usd = (
        tokens_in_uncached * cfg.neon_in_usd_1m
        + tokens_in_cached * cfg.neon_cache_usd_1m
        + tokens_out * cfg.neon_out_usd_1m
    ) / 1_000_000.0
    neon_yen = neon_usd * cfg.usd_jpy

    def _stats(attr: str) -> Dict[str, Optional[float]]:
        xs = [v for s in samples if (v := getattr(s, attr)) is not None and math.isfinite(v)]
        if not xs:
            return {"avg": None, "min": None, "max": None}
        return {"avg": round(statistics.mean(xs), 2), "min": round(min(xs), 2), "max": round(max(xs), 2)}

    raw_dur = (samples[-1].t_mono - samples[0].t_mono) if len(samples) >= 2 else 0.0
    duration_s = raw_dur if (math.isfinite(raw_dur) and raw_dur >= 0.0) else 0.0
    has_valid_tbp = any(s.tbp_w is not None and math.isfinite(s.tbp_w) and s.tbp_w > 0 for s in samples)
    return {
        "samples": len(samples),
        "unique_poll_ticks": len({s.poll_time for s in samples}),
        "duration_s": round(duration_s, 2),
        "yen_per_kwh": cfg.yen_per_kwh,
        "sensors": {
            "gpu_w": _stats("tbp_w") if has_valid_tbp else _stats("ppt_w"),
            "cpu_pkg_w": _stats("cpu_pkg_w"),
            "sclk_mhz": _stats("sclk_mhz"),
            "mclk_mhz": _stats("mclk_mhz"),
            "temp_hotspot_c": _stats("temp_hotspot_c"),
            "temp_edge_c": _stats("temp_edge_c"),
            "voltage_mv": _stats("voltage_mv"),
            "vram_used_mib": _stats("vram_used_mib"),
        },
        "energy_and_cost": {
            "gpu_energy_wh": round(e_gpu_wh, 6),
            "sys_ac_energy_wh": round(e_sys_wh, 6),
            "sys_net_energy_wh": round(e_net_wh, 6),
            "gpu_j_per_tok": round(gpu_j_tok, 4),
            "sys_ac_j_per_tok": round(sys_j_tok, 4),
            "gpu_kwh_per_1m_tok": round(gpu_kwh_1m, 4),
            "sys_ac_kwh_per_1m_tok": round(sys_kwh_1m, 4),
            "gpu_yen_per_1m_tok": round(gpu_kwh_1m * cfg.yen_per_kwh, 2),
            "sys_ac_yen_per_1m_tok": round(sys_kwh_1m * cfg.yen_per_kwh, 2),
            "sys_net_yen_per_1m_tok": round(net_kwh_1m * cfg.yen_per_kwh, 2),
            "session_local_gpu_yen": round(local_gpu_yen, 4),
            "session_local_sys_yen": round(local_sys_yen, 4),
            "session_neon_api_yen": round(neon_yen, 4),
            "neon_vs_local_sys_ratio": round(neon_yen / local_sys_yen, 1) if local_sys_yen > 0 else None,
        },
    }
