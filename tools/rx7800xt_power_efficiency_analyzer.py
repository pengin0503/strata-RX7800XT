#!/usr/bin/env python3
"""rx7800xt_power_efficiency_analyzer.py — Dual-OS (Windows 11 HWiNFO64 CSV + Linux
rocm-smi --json / amdgpu sysfs CSV & JSONL) power, thermal, and JPY/1M-token
efficiency analyzer for AMD Radeon RX 7800 XT (gfx1101, 16 GiB).

Python 3.11+ stdlib-only (zero external dependencies).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import statistics
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# =============================================================================
# Hardware & Compliance Defaults (RX 7800 XT / Navi 32 / gfx1101)
# =============================================================================

DGPU_MIN_VRAM_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB threshold to skip Ryzen iGPU
BYTES_PER_MIB = 1024.0 * 1024.0

DEFAULT_JPY_PER_KWH = 31.0
DEFAULT_PPT_LIMIT_W = 212.0
DEFAULT_VOLTAGE_CAP_MV = 1050.0

DEFAULT_TEMP_HOTSPOT_WARN_C = 95.0
DEFAULT_TEMP_HOTSPOT_THROTTLE_C = 105.0
DEFAULT_TEMP_EDGE_WARN_C = 80.0
DEFAULT_TEMP_EDGE_THROTTLE_C = 90.0
DEFAULT_TEMP_MEM_WARN_C = 90.0
DEFAULT_TEMP_MEM_THROTTLE_C = 100.0

# HWiNFO64 CSV column regexes (aligned with tools/win11_hwinfo_telemetry.py)
HWINFO_METRIC_PATTERNS: Dict[str, List[re.Pattern[str]]] = {
    "sclk_mhz": [re.compile(r"^GPU Clock$", re.I), re.compile(r"GPU Effective Clock", re.I), re.compile(r"GPU Core Clock", re.I)],
    "mclk_mhz": [re.compile(r"^GPU Memory Clock$", re.I)],
    "temp_hotspot_c": [re.compile(r"GPU Hot\s*Spot Temperature", re.I), re.compile(r"GPU Junction Temperature", re.I)],
    "temp_edge_c": [re.compile(r"^GPU Temperature$", re.I), re.compile(r"^GPU Edge Temperature$", re.I)],
    "temp_mem_c": [re.compile(r"GPU Memory Junction Temperature", re.I), re.compile(r"GPU Memory Temperature", re.I)],
    "tbp_w": [re.compile(r"GPU Total Board Power", re.I), re.compile(r"GPU TBP", re.I)],
    "ppt_w": [re.compile(r"GPU PPT", re.I), re.compile(r"GPU Total Power", re.I), re.compile(r"GPU ASIC Power", re.I), re.compile(r"GPU Core Power", re.I)],
    "voltage_mv": [re.compile(r"GPU Core Voltage.*VDDCR_GFX", re.I), re.compile(r"^GPU Core Voltage$", re.I)],
    "fan_rpm": [re.compile(r"^GPU Fan\s*1?$", re.I), re.compile(r"GPU Fan.*RPM", re.I)],
    "vram_used_mib": [re.compile(r"GPU D3D Memory Dedicated", re.I), re.compile(r"GPU Memory Allocated", re.I)],
    "cpu_pkg_w": [re.compile(r"CPU Package Power\s*\(SMU\)", re.I), re.compile(r"^CPU Package Power$", re.I), re.compile(r"^CPU PPT$", re.I)],
    "thermal_throttling": [re.compile(r"GPU Thermal Throttling", re.I), re.compile(r"Thermal Throttling", re.I)],
}

HWINFO_DATETIME_FORMATS = (
    "%d.%m.%Y %H:%M:%S.%f",
    "%d.%m.%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y %H:%M:%S.%f",
    "%m/%d/%Y %H:%M:%S",
)

_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_HWINFO_UNIT_SUFFIX_RE = re.compile(r"\s*\[[^\]]*\]\s*$")
_HWINFO_UNIT_RE = re.compile(r"\[([^\]]*)\]")
_NA_TOKENS = frozenset({"N/A", "NA", "NONE", "NULL", "-", "NAN", "INF", "-INF", "+INF"})
_BOOL_TRUE = frozenset({"true", "yes", "1", "on", "active"})
_BOOL_FALSE = frozenset({"false", "no", "0", "off", "none", "inactive"})


@dataclass
class TelemetrySample:
    """Unified Dual-OS telemetry sample."""
    timestamp_s: float
    source: str  # hwinfo_csv | amdgpu_sysfs_csv | rocm_smi_json | rocm_telemetry_jsonl
    ppt_w: Optional[float] = None
    tbp_w: Optional[float] = None
    voltage_mv: Optional[float] = None
    temp_edge_c: Optional[float] = None
    temp_hotspot_c: Optional[float] = None
    temp_mem_c: Optional[float] = None
    sclk_mhz: Optional[float] = None
    mclk_mhz: Optional[float] = None
    fan_rpm: Optional[float] = None
    vram_used_mib: Optional[float] = None
    gpu_busy_pct: Optional[float] = None
    cpu_pkg_w: Optional[float] = None
    swap_used_mib: Optional[float] = None
    zero_ssd_ok: Optional[bool] = None
    thermal_throttling: Optional[bool] = None

    @property
    def gpu_effective_w(self) -> float:
        """Primary GPU power draw for energy/cost integration (prefers TBP, else PPT)."""
        if self.tbp_w is not None and math.isfinite(self.tbp_w) and self.tbp_w > 0:
            return self.tbp_w
        if self.ppt_w is not None and math.isfinite(self.ppt_w) and self.ppt_w > 0:
            return self.ppt_w
        return 0.0

    @property
    def ppt_or_power_w(self) -> Optional[float]:
        """PPT power reading for <= 212W compliance (prefers explicit PPT, else TBP)."""
        return self.ppt_w if self.ppt_w is not None else self.tbp_w


@dataclass
class AnalyzerConfig:
    """Cost, power, voltage, and thermal compliance configuration."""
    jpy_per_kwh: float = DEFAULT_JPY_PER_KWH
    ppt_limit_w: float = DEFAULT_PPT_LIMIT_W
    voltage_cap_mv: float = DEFAULT_VOLTAGE_CAP_MV
    temp_hotspot_warn_c: float = DEFAULT_TEMP_HOTSPOT_WARN_C
    temp_hotspot_throttle_c: float = DEFAULT_TEMP_HOTSPOT_THROTTLE_C
    temp_edge_warn_c: float = DEFAULT_TEMP_EDGE_WARN_C
    temp_edge_throttle_c: float = DEFAULT_TEMP_EDGE_THROTTLE_C
    temp_mem_warn_c: float = DEFAULT_TEMP_MEM_WARN_C
    temp_mem_throttle_c: float = DEFAULT_TEMP_MEM_THROTTLE_C
    sys_base_w: float = 35.0
    default_cpu_pkg_w: float = 45.0
    psu_efficiency: float = 0.90


@dataclass
class ThermalAlert:
    severity: str  # "warning" | "critical"
    code: str
    sensor: str
    peak_c: Optional[float]
    threshold_c: Optional[float]
    sample_count: int
    message: str


# =============================================================================
# Parsing Helpers
# =============================================================================


def resolve_rocm_path(env: Optional[Dict[str, str]] = None) -> Path:
    """Resolve active ROCm installation root ($ROCM_PATH -> /opt/rocm-10.2* -> /opt/rocm)."""
    raw = ((os.environ if env is None else env).get("ROCM_PATH") or "").strip()
    if raw:
        return Path(raw)
    opt_dir = Path("/opt")
    if opt_dir.is_dir():
        try:
            for cand in sorted(opt_dir.glob("rocm-10.2*"), reverse=True):
                if cand.is_dir():
                    return cand
        except OSError:
            pass
    return Path("/opt/rocm")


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


def _parse_float(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        f = float(raw)
        return f if math.isfinite(f) else None
    s = str(raw).strip()
    if not s or s.upper() in _NA_TOKENS:
        return None
    m = _FLOAT_RE.search(s)
    if not m:
        return None
    f = float(m.group(0))
    return f if math.isfinite(f) else None


def _parse_bool(raw: Any) -> Optional[bool]:
    if raw is None or isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in _BOOL_TRUE:
        return True
    if s in _BOOL_FALSE:
        return False
    return None


def _parse_iso_timestamp(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        f = float(raw)
        return f if math.isfinite(f) else None
    s = str(raw).strip()
    if not s:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        pass
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return dt.datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def _normalize_hwinfo_unit(metric: str, val: float, unit: str) -> float:
    u = unit.strip().lower()
    if metric == "voltage_mv" and (u == "v" or (u == "" and 0.0 < val < 5.0)):
        return round(val * 1000.0, 2)
    if metric == "vram_used_mib" and u in ("gb", "gib"):
        return round(val * 1024.0, 2)
    return round(val, 3)


def _normalize_voltage_mv(val: Optional[float], key_hint: str = "") -> Optional[float]:
    if val is None:
        return None
    kh = key_hint.lower()
    if "(v)" in kh or kh.endswith("_v") or (0.0 < val < 5.0):
        return round(val * 1000.0, 2)
    return round(val, 2)


def _in_window(ts: float, start_epoch: Optional[float], end_epoch: Optional[float]) -> bool:
    return (start_epoch is None or ts >= start_epoch) and (end_epoch is None or ts <= end_epoch)


def _parse_json_records(text: str, *, allow_single_dict: bool = True) -> List[Dict[str, Any]]:
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, dict) and allow_single_dict:
            return [parsed]
        raise ValueError("Expected JSON object or array")
    except json.JSONDecodeError:
        records: List[Dict[str, Any]] = []
        for line in text.splitlines():
            s = line.strip()
            if s:
                item = json.loads(s)
                if isinstance(item, dict):
                    records.append(item)
        return records


def _row_to_telemetry_sample(
    rec: Mapping[str, Any],
    idx: int,
    source: str,
    start_epoch: Optional[float],
    end_epoch: Optional[float],
) -> Optional[TelemetrySample]:
    ts = _parse_iso_timestamp(rec.get("timestamp"))
    if ts is None:
        ts = float(idx)
    if not _in_window(ts, start_epoch, end_epoch):
        return None

    ppt_w = _parse_float(rec.get("ppt_w"))
    if ppt_w is None:
        ppt_w = _parse_float(rec.get("power_w"))
    voltage_raw = _parse_float(rec.get("voltage_mv"))
    voltage_hint = "voltage_mv"
    if voltage_raw is None:
        voltage_raw = _parse_float(rec.get("voltage_v"))
        voltage_hint = "voltage_v"
    hotspot_raw = rec.get("temp_junction_c") if rec.get("temp_junction_c") is not None else rec.get("temp_hotspot_c")
    throt_raw = rec.get("thermal_throttling") if rec.get("thermal_throttling") is not None else rec.get("throttled")

    return TelemetrySample(
        timestamp_s=ts,
        source=source,
        ppt_w=ppt_w,
        tbp_w=_parse_float(rec.get("tbp_w")),
        voltage_mv=_normalize_voltage_mv(voltage_raw, voltage_hint),
        temp_edge_c=_parse_float(rec.get("temp_edge_c")),
        temp_hotspot_c=_parse_float(hotspot_raw),
        temp_mem_c=_parse_float(rec.get("temp_mem_c")),
        sclk_mhz=_parse_float(rec.get("sclk_mhz")),
        mclk_mhz=_parse_float(rec.get("mclk_mhz")),
        vram_used_mib=_parse_float(rec.get("vram_used_mib")),
        gpu_busy_pct=_parse_float(rec.get("gpu_busy_pct")),
        cpu_pkg_w=_parse_float(rec.get("cpu_pkg_w")),
        swap_used_mib=_parse_float(rec.get("swap_used_mib")),
        zero_ssd_ok=_parse_bool(rec.get("zero_ssd_ok")),
        thermal_throttling=_parse_bool(throt_raw),
    )


# =============================================================================
# Input Format Detection & Parsers
# =============================================================================


def detect_input_format(path: Path) -> str:
    """Auto-detect Win11 HWiNFO64 CSV, Linux amdgpu sysfs CSV, rocm-smi JSON, or JSONL."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        head = fh.read(4096)
    stripped = head.lstrip()
    if not stripped:
        raise ValueError(f"Telemetry file is empty: {path}")

    if stripped[0] in ("{", "["):
        full_text = path.read_text(encoding="utf-8-sig", errors="replace").lstrip()
        try:
            obj = json.loads(full_text)
            if isinstance(obj, dict):
                return "rocm_telemetry_jsonl" if ("timestamp" in obj and ("power_w" in obj or "gpu_source" in obj)) else "rocm_smi_json"
            if isinstance(obj, list):
                return "rocm_telemetry_jsonl" if (obj and isinstance(obj[0], dict) and "gpu_source" in obj[0]) else "rocm_smi_json"
        except json.JSONDecodeError:
            obj = json.loads(full_text.splitlines()[0].strip())
            return "rocm_telemetry_jsonl" if (isinstance(obj, dict) and ("gpu_source" in obj or "power_w" in obj)) else "rocm_smi_json"

    first_line = stripped.splitlines()[0]
    lower_hdr = first_line.lower()
    if "timestamp" in lower_hdr and any(k in lower_hdr for k in ("power_w", "temp_junction_c", "gpu_source")):
        return "amdgpu_sysfs_csv"
    if "date" in lower_hdr and "time" in lower_hdr:
        return "hwinfo_csv"
    raise ValueError(f"Unrecognized telemetry format in {path} (header: {first_line[:120]!r})")


def parse_hwinfo_csv(
    path: Path,
    start_epoch: Optional[float] = None,
    end_epoch: Optional[float] = None,
) -> List[TelemetrySample]:
    """Parse Windows 11 HWiNFO64 CSV logs (cp1252 or UTF-8)."""
    raw_bytes = path.read_bytes()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("cp1252", errors="replace")

    reader = csv.DictReader(text.splitlines())
    parsed_cols = [
        (col, _HWINFO_UNIT_SUFFIX_RE.sub("", col).strip(), um.group(1) if (um := _HWINFO_UNIT_RE.search(col)) else "")
        for col in (reader.fieldnames or [])
    ]
    col_map: Dict[str, Tuple[str, str]] = {}
    for key, pats in HWINFO_METRIC_PATTERNS.items():
        for pat in pats:
            for col, lbl, unit in parsed_cols:
                if pat.search(lbl):
                    col_map[key] = (col, unit)
                    break
            if key in col_map:
                break

    samples: List[TelemetrySample] = []
    cached_fmt: Optional[str] = None
    for row in reader:
        d_s = (row.get("Date") or "").strip()
        t_s = (row.get("Time") or "").strip()
        if not d_s or not t_s or d_s.lower() == "date":
            continue
        dt_str = f"{d_s} {t_s}"
        ts: Optional[float] = None
        if cached_fmt is not None:
            try:
                ts = dt.datetime.strptime(dt_str, cached_fmt).timestamp()
            except ValueError:
                cached_fmt = None
        if ts is None:
            for fmt in HWINFO_DATETIME_FORMATS:
                try:
                    ts = dt.datetime.strptime(dt_str, fmt).timestamp()
                    cached_fmt = fmt
                    break
                except ValueError:
                    continue
        if ts is None or not _in_window(ts, start_epoch, end_epoch):
            continue

        kwargs: Dict[str, Any] = {}
        for key, (col, unit) in col_map.items():
            raw_val = row.get(col)
            if key == "thermal_throttling":
                kwargs[key] = _parse_bool(raw_val)
            else:
                num = _parse_float(raw_val)
                kwargs[key] = _normalize_hwinfo_unit(key, num, unit) if num is not None else None
        samples.append(TelemetrySample(timestamp_s=ts, source="hwinfo_csv", **kwargs))
    return samples


def parse_amdgpu_sysfs_csv(
    path: Path,
    start_epoch: Optional[float] = None,
    end_epoch: Optional[float] = None,
) -> List[TelemetrySample]:
    """Parse Linux amdgpu sysfs CSV from tools/ROCM-TELEMETRY-WATCH-LINUX.sh --format csv."""
    samples: List[TelemetrySample] = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for idx, row in enumerate(csv.DictReader(fh)):
            s = _row_to_telemetry_sample(row, idx, "amdgpu_sysfs_csv", start_epoch, end_epoch)
            if s is not None:
                samples.append(s)
    return samples


def parse_rocm_telemetry_jsonl(
    path: Path,
    start_epoch: Optional[float] = None,
    end_epoch: Optional[float] = None,
) -> List[TelemetrySample]:
    """Parse JSONL output from tools/ROCM-TELEMETRY-WATCH-LINUX.sh --format jsonl."""
    text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not text:
        return []
    samples: List[TelemetrySample] = []
    for idx, rec in enumerate(_parse_json_records(text, allow_single_dict=True)):
        s = _row_to_telemetry_sample(rec, idx, "rocm_telemetry_jsonl", start_epoch, end_epoch)
        if s is not None:
            samples.append(s)
    return samples


def _select_rocm_smi_dgpu(snapshot: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Select discrete GPU (>= 8 GiB VRAM) from rocm-smi --json dict, skipping iGPU."""
    best_dgpu: Optional[Tuple[float, Dict[str, Any]]] = None
    fallback: Optional[Tuple[float, Dict[str, Any]]] = None

    for key, info in snapshot.items():
        if not isinstance(info, dict) or key.lower() in ("system", "meta", "metadata"):
            continue
        total_vram_b: Optional[float] = None
        power_hint = 0.0
        for k, v in info.items():
            kl = k.lower()
            if "vram" in kl and "total" in kl and "used" not in kl:
                total_vram_b = _parse_float(v)
            elif "power" in kl and ("average" in kl or "socket" in kl or "package" in kl):
                pw = _parse_float(v)
                if pw is not None:
                    power_hint = max(power_hint, pw)

        if total_vram_b is not None and total_vram_b >= DGPU_MIN_VRAM_BYTES:
            if best_dgpu is None or total_vram_b > best_dgpu[0]:
                best_dgpu = (total_vram_b, info)
        else:
            score = (total_vram_b or 0.0) + power_hint * 1e6
            if fallback is None or score > fallback[0]:
                fallback = (score, info)

    if best_dgpu is not None:
        return best_dgpu[1]
    return fallback[1] if fallback is not None else None


def _parse_rocm_smi_snapshot(snapshot: Dict[str, Any], default_ts: float) -> Optional[TelemetrySample]:
    raw_ts = snapshot["timestamp"] if snapshot.get("timestamp") is not None else snapshot.get("t_s")
    ts = _parse_iso_timestamp(raw_ts)
    if ts is None:
        ts = default_ts
    card_container = snapshot.get("data") if isinstance(snapshot.get("data"), dict) else snapshot
    info = _select_rocm_smi_dgpu(card_container)
    if info is None:
        return None

    fields: Dict[str, Any] = {}
    for k, v in info.items():
        kl = k.lower()
        if "power" in kl and ("average" in kl or "socket" in kl or "package" in kl or kl == "power (w)"):
            val = _parse_float(v)
            if val is not None:
                fields["ppt_w"] = round(val, 2)
        elif "voltage" in kl or "vddcr_gfx" in kl:
            val = _parse_float(v)
            if val is not None:
                fields["voltage_mv"] = _normalize_voltage_mv(val, k)
        elif "temperature" in kl and "edge" in kl:
            fields["temp_edge_c"] = _parse_float(v)
        elif "temperature" in kl and ("junction" in kl or "hotspot" in kl):
            fields["temp_hotspot_c"] = _parse_float(v)
        elif "temperature" in kl and "memory" in kl:
            fields["temp_mem_c"] = _parse_float(v)
        elif "sclk" in kl:
            fields["sclk_mhz"] = _parse_float(v)
        elif "mclk" in kl:
            fields["mclk_mhz"] = _parse_float(v)
        elif "vram" in kl and "used" in kl:
            val = _parse_float(v)
            if val is not None:
                fields["vram_used_mib"] = round(val / BYTES_PER_MIB, 1) if val > 1_000_000 else round(val, 1)
        elif "gpu use" in kl:
            fields["gpu_busy_pct"] = _parse_float(v)
        elif "throttl" in kl:
            fields["thermal_throttling"] = _parse_bool(v)

    return TelemetrySample(timestamp_s=ts, source="rocm_smi_json", **fields)


def parse_rocm_smi_json(
    path: Path,
    sample_interval_s: float = 1.0,
    start_epoch: Optional[float] = None,
    end_epoch: Optional[float] = None,
) -> List[TelemetrySample]:
    """Parse Linux rocm-smi --json (single snapshot, JSON array, or JSONL stream)."""
    if not (math.isfinite(sample_interval_s) and sample_interval_s > 0.0):
        raise ValueError(f"sample_interval_s must be finite and > 0, got {sample_interval_s}")
    text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not text:
        return []
    samples: List[TelemetrySample] = []
    for idx, snap in enumerate(_parse_json_records(text, allow_single_dict=True)):
        s = _parse_rocm_smi_snapshot(snap, default_ts=idx * sample_interval_s)
        if s is not None and _in_window(s.timestamp_s, start_epoch, end_epoch):
            samples.append(s)
    return samples


def load_telemetry(
    path: Path,
    fmt: str = "auto",
    sample_interval_s: float = 1.0,
    start_epoch: Optional[float] = None,
    end_epoch: Optional[float] = None,
) -> Tuple[str, List[TelemetrySample]]:
    """Load telemetry samples from any supported Dual-OS source."""
    resolved_fmt = detect_input_format(path) if fmt == "auto" else fmt
    if resolved_fmt == "hwinfo_csv":
        return resolved_fmt, parse_hwinfo_csv(path, start_epoch=start_epoch, end_epoch=end_epoch)
    if resolved_fmt == "amdgpu_sysfs_csv":
        return resolved_fmt, parse_amdgpu_sysfs_csv(path, start_epoch=start_epoch, end_epoch=end_epoch)
    if resolved_fmt == "rocm_telemetry_jsonl":
        return resolved_fmt, parse_rocm_telemetry_jsonl(path, start_epoch=start_epoch, end_epoch=end_epoch)
    if resolved_fmt == "rocm_smi_json":
        return resolved_fmt, parse_rocm_smi_json(
            path, sample_interval_s=sample_interval_s, start_epoch=start_epoch, end_epoch=end_epoch
        )
    raise ValueError(f"Unsupported format: {resolved_fmt}")


# =============================================================================
# Energy Integration, Efficiency, Compliance & Thermal Throttling Analysis
# =============================================================================


def integrate_trapezoid_j(
    samples: Sequence[TelemetrySample],
    power_fn: Callable[[TelemetrySample], float],
) -> float:
    """Trapezoidal energy integration in Joules across chronologically ordered samples."""
    if len(samples) < 2:
        return 0.0
    total_j = 0.0
    for a, b in zip(samples, samples[1:]):
        delta_s = b.timestamp_s - a.timestamp_s
        if math.isfinite(delta_s) and delta_s > 0:
            pa, pb = power_fn(a), power_fn(b)
            if math.isfinite(pa) and math.isfinite(pb):
                total_j += 0.5 * (pa + pb) * delta_s
    return total_j


def _series_stats(values: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
    xs = [v for v in values if v is not None and math.isfinite(v)]
    if not xs:
        return {"avg": None, "min": None, "max": None, "count": 0}
    return {"avg": round(statistics.mean(xs), 2), "min": round(min(xs), 2), "max": round(max(xs), 2), "count": len(xs)}


def _eval_limit_compliance(
    vals: Sequence[float],
    limit: float,
    limit_key: str,
    max_key: str,
    avg_key: str,
    headroom_key: str,
) -> Dict[str, Any]:
    if not vals:
        return {
            "status": "unavailable", "compliant": None, limit_key: limit,
            max_key: None, avg_key: None, headroom_key: None,
            "exceedance_count": 0, "exceedance_pct": 0.0, "sample_count": 0,
        }
    v_max = max(vals)
    v_exc = sum(1 for v in vals if v > limit)
    return {
        "status": "pass" if v_exc == 0 else "fail",
        "compliant": v_exc == 0,
        limit_key: limit,
        max_key: round(v_max, 2),
        avg_key: round(statistics.mean(vals), 2),
        headroom_key: round(limit - v_max, 2),
        "exceedance_count": v_exc,
        "exceedance_pct": round(100.0 * v_exc / len(vals), 2),
        "sample_count": len(vals),
    }


def _eff_metrics(avg_w: float, eff_tok_per_s: Optional[float], jpy_per_kwh: float) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    if eff_tok_per_s is None or eff_tok_per_s <= 0 or avg_w <= 0:
        return None, None, None, None
    tok_per_w = eff_tok_per_s / avg_w
    j_per_tok = avg_w / eff_tok_per_s
    kwh_per_1m = j_per_tok / 3.6
    return round(tok_per_w, 4), round(j_per_tok, 4), round(kwh_per_1m, 4), round(kwh_per_1m * jpy_per_kwh, 2)


def evaluate_thermal_alerts(
    samples: Sequence[TelemetrySample],
    cfg: AnalyzerConfig,
) -> Tuple[bool, List[ThermalAlert]]:
    """Evaluate edge, hotspot/junction, memory temps and explicit throttle flags."""
    alerts: List[ThermalAlert] = []
    throttling_detected = False

    sensor_specs = (
        ("temp_hotspot_c", cfg.temp_hotspot_warn_c, cfg.temp_hotspot_throttle_c, "HOTSPOT"),
        ("temp_edge_c", cfg.temp_edge_warn_c, cfg.temp_edge_throttle_c, "EDGE"),
        ("temp_mem_c", cfg.temp_mem_warn_c, cfg.temp_mem_throttle_c, "MEM"),
    )
    hotspots: List[float] = []
    for attr, warn_c, throttle_c, prefix in sensor_specs:
        vals = [v for s in samples if (v := getattr(s, attr)) is not None and math.isfinite(v)]
        if attr == "temp_hotspot_c":
            hotspots = vals
        if not vals:
            continue
        peak = max(vals)
        crit_n = sum(1 for v in vals if v >= throttle_c)
        warn_n = sum(1 for v in vals if v >= warn_c)
        if crit_n > 0:
            throttling_detected = True
            alerts.append(ThermalAlert(
                severity="critical", code=f"{prefix}_THROTTLE", sensor=attr, peak_c=round(peak, 1),
                threshold_c=throttle_c, sample_count=crit_n,
                message=f"{attr} reached {peak:.1f} C (>= {throttle_c:.1f} C throttle threshold) in {crit_n}/{len(vals)} samples",
            ))
        elif warn_n > 0:
            alerts.append(ThermalAlert(
                severity="warning", code=f"{prefix}_WARN", sensor=attr, peak_c=round(peak, 1),
                threshold_c=warn_c, sample_count=warn_n,
                message=f"{attr} reached {peak:.1f} C (>= {warn_c:.1f} C warning threshold) in {warn_n}/{len(vals)} samples",
            ))

    flag_hits = sum(1 for s in samples if s.thermal_throttling is True)
    if flag_hits > 0:
        throttling_detected = True
        alerts.append(ThermalAlert(
            severity="critical", code="HW_THERMAL_THROTTLE_FLAG", sensor="thermal_throttling",
            peak_c=round(max(hotspots), 1) if hotspots else None, threshold_c=cfg.temp_hotspot_throttle_c,
            sample_count=flag_hits, message=f"Hardware thermal throttling flag asserted in {flag_hits}/{len(samples)} samples",
        ))
    return throttling_detected, alerts


def analyze_samples(
    samples: Sequence[TelemetrySample],
    tokens: Optional[int] = None,
    tok_per_s: Optional[float] = None,
    duration_s: Optional[float] = None,
    cfg: Optional[AnalyzerConfig] = None,
    source_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute tok/W, JPY per 1M tokens, PPT <= 212W, voltage <= 1050 mV, and thermal alerts."""
    if cfg is None:
        cfg = AnalyzerConfig()
    if not samples:
        raise ValueError("Cannot analyze empty telemetry sample list.")
    if not math.isfinite(cfg.psu_efficiency) or cfg.psu_efficiency <= 0.0:
        raise ValueError(f"psu_efficiency must be finite and > 0, got {cfg.psu_efficiency}")
    if not math.isfinite(cfg.jpy_per_kwh) or cfg.jpy_per_kwh < 0.0:
        raise ValueError(f"jpy_per_kwh must be finite and >= 0, got {cfg.jpy_per_kwh}")
    if not (math.isfinite(cfg.ppt_limit_w) and math.isfinite(cfg.voltage_cap_mv)):
        raise ValueError("ppt_limit_w and voltage_cap_mv must be finite")
    if duration_s is not None and not math.isfinite(duration_s):
        raise ValueError(f"duration_s must be finite, got {duration_s}")
    if tok_per_s is not None and not math.isfinite(tok_per_s):
        raise ValueError(f"tok_per_s must be finite, got {tok_per_s}")
    if isinstance(tokens, bool):
        raise ValueError(f"tokens must be an integer, got {tokens!r}")

    ordered = sorted(samples, key=lambda s: s.timestamp_s)
    span_raw = ordered[-1].timestamp_s - ordered[0].timestamp_s
    sample_span_s = span_raw if (math.isfinite(span_raw) and span_raw > 0.0) else 0.0

    if duration_s is not None and duration_s > 0:
        eff_duration_s = float(duration_s)
    elif sample_span_s > 0:
        eff_duration_s = sample_span_s
    elif tokens is not None and tokens > 0 and tok_per_s is not None and tok_per_s > 0:
        eff_duration_s = float(tokens) / float(tok_per_s)
    else:
        eff_duration_s = 0.0

    if tokens is not None and tokens > 0:
        eff_tokens: Optional[float] = float(tokens)
        eff_tok_per_s: Optional[float] = (
            float(tok_per_s) if (tok_per_s is not None and tok_per_s > 0)
            else (eff_tokens / eff_duration_s if eff_duration_s > 0 else None)
        )
    elif tok_per_s is not None and tok_per_s > 0:
        eff_tok_per_s = float(tok_per_s)
        eff_tokens = eff_tok_per_s * eff_duration_s if eff_duration_s > 0 else None
    else:
        eff_tokens = eff_tok_per_s = None

    def sys_ac_w(s: TelemetrySample) -> float:
        cpu_w = s.cpu_pkg_w if (s.cpu_pkg_w is not None and math.isfinite(s.cpu_pkg_w) and s.cpu_pkg_w > 0) else cfg.default_cpu_pkg_w
        return (s.gpu_effective_w + cpu_w + cfg.sys_base_w) / cfg.psu_efficiency

    if sample_span_s > 0 and len(ordered) >= 2:
        e_gpu_j_raw = integrate_trapezoid_j(ordered, lambda s: s.gpu_effective_w)
        e_sys_j_raw = integrate_trapezoid_j(ordered, sys_ac_w)
        avg_gpu_w = e_gpu_j_raw / sample_span_s
        avg_sys_ac_w = e_sys_j_raw / sample_span_s
        scale = (eff_duration_s / sample_span_s) if eff_duration_s > 0 else 1.0
        e_gpu_j, e_sys_j = e_gpu_j_raw * scale, e_sys_j_raw * scale
    else:
        gpu_power_vals = [s.gpu_effective_w for s in ordered if s.gpu_effective_w > 0]
        sys_power_vals = [sys_ac_w(s) for s in ordered]
        avg_gpu_w = statistics.mean(gpu_power_vals) if gpu_power_vals else 0.0
        avg_sys_ac_w = statistics.mean(sys_power_vals) if sys_power_vals else 0.0
        e_gpu_j, e_sys_j = avg_gpu_w * eff_duration_s, avg_sys_ac_w * eff_duration_s

    gpu_tpw, gpu_jpt, gpu_kwh1m, gpu_jpy1m = _eff_metrics(avg_gpu_w, eff_tok_per_s, cfg.jpy_per_kwh)
    sys_tpw, sys_jpt, sys_kwh1m, sys_jpy1m = _eff_metrics(avg_sys_ac_w, eff_tok_per_s, cfg.jpy_per_kwh)

    ppt_vals = [s.ppt_or_power_w for s in ordered if s.ppt_or_power_w is not None and math.isfinite(s.ppt_or_power_w)]
    volt_vals = [s.voltage_mv for s in ordered if s.voltage_mv is not None and math.isfinite(s.voltage_mv)]
    ppt_compliance = _eval_limit_compliance(ppt_vals, cfg.ppt_limit_w, "limit_w", "max_w", "avg_w", "headroom_w")
    voltage_compliance = _eval_limit_compliance(volt_vals, cfg.voltage_cap_mv, "cap_mv", "max_mv", "avg_mv", "headroom_mv")

    throttling_detected, alerts = evaluate_thermal_alerts(ordered, cfg)
    zero_ssd_flags = [s.zero_ssd_ok for s in ordered if s.zero_ssd_ok is not None]
    zero_ssd_all_ok = all(zero_ssd_flags) if zero_ssd_flags else None
    overall_pass = (
        ppt_compliance["compliant"] is not False
        and voltage_compliance["compliant"] is not False
        and not throttling_detected
        and zero_ssd_all_ok is not False
    )

    return {
        "source": source_label or ordered[0].source,
        "samples": len(ordered),
        "duration_s": round(eff_duration_s, 3),
        "tokens": round(eff_tokens, 2) if eff_tokens is not None else None,
        "tok_per_s": round(eff_tok_per_s, 3) if eff_tok_per_s is not None else None,
        "jpy_per_kwh": cfg.jpy_per_kwh,
        "efficiency": {
            "avg_gpu_w": round(avg_gpu_w, 2),
            "avg_sys_ac_w": round(avg_sys_ac_w, 2),
            "gpu_energy_wh": round(e_gpu_j / 3600.0, 6),
            "sys_ac_energy_wh": round(e_sys_j / 3600.0, 6),
            "gpu_tok_per_w": gpu_tpw,
            "sys_ac_tok_per_w": sys_tpw,
            "gpu_j_per_tok": gpu_jpt,
            "sys_ac_j_per_tok": sys_jpt,
            "gpu_kwh_per_1m_tok": gpu_kwh1m,
            "sys_ac_kwh_per_1m_tok": sys_kwh1m,
            "gpu_jpy_per_1m_tok": gpu_jpy1m,
            "sys_ac_jpy_per_1m_tok": sys_jpy1m,
        },
        "compliance": {
            "overall_pass": overall_pass,
            "ppt": ppt_compliance,
            "voltage": voltage_compliance,
            "thermal_throttling_detected": throttling_detected,
            "zero_ssd_ok": zero_ssd_all_ok,
        },
        "sensors": {
            "ppt_w": _series_stats([s.ppt_or_power_w for s in ordered]),
            "tbp_w": _series_stats([s.tbp_w for s in ordered]),
            "voltage_mv": _series_stats([s.voltage_mv for s in ordered]),
            "temp_edge_c": _series_stats([s.temp_edge_c for s in ordered]),
            "temp_hotspot_c": _series_stats([s.temp_hotspot_c for s in ordered]),
            "temp_mem_c": _series_stats([s.temp_mem_c for s in ordered]),
            "sclk_mhz": _series_stats([s.sclk_mhz for s in ordered]),
            "mclk_mhz": _series_stats([s.mclk_mhz for s in ordered]),
            "vram_used_mib": _series_stats([s.vram_used_mib for s in ordered]),
            "cpu_pkg_w": _series_stats([s.cpu_pkg_w for s in ordered]),
        },
        "alerts": [asdict(a) for a in alerts],
    }


def format_report_text(report: Dict[str, Any]) -> str:
    """Format a concise human-readable summary of a single telemetry report."""
    eff, comp, sens = report["efficiency"], report["compliance"], report["sensors"]
    ppt, volt = comp["ppt"], comp["voltage"]
    na = lambda v: v if v is not None else "N/A"
    lines = [
        f"RX 7800 XT Dual-OS Power & Efficiency Report ({report['source']})",
        f"  Samples / Duration : {report['samples']} samples | {report['duration_s']:.2f} s",
        f"  Throughput         : {na(report['tok_per_s'])} tok/s (tokens={na(report['tokens'])})",
        f"  GPU Power / Eff    : avg {eff['avg_gpu_w']:.2f} W | {na(eff['gpu_tok_per_w'])} tok/W | "
        f"{na(eff['gpu_jpy_per_1m_tok'])} JPY/1M tok (@ {report['jpy_per_kwh']:.1f} JPY/kWh)",
        f"  Sys AC Power / Eff : avg {eff['avg_sys_ac_w']:.2f} W | {na(eff['sys_ac_tok_per_w'])} tok/W | "
        f"{na(eff['sys_ac_jpy_per_1m_tok'])} JPY/1M tok",
        f"  PPT Compliance     : {ppt['status'].upper()} (max={ppt['max_w']} W <= {ppt['limit_w']} W, exceed={ppt['exceedance_count']}/{ppt['sample_count']})",
        f"  Voltage Cap        : {volt['status'].upper()} (max={volt['max_mv']} mV <= {volt['cap_mv']} mV, exceed={volt['exceedance_count']}/{volt['sample_count']})",
        f"  Thermals (max C)   : edge={sens['temp_edge_c']['max']} | hotspot={sens['temp_hotspot_c']['max']} | "
        f"mem={sens['temp_mem_c']['max']} | throttling={'YES' if comp['thermal_throttling_detected'] else 'NO'}",
        f"  Overall Gate       : {'PASS' if comp['overall_pass'] else 'FAIL'}",
    ]
    if report["alerts"]:
        lines.append("  Alerts:")
        lines.extend(f"    - [{al['severity'].upper()}] {al['code']}: {al['message']}" for al in report["alerts"])
    return "\n".join(lines)


# =============================================================================
# CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Dual-OS (Win11 HWiNFO64 CSV + Linux rocm-smi JSON / amdgpu sysfs CSV) power, thermal, and JPY/1M-token efficiency analyzer for RX 7800 XT."
    )
    ap.add_argument("input", type=Path, help="Primary telemetry file (HWiNFO64 CSV, sysfs CSV, JSONL, or rocm-smi JSON)")
    ap.add_argument("--format", choices=("auto", "hwinfo_csv", "amdgpu_sysfs_csv", "rocm_smi_json", "rocm_telemetry_jsonl"),
                    default="auto", help="Telemetry input format (default: auto)")
    ap.add_argument("--tokens", type=int, default=None, help="Total tokens processed during telemetry window")
    ap.add_argument("--tok-per-s", type=float, default=None, help="Measured throughput in tok/s (optional override)")
    ap.add_argument("--duration-s", type=float, default=None, help="Window duration in seconds (for single snapshots)")
    ap.add_argument("--sample-interval-s", type=float, default=1.0, help="Fallback interval for un-timestamped JSON lists")
    ap.add_argument("--jpy-per-kwh", type=float, default=DEFAULT_JPY_PER_KWH, help="Electricity price in JPY/kWh (default: 31.0)")
    ap.add_argument("--ppt-limit-w", type=float, default=DEFAULT_PPT_LIMIT_W, help="PPT compliance limit in Watts (default: 212.0)")
    ap.add_argument("--voltage-cap-mv", type=float, default=DEFAULT_VOLTAGE_CAP_MV, help="Voltage cap in mV (default: 1050.0)")
    ap.add_argument("--hotspot-warn-c", type=float, default=DEFAULT_TEMP_HOTSPOT_WARN_C)
    ap.add_argument("--hotspot-throttle-c", type=float, default=DEFAULT_TEMP_HOTSPOT_THROTTLE_C)
    ap.add_argument("--edge-warn-c", type=float, default=DEFAULT_TEMP_EDGE_WARN_C)
    ap.add_argument("--edge-throttle-c", type=float, default=DEFAULT_TEMP_EDGE_THROTTLE_C)
    ap.add_argument("--mem-warn-c", type=float, default=DEFAULT_TEMP_MEM_WARN_C)
    ap.add_argument("--mem-throttle-c", type=float, default=DEFAULT_TEMP_MEM_THROTTLE_C)
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON report")
    ap.add_argument("--json", action="store_true", dest="print_json", help="Print JSON report to stdout")
    ap.add_argument("--strict", action="store_true", help="Exit with code 2 if overall compliance gate fails")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = AnalyzerConfig(
        jpy_per_kwh=args.jpy_per_kwh, ppt_limit_w=args.ppt_limit_w, voltage_cap_mv=args.voltage_cap_mv,
        temp_hotspot_warn_c=args.hotspot_warn_c, temp_hotspot_throttle_c=args.hotspot_throttle_c,
        temp_edge_warn_c=args.edge_warn_c, temp_edge_throttle_c=args.edge_throttle_c,
        temp_mem_warn_c=args.mem_warn_c, temp_mem_throttle_c=args.mem_throttle_c,
    )
    detected_fmt, samples = load_telemetry(args.input, fmt=args.format, sample_interval_s=args.sample_interval_s)
    report = analyze_samples(
        samples, tokens=args.tokens, tok_per_s=args.tok_per_s, duration_s=args.duration_s,
        cfg=cfg, source_label=detected_fmt,
    )
    serialized = (
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        if (args.out_json is not None or args.print_json)
        else ""
    )
    if args.out_json is not None:
        _atomic_write_text(args.out_json, serialized + "\n")
    print(serialized if args.print_json else format_report_text(report))
    return 2 if (args.strict and not report["compliance"]["overall_pass"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
