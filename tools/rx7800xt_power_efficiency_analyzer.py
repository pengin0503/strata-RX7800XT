#!/usr/bin/env python3
"""
rx7800xt_power_efficiency_analyzer.py — Dual-OS (Windows 11 HWiNFO64 CSV + Linux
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
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    "sclk_mhz": [
        re.compile(r"^GPU Clock$", re.I),
        re.compile(r"GPU Effective Clock", re.I),
        re.compile(r"GPU Core Clock", re.I),
    ],
    "mclk_mhz": [
        re.compile(r"^GPU Memory Clock$", re.I),
    ],
    "temp_hotspot_c": [
        re.compile(r"GPU Hot\s*Spot Temperature", re.I),
        re.compile(r"GPU Junction Temperature", re.I),
    ],
    "temp_edge_c": [
        re.compile(r"^GPU Temperature$", re.I),
        re.compile(r"^GPU Edge Temperature$", re.I),
    ],
    "temp_mem_c": [
        re.compile(r"GPU Memory Junction Temperature", re.I),
        re.compile(r"GPU Memory Temperature", re.I),
    ],
    "tbp_w": [
        re.compile(r"GPU Total Board Power", re.I),
        re.compile(r"GPU TBP", re.I),
    ],
    "ppt_w": [
        re.compile(r"GPU PPT", re.I),
        re.compile(r"GPU Total Power", re.I),
        re.compile(r"GPU ASIC Power", re.I),
        re.compile(r"GPU Core Power", re.I),
    ],
    "voltage_mv": [
        re.compile(r"GPU Core Voltage.*VDDCR_GFX", re.I),
        re.compile(r"^GPU Core Voltage$", re.I),
    ],
    "fan_rpm": [
        re.compile(r"^GPU Fan\s*1?$", re.I),
        re.compile(r"GPU Fan.*RPM", re.I),
    ],
    "vram_used_mib": [
        re.compile(r"GPU D3D Memory Dedicated", re.I),
        re.compile(r"GPU Memory Allocated", re.I),
    ],
    "cpu_pkg_w": [
        re.compile(r"CPU Package Power\s*\(SMU\)", re.I),
        re.compile(r"^CPU Package Power$", re.I),
        re.compile(r"^CPU PPT$", re.I),
    ],
    "thermal_throttling": [
        re.compile(r"GPU Thermal Throttling", re.I),
        re.compile(r"Thermal Throttling", re.I),
    ],
}

HWINFO_DATETIME_FORMATS = (
    "%d.%m.%Y %H:%M:%S.%f",
    "%d.%m.%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y %H:%M:%S.%f",
    "%m/%d/%Y %H:%M:%S",
)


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
        if self.ppt_w is not None:
            return self.ppt_w
        return self.tbp_w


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
    env_map = os.environ if env is None else env
    raw = (env_map.get("ROCM_PATH") or "").strip()
    if raw:
        return Path(raw)
    opt_dir = Path("/opt")
    if opt_dir.is_dir():
        try:
            rocm102 = sorted(opt_dir.glob("rocm-10.2*"), reverse=True)
        except OSError:
            rocm102 = []
        for cand in rocm102:
            if cand.is_dir():
                return cand
    return Path("/opt/rocm")


_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_HWINFO_UNIT_SUFFIX_RE = re.compile(r"\s*\[[^\]]*\]\s*$")
_HWINFO_UNIT_RE = re.compile(r"\[([^\]]*)\]")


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
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        f = float(raw)
        return f if math.isfinite(f) else None
    s = str(raw).strip()
    if not s or s.upper() in ("N/A", "NA", "NONE", "NULL", "-", "NAN", "INF", "-INF", "+INF"):
        return None
    m = _FLOAT_RE.search(s)
    if not m:
        return None
    f = float(m.group(0))
    return f if math.isfinite(f) else None


def _parse_bool(raw: Any) -> Optional[bool]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in ("true", "yes", "1", "on", "active"):
        return True
    if s in ("false", "no", "0", "off", "none", "inactive"):
        return False
    return None


def _parse_iso_timestamp(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, bool):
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
    if metric == "voltage_mv":
        if u == "v" or (u == "" and 0.0 < val < 5.0):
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


# =============================================================================
# Input Format Detection & Parsers
# =============================================================================


def detect_input_format(path: Path) -> str:
    """Auto-detect Win11 HWiNFO64 CSV, Linux amdgpu sysfs CSV, rocm-smi JSON, or JSONL."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    stripped = text.lstrip()
    if not stripped:
        raise ValueError(f"Telemetry file is empty: {path}")

    if stripped.startswith("{") or stripped.startswith("["):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                if "timestamp" in obj and ("power_w" in obj or "gpu_source" in obj):
                    return "rocm_telemetry_jsonl"
                return "rocm_smi_json"
            if isinstance(obj, list):
                if obj and isinstance(obj[0], dict) and "gpu_source" in obj[0]:
                    return "rocm_telemetry_jsonl"
                return "rocm_smi_json"
        except json.JSONDecodeError:
            first_line = stripped.splitlines()[0].strip()
            obj = json.loads(first_line)
            if isinstance(obj, dict) and ("gpu_source" in obj or "power_w" in obj):
                return "rocm_telemetry_jsonl"
            return "rocm_smi_json"

    first_line = stripped.splitlines()[0]
    lower_hdr = first_line.lower()
    if "timestamp" in lower_hdr and (
        "power_w" in lower_hdr or "temp_junction_c" in lower_hdr or "gpu_source" in lower_hdr
    ):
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
    cols = reader.fieldnames or []
    parsed_cols = [
        (col, _HWINFO_UNIT_SUFFIX_RE.sub("", col).strip(), um.group(1) if (um := _HWINFO_UNIT_RE.search(col)) else "")
        for col in cols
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
    for row in reader:
        d_s = (row.get("Date") or "").strip()
        t_s = (row.get("Time") or "").strip()
        if not d_s or not t_s or d_s.lower() == "date":
            continue
        ts = None
        dt_str = f"{d_s} {t_s}"
        for fmt in HWINFO_DATETIME_FORMATS:
            try:
                ts = dt.datetime.strptime(dt_str, fmt).timestamp()
                break
            except ValueError:
                continue
        if ts is None:
            continue
        if start_epoch is not None and ts < start_epoch:
            continue
        if end_epoch is not None and ts > end_epoch:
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
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            ts = _parse_iso_timestamp(row.get("timestamp"))
            if ts is None:
                ts = float(idx)
            if start_epoch is not None and ts < start_epoch:
                continue
            if end_epoch is not None and ts > end_epoch:
                continue

            power_w = _parse_float(row.get("power_w"))
            ppt_w = _parse_float(row.get("ppt_w"))
            tbp_w = _parse_float(row.get("tbp_w"))
            if ppt_w is None and power_w is not None:
                ppt_w = power_w

            voltage_raw = _parse_float(row.get("voltage_mv"))
            voltage_hint = "voltage_mv"
            if voltage_raw is None:
                voltage_raw = _parse_float(row.get("voltage_v"))
                voltage_hint = "voltage_v"
            voltage_mv = _normalize_voltage_mv(voltage_raw, voltage_hint)

            temp_hotspot = _parse_float(row.get("temp_junction_c"))
            if temp_hotspot is None:
                temp_hotspot = _parse_float(row.get("temp_hotspot_c"))

            samples.append(
                TelemetrySample(
                    timestamp_s=ts,
                    source="amdgpu_sysfs_csv",
                    ppt_w=ppt_w,
                    tbp_w=tbp_w,
                    voltage_mv=voltage_mv,
                    temp_edge_c=_parse_float(row.get("temp_edge_c")),
                    temp_hotspot_c=temp_hotspot,
                    temp_mem_c=_parse_float(row.get("temp_mem_c")),
                    sclk_mhz=_parse_float(row.get("sclk_mhz")),
                    mclk_mhz=_parse_float(row.get("mclk_mhz")),
                    vram_used_mib=_parse_float(row.get("vram_used_mib")),
                    gpu_busy_pct=_parse_float(row.get("gpu_busy_pct")),
                    cpu_pkg_w=_parse_float(row.get("cpu_pkg_w")),
                    swap_used_mib=_parse_float(row.get("swap_used_mib")),
                    zero_ssd_ok=_parse_bool(row.get("zero_ssd_ok")),
                    thermal_throttling=_parse_bool(row.get("thermal_throttling") or row.get("throttled")),
                )
            )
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
    records: List[Dict[str, Any]]
    if text.startswith("["):
        parsed = json.loads(text)
        records = [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []
    else:
        records = []
        for line in text.splitlines():
            stripped_line = line.strip()
            if not stripped_line:
                continue
            item = json.loads(stripped_line)
            if isinstance(item, dict):
                records.append(item)

    samples: List[TelemetrySample] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        ts = _parse_iso_timestamp(rec.get("timestamp"))
        if ts is None:
            ts = float(idx)
        if start_epoch is not None and ts < start_epoch:
            continue
        if end_epoch is not None and ts > end_epoch:
            continue

        power_w = _parse_float(rec.get("power_w"))
        ppt_w = _parse_float(rec.get("ppt_w"))
        tbp_w = _parse_float(rec.get("tbp_w"))
        if ppt_w is None and power_w is not None:
            ppt_w = power_w

        voltage_raw = _parse_float(rec.get("voltage_mv"))
        voltage_hint = "voltage_mv"
        if voltage_raw is None:
            voltage_raw = _parse_float(rec.get("voltage_v"))
            voltage_hint = "voltage_v"

        samples.append(
            TelemetrySample(
                timestamp_s=ts,
                source="rocm_telemetry_jsonl",
                ppt_w=ppt_w,
                tbp_w=tbp_w,
                voltage_mv=_normalize_voltage_mv(voltage_raw, voltage_hint),
                temp_edge_c=_parse_float(rec.get("temp_edge_c")),
                temp_hotspot_c=_parse_float(
                    rec["temp_junction_c"] if rec.get("temp_junction_c") is not None else rec.get("temp_hotspot_c")
                ),
                temp_mem_c=_parse_float(rec.get("temp_mem_c")),
                sclk_mhz=_parse_float(rec.get("sclk_mhz")),
                mclk_mhz=_parse_float(rec.get("mclk_mhz")),
                vram_used_mib=_parse_float(rec.get("vram_used_mib")),
                gpu_busy_pct=_parse_float(rec.get("gpu_busy_pct")),
                cpu_pkg_w=_parse_float(rec.get("cpu_pkg_w")),
                swap_used_mib=_parse_float(rec.get("swap_used_mib")),
                zero_ssd_ok=_parse_bool(rec.get("zero_ssd_ok")),
                thermal_throttling=_parse_bool(
                    rec["thermal_throttling"] if rec.get("thermal_throttling") is not None else rec.get("throttled")
                ),
            )
        )
    return samples


def _select_rocm_smi_dgpu(snapshot: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Select discrete GPU (>= 8 GiB VRAM) from rocm-smi --json dict, skipping iGPU."""
    best_dgpu: Optional[Tuple[float, Dict[str, Any]]] = None
    fallback: Optional[Tuple[float, Dict[str, Any]]] = None

    for key, info in snapshot.items():
        if not isinstance(info, dict):
            continue
        if key.lower() in ("system", "meta", "metadata"):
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

    ppt_w: Optional[float] = None
    voltage_mv: Optional[float] = None
    temp_edge_c: Optional[float] = None
    temp_hotspot_c: Optional[float] = None
    temp_mem_c: Optional[float] = None
    sclk_mhz: Optional[float] = None
    mclk_mhz: Optional[float] = None
    vram_used_mib: Optional[float] = None
    gpu_busy_pct: Optional[float] = None
    thermal_throttling: Optional[bool] = None

    for k, v in info.items():
        kl = k.lower()
        if "power" in kl and ("average" in kl or "socket" in kl or "package" in kl or kl == "power (w)"):
            val = _parse_float(v)
            if val is not None:
                ppt_w = round(val, 2)
        elif "voltage" in kl or "vddcr_gfx" in kl:
            val = _parse_float(v)
            if val is not None:
                voltage_mv = _normalize_voltage_mv(val, k)
        elif "temperature" in kl and "edge" in kl:
            temp_edge_c = _parse_float(v)
        elif "temperature" in kl and ("junction" in kl or "hotspot" in kl):
            temp_hotspot_c = _parse_float(v)
        elif "temperature" in kl and "memory" in kl:
            temp_mem_c = _parse_float(v)
        elif "sclk" in kl:
            sclk_mhz = _parse_float(v)
        elif "mclk" in kl:
            mclk_mhz = _parse_float(v)
        elif "vram" in kl and "used" in kl:
            val = _parse_float(v)
            if val is not None:
                vram_used_mib = round(val / BYTES_PER_MIB, 1) if val > 1_000_000 else round(val, 1)
        elif "gpu use" in kl:
            gpu_busy_pct = _parse_float(v)
        elif "throttl" in kl:
            thermal_throttling = _parse_bool(v)

    return TelemetrySample(
        timestamp_s=ts,
        source="rocm_smi_json",
        ppt_w=ppt_w,
        voltage_mv=voltage_mv,
        temp_edge_c=temp_edge_c,
        temp_hotspot_c=temp_hotspot_c,
        temp_mem_c=temp_mem_c,
        sclk_mhz=sclk_mhz,
        mclk_mhz=mclk_mhz,
        vram_used_mib=vram_used_mib,
        gpu_busy_pct=gpu_busy_pct,
        thermal_throttling=thermal_throttling,
    )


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

    snapshots: List[Dict[str, Any]]
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            snapshots = [parsed]
        elif isinstance(parsed, list):
            snapshots = [item for item in parsed if isinstance(item, dict)]
        else:
            raise ValueError("Expected JSON object or array for rocm-smi --json")
    except json.JSONDecodeError:
        snapshots = []
        for line in text.splitlines():
            stripped_line = line.strip()
            if not stripped_line:
                continue
            item = json.loads(stripped_line)
            if isinstance(item, dict):
                snapshots.append(item)

    samples: List[TelemetrySample] = []
    for idx, snap in enumerate(snapshots):
        s = _parse_rocm_smi_snapshot(snap, default_ts=idx * sample_interval_s)
        if s is None:
            continue
        if start_epoch is not None and s.timestamp_s < start_epoch:
            continue
        if end_epoch is not None and s.timestamp_s > end_epoch:
            continue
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
            path,
            sample_interval_s=sample_interval_s,
            start_epoch=start_epoch,
            end_epoch=end_epoch,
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
            pa = power_fn(a)
            pb = power_fn(b)
            if math.isfinite(pa) and math.isfinite(pb):
                total_j += 0.5 * (pa + pb) * delta_s
    return total_j


def _series_stats(values: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
    xs = [v for v in values if v is not None and math.isfinite(v)]
    if not xs:
        return {"avg": None, "min": None, "max": None, "count": 0}
    return {
        "avg": round(statistics.mean(xs), 2),
        "min": round(min(xs), 2),
        "max": round(max(xs), 2),
        "count": len(xs),
    }


def evaluate_thermal_alerts(
    samples: Sequence[TelemetrySample],
    cfg: AnalyzerConfig,
) -> Tuple[bool, List[ThermalAlert]]:
    """Evaluate edge, hotspot/junction, memory temps and explicit throttle flags."""
    alerts: List[ThermalAlert] = []
    throttling_detected = False

    def _check_temp(
        sensor_name: str,
        vals: List[float],
        warn_c: float,
        throttle_c: float,
        code_prefix: str,
    ) -> None:
        nonlocal throttling_detected
        if not vals:
            return
        peak = max(vals)
        crit_n = sum(1 for v in vals if v >= throttle_c)
        warn_n = sum(1 for v in vals if v >= warn_c)
        if crit_n > 0:
            throttling_detected = True
            alerts.append(
                ThermalAlert(
                    severity="critical",
                    code=f"{code_prefix}_THROTTLE",
                    sensor=sensor_name,
                    peak_c=round(peak, 1),
                    threshold_c=throttle_c,
                    sample_count=crit_n,
                    message=(
                        f"{sensor_name} reached {peak:.1f} C (>= {throttle_c:.1f} C throttle threshold) "
                        f"in {crit_n}/{len(vals)} samples"
                    ),
                )
            )
        elif warn_n > 0:
            alerts.append(
                ThermalAlert(
                    severity="warning",
                    code=f"{code_prefix}_WARN",
                    sensor=sensor_name,
                    peak_c=round(peak, 1),
                    threshold_c=warn_c,
                    sample_count=warn_n,
                    message=(
                        f"{sensor_name} reached {peak:.1f} C (>= {warn_c:.1f} C warning threshold) "
                        f"in {warn_n}/{len(vals)} samples"
                    ),
                )
            )

    hotspots = [s.temp_hotspot_c for s in samples if s.temp_hotspot_c is not None and math.isfinite(s.temp_hotspot_c)]
    edges = [s.temp_edge_c for s in samples if s.temp_edge_c is not None and math.isfinite(s.temp_edge_c)]
    mems = [s.temp_mem_c for s in samples if s.temp_mem_c is not None and math.isfinite(s.temp_mem_c)]

    _check_temp("temp_hotspot_c", hotspots, cfg.temp_hotspot_warn_c, cfg.temp_hotspot_throttle_c, "HOTSPOT")
    _check_temp("temp_edge_c", edges, cfg.temp_edge_warn_c, cfg.temp_edge_throttle_c, "EDGE")
    _check_temp("temp_mem_c", mems, cfg.temp_mem_warn_c, cfg.temp_mem_throttle_c, "MEM")

    flag_hits = sum(1 for s in samples if s.thermal_throttling is True)
    if flag_hits > 0:
        throttling_detected = True
        alerts.append(
            ThermalAlert(
                severity="critical",
                code="HW_THERMAL_THROTTLE_FLAG",
                sensor="thermal_throttling",
                peak_c=round(max(hotspots), 1) if hotspots else None,
                threshold_c=cfg.temp_hotspot_throttle_c,
                sample_count=flag_hits,
                message=f"Hardware thermal throttling flag asserted in {flag_hits}/{len(samples)} samples",
            )
        )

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
    if duration_s is not None and not math.isfinite(duration_s):
        raise ValueError(f"duration_s must be finite, got {duration_s}")
    if tok_per_s is not None and not math.isfinite(tok_per_s):
        raise ValueError(f"tok_per_s must be finite, got {tok_per_s}")

    ordered = sorted(samples, key=lambda s: s.timestamp_s)
    sample_span_s = max(0.0, ordered[-1].timestamp_s - ordered[0].timestamp_s)

    eff_duration_s: float
    if duration_s is not None and duration_s > 0:
        eff_duration_s = float(duration_s)
    elif sample_span_s > 0:
        eff_duration_s = sample_span_s
    elif tokens is not None and tokens > 0 and tok_per_s is not None and tok_per_s > 0:
        eff_duration_s = float(tokens) / float(tok_per_s)
    else:
        eff_duration_s = 0.0

    eff_tokens: Optional[float]
    eff_tok_per_s: Optional[float]
    if tokens is not None and tokens > 0:
        eff_tokens = float(tokens)
        eff_tok_per_s = (
            float(tok_per_s)
            if (tok_per_s is not None and tok_per_s > 0)
            else (eff_tokens / eff_duration_s if eff_duration_s > 0 else None)
        )
    elif tok_per_s is not None and tok_per_s > 0:
        eff_tok_per_s = float(tok_per_s)
        eff_tokens = eff_tok_per_s * eff_duration_s if eff_duration_s > 0 else None
    else:
        eff_tokens = None
        eff_tok_per_s = None

    def sys_ac_w(s: TelemetrySample) -> float:
        cpu_w = s.cpu_pkg_w if (s.cpu_pkg_w is not None and math.isfinite(s.cpu_pkg_w) and s.cpu_pkg_w > 0) else cfg.default_cpu_pkg_w
        return (s.gpu_effective_w + cpu_w + cfg.sys_base_w) / cfg.psu_efficiency

    gpu_power_vals = [s.gpu_effective_w for s in ordered if s.gpu_effective_w > 0]
    sys_power_vals = [sys_ac_w(s) for s in ordered]

    if sample_span_s > 0 and len(ordered) >= 2:
        e_gpu_j_raw = integrate_trapezoid_j(ordered, lambda s: s.gpu_effective_w)
        e_sys_j_raw = integrate_trapezoid_j(ordered, sys_ac_w)
        avg_gpu_w = e_gpu_j_raw / sample_span_s
        avg_sys_ac_w = e_sys_j_raw / sample_span_s
        scale = (eff_duration_s / sample_span_s) if eff_duration_s > 0 else 1.0
        e_gpu_j = e_gpu_j_raw * scale
        e_sys_j = e_sys_j_raw * scale
    else:
        avg_gpu_w = statistics.mean(gpu_power_vals) if gpu_power_vals else 0.0
        avg_sys_ac_w = statistics.mean(sys_power_vals) if sys_power_vals else 0.0
        e_gpu_j = avg_gpu_w * eff_duration_s
        e_sys_j = avg_sys_ac_w * eff_duration_s

    gpu_tok_per_w: Optional[float] = None
    sys_ac_tok_per_w: Optional[float] = None
    gpu_j_per_tok: Optional[float] = None
    sys_ac_j_per_tok: Optional[float] = None
    gpu_kwh_per_1m_tok: Optional[float] = None
    sys_ac_kwh_per_1m_tok: Optional[float] = None
    gpu_jpy_per_1m_tok: Optional[float] = None
    sys_ac_jpy_per_1m_tok: Optional[float] = None

    if eff_tok_per_s is not None and eff_tok_per_s > 0:
        if avg_gpu_w > 0:
            gpu_tok_per_w = eff_tok_per_s / avg_gpu_w
            gpu_j_per_tok = avg_gpu_w / eff_tok_per_s
            gpu_kwh_per_1m_tok = gpu_j_per_tok / 3.6
            gpu_jpy_per_1m_tok = gpu_kwh_per_1m_tok * cfg.jpy_per_kwh
        if avg_sys_ac_w > 0:
            sys_ac_tok_per_w = eff_tok_per_s / avg_sys_ac_w
            sys_ac_j_per_tok = avg_sys_ac_w / eff_tok_per_s
            sys_ac_kwh_per_1m_tok = sys_ac_j_per_tok / 3.6
            sys_ac_jpy_per_1m_tok = sys_ac_kwh_per_1m_tok * cfg.jpy_per_kwh

    # PPT <= 212W compliance
    ppt_vals = [s.ppt_or_power_w for s in ordered if s.ppt_or_power_w is not None and math.isfinite(s.ppt_or_power_w)]
    if ppt_vals:
        ppt_max = max(ppt_vals)
        ppt_avg = statistics.mean(ppt_vals)
        ppt_exc = sum(1 for v in ppt_vals if v > cfg.ppt_limit_w)
        ppt_compliance = {
            "status": "pass" if ppt_exc == 0 else "fail",
            "compliant": ppt_exc == 0,
            "limit_w": cfg.ppt_limit_w,
            "max_w": round(ppt_max, 2),
            "avg_w": round(ppt_avg, 2),
            "headroom_w": round(cfg.ppt_limit_w - ppt_max, 2),
            "exceedance_count": ppt_exc,
            "exceedance_pct": round(100.0 * ppt_exc / len(ppt_vals), 2),
            "sample_count": len(ppt_vals),
        }
    else:
        ppt_compliance = {
            "status": "unavailable",
            "compliant": None,
            "limit_w": cfg.ppt_limit_w,
            "max_w": None,
            "avg_w": None,
            "headroom_w": None,
            "exceedance_count": 0,
            "exceedance_pct": 0.0,
            "sample_count": 0,
        }

    # Voltage <= 1050 mV cap check
    volt_vals = [s.voltage_mv for s in ordered if s.voltage_mv is not None and math.isfinite(s.voltage_mv)]
    if volt_vals:
        v_max = max(volt_vals)
        v_avg = statistics.mean(volt_vals)
        v_exc = sum(1 for v in volt_vals if v > cfg.voltage_cap_mv)
        voltage_compliance = {
            "status": "pass" if v_exc == 0 else "fail",
            "compliant": v_exc == 0,
            "cap_mv": cfg.voltage_cap_mv,
            "max_mv": round(v_max, 2),
            "avg_mv": round(v_avg, 2),
            "headroom_mv": round(cfg.voltage_cap_mv - v_max, 2),
            "exceedance_count": v_exc,
            "exceedance_pct": round(100.0 * v_exc / len(volt_vals), 2),
            "sample_count": len(volt_vals),
        }
    else:
        voltage_compliance = {
            "status": "unavailable",
            "compliant": None,
            "cap_mv": cfg.voltage_cap_mv,
            "max_mv": None,
            "avg_mv": None,
            "headroom_mv": None,
            "exceedance_count": 0,
            "exceedance_pct": 0.0,
            "sample_count": 0,
        }

    throttling_detected, alerts = evaluate_thermal_alerts(ordered, cfg)

    zero_ssd_flags = [s.zero_ssd_ok for s in ordered if s.zero_ssd_ok is not None]
    zero_ssd_all_ok = all(zero_ssd_flags) if zero_ssd_flags else None

    overall_pass = (
        (ppt_compliance["compliant"] is not False)
        and (voltage_compliance["compliant"] is not False)
        and (not throttling_detected)
        and (zero_ssd_all_ok is not False)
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
            "gpu_tok_per_w": round(gpu_tok_per_w, 4) if gpu_tok_per_w is not None else None,
            "sys_ac_tok_per_w": round(sys_ac_tok_per_w, 4) if sys_ac_tok_per_w is not None else None,
            "gpu_j_per_tok": round(gpu_j_per_tok, 4) if gpu_j_per_tok is not None else None,
            "sys_ac_j_per_tok": round(sys_ac_j_per_tok, 4) if sys_ac_j_per_tok is not None else None,
            "gpu_kwh_per_1m_tok": round(gpu_kwh_per_1m_tok, 4) if gpu_kwh_per_1m_tok is not None else None,
            "sys_ac_kwh_per_1m_tok": round(sys_ac_kwh_per_1m_tok, 4) if sys_ac_kwh_per_1m_tok is not None else None,
            "gpu_jpy_per_1m_tok": round(gpu_jpy_per_1m_tok, 2) if gpu_jpy_per_1m_tok is not None else None,
            "sys_ac_jpy_per_1m_tok": round(sys_ac_jpy_per_1m_tok, 2) if sys_ac_jpy_per_1m_tok is not None else None,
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
    eff = report["efficiency"]
    comp = report["compliance"]
    ppt = comp["ppt"]
    volt = comp["voltage"]
    sens = report["sensors"]

    lines = [
        f"RX 7800 XT Dual-OS Power & Efficiency Report ({report['source']})",
        f"  Samples / Duration : {report['samples']} samples | {report['duration_s']:.2f} s",
        f"  Throughput         : {report['tok_per_s'] if report['tok_per_s'] is not None else 'N/A'} tok/s "
        f"(tokens={report['tokens'] if report['tokens'] is not None else 'N/A'})",
        f"  GPU Power / Eff    : avg {eff['avg_gpu_w']:.2f} W | "
        f"{eff['gpu_tok_per_w'] if eff['gpu_tok_per_w'] is not None else 'N/A'} tok/W | "
        f"{eff['gpu_jpy_per_1m_tok'] if eff['gpu_jpy_per_1m_tok'] is not None else 'N/A'} JPY/1M tok "
        f"(@ {report['jpy_per_kwh']:.1f} JPY/kWh)",
        f"  Sys AC Power / Eff : avg {eff['avg_sys_ac_w']:.2f} W | "
        f"{eff['sys_ac_tok_per_w'] if eff['sys_ac_tok_per_w'] is not None else 'N/A'} tok/W | "
        f"{eff['sys_ac_jpy_per_1m_tok'] if eff['sys_ac_jpy_per_1m_tok'] is not None else 'N/A'} JPY/1M tok",
        f"  PPT Compliance     : {ppt['status'].upper()} (max={ppt['max_w']} W <= {ppt['limit_w']} W, "
        f"exceed={ppt['exceedance_count']}/{ppt['sample_count']})",
        f"  Voltage Cap        : {volt['status'].upper()} (max={volt['max_mv']} mV <= {volt['cap_mv']} mV, "
        f"exceed={volt['exceedance_count']}/{volt['sample_count']})",
        f"  Thermals (max C)   : edge={sens['temp_edge_c']['max']} | "
        f"hotspot={sens['temp_hotspot_c']['max']} | mem={sens['temp_mem_c']['max']} | "
        f"throttling={'YES' if comp['thermal_throttling_detected'] else 'NO'}",
        f"  Overall Gate       : {'PASS' if comp['overall_pass'] else 'FAIL'}",
    ]
    if report["alerts"]:
        lines.append("  Alerts:")
        for al in report["alerts"]:
            lines.append(f"    - [{al['severity'].upper()}] {al['code']}: {al['message']}")
    return "\n".join(lines)


# =============================================================================
# CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Dual-OS (Win11 HWiNFO64 CSV + Linux rocm-smi JSON / amdgpu sysfs CSV) "
        "power, thermal, and JPY/1M-token efficiency analyzer for RX 7800 XT."
    )
    ap.add_argument("input", type=Path, help="Primary telemetry file (HWiNFO64 CSV, sysfs CSV, JSONL, or rocm-smi JSON)")
    ap.add_argument(
        "--format",
        choices=("auto", "hwinfo_csv", "amdgpu_sysfs_csv", "rocm_smi_json", "rocm_telemetry_jsonl"),
        default="auto",
        help="Telemetry input format (default: auto)",
    )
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
        jpy_per_kwh=args.jpy_per_kwh,
        ppt_limit_w=args.ppt_limit_w,
        voltage_cap_mv=args.voltage_cap_mv,
        temp_hotspot_warn_c=args.hotspot_warn_c,
        temp_hotspot_throttle_c=args.hotspot_throttle_c,
        temp_edge_warn_c=args.edge_warn_c,
        temp_edge_throttle_c=args.edge_throttle_c,
        temp_mem_warn_c=args.mem_warn_c,
        temp_mem_throttle_c=args.mem_throttle_c,
    )
    detected_fmt, samples = load_telemetry(
        args.input,
        fmt=args.format,
        sample_interval_s=args.sample_interval_s,
    )
    report = analyze_samples(
        samples,
        tokens=args.tokens,
        tok_per_s=args.tok_per_s,
        duration_s=args.duration_s,
        cfg=cfg,
        source_label=detected_fmt,
    )

    if args.out_json is not None:
        _atomic_write_text(
            args.out_json,
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        )

    if args.print_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(format_report_text(report))

    if args.strict and not report["compliance"]["overall_pass"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
