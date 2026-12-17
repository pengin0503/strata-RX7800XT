#!/usr/bin/env python3
"""ROCm 10.2 power, thermal safety gate, and JPY electricity cost analyzer.

Target platform: pengin0503/Strata (RX 7800 XT gfx1101 + Ryzen 7 9700X +
32GB DDR5-5600, Ubuntu 24.04.5 LTS + ROCm 10.2 / amd-smi v27.2.0).

Standard library only (Python 3.10+).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

THERMAL_LIMITS_C: dict[str, dict[str, float]] = {
    "cpu_9700x": {"tctl": 90.0},
    "igpu_gfx1036": {"edge": 80.0},
    "dgpu_gfx1101": {"edge": 85.0, "junction": 105.0, "mem": 95.0},
    "dgpu_nvidia_rtx3060": {"edge": 83.0},
    "dgpu_nvidia": {"edge": 83.0},
}

DEFAULT_JPY_PER_KWH: float = 31.0
DEFAULT_SYSTEM_OVERHEAD_W: float = 65.0

_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_NA_TOKENS = {"", "n/a", "na", "none", "null", "-", "--", "unknown"}


@dataclass
class GpuMetric:
    gpu_id: str
    name: str
    arch: str
    role: str
    power_w: float | None = None
    temp_edge_c: float | None = None
    temp_junction_c: float | None = None
    temp_mem_c: float | None = None
    vram_used_mb: float | None = None
    gfx_activity_pct: float | None = None
    source: str = "amd-smi"


@dataclass
class CpuSensorMetric:
    chip: str
    tctl_c: float | None = None
    tccd1_c: float | None = None


@dataclass
class GpuSensorMetric:
    chip: str
    role: str
    temp_edge_c: float | None = None
    temp_junction_c: float | None = None
    temp_mem_c: float | None = None
    power_w: float | None = None


@dataclass
class SensorsSummary:
    cpus: list[CpuSensorMetric] = field(default_factory=list)
    gpus: list[GpuSensorMetric] = field(default_factory=list)


@dataclass
class ThermalCheck:
    component: str
    metric: str
    actual_c: float
    limit_c: float
    passed: bool
    source: str


@dataclass
class CostReport:
    gpu_power_w: float
    system_overhead_w: float
    total_wall_w: float
    jpy_per_kwh: float
    kwh_per_hour: float
    jpy_per_hour: float
    jpy_per_day_24h: float
    jpy_per_month_8h_30d: float
    tok_s: float | None = None
    tok_per_joule: float | None = None
    wh_per_1m_tok: float | None = None
    jpy_per_1m_tok: float | None = None


@dataclass
class AnalysisReport:
    gpus: list[GpuMetric]
    sensors: SensorsSummary
    thermal_checks: list[ThermalCheck]
    thermal_gate_passed: bool
    cost: CostReport


def _first_not_none(*values: float | None) -> float | None:
    for v in values:
        if v is not None:
            return v
    return None


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, dict):
        return _parse_float(value.get("value")) if "value" in value else None
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.lower() in _NA_TOKENS or "not supported" in cleaned.lower():
            return None
        match = _NUMBER_RE.search(cleaned)
        if match:
            fval = float(match.group(0))
            return fval if math.isfinite(fval) else None
    return None


def _parse_vram_mb(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    unit = ""
    num: float | None = None
    if isinstance(value, dict):
        num = _parse_float(value.get("value"))
        unit = str(value.get("unit", "")).strip().lower()
    elif isinstance(value, (int, float)):
        num = _parse_float(value)
    elif isinstance(value, str):
        cleaned = value.strip()
        if cleaned.lower() in _NA_TOKENS:
            return None
        num = _parse_float(cleaned)
        unit = _NUMBER_RE.sub("", cleaned).strip().lower()
    if num is None:
        return None
    if unit in {"gb", "gib"}:
        return num * 1024.0
    if unit in {"kb", "kib"}:
        return num / 1024.0
    if unit in {"b", "bytes", "byte"}:
        return num / (1024.0 * 1024.0)
    return num


def _classify_gpu_role(
    name: str = "",
    arch: str = "",
    temp_junction_c: float | None = None,
    temp_mem_c: float | None = None,
    power_w: float | None = None,
) -> str:
    combined = f"{name} {arch}".lower()
    if any(k in combined for k in ("nvidia", "geforce", "rtx", "quadro", "tesla", "sm_")):
        if "3060" in combined or "sm_86" in combined:
            return "dgpu_nvidia_rtx3060"
        return "dgpu_nvidia"
    if any(k in combined for k in ("gfx1036", "igpu", "raphael", "granite ridge")):
        return "igpu_gfx1036"
    if any(k in combined for k in ("gfx1101", "7800", "navi 32", "navi32")):
        return "dgpu_gfx1101"
    if "radeon graphics" in combined and "rx" not in combined:
        return "igpu_gfx1036"
    if temp_junction_c is not None or temp_mem_c is not None:
        return "dgpu_gfx1101"
    if power_w is not None and power_w >= 45.0:
        return "dgpu_gfx1101"
    if power_w is not None and power_w < 45.0:
        return "igpu_gfx1036"
    return "dgpu_gfx1101"


def _extract_first(
    entry: dict[str, Any],
    top_keys: tuple[str, ...],
    containers: tuple[str, ...],
    nested_keys: tuple[str, ...],
    parser: Any = _parse_float,
) -> float | None:
    for key in top_keys:
        if key in entry:
            val = parser(entry.get(key))
            if val is not None:
                return val
    for container_key in containers:
        container = entry.get(container_key)
        if isinstance(container, dict):
            for key in nested_keys:
                if key in container:
                    val = parser(container.get(key))
                    if val is not None:
                        return val
    return None


def _extract_amd_smi_power(entry: dict[str, Any]) -> float | None:
    power_obj = entry.get("power")
    if isinstance(power_obj, dict):
        val = _extract_first(
            power_obj, ("average_socket_power", "current_socket_power", "socket_power", "power", "value"), (), ()
        )
        if val is not None:
            return val
    elif power_obj is not None:
        val = _parse_float(power_obj)
        if val is not None:
            return val
    return _extract_first(entry, ("average_socket_power", "current_socket_power", "socket_power", "power_w"), (), ())


def _extract_amd_smi_temps(entry: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    temp_obj = entry.get("temperature")
    source = temp_obj if isinstance(temp_obj, dict) else entry
    edge = _first_not_none(_parse_float(source.get("edge")), _parse_float(entry.get("temp_edge")))
    junction = _first_not_none(
        _parse_float(source.get("junction")),
        _parse_float(source.get("hotspot")),
        _parse_float(entry.get("temp_junction")),
        _parse_float(entry.get("temp_hotspot")),
    )
    mem = _first_not_none(
        _parse_float(source.get("mem")),
        _parse_float(source.get("memory")),
        _parse_float(entry.get("temp_mem")),
    )
    return edge, junction, mem


def _extract_amd_smi_vram_mb(entry: dict[str, Any]) -> float | None:
    return _extract_first(
        entry,
        ("vram_used", "mem_used", "used_vram"),
        ("mem_usage", "vram", "memory_usage"),
        ("used_vram", "vram_used", "mem_used", "used"),
        parser=_parse_vram_mb,
    )


def _extract_amd_smi_gfx_activity(entry: dict[str, Any]) -> float | None:
    return _extract_first(
        entry,
        ("gfx_activity",),
        ("usage", "utilization"),
        ("gfx_activity", "gfx", "gpu_activity"),
    )


def parse_amd_smi_json(raw_data: Any) -> list[GpuMetric]:
    if isinstance(raw_data, str):
        raw_data = json.loads(raw_data)
    if isinstance(raw_data, list):
        gpu_entries = [item for item in raw_data if isinstance(item, dict)]
    elif isinstance(raw_data, dict):
        if isinstance(raw_data.get("gpu_data"), list):
            gpu_entries = [item for item in raw_data["gpu_data"] if isinstance(item, dict)]
        elif isinstance(raw_data.get("gpus"), list):
            gpu_entries = [item for item in raw_data["gpus"] if isinstance(item, dict)]
        else:
            gpu_entries = [raw_data]
    else:
        raise ValueError("Unsupported amd-smi JSON structure; expected list or dict.")

    metrics: list[GpuMetric] = []
    for idx, entry in enumerate(gpu_entries):
        asic = entry.get("asic") if isinstance(entry.get("asic"), dict) else {}
        gpu_id = str(entry.get("gpu", entry.get("gpu_id", idx)))
        name = str(entry.get("market_name") or entry.get("name") or asic.get("market_name") or f"GPU {gpu_id}")
        arch = str(
            entry.get("target_graphics_version")
            or entry.get("gfx_version")
            or entry.get("arch")
            or asic.get("target_graphics_version")
            or ""
        )
        power_w = _extract_amd_smi_power(entry)
        edge_c, junction_c, mem_c = _extract_amd_smi_temps(entry)
        vram_used_mb = _extract_amd_smi_vram_mb(entry)
        gfx_activity = _extract_amd_smi_gfx_activity(entry)
        role = _classify_gpu_role(name=name, arch=arch, temp_junction_c=junction_c, temp_mem_c=mem_c, power_w=power_w)
        metrics.append(
            GpuMetric(
                gpu_id=gpu_id,
                name=name,
                arch=arch or ("gfx1101" if role == "dgpu_gfx1101" else "gfx1036"),
                role=role,
                power_w=power_w,
                temp_edge_c=edge_c,
                temp_junction_c=junction_c,
                temp_mem_c=mem_c,
                vram_used_mb=vram_used_mb,
                gfx_activity_pct=gfx_activity,
                source="amd-smi-json",
            )
        )
    return metrics


def _csv_pick(row: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for key in candidates:
        if key in row and row[key]:
            return row[key].strip()
    return None


def parse_amd_smi_csv(csv_text: str) -> list[GpuMetric]:
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    metrics: list[GpuMetric] = []
    for idx, raw_row in enumerate(reader):
        row = {(k.strip().lower().replace(" ", "_") if k else ""): (v.strip() if v else "") for k, v in raw_row.items()}
        if not any(row.values()):
            continue
        gpu_id = _csv_pick(row, ("gpu", "gpu_id", "index", "device")) or str(idx)
        name = _csv_pick(row, ("market_name", "name", "gpu_name", "card")) or f"GPU {gpu_id}"
        arch = _csv_pick(row, ("target_graphics_version", "gfx_version", "arch", "gfx")) or ""
        power_w = _parse_float(_csv_pick(row, ("average_socket_power", "current_socket_power", "socket_power", "power", "power_w")))
        edge_c = _parse_float(_csv_pick(row, ("edge", "temp_edge", "edge_temp", "temperature_edge")))
        junction_c = _parse_float(_csv_pick(row, ("junction", "hotspot", "temp_junction", "temp_hotspot", "junction_temp", "hotspot_temp")))
        mem_c = _parse_float(_csv_pick(row, ("mem", "memory", "temp_mem", "mem_temp", "temperature_mem")))
        vram_used_mb = _parse_vram_mb(_csv_pick(row, ("vram_used", "mem_used", "used_vram", "vram_used_mb")))
        gfx_activity = _parse_float(_csv_pick(row, ("gfx_activity", "gfx_util", "gpu_util", "utilization_gfx")))
        role = _classify_gpu_role(name=name, arch=arch, temp_junction_c=junction_c, temp_mem_c=mem_c, power_w=power_w)
        metrics.append(
            GpuMetric(
                gpu_id=gpu_id,
                name=name,
                arch=arch or ("gfx1101" if role == "dgpu_gfx1101" else "gfx1036"),
                role=role,
                power_w=power_w,
                temp_edge_c=edge_c,
                temp_junction_c=junction_c,
                temp_mem_c=mem_c,
                vram_used_mb=vram_used_mb,
                gfx_activity_pct=gfx_activity,
                source="amd-smi-csv",
            )
        )
    return metrics


def _extract_sensor_input(sensor_block: Any) -> float | None:
    if isinstance(sensor_block, (int, float, str)):
        return _parse_float(sensor_block)
    if not isinstance(sensor_block, dict):
        return None
    for key, val in sensor_block.items():
        lowered = key.lower()
        if lowered.endswith("_input") or lowered.endswith("_average"):
            parsed = _parse_float(val)
            if parsed is not None:
                return parsed
    return None


def parse_sensors_json(raw_data: Any) -> SensorsSummary:
    if isinstance(raw_data, str):
        raw_data = json.loads(raw_data)
    if not isinstance(raw_data, dict):
        raise ValueError("Unsupported sensors JSON structure; expected dict.")
    summary = SensorsSummary()
    for chip_name, chip_body in raw_data.items():
        if not isinstance(chip_body, dict):
            continue
        lower_chip = chip_name.lower()
        if lower_chip.startswith("k10temp-pci-"):
            summary.cpus.append(
                CpuSensorMetric(
                    chip=chip_name,
                    tctl_c=_extract_sensor_input(chip_body.get("Tctl")),
                    tccd1_c=_extract_sensor_input(chip_body.get("Tccd1")),
                )
            )
        elif lower_chip.startswith("amdgpu-pci-"):
            edge_c = _extract_sensor_input(chip_body.get("edge"))
            junction_c = _first_not_none(
                _extract_sensor_input(chip_body.get("junction")),
                _extract_sensor_input(chip_body.get("hotspot")),
            )
            mem_c = _extract_sensor_input(chip_body.get("mem"))
            power_w = _first_not_none(
                _extract_sensor_input(chip_body.get("PPT")),
                _extract_sensor_input(chip_body.get("power1")),
            )
            role = _classify_gpu_role(name=chip_name, temp_junction_c=junction_c, temp_mem_c=mem_c, power_w=power_w)
            summary.gpus.append(
                GpuSensorMetric(
                    chip=chip_name,
                    role=role,
                    temp_edge_c=edge_c,
                    temp_junction_c=junction_c,
                    temp_mem_c=mem_c,
                    power_w=power_w,
                )
            )
    return summary


def evaluate_thermal_gate(gpus: list[GpuMetric], sensors: SensorsSummary) -> tuple[list[ThermalCheck], bool]:
    checks: list[ThermalCheck] = []

    def _add(component: str, metric: str, actual: float | None, limit: float, source: str) -> None:
        if actual is None or isinstance(actual, bool) or not math.isfinite(actual):
            return
        checks.append(ThermalCheck(component=component, metric=metric, actual_c=actual, limit_c=limit, passed=actual <= limit, source=source))

    def _add_gpu(
        label: str,
        role: str,
        edge: float | None,
        junction: float | None,
        mem: float | None,
        source: str,
    ) -> None:
        if role in ("igpu_gfx1036", "dgpu_nvidia_rtx3060", "dgpu_nvidia"):
            _add(label, "edge", edge, THERMAL_LIMITS_C[role]["edge"], source)
        else:
            limits = THERMAL_LIMITS_C["dgpu_gfx1101"]
            _add(label, "edge", edge, limits["edge"], source)
            _add(label, "junction", junction, limits["junction"], source)
            _add(label, "mem", mem, limits["mem"], source)

    for cpu in sensors.cpus:
        _add(f"Ryzen 7 9700X ({cpu.chip})", "Tctl", cpu.tctl_c, THERMAL_LIMITS_C["cpu_9700x"]["tctl"], "sensors")

    for gpu in gpus:
        _add_gpu(f"{gpu.name} ({gpu.arch})", gpu.role, gpu.temp_edge_c, gpu.temp_junction_c, gpu.temp_mem_c, gpu.source)

    for sgpu in sensors.gpus:
        label = f"iGPU gfx1036 ({sgpu.chip})" if sgpu.role == "igpu_gfx1036" else f"RX 7800 XT gfx1101 ({sgpu.chip})"
        _add_gpu(label, sgpu.role, sgpu.temp_edge_c, sgpu.temp_junction_c, sgpu.temp_mem_c, "sensors")

    return checks, all(c.passed for c in checks)


def resolve_gpu_power_w(gpus: list[GpuMetric], sensors: SensorsSummary) -> float:
    smi_powers = [g.power_w for g in gpus if g.power_w is not None and not isinstance(g.power_w, bool) and math.isfinite(g.power_w)]
    if smi_powers:
        return sum(smi_powers)
    sensor_powers = [g.power_w for g in sensors.gpus if g.power_w is not None and not isinstance(g.power_w, bool) and math.isfinite(g.power_w)]
    return sum(sensor_powers) if sensor_powers else 0.0


def parse_nvidia_smi_csv(csv_text: str) -> list[GpuMetric]:
    """Parse `nvidia-smi --query-gpu=index,name,power.draw,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader,nounits`."""
    metrics: list[GpuMetric] = []
    for idx, raw_line in enumerate(csv_text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        # Skip header line if caller passed CSV with header
        if line.lower().startswith("index,") or "power.draw" in line.lower():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        gpu_id = parts[0] or str(idx)
        name = parts[1] or f"NVIDIA GPU {gpu_id}"
        power_w = _parse_float(parts[2]) if len(parts) >= 3 else None
        temp_c = _parse_float(parts[3]) if len(parts) >= 4 else None
        vram_used_mb = _parse_vram_mb(parts[4]) if len(parts) >= 5 else None
        util_pct = _parse_float(parts[5]) if len(parts) >= 6 else None
        role = _classify_gpu_role(name=name, arch="sm_86" if "3060" in name else "cuda", power_w=power_w)
        metrics.append(
            GpuMetric(
                gpu_id=f"nv{gpu_id}",
                name=name,
                arch="sm_86" if "3060" in name else "cuda",
                role=role,
                power_w=power_w,
                temp_edge_c=temp_c,
                vram_used_mb=vram_used_mb,
                gfx_activity_pct=util_pct,
                source="nvidia-smi-csv",
            )
        )
    return metrics


def calculate_electricity_cost(
    gpu_power_w: float,
    system_overhead_w: float = DEFAULT_SYSTEM_OVERHEAD_W,
    jpy_per_kwh: float = DEFAULT_JPY_PER_KWH,
    tok_s: float | None = None,
) -> CostReport:
    if any(isinstance(v, bool) or not math.isfinite(v) for v in (gpu_power_w, system_overhead_w, jpy_per_kwh)):
        raise ValueError("Power and electricity rate inputs must be finite numbers.")
    gpu_power_w = max(0.0, float(gpu_power_w))
    system_overhead_w = max(0.0, float(system_overhead_w))
    jpy_per_kwh = max(0.0, float(jpy_per_kwh))
    if tok_s is not None and (isinstance(tok_s, bool) or not math.isfinite(tok_s)):
        tok_s = None
    total_wall_w = gpu_power_w + system_overhead_w
    kwh_per_hour = total_wall_w / 1000.0
    jpy_per_hour = kwh_per_hour * jpy_per_kwh
    jpy_per_day_24h = jpy_per_hour * 24.0
    jpy_per_month_8h_30d = jpy_per_hour * 8.0 * 30.0
    tok_per_joule = None
    wh_per_1m_tok = None
    jpy_per_1m_tok = None
    if tok_s is not None and tok_s > 0.0:
        if total_wall_w > 0.0:
            tok_per_joule = tok_s / total_wall_w
        wh_per_1m_tok = (1_000_000.0 / tok_s) * total_wall_w / 3600.0
        jpy_per_1m_tok = (wh_per_1m_tok / 1000.0) * jpy_per_kwh
    return CostReport(
        gpu_power_w=gpu_power_w,
        system_overhead_w=system_overhead_w,
        total_wall_w=total_wall_w,
        jpy_per_kwh=jpy_per_kwh,
        kwh_per_hour=kwh_per_hour,
        jpy_per_hour=jpy_per_hour,
        jpy_per_day_24h=jpy_per_day_24h,
        jpy_per_month_8h_30d=jpy_per_month_8h_30d,
        tok_s=tok_s if (tok_s is not None and tok_s > 0.0) else None,
        tok_per_joule=tok_per_joule,
        wh_per_1m_tok=wh_per_1m_tok,
        jpy_per_1m_tok=jpy_per_1m_tok,
    )


def get_dry_run_samples() -> tuple[dict[str, Any], dict[str, Any]]:
    amd_smi_sample: dict[str, Any] = {
        "gpu_data": [
            {
                "gpu": 0,
                "asic": {"market_name": "AMD Radeon RX 7800 XT", "target_graphics_version": "gfx1101"},
                "power": {
                    "average_socket_power": {"value": 212.0, "unit": "W"},
                    "current_socket_power": {"value": 215.0, "unit": "W"},
                },
                "temperature": {
                    "edge": {"value": 64.0, "unit": "C"},
                    "hotspot": {"value": 82.0, "unit": "C"},
                    "mem": {"value": 76.0, "unit": "C"},
                },
                "mem_usage": {"used_vram": {"value": 13824, "unit": "MB"}},
                "usage": {"gfx_activity": {"value": 97, "unit": "%"}},
            }
        ]
    }
    sensors_sample: dict[str, Any] = {
        "k10temp-pci-00c3": {"Tctl": {"temp1_input": 68.5}, "Tccd1": {"temp3_input": 65.2}},
        "amdgpu-pci-0300": {
            "edge": {"temp1_input": 64.0},
            "junction": {"temp2_input": 82.0},
            "mem": {"temp3_input": 76.0},
            "PPT": {"power1_average": 212.0},
        },
        "amdgpu-pci-1200": {"edge": {"temp1_input": 44.0}, "PPT": {"power1_average": 4.2}},
    }
    return amd_smi_sample, sensors_sample


def collect_live_data(timeout: float = 10.0) -> tuple[list[GpuMetric], SensorsSummary]:
    def _run_required(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=True,
        )

    def _run_nv(nv_bin: str) -> str:
        try:
            nv_proc = subprocess.run(
                [
                    nv_bin,
                    "--query-gpu=index,name,power.draw,temperature.gpu,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            return nv_proc.stdout if nv_proc.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            return ""

    nv_bin = shutil.which("nvidia-smi")
    with ThreadPoolExecutor(max_workers=3 if nv_bin else 2) as pool:
        smi_fut = pool.submit(_run_required, ["amd-smi", "metric", "--json"])
        sensors_fut = pool.submit(_run_required, ["sensors", "-j"])
        nv_fut = pool.submit(_run_nv, nv_bin) if nv_bin else None
        smi_proc = smi_fut.result()
        sensors_proc = sensors_fut.result()
        nv_stdout = nv_fut.result() if nv_fut is not None else ""

    gpus = parse_amd_smi_json(smi_proc.stdout)
    if nv_stdout.strip():
        gpus.extend(parse_nvidia_smi_csv(nv_stdout))
    return gpus, parse_sensors_json(sensors_proc.stdout)


def format_markdown(report: AnalysisReport) -> str:
    gate = "PASS" if report.thermal_gate_passed else "FAIL"
    lines = [
        f"# ROCm Power, Thermal & Cost Report — Thermal Gate: {gate}",
        "",
        "## Thermal Safety Gate",
        "",
        "| Component | Metric | Actual (°C) | Limit (°C) | Status | Source |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for chk in report.thermal_checks:
        lines.append(
            f"| {chk.component} | {chk.metric} | {chk.actual_c:.1f} | {chk.limit_c:.1f} | "
            f"{'PASS' if chk.passed else 'FAIL'} | {chk.source} |"
        )
    c = report.cost
    lines.extend(
        [
            "",
            "## Power & Electricity Cost",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| GPU Power | {c.gpu_power_w:.2f} W |",
            f"| System Overhead | {c.system_overhead_w:.2f} W |",
            f"| Total Wall Power | {c.total_wall_w:.2f} W |",
            f"| Electricity Rate | {c.jpy_per_kwh:.2f} JPY/kWh |",
            f"| Cost / Hour | {c.jpy_per_hour:.2f} JPY |",
            f"| Cost / Day (24h) | {c.jpy_per_day_24h:.2f} JPY |",
            f"| Cost / Month (8h x 30d) | {c.jpy_per_month_8h_30d:.2f} JPY |",
        ]
    )
    if c.tok_s is not None and c.tok_per_joule is not None and c.wh_per_1m_tok is not None and c.jpy_per_1m_tok is not None:
        lines.extend(
            [
                f"| Throughput | {c.tok_s:.2f} tok/s |",
                f"| Efficiency | {c.tok_per_joule:.4f} tok/J |",
                f"| Energy / 1M Tokens | {c.wh_per_1m_tok:.2f} Wh |",
                f"| Cost / 1M Tokens | {c.jpy_per_1m_tok:.2f} JPY |",
            ]
        )
    return "\n".join(lines) + "\n"


def format_json(report: AnalysisReport) -> str:
    payload = {
        "thermal_gate_passed": report.thermal_gate_passed,
        "thermal_checks": [asdict(c) for c in report.thermal_checks],
        "gpus": [asdict(g) for g in report.gpus],
        "sensors": asdict(report.sensors),
        "cost": asdict(report.cost),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ROCm 10.2 power, thermal gate & JPY electricity cost analyzer.")
    p.add_argument("--amd-smi-json", type=Path, help="Path to amd-smi --json output")
    p.add_argument("--amd-smi-csv", type=Path, help="Path to amd-smi --csv output")
    p.add_argument("--nvidia-smi-csv", type=Path, help="Optional path to nvidia-smi CSV output (secondary CUDA GPU)")
    p.add_argument("--sensors-json", type=Path, help="Path to sensors -j output")
    p.add_argument("--live", action="store_true", help="Run live amd-smi metric --json and sensors -j")
    p.add_argument("--dry-run", action="store_true", help="Use built-in RX 7800 XT + 9700X sample")
    p.add_argument("--jpy-per-kwh", type=float, default=DEFAULT_JPY_PER_KWH, help="Electricity rate in JPY/kWh (default: 31.0)")
    p.add_argument("--system-overhead-w", type=float, default=DEFAULT_SYSTEM_OVERHEAD_W, help="Non-GPU wall overhead in watts (default: 65.0)")
    p.add_argument("--tok-s", type=float, default=None, help="Measured decode/prefill throughput in tok/s")
    p.add_argument("--format", choices=("markdown", "json"), default="markdown", help="Output format")
    p.add_argument("--no-fail", action="store_true", help="Always exit 0 even if thermal gate fails")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    gpus: list[GpuMetric] = []
    sensors = SensorsSummary()

    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

    if args.dry_run or not any((args.amd_smi_json, args.amd_smi_csv, args.nvidia_smi_csv, args.sensors_json, args.live)):
        smi_sample, sensors_sample = get_dry_run_samples()
        gpus = parse_amd_smi_json(smi_sample)
        sensors = parse_sensors_json(sensors_sample)
    elif args.live:
        gpus, sensors = collect_live_data()
    else:
        if args.amd_smi_json:
            gpus.extend(parse_amd_smi_json(args.amd_smi_json.read_text(encoding="utf-8")))
        if args.amd_smi_csv:
            gpus.extend(parse_amd_smi_csv(args.amd_smi_csv.read_text(encoding="utf-8")))
        if args.nvidia_smi_csv:
            gpus.extend(parse_nvidia_smi_csv(args.nvidia_smi_csv.read_text(encoding="utf-8")))
        if args.sensors_json:
            sensors = parse_sensors_json(args.sensors_json.read_text(encoding="utf-8"))

    checks, passed = evaluate_thermal_gate(gpus, sensors)
    gpu_power = resolve_gpu_power_w(gpus, sensors)
    cost = calculate_electricity_cost(
        gpu_power_w=gpu_power,
        system_overhead_w=args.system_overhead_w,
        jpy_per_kwh=args.jpy_per_kwh,
        tok_s=args.tok_s,
    )
    report = AnalysisReport(gpus=gpus, sensors=sensors, thermal_checks=checks, thermal_gate_passed=passed, cost=cost)
    sys.stdout.write(format_json(report) if args.format == "json" else format_markdown(report))
    if not passed and not args.no_fail:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
