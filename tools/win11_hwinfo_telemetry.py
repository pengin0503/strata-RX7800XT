#!/usr/bin/env python3
"""
win11_hwinfo_telemetry.py — Windows 11 HWiNFO64 Shared Memory (SM2) & CSV
telemetry collector, trapezoid energy integrator, and cost calculator (31 JPY/kWh).
Python 3.11+ stdlib-only (no external packages required).
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import datetime as dt
import json
import math
import mmap
import os
import re
import statistics
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# HWiNFO Shared Memory v2 binary layout (#pragma pack(1))
HWINFO_SM2_NAMES = ("Global\\HWiNFO_SENS_SM2", "Local\\HWiNFO_SENS_SM2")
HWINFO_SM2_MUTEXES = ("Global\\HWiNFO_SM2_MUTEX", "Local\\HWiNFO_SM2_MUTEX")
_HDR_FMT = "<4sIIqIIIIII"
_HDR_SIZE = struct.calcsize(_HDR_FMT)  # 44 bytes
_SENSOR_FMT = "<II128s128s"            # 264 bytes
_READING_FMT = "<III128s128s16sdddd"   # 316 bytes
_VAL_OFFSET = struct.calcsize("<III128s128s16s")

DGPU_SENSOR_RE = re.compile(r"(RX\s*7800\s*XT|Navi\s*32|gfx1101)", re.IGNORECASE)
CPU_SENSOR_RE = re.compile(r"(Ryzen|AMD\s+CPU|SMU)", re.IGNORECASE)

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


def _cstr(raw: bytes) -> str:
    enc = "mbcs" if sys.platform == "win32" else "utf-8"
    return raw.split(b"\x00", 1)[0].decode(enc, errors="replace").strip()


def _normalize_unit(metric: str, val: float, unit: str) -> Optional[float]:
    if not math.isfinite(val):
        return None
    u = unit.strip().lower()
    if metric == "voltage_mv" and u == "v":
        return round(val * 1000.0, 2)
    if metric == "vram_used_mib" and u in ("gb", "gib"):
        return round(val * 1024.0, 2)
    return round(val, 3)


class HWiNFOSharedMemoryReader:
    """Reads HWiNFO64 Shared Memory v2 via stdlib mmap + ctypes mutex."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("HWiNFO64 Shared Memory is only supported on Windows.")
        self._k32 = ctypes.windll.kernel32
        self._k32.OpenMutexW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
        self._k32.OpenMutexW.restype = ctypes.c_void_p
        self._k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self._k32.ReleaseMutex.argtypes = [ctypes.c_void_p]
        self._k32.CloseHandle.argtypes = [ctypes.c_void_p]
        self._sm_name = self._detect_sm_name()
        self._mutex = self._open_mutex()
        self._last_layout: Optional[Tuple[int, int, int]] = None
        self._idx_map: Dict[str, Tuple[int, str]] = {}
        self._matched_desc: Dict[str, str] = {}

    def _detect_sm_name(self) -> str:
        for name in HWINFO_SM2_NAMES:
            try:
                with mmap.mmap(-1, _HDR_SIZE, tagname=name, access=mmap.ACCESS_READ) as mm:
                    sig = mm[:4]
                if sig in (b"HWiS", b"SiWH"):
                    return name
            except OSError:
                continue
        raise RuntimeError(
            "HWiNFO64 Shared Memory (Global\\HWiNFO_SENS_SM2) not found. "
            "Start HWiNFO64 in Sensors-only mode and enable 'Shared Memory Support' (note 12h free-tier limit), or use --hwinfo-csv."
        )

    def _open_mutex(self) -> Optional[int]:
        SYNCHRONIZE = 0x00100000
        for name in HWINFO_SM2_MUTEXES:
            h = self._k32.OpenMutexW(SYNCHRONIZE, 0, name)
            if h:
                return h
        return None

    def _read_buffer(self) -> bytes:
        locked = False
        if self._mutex:
            rc = self._k32.WaitForSingleObject(self._mutex, 100)
            locked = (rc == 0)
        try:
            with mmap.mmap(-1, _HDR_SIZE, tagname=self._sm_name, access=mmap.ACCESS_READ) as mm_h:
                hdr = mm_h.read(_HDR_SIZE)
            sig, _v, _r, _pt, off_s, sz_s, num_s, off_r, sz_r, num_r = struct.unpack(_HDR_FMT, hdr)
            if sig not in (b"HWiS", b"SiWH"):
                raise RuntimeError(f"HWiNFO Shared Memory inactive (signature={sig!r}).")
            total = max(_HDR_SIZE, off_s + sz_s * num_s, off_r + sz_r * num_r)
            with mmap.mmap(-1, total, tagname=self._sm_name, access=mmap.ACCESS_READ) as mm_all:
                return mm_all.read(total)
        finally:
            if locked and self._mutex:
                self._k32.ReleaseMutex(self._mutex)

    def _build_index_map(self, buf: bytes, off_s: int, sz_s: int, num_s: int, off_r: int, sz_r: int, num_r: int) -> None:
        sensors: List[str] = []
        for i in range(num_s):
            _, _, s_orig, _ = struct.unpack_from(_SENSOR_FMT, buf, off_s + i * sz_s)
            sensors.append(_cstr(s_orig))

        readings: List[Tuple[int, str, str, str]] = []
        for i in range(num_r):
            _t, s_idx, _id, l_orig, _l_user, unit, *_ = struct.unpack_from(_READING_FMT, buf, off_r + i * sz_r)
            s_name = sensors[s_idx] if s_idx < len(sensors) else ""
            readings.append((i, s_name, _cstr(l_orig), _cstr(unit)))

        dgpu_rows = [r for r in readings if DGPU_SENSOR_RE.search(r[1])]
        cpu_rows = [r for r in readings if CPU_SENSOR_RE.search(r[1])] or readings

        idx_map: Dict[str, Tuple[int, str]] = {}
        matched: Dict[str, str] = {}
        for key, pats in METRIC_PATTERNS.items():
            for pat in pats:
                hit = next((r for r in dgpu_rows if pat.search(r[2])), None)
                if hit is not None:
                    idx_map[key] = (hit[0], hit[3])
                    matched[key] = f"{hit[1]} :: {hit[2]} [{hit[3]}]"
                    break

        for pat in CPU_PKG_PATTERNS:
            hit = next((r for r in cpu_rows if pat.search(r[2])), None)
            if hit is not None:
                idx_map["cpu_pkg_w"] = (hit[0], hit[3])
                matched["cpu_pkg_w"] = f"{hit[1]} :: {hit[2]} [{hit[3]}]"
                break

        pf_hit = next((r for r in readings if re.search(r"Page File Usage", r[2], re.I)), None)
        if pf_hit is not None:
            idx_map["pagefile_pct"] = (pf_hit[0], pf_hit[3])
            matched["pagefile_pct"] = f"{pf_hit[1]} :: {pf_hit[2]} [{pf_hit[3]}]"

        self._idx_map = idx_map
        self._matched_desc = matched
        self._last_layout = (off_r, sz_r, num_r)

    def probe(self) -> Tuple[PowerSample, Dict[str, str]]:
        sample = self.read_once()
        return sample, dict(self._matched_desc)

    def read_once(self) -> PowerSample:
        t_mono = time.perf_counter()
        buf = self._read_buffer()
        _sig, _v, _r, poll_time, off_s, sz_s, num_s, off_r, sz_r, num_r = struct.unpack_from(_HDR_FMT, buf, 0)
        if self._last_layout != (off_r, sz_r, num_r):
            self._build_index_map(buf, off_s, sz_s, num_s, off_r, sz_r, num_r)

        kwargs: Dict[str, Optional[float]] = {}
        for key, (idx, unit) in self._idx_map.items():
            (val,) = struct.unpack_from("<d", buf, off_r + idx * sz_r + _VAL_OFFSET)
            kwargs[key] = _normalize_unit(key, val, unit)
        return PowerSample(t_mono=t_mono, poll_time=poll_time, **kwargs)

    def close(self) -> None:
        if self._mutex:
            self._k32.CloseHandle(self._mutex)
            self._mutex = None


class PowerSamplerThread:
    """Background 100-200ms sampler using HWiNFO64 Shared Memory."""

    def __init__(self, reader: HWiNFOSharedMemoryReader, interval_s: float = 0.2) -> None:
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
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        col_map: Dict[str, Tuple[str, str]] = {}
        all_pats = {**METRIC_PATTERNS, "cpu_pkg_w": CPU_PKG_PATTERNS, "pagefile_pct": [re.compile(r"Page File Usage", re.I)]}
        for key, pats in all_pats.items():
            for pat in pats:
                for col in cols:
                    lbl = re.sub(r"\s*\[[^\]]*\]\s*$", "", col).strip()
                    um = re.search(r"\[([^\]]*)\]", col)
                    unit = um.group(1) if um else ""
                    if pat.search(lbl):
                        col_map[key] = (col, unit)
                        break
                if key in col_map:
                    break

        for row in reader:
            d_s = (row.get("Date") or "").strip()
            t_s = (row.get("Time") or "").strip()
            if not d_s or not t_s or d_s.lower() == "date":
                continue
            ts = None
            for fmt in ("%d.%m.%Y %H:%M:%S.%f", "%d.%m.%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
                try:
                    ts = dt.datetime.strptime(f"{d_s} {t_s}", fmt).timestamp()
                    break
                except ValueError:
                    continue
            if ts is None:
                continue
            if start_epoch is not None and ts < start_epoch:
                continue
            if end_epoch is not None and ts > end_epoch:
                continue
            vals: Dict[str, Optional[float]] = {}
            for k, (col, unit) in col_map.items():
                raw = (row.get(col) or "").strip()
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
    for a, b in zip(samples, samples[1:]):
        delta = b.t_mono - a.t_mono
        if delta > 0:
            total_j += 0.5 * (power_fn(a) + power_fn(b)) * delta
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

    def sys_ac_w(s: PowerSample) -> float:
        cpu_w = s.cpu_pkg_w if (s.cpu_pkg_w is not None and math.isfinite(s.cpu_pkg_w) and s.cpu_pkg_w > 0) else 45.0
        return (s.gpu_effective_w + cpu_w + cfg.sys_base_w) / psu_eff

    e_gpu_j = integrate_trapezoid_j(samples, lambda s: s.gpu_effective_w)
    e_sys_j = integrate_trapezoid_j(samples, sys_ac_w)
    e_net_j = integrate_trapezoid_j(samples, lambda s: max(0.0, sys_ac_w(s) - idle_sys_ac_w))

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

    duration_s = (samples[-1].t_mono - samples[0].t_mono) if len(samples) >= 2 else 0.0
    return {
        "samples": len(samples),
        "unique_poll_ticks": len({s.poll_time for s in samples}),
        "duration_s": round(duration_s, 2),
        "yen_per_kwh": cfg.yen_per_kwh,
        "sensors": {
            "gpu_w": _stats("tbp_w") if any(s.tbp_w for s in samples) else _stats("ppt_w"),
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


def _self_test() -> None:
    s0 = PowerSample(t_mono=0.0, poll_time=1, ppt_w=212.0, cpu_pkg_w=45.0)
    s1 = PowerSample(t_mono=10.0, poll_time=10, ppt_w=212.0, cpu_pkg_w=45.0)
    res = summarize_telemetry_and_cost([s0, s1], tokens_out=1260, cfg=CostConfig(yen_per_kwh=31.0))
    ec = res["energy_and_cost"]
    assert abs(ec["gpu_j_per_tok"] - (2120.0 / 1260.0)) < 1e-3
    assert abs(ec["gpu_kwh_per_1m_tok"] - (ec["gpu_j_per_tok"] / 3.6)) < 1e-3
    assert abs(ec["gpu_yen_per_1m_tok"] - round(ec["gpu_kwh_per_1m_tok"] * 31.0, 2)) < 0.05
    print("self-test OK:", json.dumps(ec))


def main() -> int:
    ap = argparse.ArgumentParser(description="Windows 11 HWiNFO64 Telemetry & Cost Calculator")
    ap.add_argument("--probe", action="store_true", help="Probe HWiNFO64 Shared Memory sensors and exit")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit self-test")
    ap.add_argument("--hwinfo-csv", type=Path, help="Analyze an existing HWiNFO64 CSV log")
    ap.add_argument("--tokens-out", type=int, default=1000)
    ap.add_argument("--tokens-in-uncached", type=int, default=0)
    ap.add_argument("--tokens-in-cached", type=int, default=0)
    ap.add_argument("--yen-per-kwh", type=float, default=31.0)
    ap.add_argument("--watch-sec", type=float, default=0.0, help="Record Shared Memory for N seconds")
    ap.add_argument("--interval-ms", type=int, default=200)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return 0

    cfg = CostConfig(yen_per_kwh=args.yen_per_kwh)
    if args.probe:
        reader = HWiNFOSharedMemoryReader()
        try:
            sample, matched = reader.probe()
        finally:
            reader.close()
        out = {"matched_sensors": matched, "sample": sample.__dict__, "gpu_effective_w": sample.gpu_effective_w}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        missing = [k for k in ("sclk_mhz", "temp_hotspot_c", "voltage_mv") if getattr(sample, k) is None]
        if sample.gpu_effective_w <= 0 or missing:
            print(f"WARNING: Missing required RX 7800 XT sensors: {missing}", file=sys.stderr)
            return 2
        return 0

    if args.hwinfo_csv:
        samples = load_hwinfo_csv(args.hwinfo_csv)
    elif args.watch_sec > 0:
        reader = HWiNFOSharedMemoryReader()
        sampler = PowerSamplerThread(reader, interval_s=max(0.05, args.interval_ms / 1000.0))
        try:
            sampler.start()
            time.sleep(args.watch_sec)
            samples = sampler.stop()
        finally:
            sampler.stop()
            reader.close()
    else:
        ap.print_help()
        return 1

    summary = summarize_telemetry_and_cost(
        samples,
        tokens_out=args.tokens_out,
        tokens_in_uncached=args.tokens_in_uncached,
        tokens_in_cached=args.tokens_in_cached,
        cfg=cfg,
    )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = args.out_json.with_name(f".{args.out_json.name}.tmp.{os.getpid()}")
        try:
            tmp_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_path, args.out_json)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
