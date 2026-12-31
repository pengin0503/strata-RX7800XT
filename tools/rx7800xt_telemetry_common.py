#!/usr/bin/env python3
"""Shared live RX 7800 XT (gfx1101) Linux telemetry and Strata inference parser.

Stdlib-only SSOT consolidating:
  - Discrete GPU auto-discovery (>= 8 GiB VRAM, skipping Ryzen iGPU)
  - /proc/meminfo, /proc/vmstat, /proc/swaps snapshots (SwapUsed, pswpin/out, pgmajfault)
  - Sysfs + hwmon GPU telemetry (busy%, VRAM, GTT, edge/junction/mem temps,
    power, fan RPM, active DPM SCLK/MCLK, active power profile) with optional
    rocm-smi --json fallback
  - /proc/<pid>/status process VmRSS / VmHWM reader
  - BackgroundTelemetrySampler daemon thread (pure /sys + /proc reads at 0.2s,
    zero rocprof/rocprofv3 interference)
  - parse_strata_inference_metrics covering all 5 Strata engines:
    strata, strata-q4-lite, strata-q36, strata-nemochonk, strata-inkling
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

DGPU_MIN_VRAM_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB threshold to skip Ryzen iGPU
BYTES_PER_MIB = 1024.0 * 1024.0
KIB_PER_MIB = 1024.0
THERMAL_THROTTLE_JUNCTION_C = 95.0

_CARD_INDEX_RE = re.compile(r"^card(\d+)$")
_DPM_CLOCK_RE = re.compile(r"(\d+)\s*[Mm][Hh][Zz]")
_POWER_PROFILE_RE = re.compile(r"^\s*\d+\s*:?\s*([A-Za-z0-9_/-]+)\s*\*")
_POWER_PROFILE_ALT_RE = re.compile(r"^\s*\d+\s+([A-Za-z0-9_/-]+)\*")

# ---------------------------------------------------------------------------
# Engine-specific verified regexes (see docs/TELEMETRY_METRICS_MAP.md)
# ---------------------------------------------------------------------------

# Strict numeric sub-patterns (reject stray '.', support scientific notation)
_F = r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
_SF = r"[-+]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"

# 1. Main `strata` (engine/src/program/generate.cpp)
_STRATA_DECODE_RE = re.compile(
    rf"^decode\s+(\d+)\s+tokens\s+in\s+({_F})\s+ms\s+->\s+({_F})\s+tok/s",
    re.M,
)
_STRATA_PREFILL_RE = re.compile(
    rf"^prefill\s+(\d+)\s+tokens\s+in\s+({_F})\s+ms\s+->\s+({_F})\s+tok/s"
    rf"(?:\s+\(time to first token\s+({_F})\s+ms\))?",
    re.M,
)
_STRATA_PER_TOKEN_RE = re.compile(rf"^\s*per token\s+({_F})\s+ms/token", re.M)
_STRATA_SPEC_RE = re.compile(
    rf"^speculation\s+(\d+)\s+rounds\s+of\s+(\d+),\s+drafts\s+accepted\s+(\d+)\s+of\s+(\d+)"
    rf"\s+\(({_F})\),\s+({_F})\s+tokens\s+per\s+round",
    re.M,
)
_STRATA_BATCH_MTP_RE = re.compile(
    rf"strata batch:\s+MTP proposals accepted\s+(\d+)\s+of\s+(\d+)\s+\(({_F})%\)",
)
_STRATA_SERVE_REQ_RE = re.compile(
    rf"(\d+)\s+generated\s+in\s+({_F})\s+ms\s+\(({_F})\s+tok/s\),\s+drafts\s+accepted\s+(\d+)\s+of\s+(\d+)",
)
_STRATA_TOKEN_GRAPH_RE = re.compile(
    rf"^\s*token graph\s+wait for rings\s+({_F})\s+pool\s+({_F})\s+ms/token\s+"
    r"\((\d+)\s+flushes\s+over\s+(\d+)\s+positions\)",
    re.M,
)
_STRATA_TOKEN_GRAPH_CAP_RE = re.compile(r"strata generate:\s+token graph captured", re.I)
_STRATA_R4_CACHE_RE = re.compile(rf"R4 expert-cache hits\s+(\d+)\s+of\s+(\d+)\s+=\s+({_F})")
_STRATA_SERVE_CACHE_RE = re.compile(rf"decode expert cache hit rate:\s+({_F})%")
_STRATA_KV_VRAM_HIT_RE = re.compile(rf"KV streaming:\s+({_F})%\s+of\s+(\d+)\s+block reads hit VRAM")
_STRATA_WEIGHT_LOAD_RE = re.compile(
    rf"strata generate:\s+(\d+)\s+MiB\s+of\s+weights\s+loaded\s+from\s+[^\n]+?\s+in\s+({_F})\s+s",
)
_STRATA_OUTPUT_IDS_RE = re.compile(r"^output[ \t]*:[ \t]*([0-9][0-9 \t]*)$", re.M)

# 2. `strata-q4-lite` (engine/src/q4lite/q4_main.cpp)
_Q4L_PLAIN_RE = re.compile(
    rf"^prompt\s+\d+\s+\((\d+)\s+tokens\):\s+prefill\s+({_F})\s+s;\s+plain\s+decode\s+"
    rf"(\d+)\s+tokens\s+({_F})\s+s\s+\(({_F})\s+tok/s\)",
    re.M,
)
_Q4L_SPEC_RE = re.compile(
    rf"^\s*spec\s+K=(\d+):\s+(\d+)\s+tokens,\s+(\d+)\s+rounds\s+\(({_F})\s+tok/round\),\s+"
    rf"decode\s+({_F})\s+s\s+\(({_F})\s+tok/s"
    rf"(?:;\s+verify\s+({_F})\s+ms/round,\s+mtp\s+({_F})\s+ms/round,\s+launch\s+({_F})\s+ms/round)?\)",
    re.M,
)
_Q4L_ACC_LINE_RE = re.compile(r"acceptance\s+per\s+step:[^\n]+", re.I)
_Q4L_ACC_STEP_RE = re.compile(rf"step(\d+)\s+({_F})\s+\((\d+)/(\d+)\)")
_Q4L_SUMMARY_RE = re.compile(
    rf"^SUMMARY:\s+(\d+)\s*/\s*(\d+)\s+prompts\s+identical;\s+plain\s+({_F})\s+tok/s,\s+"
    rf"spec\s+K=(\d+)\s+({_F})\s+tok/s\s+\(x({_F})\);\s+({_F})\s+tokens/round",
    re.M,
)
_Q4L_IDS_RE = re.compile(r"^ids:[ \t]*([0-9][0-9 \t]*)$", re.M)

# 3. `strata-q36` (engine/src/qwen35/q36_engine.cu)
_Q36_BENCH_RE = re.compile(
    rf"^bench\s+(\d+):\s+pp(\d+)\s+({_F})\s+tok/s,\s+tg(\d+)\s+({_F})\s+tok/s",
    re.M,
)
_Q36_PLAIN_RE = re.compile(
    rf"^strata-q36:\s+prompt\s+(\d+)\s+tokens\s+in\s+({_F})\s+ms\s+\(({_F})\s+tok/s\),\s+"
    rf"(\d+)\s+generated\s+in\s+({_F})\s+ms\s+\(({_F})\s+tok/s\)",
    re.M,
)
_Q36_MTP_RE = re.compile(
    rf"^strata-q36:\s+prompt\s+(\d+)\s+tokens\s+in\s+({_F})\s+ms,\s+"
    rf"(\d+)\s+generated\s+in\s+({_F})\s+ms\s+\(({_F})\s+tok/s\),\s+"
    rf"MTP\s+(\d+)\s+drafts:\s+(\d+)\s+of\s+(\d+)\s+accepted\s+\(({_F})%\)",
    re.M,
)
_Q36_GEN_IDS_RE = re.compile(r"^gen:[ \t]*([0-9][0-9 \t]*)$", re.M)

# 4. `strata-nemochonk` (engine/src/nemochonk/)
_NEMO_WARMUP_RE = re.compile(
    rf"\[strata-nemochonk\]\s+rdna3_wmma_warmup:\s+warmed_up=(\w+)\s+tiles=(\d+)\s+elapsed_ms=({_F})",
)

# 5. `strata-inkling` (engine/src/inkling2/ink_main.cpp)
_INKLING_BENCH_RE = re.compile(
    rf"^\[bench\][^\n]*?prompt=(\d+)\s+gen=(\d+)\s+\|\s+prefill=({_F})\s+ppts\s+\(({_F})s\)\s+\|\s+"
    rf"decode=({_F})\s+tps(?:\s+agg\s+\(({_F})\s+tps/slot,\s+({_F})s\))?",
    re.M,
)
_INKLING_LOGITS_HASH_RE = re.compile(r"^\[logits-hash\]\s+step\s+(-?\d+)\s+([0-9a-fA-F]{16})", re.M)

# Generic fallback regexes
_DECODE_TOK_S_RE = re.compile(
    rf"(?:decode|steady|warm|eval|gen|dec)[ \t]*(?:speed|throughput|rate)?[ \t]*[:= ][ \t]*({_F})[ \t]*tok/s",
    re.I,
)
_PREFILL_TOK_S_RE = re.compile(
    rf"(?:prefill|prompt(?:[ \t]+eval)?|\bpf\b)[ \t]*(?:speed|throughput|rate)?[ \t]*[:= ][ \t]*({_F})[ \t]*tok/s",
    re.I,
)
_GENERIC_TOK_S_RE = re.compile(rf"({_F})[ \t]*tok/s", re.I)
_TTFT_RE = re.compile(rf"\bttft(?:_ms)?[ \t]*[:= ][ \t]*({_F})[ \t]*(ms|s)?\b", re.I)
_TPOT_RE = re.compile(rf"\btpot(?:_ms)?[ \t]*[:= ][ \t]*({_F})[ \t]*(ms|s)?\b", re.I)
_WARM_MS_RE = re.compile(
    rf"(?:warm_steady_ms[ \t]*[:=][ \t]*({_F})|({_F})[ \t]*ms/(?:r|rnd|round|tok))",
    re.I,
)
_COLD_LOAD_RE = re.compile(
    rf"(?:cold_load_warmup_s|model_load|load|warmup|warm-up)[ \t]*[:= ][ \t]*({_F})[ \t]*(ms|s)\b",
    re.I,
)
_MTP_ACCEPT_RATE_RE = re.compile(
    rf"(?:mtp_accept_rate|accept_rate|\bacc\b)[ \t]*[:=][ \t]*({_F})[ \t]*(%)?",
    re.I,
)
_SPEC_ACCEPT_LEN_RE = re.compile(
    rf"(?:(?:spec_accept_len|accept_len|\btpr\b)[ \t]*[:=][ \t]*({_F})|({_F})[ \t]*tok/(?:r|rnd|round)\b)",
    re.I,
)
_HIP_GRAPH_HITS_RE = re.compile(
    r"(?:hip_graph_hits|hip[ \t]+graph[ \t]+hits|graph[ \t]+hits)[ \t]*[:=][ \t]*(\d+)",
    re.I,
)
_HIP_GRAPH_CAPTURES_RE = re.compile(
    r"(?:hip_graph_captures|hip[ \t]+graph[ \t]+captures|graph[ \t]+captures)[ \t]*[:=][ \t]*(\d+)",
    re.I,
)
_TOKENS_GEN_RE = re.compile(
    r"(?:(?:tokens_generated|gen_tokens|generated_tokens)[ \t]*[:=][ \t]*(\d+)|(?:generated|decoded)[ \t]+(\d+)[ \t]+tokens?\b|\b(\d+)[ \t]+tokens?[ \t]+generated\b)",
    re.I,
)
_TOKEN_HASH_RE = re.compile(r"(?:token_hash|exact_hash|\bhash)[ \t]*[:=][ \t]*([0-9a-fA-F]{8,64})")
_TOKENS_RE = re.compile(r"(?:token_ids|\btokens)[ \t]*[:=][ \t]*\[?([0-9][0-9, \t]*)\]?")
_KLD_RE = re.compile(rf"\bkld[ \t]*[:=][ \t]*({_SF})", re.I)
_VRAM_FREE_RE = re.compile(rf"free(?:_vram)?[ \t]*[:=][ \t]*({_SF})[ \t]*MiB", re.I)
_VRAM_PEAK_RE = re.compile(rf"peak(?:_vram)?[ \t]*[:=][ \t]*({_F})[ \t]*MiB", re.I)
_NEEDLE_RE = re.compile(r"needle[^:\n]{0,120}?(\d+)[ \t]*/[ \t]*(\d+)[ \t]*PASS", re.I)
_NAN_INF_RE = re.compile(
    r"(?:\bnan\b|\binf\b|-inf\b|non-finite\s+logit|logit[^\n]{0,120}(?:nan|inf)|floating[- ]point\s+exception)",
    re.I,
)
_VRAM_SPILL_RE = re.compile(
    r"(?:gtt\s+evict|vram\s+spill|out\s+of\s+(?:device\s+)?memory|hipErrorOutOfMemory)",
    re.I,
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class SwapAndFaultSnapshot:
    mem_total_mib: float = 0.0
    mem_avail_mib: float = 0.0
    mem_used_mib: float = 0.0
    swap_total_kb: int = 0
    swap_free_kb: int = 0
    swap_used_kb: int = 0
    pswpin: int = 0
    pswpout: int = 0
    pgmajfault: int = 0
    swaps_active_count: int = 0
    observed: bool = True  # synthetic callers explicitly provide counters

    @property
    def zero_ssd_ok(self) -> bool:
        return self.observed and self.swap_used_kb == 0


@dataclass
class GpuTelemetrySample:
    timestamp_s: float = 0.0
    source: str = "unavailable"  # "sysfs" | "rocm-smi" | "unavailable"
    card: str = ""
    gpu_busy_percent: Optional[float] = None
    vram_total_mib: Optional[float] = None
    vram_used_mib: Optional[float] = None
    vram_free_mib: Optional[float] = None
    gtt_used_mib: Optional[float] = None
    edge_temp_c: Optional[float] = None
    junction_temp_c: Optional[float] = None
    mem_temp_c: Optional[float] = None
    power_w: Optional[float] = None
    fan_rpm: Optional[int] = None
    sclk_mhz: Optional[int] = None
    mclk_mhz: Optional[int] = None
    power_profile: Optional[str] = None


@dataclass
class LiveTelemetrySummary:
    sample_count: int = 0
    duration_s: float = 0.0
    gpu_busy_mean_pct: float = 0.0
    gpu_busy_p95_pct: float = 0.0
    gpu_busy_max_pct: float = 0.0
    vram_peak_mib: float = 0.0
    vram_mean_mib: float = 0.0
    vram_delta_mib: float = 0.0
    vram_min_free_mib: float = 0.0
    gtt_peak_mib: float = 0.0
    gtt_delta_mib: float = 0.0
    edge_temp_max_c: Optional[float] = None
    junction_temp_max_c: Optional[float] = None
    mem_temp_max_c: Optional[float] = None
    power_mean_w: Optional[float] = None
    power_max_w: Optional[float] = None
    sclk_mean_mhz: Optional[float] = None
    sclk_min_mhz: Optional[int] = None
    mclk_mean_mhz: Optional[float] = None
    fan_max_rpm: Optional[int] = None
    ram_avail_min_mib: float = 0.0
    swap_peak_kb: int = 0
    swap_delta_in: int = 0
    swap_delta_out: int = 0
    swap_observed: bool = False
    pgmajfault_delta: int = 0
    process_max_rss_mib: float = 0.0
    thermal_throttle_suspected: bool = False
    power_profile: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Low-level file helpers
# ---------------------------------------------------------------------------

def _read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_int(path: Path) -> Optional[int]:
    txt = _read_text(path)
    if txt is None:
        return None
    try:
        return int(txt)
    except ValueError:
        return None


def _extract_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    m = re.search(_SF, str(val))
    if not m:
        return None
    fval = float(m.group(0))
    return fval if math.isfinite(fval) else None


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


# ---------------------------------------------------------------------------
# Sysfs dGPU discovery & telemetry readers
# ---------------------------------------------------------------------------

def find_dgpu_drm_device(drm_root: Path = Path("/sys/class/drm")) -> Optional[Path]:
    """Auto-select discrete GPU (>= 8 GiB VRAM) device path under /sys/class/drm."""
    if not drm_root.is_dir():
        return None
    candidates: List[Tuple[bool, int, int, Path]] = []
    try:
        entries = list(drm_root.iterdir())
    except OSError:
        return None
    for entry in entries:
        m = _CARD_INDEX_RE.match(entry.name)
        if not m:
            continue
        card_idx = int(m.group(1))
        dev_dir = entry / "device"
        if not dev_dir.is_dir():
            continue
        vram_total = _read_int(dev_dir / "mem_info_vram_total")
        if vram_total is None or vram_total < DGPU_MIN_VRAM_BYTES:
            continue
        vendor = (_read_text(dev_dir / "vendor") or "").lower()
        is_amd = vendor == "0x1002"
        candidates.append((is_amd, vram_total, -card_idx, dev_dir))

    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][3]


def _parse_dpm_active_clock_mhz(path: Path) -> Optional[int]:
    txt = _read_text(path)
    if not txt:
        return None
    for line in txt.splitlines():
        if "*" in line:
            m = _DPM_CLOCK_RE.search(line)
            if m:
                return int(m.group(1))
    return None


def _parse_active_power_profile(path: Path) -> Optional[str]:
    txt = _read_text(path)
    if not txt:
        return None
    for line in txt.splitlines():
        if "*" not in line:
            continue
        m = _POWER_PROFILE_ALT_RE.match(line) or _POWER_PROFILE_RE.match(line)
        if m:
            return m.group(1).strip()
        tokens = line.split()
        for idx, tok in enumerate(tokens):
            if "*" in tok:
                cleaned = tok.replace("*", "").rstrip(":")
                if cleaned and not cleaned.isdigit():
                    return cleaned
                if idx > 0:
                    prev = tokens[idx - 1].rstrip(":")
                    if prev and not prev.isdigit():
                        return prev
    return None


def _read_hwmon_metrics(
    dev_dir: Path, *, want_sclk: bool = True, want_mclk: bool = True,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[int], Optional[int], Optional[int]]:
    """Return (edge_c, junction_c, mem_c, power_w, fan_rpm, sclk_fb_mhz, mclk_fb_mhz)."""
    hwmon_root = dev_dir / "hwmon"
    if not hwmon_root.is_dir():
        return None, None, None, None, None, None, None
    try:
        hwmon_dirs = sorted(p for p in hwmon_root.glob("hwmon*") if p.is_dir())
    except OSError:
        return None, None, None, None, None, None, None
    if not hwmon_dirs:
        return None, None, None, None, None, None, None
    hwmon_dir = hwmon_dirs[0]

    labeled_temps: Dict[str, float] = {}
    input_temps: Dict[str, float] = {}
    try:
        temp_inputs = sorted(hwmon_dir.glob("temp*_input"))
    except OSError:
        temp_inputs = []
    for input_path in temp_inputs:
        raw = _read_int(input_path)
        if raw is None:
            continue
        temp_c = round(raw / 1000.0, 1)
        input_temps[input_path.name] = temp_c
        label_path = input_path.with_name(input_path.name.replace("_input", "_label"))
        label = (_read_text(label_path) or "").strip().lower()
        if label:
            labeled_temps[label] = temp_c

    def _pick_temp(labels: Sequence[str], fallback_name: str) -> Optional[float]:
        for lbl in labels:
            if lbl in labeled_temps:
                return labeled_temps[lbl]
        return input_temps.get(fallback_name)

    edge_c = _pick_temp(("edge",), "temp1_input")
    junction_c = _pick_temp(("junction", "hotspot"), "temp2_input")
    mem_c = _pick_temp(("mem", "memory"), "temp3_input")

    raw_pwr = _read_int(hwmon_dir / "power1_average")
    if raw_pwr is None:
        raw_pwr = _read_int(hwmon_dir / "power1_input")
    power_w = round(raw_pwr / 1_000_000.0, 2) if raw_pwr is not None else None

    fan_rpm = _read_int(hwmon_dir / "fan1_input")

    raw_f1 = _read_int(hwmon_dir / "freq1_input") if want_sclk else None
    sclk_fb = int(round(raw_f1 / 1_000_000.0)) if raw_f1 is not None and raw_f1 > 0 else None
    raw_f2 = _read_int(hwmon_dir / "freq2_input") if want_mclk else None
    mclk_fb = int(round(raw_f2 / 1_000_000.0)) if raw_f2 is not None and raw_f2 > 0 else None

    return edge_c, junction_c, mem_c, power_w, fan_rpm, sclk_fb, mclk_fb


def find_rocm_smi_bin() -> Optional[str]:
    found = shutil.which("rocm-smi")
    if found:
        return found
    for candidate in ("/opt/rocm/bin/rocm-smi", "/usr/bin/rocm-smi"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def read_gpu_rocm_smi(
    rocm_smi_bin: Optional[str] = None,
    *,
    raw_json_text: Optional[str] = None,
) -> Optional[GpuTelemetrySample]:
    """Fallback telemetry via rocm-smi --json when sysfs dGPU is unavailable."""
    if raw_json_text is None:
        smi = rocm_smi_bin or find_rocm_smi_bin()
        if not smi:
            return None
        cmd = [
            smi,
            "--showmeminfo", "vram",
            "--showmeminfo", "gtt",
            "--showuse",
            "--showtemp",
            "--showpower",
            "--showfan",
            "--showclocks",
            "--json",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2.5, check=False)
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            raw_json_text = proc.stdout
        except (OSError, subprocess.SubprocessError):
            return None

    try:
        data = json.loads(raw_json_text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None

    best_card: Optional[Tuple[str, Dict[str, Any]]] = None
    best_total = -1.0
    for card_key, info in data.items():
        if not isinstance(info, dict):
            continue
        total_b = None
        for k, v in info.items():
            kl = k.lower()
            if "vram" in kl and "total" in kl and "used" not in kl:
                total_b = _extract_float(v)
                break
        if total_b is not None and total_b >= DGPU_MIN_VRAM_BYTES and total_b > best_total:
            best_total = total_b
            best_card = (card_key, info)

    if best_card is None:
        return None

    card_key, info = best_card
    sample = GpuTelemetrySample(
        timestamp_s=time.monotonic(),
        source="rocm-smi",
        card=card_key,
        vram_total_mib=round(best_total / BYTES_PER_MIB, 2),
    )
    for k, v in info.items():
        kl = k.lower()
        val = _extract_float(v)
        if val is None:
            continue
        if "vram" in kl and "used" in kl:
            sample.vram_used_mib = round(val / BYTES_PER_MIB, 2)
        elif "gtt" in kl and "used" in kl:
            sample.gtt_used_mib = round(val / BYTES_PER_MIB, 2)
        elif "gpu use" in kl:
            sample.gpu_busy_percent = round(val, 2)
        elif "sclk" in kl:
            sample.sclk_mhz = int(round(val))
        elif "mclk" in kl:
            sample.mclk_mhz = int(round(val))
        elif "temperature" in kl and "edge" in kl:
            sample.edge_temp_c = round(val, 1)
        elif "temperature" in kl and ("junction" in kl or "hotspot" in kl):
            sample.junction_temp_c = round(val, 1)
        elif "temperature" in kl and "mem" in kl:
            sample.mem_temp_c = round(val, 1)
        elif "power" in kl and ("average" in kl or "socket" in kl or "package" in kl):
            sample.power_w = round(val, 2)
        elif "fan" in kl and "rpm" in kl:
            sample.fan_rpm = int(round(val))

    if sample.vram_total_mib is not None and sample.vram_used_mib is not None:
        sample.vram_free_mib = round(max(0.0, sample.vram_total_mib - sample.vram_used_mib), 2)
    return sample


def read_gpu_telemetry_sample(
    device_dir: Optional[Path] = None,
    *,
    drm_root: Path = Path("/sys/class/drm"),
    use_rocm_smi_fallback: bool = True,
) -> GpuTelemetrySample:
    """Read a live GPU telemetry sample from sysfs (or optional rocm-smi fallback)."""
    dev = device_dir if device_dir is not None else find_dgpu_drm_device(drm_root)
    if dev is not None and (dev / "device").is_dir() and not (dev / "mem_info_vram_total").is_file():
        dev = dev / "device"

    if dev is not None and dev.is_dir():
        vram_tot_b = _read_int(dev / "mem_info_vram_total")
        vram_used_b = _read_int(dev / "mem_info_vram_used")
        gtt_used_b = _read_int(dev / "mem_info_gtt_used")
        busy = _read_int(dev / "gpu_busy_percent")
        sclk = _parse_dpm_active_clock_mhz(dev / "pp_dpm_sclk")
        mclk = _parse_dpm_active_clock_mhz(dev / "pp_dpm_mclk")
        profile = _parse_active_power_profile(dev / "pp_power_profile_mode")
        edge_c, junc_c, mem_c, power_w, fan_rpm, sclk_fb, mclk_fb = _read_hwmon_metrics(dev,want_sclk=sclk is None,want_mclk=mclk is None)

        vram_tot_mib = round(vram_tot_b / BYTES_PER_MIB, 2) if vram_tot_b is not None else None
        vram_used_mib = round(vram_used_b / BYTES_PER_MIB, 2) if vram_used_b is not None else None
        vram_free_mib = (
            round(max(0.0, vram_tot_mib - vram_used_mib), 2)
            if vram_tot_mib is not None and vram_used_mib is not None
            else None
        )
        gtt_used_mib = round(gtt_used_b / BYTES_PER_MIB, 2) if gtt_used_b is not None else None
        card_name = dev.parent.name if dev.name == "device" else dev.name

        return GpuTelemetrySample(
            timestamp_s=time.monotonic(),
            source="sysfs",
            card=card_name,
            gpu_busy_percent=float(busy) if busy is not None else None,
            vram_total_mib=vram_tot_mib,
            vram_used_mib=vram_used_mib,
            vram_free_mib=vram_free_mib,
            gtt_used_mib=gtt_used_mib,
            edge_temp_c=edge_c,
            junction_temp_c=junc_c,
            mem_temp_c=mem_c,
            power_w=power_w,
            fan_rpm=fan_rpm,
            sclk_mhz=sclk if sclk is not None else sclk_fb,
            mclk_mhz=mclk if mclk is not None else mclk_fb,
            power_profile=profile,
        )

    if use_rocm_smi_fallback:
        smi = read_gpu_rocm_smi()
        if smi is not None:
            return smi

    return GpuTelemetrySample(timestamp_s=time.monotonic(), source="unavailable")


# ---------------------------------------------------------------------------
# /proc readers (meminfo, vmstat, swaps, process RSS)
# ---------------------------------------------------------------------------

def read_swap_and_fault_snapshot(
    meminfo_path: Path = Path("/proc/meminfo"),
    vmstat_path: Path = Path("/proc/vmstat"),
    swaps_path: Path = Path("/proc/swaps"),
) -> SwapAndFaultSnapshot:
    snap = SwapAndFaultSnapshot(observed=False)
    vals: Dict[str, int] = {}
    invalid=set()
    mem_txt = _read_text(meminfo_path)
    required_mem={"SwapTotal","SwapFree"}
    if mem_txt:
        for line in mem_txt.splitlines():
            parts = line.split()
            if not parts:
                continue
            key=parts[0].rstrip(":")
            if key not in ("MemTotal","MemAvailable","SwapTotal","SwapFree"):
                continue
            if key in vals or len(parts)!=3 or parts[2]!="kB" or not parts[1].isascii() or not parts[1].isdecimal():
                invalid.add(key);continue
            vals[key]=int(parts[1])
        mem_tot_kb = vals.get("MemTotal", 0)
        mem_avail_kb = vals.get("MemAvailable", 0)
        snap.mem_total_mib = round(mem_tot_kb / KIB_PER_MIB, 2)
        snap.mem_avail_mib = round(mem_avail_kb / KIB_PER_MIB, 2)
        snap.mem_used_mib = round(max(0, mem_tot_kb - mem_avail_kb) / KIB_PER_MIB, 2)
        snap.swap_total_kb = vals.get("SwapTotal", 0)
        snap.swap_free_kb = vals.get("SwapFree", snap.swap_total_kb)
        snap.swap_used_kb = max(0, snap.swap_total_kb - snap.swap_free_kb)

    counters = {}
    vm_txt = _read_text(vmstat_path)
    if vm_txt:
        for line in vm_txt.splitlines():
            parts = line.split()
            if not parts or parts[0] not in ("pswpin","pswpout","pgmajfault"):
                continue
            key=parts[0]
            if key in counters or len(parts)!=2 or not parts[1].isascii() or not parts[1].isdecimal():
                invalid.add(key);continue
            counters[key]=int(parts[1]);setattr(snap,key,counters[key])
    required_vm={"pswpin","pswpout"}
    snap.observed=(required_mem<=vals.keys() and required_vm<=counters.keys()
                   and not (required_mem|required_vm)&invalid and snap.swap_free_kb<=snap.swap_total_kb)

    swaps_txt = _read_text(swaps_path)
    if swaps_txt:
        lines = [ln for ln in swaps_txt.splitlines() if ln.strip()]
        snap.swaps_active_count = max(0, len(lines) - 1)

    return snap


def read_process_rss_mib(pid: int, proc_root: Path = Path("/proc")) -> Tuple[float, float]:
    """Read (VmRSS_MiB, VmHWM_MiB) from /proc/<pid>/status; (0.0, 0.0) if unavailable."""
    if pid <= 0:
        return (0.0, 0.0)
    txt = _read_text(proc_root / str(pid) / "status")
    if not txt:
        return (0.0, 0.0)
    rss_kb = 0
    hwm_kb = 0
    for line in txt.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                rss_kb = int(parts[1])
        elif line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                hwm_kb = int(parts[1])
    return (round(rss_kb / KIB_PER_MIB, 2), round(hwm_kb / KIB_PER_MIB, 2))


# ---------------------------------------------------------------------------
# BackgroundTelemetrySampler (pure /sys + /proc daemon thread)
# ---------------------------------------------------------------------------

class BackgroundTelemetrySampler:
    """Lightweight daemon thread sampling /sys + /proc every interval_s (default 0.2s)."""

    def __init__(
        self,
        *,
        interval_s: float = 0.2,
        device_dir: Optional[Path] = None,
        drm_root: Path = Path("/sys/class/drm"),
        gpu_probe: Optional[Callable[[], GpuTelemetrySample]] = None,
        swap_probe: Optional[Callable[[], SwapAndFaultSnapshot]] = None,
        rss_probe: Optional[Callable[[int], Tuple[float, float]]] = None,
        use_rocm_smi_fallback: bool = False,
    ) -> None:
        if interval_s <= 0:
            raise ValueError(f"interval_s must be > 0 (got {interval_s})")
        self.interval_s = interval_s
        self._resolved_dev = device_dir if device_dir is not None else (
            None if gpu_probe is not None else find_dgpu_drm_device(drm_root)
        )
        self._gpu_probe = gpu_probe or (
            lambda: read_gpu_telemetry_sample(
                self._resolved_dev,
                drm_root=drm_root,
                use_rocm_smi_fallback=use_rocm_smi_fallback,
            )
        )
        self._swap_probe = swap_probe or read_swap_and_fault_snapshot
        self._rss_probe = rss_probe or read_process_rss_mib

        self._pid: Optional[int] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._started: bool = False
        self._stopped: bool = False
        self._generation = 0
        self._sampling_complete = False
        self._start_mono: float = 0.0
        self._last_duration_s: float = 0.0
        self._gpu_samples: List[GpuTelemetrySample] = []
        self._swap_samples: List[SwapAndFaultSnapshot] = []
        self._rss_max_mib: float = 0.0

    def _collect_once(self, generation: int, pid: Optional[int]) -> None:
        try:
            g = self._gpu_probe()
        except Exception:
            g = GpuTelemetrySample(timestamp_s=time.monotonic(), source="unavailable")
        try:
            s = self._swap_probe()
        except Exception:
            s = SwapAndFaultSnapshot(observed=False)
        rss_peak = 0.0
        if pid is not None and pid > 0:
            try:
                rss, hwm = self._rss_probe(pid)
                rss_peak = max(float(rss), float(hwm))
            except Exception:
                rss_peak = 0.0
        with self._lock:
            if generation != self._generation:
                return
            self._gpu_samples.append(g)
            self._swap_samples.append(s)
            if rss_peak > self._rss_max_mib:
                self._rss_max_mib = rss_peak

    def _run_loop(self, stop_event, generation, pid) -> None:
        while not stop_event.wait(self.interval_s):
            self._collect_once(generation,pid)

    def start(self, pid: Optional[int] = None) -> "BackgroundTelemetrySampler":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._pid = pid
        # A timed-out old probe retains its own stop event and generation.
        # Never clear the event it relies on or publish into the next run.
        self._stop_event = threading.Event()
        with self._lock:
            self._generation += 1
            generation=self._generation
            self._gpu_samples.clear()
            self._swap_samples.clear()
            self._rss_max_mib = 0.0
        self._start_mono = time.monotonic()
        self._last_duration_s = 0.0
        self._started = True
        self._stopped = False
        self._sampling_complete = True
        self._collect_once(generation,pid)  # synchronous baseline for short runs
        self._thread = threading.Thread(
            target=self._run_loop,args=(self._stop_event,generation,pid),
            name="rx7800xt-telemetry-sampler",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> LiveTelemetrySummary:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_s * 5.0))
            if self._thread.is_alive():
                with self._lock:
                    self._generation += 1
                    self._sampling_complete = False
            self._thread = None
        if not self._started:
            return LiveTelemetrySummary()
        if not self._stopped:
            if self._sampling_complete:
                self._collect_once(self._generation,self._pid)  # synchronous final sample
            self._last_duration_s = max(0.0, time.monotonic() - self._start_mono)
            self._stopped = True
        with self._lock:
            gpu_samples = list(self._gpu_samples)
            swap_samples = list(self._swap_samples)
            rss_max = self._rss_max_mib
        result=aggregate_telemetry_samples(
            gpu_samples=gpu_samples,
            swap_samples=swap_samples,
            duration_s=self._last_duration_s,
            process_max_rss_mib=rss_max,
        )
        if not self._sampling_complete:
            result.swap_observed=False
        return result

    def __enter__(self) -> "BackgroundTelemetrySampler":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def aggregate_telemetry_samples(
    *,
    gpu_samples: Sequence[GpuTelemetrySample],
    swap_samples: Sequence[SwapAndFaultSnapshot],
    duration_s: float,
    process_max_rss_mib: float = 0.0,
) -> LiveTelemetrySummary:
    """Aggregate collected GPU + /proc snapshots into a LiveTelemetrySummary."""
    sample_count = max(len(gpu_samples), len(swap_samples))

    busy_vals = [g.gpu_busy_percent for g in gpu_samples if g.gpu_busy_percent is not None]
    vram_used_vals = [g.vram_used_mib for g in gpu_samples if g.vram_used_mib is not None]
    vram_free_vals = [g.vram_free_mib for g in gpu_samples if g.vram_free_mib is not None]
    gtt_used_vals = [g.gtt_used_mib for g in gpu_samples if g.gtt_used_mib is not None]
    edge_vals = [g.edge_temp_c for g in gpu_samples if g.edge_temp_c is not None]
    junc_vals = [g.junction_temp_c for g in gpu_samples if g.junction_temp_c is not None]
    mem_t_vals = [g.mem_temp_c for g in gpu_samples if g.mem_temp_c is not None]
    pwr_vals = [g.power_w for g in gpu_samples if g.power_w is not None]
    sclk_vals = [g.sclk_mhz for g in gpu_samples if g.sclk_mhz is not None]
    mclk_vals = [g.mclk_mhz for g in gpu_samples if g.mclk_mhz is not None]
    fan_vals = [g.fan_rpm for g in gpu_samples if g.fan_rpm is not None]
    profiles = [g.power_profile for g in gpu_samples if g.power_profile]

    vram_peak = max(vram_used_vals) if vram_used_vals else 0.0
    vram_delta = (vram_peak - vram_used_vals[0]) if vram_used_vals else 0.0
    gtt_peak = max(gtt_used_vals) if gtt_used_vals else 0.0
    gtt_delta = (gtt_peak - gtt_used_vals[0]) if gtt_used_vals else 0.0

    junc_max = max(junc_vals) if junc_vals else None

    ram_avail_vals = [s.mem_avail_mib for s in swap_samples if s.mem_total_mib > 0 or s.mem_avail_mib > 0]
    swap_peak_kb = max((s.swap_used_kb for s in swap_samples), default=0)
    swap_observed = bool(swap_samples) and all(s.observed for s in swap_samples) and all(
        swap_samples[i].pswpin>=swap_samples[i-1].pswpin and swap_samples[i].pswpout>=swap_samples[i-1].pswpout
        for i in range(1,len(swap_samples)))
    swap_delta_in = max(0, swap_samples[-1].pswpin - swap_samples[0].pswpin) if len(swap_samples) >= 2 else 0
    swap_delta_out = max(0, swap_samples[-1].pswpout - swap_samples[0].pswpout) if len(swap_samples) >= 2 else 0
    pgmajfault_delta = max(0, swap_samples[-1].pgmajfault - swap_samples[0].pgmajfault) if len(swap_samples) >= 2 else 0

    return LiveTelemetrySummary(
        sample_count=sample_count,
        duration_s=round(duration_s, 4),
        gpu_busy_mean_pct=round(statistics.mean(busy_vals), 2) if busy_vals else 0.0,
        gpu_busy_p95_pct=round(_percentile(busy_vals, 95.0), 2) if busy_vals else 0.0,
        gpu_busy_max_pct=round(max(busy_vals), 2) if busy_vals else 0.0,
        vram_peak_mib=round(vram_peak, 2),
        vram_mean_mib=round(statistics.mean(vram_used_vals), 2) if vram_used_vals else 0.0,
        vram_delta_mib=round(vram_delta, 2),
        vram_min_free_mib=round(min(vram_free_vals), 2) if vram_free_vals else 0.0,
        gtt_peak_mib=round(gtt_peak, 2),
        gtt_delta_mib=round(gtt_delta, 2),
        edge_temp_max_c=round(max(edge_vals), 1) if edge_vals else None,
        junction_temp_max_c=round(junc_max, 1) if junc_max is not None else None,
        mem_temp_max_c=round(max(mem_t_vals), 1) if mem_t_vals else None,
        power_mean_w=round(statistics.mean(pwr_vals), 2) if pwr_vals else None,
        power_max_w=round(max(pwr_vals), 2) if pwr_vals else None,
        sclk_mean_mhz=round(statistics.mean(sclk_vals), 1) if sclk_vals else None,
        sclk_min_mhz=min(sclk_vals) if sclk_vals else None,
        mclk_mean_mhz=round(statistics.mean(mclk_vals), 1) if mclk_vals else None,
        fan_max_rpm=max(fan_vals) if fan_vals else None,
        ram_avail_min_mib=round(min(ram_avail_vals), 2) if ram_avail_vals else 0.0,
        swap_peak_kb=swap_peak_kb,
        swap_delta_in=swap_delta_in,
        swap_delta_out=swap_delta_out,
        swap_observed=swap_observed,
        pgmajfault_delta=pgmajfault_delta,
        process_max_rss_mib=round(process_max_rss_mib, 2),
        thermal_throttle_suspected=(junc_max is not None and junc_max >= THERMAL_THROTTLE_JUNCTION_C),
        power_profile=profiles[-1] if profiles else None,
    )


# ---------------------------------------------------------------------------
# Unified Strata Inference Output Parser (all 5 real engines + generic)
# ---------------------------------------------------------------------------

def _last_match(pattern: re.Pattern[str], text: str) -> Optional[re.Match[str]]:
    """Return the last regex match in text (prefers steady-state/summary over warmup)."""
    last: Optional[re.Match[str]] = None
    for m in pattern.finditer(text):
        last = m
    return last


def _extract_nemochonk_timings_json(text: str) -> Optional[Dict[str, Any]]:
    """Find the final valid timings object without materializing all SSE lines."""
    if '"timings"' not in text and "ttft_first_token_ms" not in text:
        return None

    def parse(raw):
        try:
            obj = json.loads(raw)
        except ValueError:
            return None
        if isinstance(obj,dict):
            if isinstance(obj.get("timings"),dict):return obj["timings"]
            if "ttft_first_token_ms" in obj:return obj
        return None

    end=len(text)
    while end:
        newline=text.rfind("\n",0,end)
        start=newline+1
        if text.find('"timings"',start,end)>=0 or text.find("ttft_first_token_ms",start,end)>=0:
            line=text[start:end].strip()
            if line.startswith("data:"):
                line=line[5:].strip()
            if line.startswith("{") and line.endswith("}"):
                obj=parse(line)
                if obj is not None:return obj
        if newline<0:break
        end=newline
    # Whole multiline JSON was a lower-priority candidate in the old parser.
    start=0;end=len(text)
    while start<end and text[start].isspace():start+=1
    while end>start and text[end-1].isspace():end-=1
    if start<end and text[start]=="{" and text[end-1]=="}":
        return parse(text)
    return None


_TOKEN_SEPARATORS=re.compile(r"[, \t]+")

def _parse_int_list(raw: str) -> List[int]:
    # Large token receipts can exceed a million IDs. Split bounded chunks at
    # real delimiters so temporary strings scale with a chunk, not context.
    raw=raw.strip()
    tokens=[];start=0;total=len(raw)
    while start<total:
        end=min(total,start+65536)
        if end<total and raw[end-1] not in ", \t":
            match=_TOKEN_SEPARATORS.search(raw,end)
            end=match.end() if match else total
        chunk=raw[start:end]
        parts=chunk.split(" ") if "," not in chunk and "\t" not in chunk else _TOKEN_SEPARATORS.split(chunk)
        tokens.extend(int(part) for part in parts if part.isdigit())
        start=end
    return tokens


def parse_strata_inference_metrics(stdout: str, stderr: str = "") -> Dict[str, Any]:
    """Extract all Strata engine inference metrics from stdout/stderr across all 5 engines.

    For throughput and steady-state metrics, uses the LAST match so warmup output
    followed by steady-state or SUMMARY output reports the steady-state measurement.
    """
    combined = f"{stdout}\n{stderr}"

    decode_tok_s: float = 0.0
    decode_ms_total: Optional[float] = None
    prefill_tok_s: Optional[float] = None
    ttft_ms: Optional[float] = None
    tpot_ms: Optional[float] = None
    warm_steady_ms: float = 0.0
    cold_load_warmup_s: float = 0.0
    mtp_accept_rate: Optional[float] = None
    spec_accept_len: Optional[float] = None
    hip_graph_hits: Optional[int] = None
    hip_graph_captures: Optional[int] = None
    hip_graph_flushes: Optional[int] = None
    expert_cache_hit_rate: Optional[float] = None
    kv_vram_hit_pct: Optional[float] = None
    tokens_generated: Optional[int] = None
    tokens: List[int] = []
    token_hash: str = ""

    # --- Format 1: Main `strata` (generate.cpp) ---
    m_s_dec = _last_match(_STRATA_DECODE_RE, combined)
    if m_s_dec:
        tokens_generated = int(m_s_dec.group(1))
        decode_ms_total = float(m_s_dec.group(2))
        decode_tok_s = float(m_s_dec.group(3))

    m_s_pf = _last_match(_STRATA_PREFILL_RE, combined)
    if m_s_pf:
        prefill_tok_s = float(m_s_pf.group(3))
        if m_s_pf.group(4) is not None:
            ttft_ms = float(m_s_pf.group(4))
        else:
            ttft_ms = float(m_s_pf.group(2))

    m_s_pt = _last_match(_STRATA_PER_TOKEN_RE, combined)
    if m_s_pt:
        tpot_ms = float(m_s_pt.group(1))
        warm_steady_ms = tpot_ms

    m_s_spec = _last_match(_STRATA_SPEC_RE, combined)
    if m_s_spec:
        mtp_accept_rate = float(m_s_spec.group(5))
        spec_accept_len = float(m_s_spec.group(6))

    m_s_batch = _last_match(_STRATA_BATCH_MTP_RE, combined)
    if m_s_batch and mtp_accept_rate is None:
        mtp_accept_rate = round(float(m_s_batch.group(3)) / 100.0, 4)

    m_s_srv = _last_match(_STRATA_SERVE_REQ_RE, combined)
    if m_s_srv:
        if tokens_generated is None:
            tokens_generated = int(m_s_srv.group(1))
        if decode_tok_s == 0.0:
            decode_tok_s = float(m_s_srv.group(3))
            decode_ms_total = float(m_s_srv.group(2))
        acc, tot = int(m_s_srv.group(4)), int(m_s_srv.group(5))
        if mtp_accept_rate is None and tot > 0:
            mtp_accept_rate = round(acc / tot, 4)

    m_s_tg = _last_match(_STRATA_TOKEN_GRAPH_RE, combined)
    if m_s_tg:
        hip_graph_flushes = int(m_s_tg.group(3))
        hip_graph_hits = int(m_s_tg.group(4))
    captures = sum(1 for _ in _STRATA_TOKEN_GRAPH_CAP_RE.finditer(combined))
    if captures:
        hip_graph_captures = captures

    m_s_r4 = _last_match(_STRATA_R4_CACHE_RE, combined)
    if m_s_r4:
        expert_cache_hit_rate = float(m_s_r4.group(3))
    else:
        m_s_sc = _last_match(_STRATA_SERVE_CACHE_RE, combined)
        if m_s_sc:
            expert_cache_hit_rate = round(float(m_s_sc.group(1)) / 100.0, 4)

    m_s_kv = _last_match(_STRATA_KV_VRAM_HIT_RE, combined)
    if m_s_kv:
        kv_vram_hit_pct = float(m_s_kv.group(1))

    m_s_ld = _STRATA_WEIGHT_LOAD_RE.search(combined)
    if m_s_ld:
        cold_load_warmup_s = float(m_s_ld.group(2))

    m_s_out = _last_match(_STRATA_OUTPUT_IDS_RE, combined)
    if m_s_out:
        tokens = _parse_int_list(m_s_out.group(1))

    # --- Format 2: `strata-q4-lite` (q4_main.cpp) ---
    m_q4_plain = _last_match(_Q4L_PLAIN_RE, combined)
    if m_q4_plain:
        p_toks = int(m_q4_plain.group(1))
        pf_s = float(m_q4_plain.group(2))
        if prefill_tok_s is None and pf_s > 0:
            prefill_tok_s = round(p_toks / pf_s, 2)
        if ttft_ms is None:
            ttft_ms = round(pf_s * 1000.0, 2)
        if tokens_generated is None:
            tokens_generated = int(m_q4_plain.group(3))
        if decode_tok_s == 0.0:
            decode_tok_s = float(m_q4_plain.group(5))
            decode_ms_total = float(m_q4_plain.group(4)) * 1000.0

    m_q4_spec = _last_match(_Q4L_SPEC_RE, combined)
    if m_q4_spec:
        tokens_generated = int(m_q4_spec.group(2))
        rounds_n = int(m_q4_spec.group(3))
        spec_accept_len = float(m_q4_spec.group(4))
        dec_s = float(m_q4_spec.group(5))
        decode_tok_s = float(m_q4_spec.group(6))
        decode_ms_total = dec_s * 1000.0
        if rounds_n > 0:
            warm_steady_ms = round((dec_s * 1000.0) / rounds_n, 4)

    if mtp_accept_rate is None:
        m_q4_acc_line = _last_match(_Q4L_ACC_LINE_RE, combined)
        start,end = m_q4_acc_line.span() if m_q4_acc_line else (0,len(combined))
        tot_acc=tot_prop=0
        for step in _Q4L_ACC_STEP_RE.finditer(combined,start,end):
            tot_acc += int(step.group(3));tot_prop += int(step.group(4))
        if tot_prop > 0:
            mtp_accept_rate = round(tot_acc / tot_prop, 4)

    m_q4_sum = _last_match(_Q4L_SUMMARY_RE, combined)
    if m_q4_sum:
        decode_tok_s = float(m_q4_sum.group(5))
        spec_accept_len = float(m_q4_sum.group(7))

    if not tokens:
        m_q4_ids = _last_match(_Q4L_IDS_RE, combined)
        if m_q4_ids:
            tokens = _parse_int_list(m_q4_ids.group(1))

    # --- Format 3: `strata-q36` (q36_engine.cu) ---
    m_q36_bench = _last_match(_Q36_BENCH_RE, combined)
    if m_q36_bench:
        if prefill_tok_s is None:
            prefill_tok_s = float(m_q36_bench.group(3))
        if tokens_generated is None:
            tokens_generated = int(m_q36_bench.group(4))
        if decode_tok_s == 0.0:
            decode_tok_s = float(m_q36_bench.group(5))

    m_q36_plain = _last_match(_Q36_PLAIN_RE, combined)
    if m_q36_plain:
        if ttft_ms is None:
            ttft_ms = float(m_q36_plain.group(2))
        if prefill_tok_s is None:
            prefill_tok_s = float(m_q36_plain.group(3))
        if tokens_generated is None:
            tokens_generated = int(m_q36_plain.group(4))
        if decode_tok_s == 0.0:
            decode_ms_total = float(m_q36_plain.group(5))
            decode_tok_s = float(m_q36_plain.group(6))

    m_q36_mtp = _last_match(_Q36_MTP_RE, combined)
    if m_q36_mtp:
        p_toks = int(m_q36_mtp.group(1))
        p_ms = float(m_q36_mtp.group(2))
        if ttft_ms is None:
            ttft_ms = p_ms
        if prefill_tok_s is None and p_ms > 0:
            prefill_tok_s = round(p_toks / (p_ms / 1000.0), 2)
        if tokens_generated is None:
            tokens_generated = int(m_q36_mtp.group(3))
        if decode_tok_s == 0.0:
            decode_ms_total = float(m_q36_mtp.group(4))
            decode_tok_s = float(m_q36_mtp.group(5))
        if mtp_accept_rate is None:
            mtp_accept_rate = round(float(m_q36_mtp.group(9)) / 100.0, 4)

    if not tokens:
        m_q36_gen = _last_match(_Q36_GEN_IDS_RE, combined)
        if m_q36_gen:
            tokens = _parse_int_list(m_q36_gen.group(1))

    # --- Format 4: `strata-nemochonk` (JSON timings + WMMA warmup) ---
    m_nemo_w = _NEMO_WARMUP_RE.search(combined)
    if m_nemo_w and cold_load_warmup_s == 0.0:
        cold_load_warmup_s = round(float(m_nemo_w.group(3)) / 1000.0, 4)

    nemo_timings = _extract_nemochonk_timings_json(combined)
    if nemo_timings:
        j_ttft = _extract_float(nemo_timings.get("ttft_first_token_ms"))
        j_total = _extract_float(nemo_timings.get("total_ms"))
        j_ptoks = _extract_float(nemo_timings.get("prompt_tokens"))
        j_ctoks = _extract_float(nemo_timings.get("completion_tokens"))
        j_acc = _extract_float(nemo_timings.get("mtp_ema_accept_rate"))
        if j_ttft is not None and ttft_ms is None:
            ttft_ms = round(j_ttft, 4)
        if j_ctoks is not None and tokens_generated is None:
            tokens_generated = int(j_ctoks)
        if j_acc is not None and mtp_accept_rate is None:
            mtp_accept_rate = round(j_acc, 4)
        if j_ptoks and j_ttft and j_ttft > 0 and prefill_tok_s is None:
            prefill_tok_s = round(j_ptoks / (j_ttft / 1000.0), 2)
        if j_total is not None and j_ttft is not None and j_ctoks and j_ctoks > 0:
            dec_ms = max(0.0, j_total - j_ttft)
            denom = max(1.0, j_ctoks - 1.0)
            if dec_ms > 0:
                if tpot_ms is None:
                    tpot_ms = round(dec_ms / denom, 4)
                if decode_tok_s == 0.0 and tpot_ms > 0:
                    decode_tok_s = round(1000.0 / tpot_ms, 2)

    # --- Format 5: `strata-inkling` (ink_main.cpp) ---
    m_ink = _last_match(_INKLING_BENCH_RE, combined)
    if m_ink:
        if tokens_generated is None:
            tokens_generated = int(m_ink.group(2))
        if prefill_tok_s is None:
            prefill_tok_s = float(m_ink.group(3))
        if ttft_ms is None:
            ttft_ms = round(float(m_ink.group(4)) * 1000.0, 2)
        if decode_tok_s == 0.0:
            decode_tok_s = float(m_ink.group(5))
    m_ink_h = _last_match(_INKLING_LOGITS_HASH_RE, combined)
    if m_ink_h and not token_hash:
        token_hash = m_ink_h.group(2)

    # --- Generic fallbacks (LAST match = steady-state/final summary) ---
    if prefill_tok_s is None:
        pf_m = _last_match(_PREFILL_TOK_S_RE, combined)
        if pf_m:
            prefill_tok_s = float(pf_m.group(1))
    if decode_tok_s == 0.0:
        dec_m = _last_match(_DECODE_TOK_S_RE, combined)
        if dec_m:
            decode_tok_s = float(dec_m.group(1))
        else:
            gen_tok_m = _last_match(_GENERIC_TOK_S_RE, combined)
            if gen_tok_m:
                decode_tok_s = float(gen_tok_m.group(1))

    if ttft_ms is None:
        ttft_m = _last_match(_TTFT_RE, combined)
        if ttft_m:
            val = float(ttft_m.group(1))
            unit = (ttft_m.group(2) or "ms").lower()
            ttft_ms = round(val * 1000.0 if unit == "s" else val, 4)

    if tpot_ms is None:
        tpot_m = _last_match(_TPOT_RE, combined)
        if tpot_m:
            val = float(tpot_m.group(1))
            unit = (tpot_m.group(2) or "ms").lower()
            tpot_ms = round(val * 1000.0 if unit == "s" else val, 4)
        elif decode_ms_total is not None and tokens_generated and tokens_generated > 0:
            tpot_ms = round(decode_ms_total / tokens_generated, 4)
        elif decode_tok_s > 0.0:
            tpot_ms = round(1000.0 / decode_tok_s, 4)

    if warm_steady_ms == 0.0:
        warm_ms_m = _last_match(_WARM_MS_RE, combined)
        if warm_ms_m:
            warm_steady_ms = float(warm_ms_m.group(1) or warm_ms_m.group(2))
        elif tpot_ms is not None:
            warm_steady_ms = tpot_ms

    if cold_load_warmup_s == 0.0:
        load_m = _COLD_LOAD_RE.search(combined)
        if load_m:
            val = float(load_m.group(1))
            cold_load_warmup_s = round(val / 1000.0 if load_m.group(2).lower() == "ms" else val, 4)

    if mtp_accept_rate is None:
        acc_m = _last_match(_MTP_ACCEPT_RATE_RE, combined)
        if acc_m:
            val = float(acc_m.group(1))
            is_pct = bool(acc_m.group(2)) or val > 1.0
            mtp_accept_rate = round(val / 100.0 if is_pct else val, 4)

    if spec_accept_len is None:
        spec_m = _last_match(_SPEC_ACCEPT_LEN_RE, combined)
        if spec_m:
            spec_accept_len = float(spec_m.group(1) or spec_m.group(2))

    if hip_graph_hits is None:
        hits_m = _last_match(_HIP_GRAPH_HITS_RE, combined)
        if hits_m:
            hip_graph_hits = int(hits_m.group(1))

    if hip_graph_captures is None:
        caps_m = _last_match(_HIP_GRAPH_CAPTURES_RE, combined)
        if caps_m:
            hip_graph_captures = int(caps_m.group(1))

    if tokens_generated is None:
        gen_m = _last_match(_TOKENS_GEN_RE, combined)
        if gen_m:
            raw_gen = gen_m.group(1) or gen_m.group(2) or gen_m.group(3)
            if raw_gen:
                tokens_generated = int(raw_gen)

    if not token_hash:
        hash_m = _last_match(_TOKEN_HASH_RE, combined)
        if hash_m:
            token_hash = hash_m.group(1)

    if not tokens:
        toks_m = _last_match(_TOKENS_RE, combined)
        if toks_m:
            tokens = _parse_int_list(toks_m.group(1))

    kld_m = _last_match(_KLD_RE, combined)
    vfree_m = _last_match(_VRAM_FREE_RE, combined)
    vpeak_m = _last_match(_VRAM_PEAK_RE, combined)
    needle_m = _last_match(_NEEDLE_RE, combined)

    return {
        "warm_steady_tok_s": decode_tok_s,
        "decode_tok_s": decode_tok_s,
        "prefill_tok_s": prefill_tok_s,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "warm_steady_ms": warm_steady_ms,
        "cold_load_warmup_s": cold_load_warmup_s,
        "mtp_accept_rate": mtp_accept_rate,
        "spec_accept_len": spec_accept_len,
        "hip_graph_hits": hip_graph_hits,
        "hip_graph_captures": hip_graph_captures,
        "hip_graph_flushes": hip_graph_flushes,
        "expert_cache_hit_rate": expert_cache_hit_rate,
        "kv_vram_hit_pct": kv_vram_hit_pct,
        "tokens_generated": tokens_generated,
        "tokens": tokens,
        "token_hash": token_hash,
        "kld": float(kld_m.group(1)) if kld_m else None,
        "needle_passed": int(needle_m.group(1)) if needle_m else None,
        "needle_total": int(needle_m.group(2)) if needle_m else None,
        "free_vram_mib": float(vfree_m.group(1)) if vfree_m else 0.0,
        "peak_vram_mib": float(vpeak_m.group(1)) if vpeak_m else 0.0,
        "has_nan_or_inf": bool(_NAN_INF_RE.search(combined)),
        "vram_spill": bool(_VRAM_SPILL_RE.search(combined)),
    }
