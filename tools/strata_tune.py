#!/usr/bin/env python3
"""Strata Tune — RX 7800 XT (gfx1101) 15-Min Resumable Auto-Tuner & Promotion CLI.

Subcommands:
  run --minutes 15   Resumable SQLite WAL Ask-and-Tell loop honoring STOP_REQUESTED.flag.
  promote --lever    Strict 1-lever-per-promotion (runtime_flags | moe_pin | spec_stack)
                     with fixed-EMA gamma=0.90 + exact concave-knapsack 40-layer MoE solver.
  bisect             Drift-immune git bisect run wrapper (returns 125 on SDMA/thermal/WHEA).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import heapq
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request
import zlib

BASELINE_JA_TOKS = 126.42
BASELINE_CODE_TOKS = 161.03
BASELINE_P16K_TOKS = 3904.19
FUTILITY_SCORE_THRESHOLD = 0.992

TARGET_GPU = "RX 7800 XT"
TARGET_GFX = "gfx1101"
VRAM_CAP_GIB = 14.50
RAM_CAP_GIB = 25.50
VRAM_CAP_MIB = 14848.0
RAM_CAP_MIB = 26112.0
SDMA_MIN_MBS = 6000.0
TMEM_ABORT_C = 94.0

KLD_GOLD_MAX = 0.001
KLD_P999_MAX = 0.15
KLD_TOP1_MATCH_MIN = 0.995
KLD_ALLOWED_BASELINES: tuple[str, ...] = ("base_w9", "v000_golden_base_w9")

DEFAULT_JPY_PER_KWH = 31.0
SYSTEM_OVERHEAD_W = 35.0
PSU_EFFICIENCY = 0.90
JPY_1M_OUT_FACTOR_AT_31 = 8.6111

MTP_SIDECAR_FILENAME = "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata"
MTP_SIDECAR_DEC7_SHA256 = "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248"
MTP_SIDECAR_DEC4_SHA256 = "a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2"

NUM_LAYERS = 40
NUM_EXPERTS_PER_LAYER = 256
DEFAULT_TOTAL_MOE_SLOTS = 8768
MOE_EMA_GAMMA = 0.90
MOE_MIN_TOKENS = 512
VALID_LEVERS: tuple[str, ...] = ("runtime_flags", "moe_pin", "spec_stack")

BISECT_GOOD = 0
BISECT_BAD = 1
BISECT_SKIP = 125

WARM_STATE_MAGIC = b"STRW"
WARM_STATE_HEADER_FMT = "<4sHHII"

STRP_MAGIC = b"STRP"
STRP_VERSION = 1
STRP_HEADER_FMT = "<4s5I"
STRP_QWEN4_BYTES = 24 + 4 * (NUM_LAYERS * NUM_EXPERTS_PER_LAYER) * 2  # 81,944 B

POWER_PRESETS: dict[str, dict[str, Any]] = {
    "210w": {
        "tbp_w": 210.0,
        "cpu_w": 20.0,
        "wall_w": round((210.0 + 20.0 + SYSTEM_OVERHEAD_W) / PSU_EFFICIENCY, 2),
        "label": "Balanced 210W",
    },
    "180w": {
        "tbp_w": 180.0,
        "cpu_w": 20.0,
        "wall_w": round((180.0 + 20.0 + SYSTEM_OVERHEAD_W) / PSU_EFFICIENCY, 2),
        "label": "Quiet/Efficiency 180W",
    },
}


P0_UNSET_ENV_KEYS: tuple[str, ...] = (
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
    "STRATA_RDNA23_NO_PLE_MMAP",
    "STRATA_RDNA23_SPEC",
    "STRATA_DRIVE_TEMP",
)
P0_BLOCKED_TRUTHY_ENV_KEYS: tuple[str, ...] = (
    "STRATA_MTP_COND_GRAPH",
    "STRATA_MTP_DUAL_STREAM",
    "STRATA_MTP_FAST_PROB_SAMPLE",
)
P0_REQUIRED_ENV_VALUES: dict[str, str] = {
    "STRATA_HC_Q8": "0",
    "STRATA_KV_FP8": "0",
    "STRATA_HIP_GRAPH": "0",
    "STRATA_HIP_VMM": "0",
    "STRATA_VERIFY_ASYNC_LAUNCH": "0",
    "PAL_DISABLE_SDMA": "1",
}

SWIFT_DISPLAY_CAP_MIB: int = 15360
SWIFT_HEADLESS_CAP_MIB: int = 15872
SWIFT_VALID_CAP_MIBS: tuple[int, int] = (SWIFT_DISPLAY_CAP_MIB, SWIFT_HEADLESS_CAP_MIB)
SWIFT_MALL_SAFE_CAP_MIB: int = 52
SWIFT_KLD_MAX: float = 0.006
SWIFT_NEEDLE_REQUIRED: int = 3

SWIFT_PRESENCE_ONLY_FLAGS: frozenset[str] = frozenset({
    "STRATA_RDNA_KQ_ALL",
    "STRATA_KV_MAIN_OFF",
    "STRATA_MOE_DECOUPLED_K1",
    "STRATA_MOE_DECOUPLED_K2",
})
SWIFT_FORBIDDEN_UNSET_FLAGS: frozenset[str] = frozenset({
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
    "STRATA_DRIVE_TEMP",
})


class RebootRequiredError(RuntimeError):
    pass


class OneLeverViolationError(RuntimeError):
    pass


class GuardrailViolationError(RuntimeError):
    pass


class TunerPortRangeError(ValueError):
    """Raised when a tuner port falls outside the Windows-safe non-ephemeral range."""


class RunConfigCollisionError(RuntimeError):
    """Raised when writing a run config would overwrite a different model's saved config (#7911)."""


TUNER_PORT_LOW: int = 20000
TUNER_PORT_HIGH: int = 29999
STOP_SETTLE_S: float = 12.0


def _default_state_dir() -> Path:
    env_dir = os.environ.get("STRATA_STATE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if sys.platform == "win32":
        return Path("K:/Strata/state")
    return Path.home() / ".local" / "state" / "strata"


def detect_gpu_topology(*, timeout_s: float = 5.0) -> dict[str, Any]:
    """Detect RX 7800 XT (gfx1101, ROCm 10.2) + RTX 3060 (sm_86, CUDA) coexistence safely."""
    rocm_archs: list[str] = []
    cuda_gpus: list[dict[str, str]] = []
    if shutil.which("rocminfo"):
        try:
            out = subprocess.run(["rocminfo"], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", timeout=timeout_s).stdout
            rocm_archs = sorted(set(re.findall(r"\bgfx[0-9a-f]{3,5}\b", out.lower())))
        except (OSError, subprocess.SubprocessError):
            pass
    if not rocm_archs and sys.platform.startswith("linux"):
        kfd_root = Path("/sys/class/kfd/kfd/topology/nodes")
        if kfd_root.is_dir():
            for prop in kfd_root.glob("*/properties"):
                try:
                    txt = prop.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                m = re.search(r"^gfx_target_version\s+(\d+)", txt, re.MULTILINE)
                if m:
                    ver = int(m.group(1))
                    if ver > 0:
                        major, minor, step = ver // 10000, (ver // 100) % 100, ver % 100
                        rocm_archs.append(f"gfx{major}{minor}{step:x}")
            rocm_archs = sorted(set(rocm_archs))
    if shutil.which("nvidia-smi"):
        try:
            nv_res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s,
            )
            out = nv_res.stdout if nv_res.returncode == 0 else ""
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0]:
                    cap = parts[1].replace(".", "")
                    cuda_gpus.append({
                        "name": parts[0],
                        "arch": f"sm_{cap}" if cap.isdigit() else parts[1],
                        "memory": parts[2] if len(parts) >= 3 else "",
                    })
        except (OSError, subprocess.SubprocessError):
            pass
    has_gfx1101 = TARGET_GFX in rocm_archs
    has_sm86 = any(g.get("arch") == "sm_86" for g in cuda_gpus)
    return {
        "platform": sys.platform,
        "rocm_archs": rocm_archs,
        "cuda_gpus": cuda_gpus,
        "has_rocm_gfx1101": has_gfx1101,
        "has_cuda_sm86": has_sm86,
        "coexistence_mode": bool(rocm_archs and cuda_gpus),
    }


def _is_truthy(val: Any) -> bool:
    if val is None:
        return False
    return str(val).strip().lower() not in ("", "0", "false", "off")


def validate_runtime_flags(flags: Mapping[str, Any]) -> list[str]:
    """Return Round 24/25/27 P0 guardrail violations for a runtime_flags dict."""
    violations: list[str] = []
    for key in P0_UNSET_ENV_KEYS:
        val = flags.get(key)
        if val is not None and str(val).strip() != "":
            hint = " (prevents silent --spec-min-p clamp to 0.20)" if key == "STRATA_RDNA23_SPEC" else ""
            violations.append(f"{key}={val!r} must remain unset{hint}")
    for key in P0_BLOCKED_TRUTHY_ENV_KEYS:
        val = flags.get(key)
        if _is_truthy(val):
            violations.append(f"{key}={val!r} is blocked on Win11 gfx1101 HIP (PR #8737)")
    for key, req in P0_REQUIRED_ENV_VALUES.items():
        if key in flags and str(flags[key]) != req:
            violations.append(f"{key}={flags[key]!r} must be {req!r}")
    if _is_truthy(flags.get("STRATA_SPEC_PROB")):
        gate_val = str(flags.get("STRATA_SPEC_PROB_GATE", "")).strip().lower()
        for tau_key in ("STRATA_MTP_STOCH_TAU", "STRATA_MTP_CONF_TAU"):
            raw_tau = flags.get(tau_key)
            if raw_tau is not None and str(raw_tau).strip() != "":
                try:
                    tau_val = float(raw_tau)
                except ValueError:
                    tau_val = 0.0
                if tau_val > 0.0 and gate_val != "top":
                    violations.append(
                        f"{tau_key}={tau_val:g} requires STRATA_SPEC_PROB_GATE='top' (got {gate_val!r}, PR #8737 ΔKLD=0.0)"
                    )
    for po_key in sorted(SWIFT_PRESENCE_ONLY_FLAGS):
        if po_key in flags and not _is_truthy(flags[po_key]):
            violations.append(f"{po_key}={flags[po_key]!r} is presence-only and must be unset when disabled")
    if "STRATA_L2_PF_MIB" in flags:
        try:
            pf_mib = int(str(flags["STRATA_L2_PF_MIB"]))
            if pf_mib < 0 or pf_mib > SWIFT_MALL_SAFE_CAP_MIB:
                violations.append(f"STRATA_L2_PF_MIB={pf_mib} exceeds safe MALL cap {SWIFT_MALL_SAFE_CAP_MIB} MiB")
        except ValueError:
            violations.append(f"invalid STRATA_L2_PF_MIB={flags['STRATA_L2_PF_MIB']!r}")
    return violations


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_mtp_sidecar(
    sidecar_path: str | Path | None = None,
    *,
    sha256: str | None = None,
    require_exists: bool = False,
) -> list[str]:
    """Validate v0.2.29 Dec-7 MTP sidecar (Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata)."""
    violations: list[str] = []
    norm_sha = sha256.strip().lower() if sha256 is not None else None

    if sidecar_path is not None:
        p = Path(sidecar_path)
        if p.name != MTP_SIDECAR_FILENAME:
            violations.append(f"mtp_sidecar={p.name!r} != expected {MTP_SIDECAR_FILENAME!r}")
        if p.is_file():
            file_sha = _sha256_file(p)
            if norm_sha is None:
                norm_sha = file_sha
            elif not file_sha.startswith(norm_sha):
                violations.append(f"mtp_sidecar file sha256={file_sha[:12]} != provided {norm_sha[:12]}")
        elif require_exists:
            violations.append(f"mtp_sidecar file not found: {p}")

    if norm_sha is not None:
        if len(norm_sha) < 8 or any(ch not in "0123456789abcdef" for ch in norm_sha):
            violations.append(f"invalid mtp_sidecar sha256={norm_sha!r}")
        elif MTP_SIDECAR_DEC4_SHA256.startswith(norm_sha):
            violations.append(
                f"superseded Dec-4 MTP sidecar ({norm_sha[:8]}); refresh to Dec-7 {MTP_SIDECAR_FILENAME} ({MTP_SIDECAR_DEC7_SHA256[:8]})"
            )
        elif not MTP_SIDECAR_DEC7_SHA256.startswith(norm_sha):
            violations.append(f"mtp_sidecar sha256={norm_sha[:12]} != Dec-7 {MTP_SIDECAR_DEC7_SHA256[:12]}")
    elif sidecar_path is None:
        violations.append("mtp_sidecar path or sha256 required")

    return violations


def compute_energy_efficiency(
    tok_s: float,
    *,
    gpu_w: float | None = None,
    cpu_w: float = 20.0,
    power_preset: str | None = None,
    jpy_per_kwh: float = DEFAULT_JPY_PER_KWH,
) -> dict[str, float]:
    """Compute wall power, tok/kWh, and JPY/1M tok at 31 JPY/kWh."""
    if not math.isfinite(tok_s) or tok_s <= 0:
        raise ValueError("tok_s must be finite and > 0")
    if power_preset is not None:
        key = power_preset.strip().lower()
        if key not in POWER_PRESETS:
            raise ValueError(f"Unknown power preset {power_preset!r}")
        cfg = POWER_PRESETS[key]
        eff_gpu = float(cfg["tbp_w"])
        eff_cpu = float(cfg["cpu_w"])
    elif gpu_w is not None:
        eff_gpu = float(gpu_w)
        eff_cpu = float(cpu_w)
    else:
        raise ValueError("Either power_preset or gpu_w must be provided")
    if not (math.isfinite(eff_gpu) and math.isfinite(eff_cpu) and math.isfinite(jpy_per_kwh)) or eff_gpu < 0 or eff_cpu < 0 or jpy_per_kwh < 0:
        raise ValueError("power and tariff inputs must be finite and >= 0")
    p_wall = (eff_gpu + eff_cpu + SYSTEM_OVERHEAD_W) / PSU_EFFICIENCY
    tok_per_kwh = (tok_s * 3_600_000.0) / p_wall
    factor = JPY_1M_OUT_FACTOR_AT_31 * (jpy_per_kwh / DEFAULT_JPY_PER_KWH)
    jpy_per_1m_tok = factor * p_wall / tok_s
    return {
        "wall_power_w": p_wall,
        "tok_per_kwh": tok_per_kwh,
        "jpy_per_1m_tok": jpy_per_1m_tok,
        "jpy_per_kwh": float(jpy_per_kwh),
    }


def validate_rx7800xt_invariants(metrics: Mapping[str, Any]) -> list[str]:
    """Validate RX 7800 XT gfx1101 WDDM/ROCm 0-SSD (14.50 GiB / 25.50 GiB) & Base_W9 KLD invariants."""
    violations: list[str] = []
    if "gfx" in metrics and str(metrics["gfx"]).strip().lower() != TARGET_GFX:
        violations.append(f"gfx={metrics['gfx']!r} != {TARGET_GFX!r}")

    def _chk_float(key: str, default: float) -> float:
        val = float(metrics.get(key, default))
        if not math.isfinite(val):
            violations.append(f"{key}={val!r} is non-finite")
            return default
        return val

    shared_vram = _chk_float("shared_vram_mib", 0.0)
    if shared_vram > 0.0:
        violations.append(f"shared_vram_mib={shared_vram:.2f} > 0 (WDDM shared VRAM spill)")

    if "vram_mib" in metrics:
        vram_mib = _chk_float("vram_mib", 0.0)
    elif "dedicated_vram_mib" in metrics:
        vram_mib = _chk_float("dedicated_vram_mib", 0.0) + shared_vram
    else:
        vram_mib = 0.0
    if vram_mib > VRAM_CAP_MIB:
        violations.append(f"vram_mib={vram_mib:.2f} > {VRAM_CAP_MIB:.1f} ({VRAM_CAP_GIB:.2f} GiB)")

    ram_mib = _chk_float("ram_mib", 0.0)
    if ram_mib > RAM_CAP_MIB:
        violations.append(f"ram_mib={ram_mib:.2f} > {RAM_CAP_MIB:.1f} ({RAM_CAP_GIB:.2f} GiB)")

    if int(metrics.get("pagefile_bytes", 0)) > 0 or _chk_float("pagefile_mib", 0.0) > 0.0:
        violations.append("0-SSD breach: pagefile > 0")
    if int(metrics.get("io_read_bytes", 0)) > 0 or _chk_float("io_read_mbps", 0.0) > 0.0:
        violations.append("0-SSD breach: io_read > 0")

    if "kld_baseline" in metrics:
        kb = str(metrics["kld_baseline"]).strip().lower()
        if kb not in KLD_ALLOWED_BASELINES:
            violations.append(f"kld_baseline={metrics['kld_baseline']!r} not in {KLD_ALLOWED_BASELINES}")
    kld_mean = _chk_float("kld_mean", 0.0)
    if kld_mean > KLD_GOLD_MAX:
        violations.append(f"kld_mean={kld_mean:.6f} > {KLD_GOLD_MAX}")
    kld_p999 = _chk_float("kld_p999", 0.0)
    if kld_p999 > KLD_P999_MAX:
        violations.append(f"kld_p999={kld_p999:.6f} > {KLD_P999_MAX}")
    kld_top1 = _chk_float("kld_top1_match", 1.0)
    if kld_top1 < KLD_TOP1_MATCH_MIN:
        violations.append(f"kld_top1_match={kld_top1:.4f} < {KLD_TOP1_MATCH_MIN}")

    sdma_mbs = _chk_float("sdma_mbs", 8000.0)
    if sdma_mbs < SDMA_MIN_MBS:
        violations.append(f"sdma_mbs={sdma_mbs:.1f} < {SDMA_MIN_MBS}")
    if "t_mem_c" in metrics:
        t_mem_c = _chk_float("t_mem_c", 0.0)
        if t_mem_c >= TMEM_ABORT_C:
            violations.append(f"t_mem_c={t_mem_c:.1f} >= {TMEM_ABORT_C}")

    if "mtp_sidecar" in metrics or "mtp_sidecar_sha256" in metrics:
        violations.extend(
            validate_mtp_sidecar(
                metrics.get("mtp_sidecar"),
                sha256=metrics.get("mtp_sidecar_sha256"),
            )
        )
    return violations


def validate_tuner_port(port: int, *, low: int = TUNER_PORT_LOW, high: int = TUNER_PORT_HIGH) -> int:
    if isinstance(port, bool) or not isinstance(port, int):
        raise TunerPortRangeError(f"Tuner port must be an int, got {port!r}")
    if not (low <= port <= high):
        raise TunerPortRangeError(f"Tuner port {port} outside Windows-safe range {low}-{high}")
    return port


def allocate_tuner_port(
    *,
    host: str = "127.0.0.1",
    low: int = TUNER_PORT_LOW,
    high: int = TUNER_PORT_HIGH,
    max_attempts: int = 50,
    rng: random.Random | None = None,
    allow_ephemeral_fallback: bool = False,
) -> int:
    if low > high or low < 1024 or high >= 32768:
        raise TunerPortRangeError(f"Invalid tuner port range {low}-{high}; must be 1024..32767")
    chooser = rng if rng is not None else random
    for _ in range(max(1, max_attempts)):
        port = chooser.randint(low, high)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
            except OSError:
                continue
        return port
    if allow_ephemeral_fallback:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            return int(sock.getsockname()[1])
    raise TunerPortRangeError(f"No free loopback port on {host} in {low}-{high} after {max_attempts} attempts")


def loopback_urlopen_safe(
    request: str | urllib.request.Request,
    *,
    timeout: float = 2.0,
    opener: Callable[..., Any] | None = None,
) -> Any:
    open_fn = opener or urllib.request.urlopen
    try:
        return open_fn(request, timeout=timeout)
    except http.client.HTTPException as exc:
        raise urllib.error.URLError(f"{type(exc).__name__}: {exc}") from None


def hand_set_keys(profile: Mapping[str, Any], *, lever: str | None = None) -> list[str]:
    raw = profile.get("hand_set")
    if not raw:
        return []
    if lever is None:
        overrides = profile.get("overrides") or {}
        if not isinstance(raw, list) or not isinstance(overrides, Mapping):
            return []
        return [k for k in raw if isinstance(k, str) and k in overrides]
    levers = profile.get("levers") or {}
    lever_map = levers.get(lever) if isinstance(levers, Mapping) else None
    if not isinstance(lever_map, Mapping):
        return []
    candidates = raw.get(lever, []) if isinstance(raw, Mapping) else (raw if isinstance(raw, list) else [])
    return [k for k in candidates if isinstance(k, str) and k in lever_map]


def mark_hand_set(profile: Mapping[str, Any], *, lever: str, keys: Sequence[str]) -> dict[str, Any]:
    if lever not in VALID_LEVERS:
        raise OneLeverViolationError(f"Invalid lever {lever!r}; must be one of {VALID_LEVERS}")
    out = dict(profile)
    existing = out.get("hand_set")
    hs_map: dict[str, list[str]] = (
        {k: list(v) for k, v in existing.items() if isinstance(v, list)}
        if isinstance(existing, Mapping)
        else {}
    )
    merged = sorted(set(hs_map.get(lever, [])) | {str(k) for k in keys})
    if merged:
        hs_map[lever] = merged
    else:
        hs_map.pop(lever, None)
    if hs_map:
        out["hand_set"] = hs_map
    else:
        out.pop("hand_set", None)
    return out


def merge_profile_overrides(
    current: Mapping[str, Any],
    proposed_overrides: Mapping[str, Any],
    *,
    profile_name: str = "active",
    warn_keys: Sequence[str] = ("host", "port", "parallel"),
) -> tuple[dict[str, Any], list[str]]:
    saved = dict(current.get("overrides") or {})
    want = dict(proposed_overrides)
    keep = hand_set_keys(current)
    warnings: list[str] = []
    for key in keep:
        if want.get(key) != saved[key] and key in warn_keys:
            chose = f"{key}={want[key]}" if key in want else f"no {key} setting"
            warnings.append(
                f"Keeping your saved {key}={saved[key]} for profile {profile_name}: "
                f"this launch would have used {chose}. "
                f"To change it, run: strata profile set {profile_name} {key}=<value>"
            )
        want[key] = saved[key]
    merged = {k: v for k, v in current.items() if k != "hand_set"}
    merged["overrides"] = want
    if keep:
        merged["hand_set"] = keep
    return merged, warnings


def merge_lever_preserving_hand_set(
    profile: Mapping[str, Any],
    *,
    lever: str,
    new_lever_value: Mapping[str, Any],
    respect_hand_set: bool = True,
) -> tuple[dict[str, Any], dict[str, tuple[Any, Any]]]:
    merged = dict(new_lever_value)
    conflicts: dict[str, tuple[Any, Any]] = {}
    if not respect_hand_set:
        return merged, conflicts
    saved_lever = (profile.get("levers") or {}).get(lever) or {}
    for key in hand_set_keys(profile, lever=lever):
        saved_val = saved_lever[key]
        if key not in merged or merged[key] != saved_val:
            conflicts[key] = (saved_val, merged.get(key))
        merged[key] = saved_val
    return merged, conflicts


def guard_run_config_collision(previous: Mapping[str, Any] | None, cfg: Mapping[str, Any], path: Path) -> None:
    if not isinstance(previous, Mapping):
        return
    was = previous.get("model_name")
    want = cfg.get("model_name")
    if isinstance(was, str) and isinstance(want, str) and was.strip() and want.strip() and was != want:
        raise RunConfigCollisionError(
            f"The saved launch at {path} belongs to {was}, not {want}. "
            f'Run again with --name "{want[:40]}" to keep the two apart.'
        )


def write_run_config_safe(path: Path, cfg: Mapping[str, Any]) -> None:
    previous: Mapping[str, Any] | None = None
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                previous = loaded
        except (OSError, json.JSONDecodeError):
            previous = None
    guard_run_config_collision(previous, cfg, path)
    _atomic_write(path, (json.dumps(cfg, indent=2, sort_keys=True) + "\n").encode("utf-8"))


@dataclass(frozen=True)
class StateLayout:
    state_dir: Path
    ledger_path: Path
    active_override: Path | None = None
    state_db_override: Path | None = None
    stop_flag_override: Path | None = None

    @property
    def active_json(self) -> Path:
        return self.active_override if self.active_override is not None else self.state_dir / "ACTIVE.json"

    @property
    def lkg_json(self) -> Path:
        return self.state_dir / "LAST_KNOWN_GOOD.json"

    @property
    def state_db(self) -> Path:
        return self.state_db_override if self.state_db_override is not None else self.state_dir / "strata_state.db"

    @property
    def warm_state_bin(self) -> Path:
        return self.state_dir / "warm_state.bin"

    @property
    def reboot_sentinel(self) -> Path:
        return self.state_dir / "REBOOT_REQUIRED.sentinel"

    @property
    def stop_flag(self) -> Path:
        return self.stop_flag_override if self.stop_flag_override is not None else self.state_dir / "STOP_REQUESTED.flag"

    def ensure_dirs(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def check_reboot_sentinel(self) -> None:
        if self.reboot_sentinel.exists():
            raise RebootRequiredError(f"Refusing to start: {self.reboot_sentinel} exists")

    def is_stop_requested(self) -> bool:
        return self.stop_flag.exists()


def _atomic_write(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def compute_s_40_40_20(ja: float, code: float, p16k: float) -> float:
    if not (math.isfinite(ja) and math.isfinite(code) and math.isfinite(p16k)) or ja <= 0 or code <= 0 or p16k <= 0:
        return 0.0
    return ((ja / BASELINE_JA_TOKS) ** 0.40) * ((code / BASELINE_CODE_TOKS) ** 0.40) * ((p16k / BASELINE_P16K_TOKS) ** 0.20)


def write_warm_state(path: Path, meta: dict[str, Any]) -> None:
    payload = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(WARM_STATE_HEADER_FMT, WARM_STATE_MAGIC, 1, 0, crc, len(payload))
    _atomic_write(path, header + payload)


def read_warm_state(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    hdr_sz = struct.calcsize(WARM_STATE_HEADER_FMT)
    if len(raw) < hdr_sz:
        raise ValueError("warm_state.bin truncated header")
    magic, ver, _, crc, length = struct.unpack(WARM_STATE_HEADER_FMT, raw[:hdr_sz])
    if magic != WARM_STATE_MAGIC or ver != 1:
        raise ValueError("Invalid warm_state.bin header")
    if len(raw) < hdr_sz + length:
        raise ValueError("warm_state.bin truncated payload")
    payload = raw[hdr_sz : hdr_sz + length]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("warm_state.bin CRC mismatch")
    return json.loads(payload.decode("utf-8"))


def write_strp_v1(
    path: Path,
    *,
    ranked_entries: Sequence[tuple[int, int, float]],
    num_layers: int = NUM_LAYERS,
    num_experts_per_layer: int = NUM_EXPERTS_PER_LAYER,
    total_slots: int = DEFAULT_TOTAL_MOE_SLOTS,
) -> int:
    """Write STRP v1 binary MoE pin ranking table (81,944 B for 40x256 Qwen4)."""
    expected = num_layers * num_experts_per_layer
    if len(ranked_entries) != expected:
        raise ValueError(f"Expected {expected} ranked entries, got {len(ranked_entries)}")
    packed_ids = bytearray()
    packed_scores = bytearray()
    for layer, expert_id, score in ranked_entries:
        if not (0 <= layer < num_layers and 0 <= expert_id < num_experts_per_layer):
            raise ValueError(f"Out-of-range (layer={layer}, expert_id={expert_id})")
        packed_ids.extend(struct.pack("<I", (layer << 16) | expert_id))
        packed_scores.extend(struct.pack("<f", float(score)))
    payload = bytes(packed_ids) + bytes(packed_scores)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        STRP_HEADER_FMT,
        STRP_MAGIC,
        STRP_VERSION,
        num_layers,
        num_experts_per_layer,
        total_slots,
        crc,
    )
    blob = header + payload
    _atomic_write(path, blob)
    return len(blob)


def read_strp_v1(path: Path) -> dict[str, Any]:
    """Read and CRC-verify an STRP v1 binary MoE pin ranking table."""
    raw = path.read_bytes()
    hdr_sz = struct.calcsize(STRP_HEADER_FMT)
    if len(raw) < hdr_sz:
        raise ValueError("STRP file too short")
    magic, version, num_layers, num_experts, total_slots, crc = struct.unpack(STRP_HEADER_FMT, raw[:hdr_sz])
    if magic != STRP_MAGIC or version != STRP_VERSION:
        raise ValueError(f"Invalid STRP header: magic={magic!r}, version={version}")
    n = num_layers * num_experts
    payload = raw[hdr_sz:]
    if len(payload) != n * 8:
        raise ValueError(f"STRP payload size mismatch: expected {n * 8}, got {len(payload)}")
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("STRP payload CRC mismatch")
    ids = struct.unpack(f"<{n}I", payload[: n * 4])
    scores = struct.unpack(f"<{n}f", payload[n * 4 :])
    ranked = [((code >> 16) & 0xFFFF, code & 0xFFFF, float(sc)) for code, sc in zip(ids, scores)]
    return {
        "version": version,
        "num_layers": num_layers,
        "num_experts_per_layer": num_experts,
        "total_slots": total_slots,
        "ranked_entries": ranked,
    }


def default_active_profile() -> dict[str, Any]:
    base, rem = divmod(DEFAULT_TOTAL_MOE_SLOTS, NUM_LAYERS)
    return {
        "version": "v000",
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_promoted_lever": None,
        "power_preset": "210w",
        "jpy_per_kwh": DEFAULT_JPY_PER_KWH,
        "levers": {
            "runtime_flags": {
                "STRATA_HIP_GRAPH": "0",
                "STRATA_HC_Q8": "0",
                "STRATA_HIP_VMM": "0",
                "STRATA_VERIFY_ASYNC_LAUNCH": "0",
                "PAL_DISABLE_SDMA": "1",
                "STRATA_NO_QWEN4_MEMORY_GUARD": "1",
                "STRATA_EXP_MODE_DEC": "7",
            },
            "moe_pin": {"total_slots": DEFAULT_TOTAL_MOE_SLOTS, "ema_gamma": MOE_EMA_GAMMA, "layer_slots": [base + (1 if i < rem else 0) for i in range(NUM_LAYERS)]},
            "spec_stack": {
                "draft_vocab_size": 49152,
                "spec_max_k": 4,
                "curvek_enabled": True,
                "mtp_sidecar": MTP_SIDECAR_FILENAME,
                "mtp_sidecar_sha256": MTP_SIDECAR_DEC7_SHA256,
            },
        },
    }


def open_state_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS trials (
            trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
            lever TEXT NOT NULL,
            params_json TEXT NOT NULL,
            status TEXT NOT NULL,
            s_40_40_20 REAL,
            jpy_per_1m REAL,
            reason TEXT,
            created_at TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS promotions (
            promo_id INTEGER PRIMARY KEY AUTOINCREMENT,
            version TEXT NOT NULL,
            lever TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            created_at TEXT NOT NULL
        )"""
    )
    conn.commit()
    return conn


def update_moe_ema(
    prev_ema: Sequence[Sequence[float]] | None,
    session_hits: Sequence[Sequence[float]],
    *,
    rc: int,
    tok: int,
    gamma: float = MOE_EMA_GAMMA,
    min_tokens: int = MOE_MIN_TOKENS,
) -> tuple[list[list[float]], bool]:
    if rc != 0 or tok < min_tokens:
        if prev_ema is None:
            return [[0.0 for _ in row] for row in session_hits], False
        return [[float(v) for v in row] for row in prev_ema], False
    if prev_ema is None:
        return [[float(v) for v in row] for row in session_hits], True
    alpha = 1.0 - gamma
    return [
        [gamma * float(p) + alpha * float(c) for p, c in zip(pr, cr)]
        for pr, cr in zip(prev_ema, session_hits)
    ], True


def solve_moe_pin_ranked(
    expert_scores: Sequence[Sequence[float]],
    total_slots: int = DEFAULT_TOTAL_MOE_SLOTS,
    *,
    layer_weights: Sequence[float] | None = None,
    min_per_layer: int = 0,
    max_per_layer: int | None = None,
) -> tuple[list[int], float, list[tuple[int, int, float]]]:
    """Exact concave-knapsack reallocation preserving (layer, expert_id, weighted_score) ranking."""
    L = len(expert_scores)
    weights = list(layer_weights) if layer_weights is not None else [
        1.35 if i <= 2 else (0.90 if i % 4 == 3 else 1.00) for i in range(L)
    ]
    indexed_layers = [
        sorted(((eid, float(v) if math.isfinite(float(v)) else 0.0) for eid, v in enumerate(row)), key=lambda t: (-t[1], t[0]))
        for row in expert_scores
    ]
    cap_per = [min(len(r), max_per_layer if max_per_layer is not None else len(r)) for r in indexed_layers]
    slots = [min(min_per_layer, cap_per[i]) for i in range(L)]
    remaining = max(0, min(total_slots, sum(cap_per)) - sum(slots))

    heap: list[tuple[float, int]] = []
    for i in range(L):
        if slots[i] < cap_per[i]:
            heapq.heappush(heap, (-(weights[i] * indexed_layers[i][slots[i]][1]), i))

    while remaining > 0 and heap:
        _, i = heapq.heappop(heap)
        slots[i] += 1
        remaining -= 1
        if slots[i] < cap_per[i]:
            heapq.heappush(heap, (-(weights[i] * indexed_layers[i][slots[i]][1]), i))

    total_val = sum(weights[i] * sum(v for _, v in indexed_layers[i][: slots[i]]) for i in range(L))
    ranked: list[tuple[int, int, float]] = [
        (i, eid, weights[i] * val)
        for i, row in enumerate(indexed_layers)
        for eid, val in row
    ]
    ranked.sort(key=lambda t: (-t[2], t[0], t[1]))
    return slots, total_val, ranked


def solve_moe_pin_concave_knapsack(
    expert_scores: Sequence[Sequence[float]],
    total_slots: int = DEFAULT_TOTAL_MOE_SLOTS,
    *,
    layer_weights: Sequence[float] | None = None,
    min_per_layer: int = 0,
    max_per_layer: int | None = None,
) -> tuple[list[int], float]:
    """Exact concave-knapsack donor->trough reallocation across L layers."""
    slots, total_val, _ = solve_moe_pin_ranked(
        expert_scores,
        total_slots=total_slots,
        layer_weights=layer_weights,
        min_per_layer=min_per_layer,
        max_per_layer=max_per_layer,
    )
    return slots, total_val


def run_tuning_session(
    layout: StateLayout,
    *,
    minutes: float = 15.0,
    candidates: Sequence[dict[str, Any]],
    evaluator: Callable[[dict[str, Any]], dict[str, Any]],
    lever: str = "runtime_flags",
) -> dict[str, Any]:
    layout.check_reboot_sentinel()
    layout.ensure_dirs()
    conn = open_state_db(layout.state_db)
    deadline = time.monotonic() + max(0.0, minutes * 60.0)
    completed = 0
    pruned = 0
    stopped_early = False

    try:
        already = {row[0] for row in conn.execute("SELECT params_json FROM trials WHERE lever = ?", (lever,))}
        for cand in candidates:
            if layout.is_stop_requested() or time.monotonic() >= deadline:
                stopped_early = True
                break
            pjson = json.dumps(cand, sort_keys=True)
            if pjson in already:
                continue
            guard_violations = validate_runtime_flags(cand)
            if "mtp_sidecar" in cand or "mtp_sidecar_sha256" in cand:
                guard_violations.extend(
                    validate_mtp_sidecar(
                        cand.get("mtp_sidecar"),
                        sha256=cand.get("mtp_sidecar_sha256"),
                    )
                )
            if guard_violations:
                pruned += 1
                conn.execute(
                    "INSERT INTO trials(lever, params_json, status, s_40_40_20, jpy_per_1m, reason, created_at) VALUES(?,?,?,?,?,?,?)",
                    (lever, pjson, "PRUNED", 0.0, 0.0, "p0_guardrail:" + "; ".join(guard_violations), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                )
                conn.commit()
                continue
            res = evaluator(cand)
            s = compute_s_40_40_20(res["ja_toks"], res["code_toks"], res["p16k_toks"])
            inv_violations = validate_rx7800xt_invariants(res)
            if inv_violations or s < FUTILITY_SCORE_THRESHOLD:
                status = "PRUNED"
                reason = ("invariant_breach:" + "; ".join(inv_violations)) if inv_violations else f"futility<{FUTILITY_SCORE_THRESHOLD}"
                pruned += 1
            else:
                status, reason = "COMPLETE", "ok"
                completed += 1
            jpy_per_1m = res.get("jpy_per_1m")
            if jpy_per_1m is None and res.get("ja_toks", 0.0) > 0 and (res.get("power_preset") or res.get("gpu_w") is not None):
                eff = compute_energy_efficiency(
                    float(res["ja_toks"]),
                    gpu_w=res.get("gpu_w"),
                    cpu_w=float(res.get("cpu_w", 20.0)),
                    power_preset=res.get("power_preset"),
                    jpy_per_kwh=float(res.get("jpy_per_kwh", DEFAULT_JPY_PER_KWH)),
                )
                jpy_per_1m = round(eff["jpy_per_1m_tok"], 3)
            conn.execute(
                "INSERT INTO trials(lever, params_json, status, s_40_40_20, jpy_per_1m, reason, created_at) VALUES(?,?,?,?,?,?,?)",
                (lever, pjson, status, s, float(jpy_per_1m or 0.0), reason, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
            )
            conn.commit()
    finally:
        conn.close()

    return {"completed": completed, "pruned": pruned, "stopped_early": stopped_early}


def promote_lever(
    layout: StateLayout,
    *,
    lever: str,
    new_lever_value: dict[str, Any],
    note: str = "",
    respect_hand_set: bool = True,
    model_name: str | None = None,
) -> dict[str, Any]:
    if lever not in VALID_LEVERS:
        raise OneLeverViolationError(f"Invalid lever {lever!r}; must be one of {VALID_LEVERS}")
    layout.check_reboot_sentinel()
    layout.ensure_dirs()
    profile = json.loads(layout.active_json.read_text(encoding="utf-8")) if layout.active_json.exists() else default_active_profile()

    if model_name is not None:
        guard_run_config_collision(profile, {"model_name": model_name}, layout.active_json)

    merged_lever, preserved_conflicts = merge_lever_preserving_hand_set(
        profile,
        lever=lever,
        new_lever_value=new_lever_value,
        respect_hand_set=respect_hand_set,
    )
    if lever == "runtime_flags":
        guard_violations = validate_runtime_flags(merged_lever)
        if guard_violations:
            raise GuardrailViolationError("Refusing to promote P0 guardrail violation: " + "; ".join(guard_violations))
    elif lever == "spec_stack" and ("mtp_sidecar" in merged_lever or "mtp_sidecar_sha256" in merged_lever):
        mtp_violations = validate_mtp_sidecar(
            merged_lever.get("mtp_sidecar"),
            sha256=merged_lever.get("mtp_sidecar_sha256"),
        )
        if mtp_violations:
            raise GuardrailViolationError("Refusing to promote MTP sidecar violation: " + "; ".join(mtp_violations))

    _atomic_write(layout.lkg_json, (json.dumps(profile, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    cur_v = int("".join(ch for ch in str(profile.get("version", "v000")) if ch.isdigit()) or "0")
    next_v = f"v{cur_v + 1:03d}"
    profile["version"] = next_v
    profile["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    profile["last_promoted_lever"] = lever
    if model_name is not None:
        profile["model_name"] = model_name
    profile["levers"][lever] = merged_lever

    raw = (json.dumps(profile, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write(layout.active_json, raw)
    sha = hashlib.sha256(raw).hexdigest()

    conn = open_state_db(layout.state_db)
    try:
        conn.execute("INSERT INTO promotions(version, lever, sha256, created_at) VALUES(?,?,?,?)", (next_v, lever, sha, profile["updated_at"]))
        conn.commit()
    finally:
        conn.close()

    row = f"| {profile['updated_at']} | `{next_v}` | `{lever}` | `{sha[:12]}` | {note} |\n"
    if not layout.ledger_path.exists():
        header = "# RX 7800 XT Measured Ledger\n\n| Timestamp | Version | Lever | SHA | Note |\n| :--- | :--- | :--- | :--- | :--- |\n"
        _atomic_write(layout.ledger_path, (header + row).encode("utf-8"))
    else:
        existing = layout.ledger_path.read_text(encoding="utf-8")
        _atomic_write(layout.ledger_path, (existing + row).encode("utf-8"))

    return {"version": next_v, "lever": lever, "sha256": sha, "preserved_hand_set": sorted(preserved_conflicts)}


def evaluate_bisect_health(*, sdma_mbs: float, t_mem_c: float, whea_errors: int, display_4101_errors: int, regression_detected: bool) -> int:
    if not (math.isfinite(sdma_mbs) and math.isfinite(t_mem_c)) or sdma_mbs < SDMA_MIN_MBS or t_mem_c >= TMEM_ABORT_C or whea_errors > 0 or display_4101_errors > 0:
        return BISECT_SKIP
    return BISECT_BAD if regression_detected else BISECT_GOOD



def sanitize_swift_round6_env(flags: Mapping[str, Any]) -> dict[str, str]:
    """Strip forbidden unset flags, omit disabled presence-only flags, and enforce HC_Q8=0/KV_FP8=0."""
    cleaned: dict[str, str] = {}
    for k in sorted(flags.keys()):
        v = flags[k]
        if k in SWIFT_FORBIDDEN_UNSET_FLAGS or v is None:
            continue
        sv = str(v).strip()
        if k in SWIFT_PRESENCE_ONLY_FLAGS:
            if not _is_truthy(sv):
                continue
            cleaned[k] = "1"
            continue
        cleaned[k] = sv
    cleaned["STRATA_HC_Q8"] = "0"
    cleaned["STRATA_KV_FP8"] = "0"
    return cleaned


def validate_swift_round6_flags(
    flags: Mapping[str, Any],
    *,
    cap_mib: int = SWIFT_DISPLAY_CAP_MIB,
) -> list[str]:
    """Validate Swift Q4Lite Round-5 + Round-6 dynamic env switches and safety invariants."""
    violations: list[str] = []
    if isinstance(cap_mib, bool) or cap_mib not in SWIFT_VALID_CAP_MIBS:
        violations.append(f"invalid_cap_mib={cap_mib!r} (expected {SWIFT_VALID_CAP_MIBS})")

    for key in sorted(SWIFT_FORBIDDEN_UNSET_FLAGS):
        val = flags.get(key)
        if val is not None and str(val).strip() != "":
            violations.append(f"{key}={val!r} must remain unset")

    if str(flags.get("STRATA_HC_Q8", "0")).strip() != "0":
        violations.append(f"STRATA_HC_Q8={flags.get('STRATA_HC_Q8')!r} must be '0'")
    if str(flags.get("STRATA_KV_FP8", "0")).strip() != "0":
        violations.append(f"STRATA_KV_FP8={flags.get('STRATA_KV_FP8')!r} must be '0'")

    if "STRATA_HIP_SAFE_CAP_MIB" in flags:
        try:
            env_cap = int(str(flags["STRATA_HIP_SAFE_CAP_MIB"]))
            if env_cap not in SWIFT_VALID_CAP_MIBS or (cap_mib in SWIFT_VALID_CAP_MIBS and env_cap > cap_mib):
                violations.append(f"STRATA_HIP_SAFE_CAP_MIB={env_cap} violates cap_mib={cap_mib}")
        except ValueError:
            violations.append(f"invalid STRATA_HIP_SAFE_CAP_MIB={flags['STRATA_HIP_SAFE_CAP_MIB']!r}")

    for po_key in sorted(SWIFT_PRESENCE_ONLY_FLAGS):
        if po_key in flags and not _is_truthy(flags[po_key]):
            violations.append(f"{po_key}={flags[po_key]!r} is presence-only and must be unset when disabled")

    if "STRATA_L2_PF_MIB" in flags:
        try:
            pf_mib = int(str(flags["STRATA_L2_PF_MIB"]))
            if pf_mib < 0 or pf_mib > SWIFT_MALL_SAFE_CAP_MIB:
                violations.append(f"STRATA_L2_PF_MIB={pf_mib} exceeds safe MALL cap {SWIFT_MALL_SAFE_CAP_MIB} MiB")
        except ValueError:
            violations.append(f"invalid STRATA_L2_PF_MIB={flags['STRATA_L2_PF_MIB']!r}")

    return violations


def validate_swift_round6_metrics(
    metrics: Mapping[str, Any],
    *,
    cap_mib: int = SWIFT_DISPLAY_CAP_MIB,
) -> list[str]:
    """Validate Swift Q4Lite Round-6 hard quality/memory acceptance gates (KLD<=0.006, Needle 3/3, 0-SSD, <=52 MiB MALL)."""
    violations: list[str] = []
    if isinstance(cap_mib, bool) or cap_mib not in SWIFT_VALID_CAP_MIBS:
        violations.append(f"invalid_cap_mib={cap_mib!r}")

    for key, val in sorted(metrics.items()):
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)) and not math.isfinite(float(val)):
            violations.append(f"{key}={val!r} is non-finite")

    raw_kld = metrics.get("kld_mean", metrics.get("kld"))
    if isinstance(raw_kld, bool) or not isinstance(raw_kld, (int, float)):
        violations.append(f"kld={raw_kld!r} missing or invalid")
    else:
        kld_val = float(raw_kld)
        if not math.isfinite(kld_val) or kld_val < 0.0 or kld_val > SWIFT_KLD_MAX:
            violations.append(f"kld={kld_val!r} violates [0.0, {SWIFT_KLD_MAX}]")

    n_pass = metrics.get("needle_passed")
    n_tot = metrics.get("needle_total")
    if (
        isinstance(n_pass, bool) or isinstance(n_tot, bool)
        or not isinstance(n_pass, int) or not isinstance(n_tot, int)
        or n_pass != SWIFT_NEEDLE_REQUIRED or n_tot != SWIFT_NEEDLE_REQUIRED
    ):
        violations.append(f"needle={n_pass}/{n_tot} != {SWIFT_NEEDLE_REQUIRED}/{SWIFT_NEEDLE_REQUIRED}")

    swap_kib = metrics.get("swap_used_kib", 0)
    swap_gib = metrics.get("swap_used_gib", 0.0)
    if isinstance(swap_kib, bool) or not isinstance(swap_kib, (int, float)) or not math.isfinite(float(swap_kib)) or float(swap_kib) != 0.0:
        violations.append(f"swap_used_kib={swap_kib!r} != 0 (0-SSD breach)")
    if isinstance(swap_gib, bool) or not isinstance(swap_gib, (int, float)) or not math.isfinite(float(swap_gib)) or float(swap_gib) != 0.0:
        violations.append(f"swap_used_gib={swap_gib!r} != 0.0 (0-SSD breach)")

    mall_mib = metrics.get("mall_mib", 0.0)
    if isinstance(mall_mib, bool) or not isinstance(mall_mib, (int, float)) or not math.isfinite(float(mall_mib)) or not (0.0 <= float(mall_mib) <= SWIFT_MALL_SAFE_CAP_MIB):
        violations.append(f"mall_mib={mall_mib!r} exceeds {SWIFT_MALL_SAFE_CAP_MIB}")

    vram_mib = metrics.get("vram_mib", 0.0)
    if isinstance(vram_mib, bool) or not isinstance(vram_mib, (int, float)) or not math.isfinite(float(vram_mib)) or float(vram_mib) < 0.0 or (cap_mib in SWIFT_VALID_CAP_MIBS and float(vram_mib) > float(cap_mib)):
        violations.append(f"vram_mib={vram_mib!r} exceeds cap_mib={cap_mib}")

    return violations


def generate_swift_round6_candidates(
    *,
    cap_mib: int = SWIFT_DISPLAY_CAP_MIB,
    mall_mib: int = SWIFT_MALL_SAFE_CAP_MIB,
    include_presence_only: bool = False,
) -> list[dict[str, Any]]:
    """Generate deterministic Swift Q4Lite Round-5 + Round-6 candidate env configs."""
    if isinstance(cap_mib, bool) or cap_mib not in SWIFT_VALID_CAP_MIBS:
        raise GuardrailViolationError(f"cap_mib must be in {SWIFT_VALID_CAP_MIBS}, got {cap_mib!r}")
    if isinstance(mall_mib, bool) or not isinstance(mall_mib, int) or not (0 <= mall_mib <= SWIFT_MALL_SAFE_CAP_MIB):
        raise GuardrailViolationError(f"mall_mib must be an int in [0, {SWIFT_MALL_SAFE_CAP_MIB}], got {mall_mib!r}")

    base: dict[str, Any] = {
        "HIP_VISIBLE_DEVICES": "0",
        "STRATA_HIP_SAFE_CAP_MIB": str(cap_mib),
        "STRATA_HC_Q8": "0",
        "STRATA_KV_FP8": "0",
        "STRATA_NATIVE_ROUTER_256": "1",
        "STRATA_HIP_GRAPH": "1",
        "STRATA_L2_PF": "2",
        "STRATA_L2_PF_MIB": str(mall_mib),
        "STRATA_SWIFT_MALL_COLD": "1",
        "STRATA_MTP_Q4_PACKED": "1",
        "STRATA_KV_HOT_RECENT": "8192",
        "STRATA_KV_HOT_SINK": "16",
    }

    arms: list[tuple[str, dict[str, str]]] = [
        (
            "swift_r6_baseline",
            {
                "STRATA_SWIFT_HIP_GRAPH_SHAPE_CACHE": "0",
                "STRATA_SWIFT_LM_HEAD_NT_STREAM": "0",
                "STRATA_SWIFT_DYNAMIC_SPEC_DEPTH": "0",
                "STRATA_SWIFT_TREE_SPEC": "0",
                "STRATA_SWIFT_RYZEN9700X_POOL_SPIN": "0",
                "STRATA_SWIFT_LEARNED_EXPERT_PLACEMENT": "0",
                "STRATA_SWIFT_PLE_PREDICTIVE_PREFETCH": "0",
                "STRATA_SWIFT_DYNAMIC_KV_DEMOTION": "0",
                "STRATA_SWIFT_KV_ROTATED_Q4": "0",
            },
        ),
        (
            "swift_r6_graph_lmhead_spin",
            {
                "STRATA_SWIFT_HIP_GRAPH_SHAPE_CACHE": "1",
                "STRATA_SWIFT_LM_HEAD_NT_STREAM": "1",
                "STRATA_SWIFT_DYNAMIC_SPEC_DEPTH": "1",
                "STRATA_SWIFT_TREE_SPEC": "0",
                "STRATA_SWIFT_RYZEN9700X_POOL_SPIN": "1",
                "STRATA_SWIFT_LEARNED_EXPERT_PLACEMENT": "1",
                "STRATA_SWIFT_PLE_PREDICTIVE_PREFETCH": "1",
                "STRATA_SWIFT_DYNAMIC_KV_DEMOTION": "0",
                "STRATA_SWIFT_KV_ROTATED_Q4": "0",
            },
        ),
        (
            "swift_r6_tree_spec_kv_rotq4",
            {
                "STRATA_SWIFT_HIP_GRAPH_SHAPE_CACHE": "1",
                "STRATA_SWIFT_LM_HEAD_NT_STREAM": "1",
                "STRATA_SWIFT_DYNAMIC_SPEC_DEPTH": "1",
                "STRATA_SWIFT_TREE_SPEC": "1",
                "STRATA_SWIFT_TREE_SPEC_WIDTH": "2",
                "STRATA_SWIFT_RYZEN9700X_POOL_SPIN": "1",
                "STRATA_SWIFT_LEARNED_EXPERT_PLACEMENT": "1",
                "STRATA_SWIFT_PLE_PREDICTIVE_PREFETCH": "1",
                "STRATA_SWIFT_DYNAMIC_KV_DEMOTION": "1",
                "STRATA_SWIFT_KV_ROTATED_Q4": "1",
            },
        ),
    ]
    if include_presence_only:
        arms.append((
            "swift_r6_presence_optin",
            {
                "STRATA_SWIFT_HIP_GRAPH_SHAPE_CACHE": "1",
                "STRATA_SWIFT_LM_HEAD_NT_STREAM": "1",
                "STRATA_RDNA_Q6K": "1",
                "STRATA_RDNA_KQ_ALL": "1",
            },
        ))

    out: list[dict[str, Any]] = []
    for name, overrides in arms:
        merged = dict(base)
        merged.update(overrides)
        env = sanitize_swift_round6_env(merged)
        violations = validate_swift_round6_flags(env, cap_mib=cap_mib)
        if violations:
            raise GuardrailViolationError("; ".join(violations))
        out.append({"candidate_id": name, "cap_mib": cap_mib, "mall_mib": mall_mib, "env": env})
    return out


def build_swift_round6_dry_run_plan(
    *,
    cap_mib: int = SWIFT_DISPLAY_CAP_MIB,
    mall_mib: int = SWIFT_MALL_SAFE_CAP_MIB,
    include_presence_only: bool = False,
) -> dict[str, Any]:
    """Build a pure deterministic dry-run plan for Swift Q4Lite Round-6 autotuning."""
    candidates = generate_swift_round6_candidates(
        cap_mib=cap_mib,
        mall_mib=mall_mib,
        include_presence_only=include_presence_only,
    )
    return {
        "schema_version": "swift-q4lite-r6-v1",
        "dry_run": True,
        "target_gpu": TARGET_GPU,
        "gfx": TARGET_GFX,
        "cap_mib": cap_mib,
        "mall_safe_cap_mib": SWIFT_MALL_SAFE_CAP_MIB,
        "gates": {
            "kld_max": SWIFT_KLD_MAX,
            "needle_required": f"{SWIFT_NEEDLE_REQUIRED}/{SWIFT_NEEDLE_REQUIRED}",
            "swap_used_kib": 0,
            "mall_max_mib": SWIFT_MALL_SAFE_CAP_MIB,
            "vram_cap_mib": cap_mib,
            "required_env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
            "forbidden_unset_env": sorted(SWIFT_FORBIDDEN_UNSET_FLAGS),
            "presence_only_env": sorted(SWIFT_PRESENCE_ONLY_FLAGS),
        },
        "candidates": candidates,
    }

def _default_dry_run_candidates(lever: str) -> list[dict[str, Any]]:
    if lever == "moe_pin":
        return [{"moe_pin_slots": DEFAULT_TOTAL_MOE_SLOTS}]
    if lever == "spec_stack":
        return [{
            "mtp_depth": 4,
            "spec_min_p": 0.5,
            "draft_vocab_size": 49152,
            "mtp_sidecar": MTP_SIDECAR_FILENAME,
            "mtp_sidecar_sha256": MTP_SIDECAR_DEC7_SHA256,
        }]
    return [{
        "STRATA_HC_Q8": "0",
        "STRATA_HIP_GRAPH": "0",
        "STRATA_HIP_VMM": "0",
        "STRATA_VERIFY_ASYNC_LAUNCH": "0",
        "PAL_DISABLE_SDMA": "1",
        "STRATA_NO_QWEN4_MEMORY_GUARD": "1",
        "STRATA_PLE_RAM_NOPIN": "1",
    }]


def _dry_run_evaluator(_cand: dict[str, Any]) -> dict[str, Any]:
    eff = compute_energy_efficiency(BASELINE_JA_TOKS, power_preset="210w", jpy_per_kwh=DEFAULT_JPY_PER_KWH)
    return {
        "ja_toks": BASELINE_JA_TOKS,
        "code_toks": BASELINE_CODE_TOKS,
        "p16k_toks": BASELINE_P16K_TOKS,
        "vram_mib": 14100.0,
        "ram_mib": 21500.0,
        "shared_vram_mib": 0.0,
        "pagefile_bytes": 0,
        "io_read_bytes": 0,
        "kld_baseline": "base_w9",
        "kld_mean": 0.0,
        "sdma_mbs": 8200.0,
        "tok_per_kwh": round(eff["tok_per_kwh"], 2),
        "jpy_per_1m": round(eff["jpy_per_1m_tok"], 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="strata_tune.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--minutes", type=float, default=15.0)
    p_run.add_argument("--state-dir", type=Path, default=_default_state_dir())
    p_run.add_argument("--ledger", type=Path, default=Path("docs/RX7800XT_MEASURED_LEDGER.md"))
    p_run.add_argument("--profile", type=Path, default=None)
    p_run.add_argument("--state-db", type=Path, default=None)
    p_run.add_argument("--stop-flag", type=Path, default=None)
    p_run.add_argument("--lever", choices=VALID_LEVERS, default="runtime_flags")
    p_run.add_argument("--power-preset", choices=tuple(POWER_PRESETS.keys()), default="210w")
    p_run.add_argument("--dry-run", action="store_true")

    p_pro = sub.add_parser("promote")
    p_pro.add_argument("--lever", choices=VALID_LEVERS, required=True)
    p_pro.add_argument("--state-dir", type=Path, default=_default_state_dir())
    p_pro.add_argument("--ledger", type=Path, default=Path("docs/RX7800XT_MEASURED_LEDGER.md"))
    p_pro.add_argument("--payload-json", required=True)

    p_bi = sub.add_parser("bisect")
    p_bi.add_argument("--sdma-mbs", type=float, default=8000.0)
    p_bi.add_argument("--t-mem-c", type=float, default=78.0)
    p_bi.add_argument("--whea", type=int, default=0)
    p_bi.add_argument("--display-4101", type=int, default=0)
    p_bi.add_argument("--regressed", action="store_true")

    p_sw = sub.add_parser("swift-plan", help="Emit deterministic Swift Q4Lite Round-6 dry-run plan")
    p_sw.add_argument("--cap-mib", type=int, choices=SWIFT_VALID_CAP_MIBS, default=SWIFT_DISPLAY_CAP_MIB)
    p_sw.add_argument("--mall-mib", type=int, default=SWIFT_MALL_SAFE_CAP_MIB)
    p_sw.add_argument("--dry-run", action="store_true", default=True)

    args = parser.parse_args(argv)
    if args.cmd == "swift-plan":
        plan = build_swift_round6_dry_run_plan(cap_mib=args.cap_mib, mall_mib=args.mall_mib)
        print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.cmd == "bisect":
        return evaluate_bisect_health(sdma_mbs=args.sdma_mbs, t_mem_c=args.t_mem_c, whea_errors=args.whea, display_4101_errors=args.display_4101, regression_detected=args.regressed)
    if args.cmd == "promote":
        layout = StateLayout(args.state_dir, args.ledger)
        res = promote_lever(layout, lever=args.lever, new_lever_value=json.loads(args.payload_json))
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "run":
        state_dir = args.state_db.parent if args.state_db is not None else args.state_dir
        layout = StateLayout(
            state_dir=state_dir,
            ledger_path=args.ledger,
            active_override=args.profile,
            state_db_override=args.state_db,
            stop_flag_override=args.stop_flag,
        )
        res = run_tuning_session(
            layout,
            minutes=args.minutes,
            candidates=_default_dry_run_candidates(args.lever),
            evaluator=_dry_run_evaluator,
            lever=args.lever,
        )
        print(json.dumps({"lever": args.lever, "power_preset": args.power_preset, "jpy_per_kwh": DEFAULT_JPY_PER_KWH, "dry_run": args.dry_run, **res}, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
