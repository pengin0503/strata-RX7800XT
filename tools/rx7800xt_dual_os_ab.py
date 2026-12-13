#!/usr/bin/env python3
"""Dual-OS First-Boot Automated A/B & 1-Flag-Per-PR Gate Runner (R34-T2).

Dual-OS extension of `tools/rx7800xt_first_boot_ab.py` for AMD Radeon RX 7800 XT
(gfx1101, 16 GiB VRAM, 32 GB DDR5 0-SSD, PPT 212W, 31.0 JPY/kWh) targeting
`pengin0503/Strata`.

Strictly separated OS numeric profiles (never unified):
  - `win11_wddm`:
      VRAM cap 14,848 MiB (14.50 GiB), RAM soft 24.50 GiB / hard 25.50 GiB,
      STRATA_HIP_GRAPH=1 HARD ROLLBACK, TDR == 0, PowerShell 7 (--telemetry-hwinfo).
  - `linux_rocm_display`:
      VRAM cap 15,360 MiB (15.00 GiB), RAM soft 25.50 GiB / hard 26.50 GiB,
      STRATA_HIP_GRAPH=1 opt-in allowed, Bash (--telemetry-sysfs, ROCR_VISIBLE_DEVICES).
  - `linux_rocm_headless`:
      VRAM cap 15,872 MiB (15.50 GiB), RAM soft 25.50 GiB / hard 26.50 GiB,
      STRATA_HIP_GRAPH=1 opt-in allowed, Bash (--telemetry-sysfs, ROCR_VISIBLE_DEVICES).

Pure Python 3 standard library only; 100% hardware-free testable.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "2.0.0"
TASK_ID = "R34-T2"
TASK_DATE = "2026-12-09"

# Hardware Constants (AMD Radeon RX 7800 XT / gfx1101)
GPU_NAME = "AMD Radeon RX 7800 XT"
GPU_ARCH = "gfx1101"
VRAM_TOTAL_GIB = 16.0
RAM_TOTAL_GB = 32
ELECTRICITY_RATE_JPY_PER_KWH = 31.0

# OS Profile Identifiers
OS_AUTO = "auto"
PROFILE_WIN11_WDDM = "win11_wddm"
PROFILE_LINUX_ROCM_DISPLAY = "linux_rocm_display"
PROFILE_LINUX_ROCM_HEADLESS = "linux_rocm_headless"

SUPPORTED_OS_PROFILES: Tuple[str, ...] = (
    PROFILE_WIN11_WDDM,
    PROFILE_LINUX_ROCM_DISPLAY,
    PROFILE_LINUX_ROCM_HEADLESS,
)
LINUX_OS_PROFILES: Tuple[str, ...] = (
    PROFILE_LINUX_ROCM_DISPLAY,
    PROFILE_LINUX_ROCM_HEADLESS,
)
CLI_OS_CHOICES: Tuple[str, ...] = (OS_AUTO, *SUPPORTED_OS_PROFILES)

# All-OS Common Hard Gate Thresholds
GOLD_KLD_MAX = 0.001
GOLD_KLD_P999_MAX = 0.15
GOLD_TOP1_MIN = 0.995
VGPR_COUNT_MAX = 120
VGPR_SPILL_MAX = 0
PAGEFILE_MAX_MIB = 0.0
SWAP_USED_MAX_MIB = 0.0
IO_READ_MAX_MIB = 0.0
T_MEM_MAX_C = 84.0
AVG_POWER_MAX_W = 212.0
TDR_COUNT_MAX = 0

# Verdict Thresholds
DEFAULT_PROMOTE_MIN_GAIN_PCT = 0.5
DEFAULT_ROLLBACK_REGRESSION_PCT = -1.0
DEFAULT_TURNS_PER_TASK = 20
DEFAULT_TOKENS_PER_TURN = 512

# Verdict Strings
VERDICT_PROMOTE = "PROMOTE"
VERDICT_HOLD = "HOLD"
VERDICT_ROLLBACK = "ROLLBACK"

# Phase-2 Ladder Tiers (strictly ordered)
TIER_FOUNDATION_ZERO_KLD = "FOUNDATION_ZERO_KLD"
TIER_MALL_SPEC = "MALL_SPEC"
TIER_KV_QUANT = "KV_QUANT"
TIER_RUNTIME_OPTIN = "RUNTIME_OPTIN"
TIER_LINUX_ROCM_OPTIN = "LINUX_ROCM_OPTIN"

TIER_ORDER: Tuple[str, ...] = (
    TIER_FOUNDATION_ZERO_KLD,
    TIER_MALL_SPEC,
    TIER_KV_QUANT,
    TIER_RUNTIME_OPTIN,
    TIER_LINUX_ROCM_OPTIN,
)
TIER_RANK: Dict[str, int] = {tier: idx for idx, tier in enumerate(TIER_ORDER)}

# All-OS Forbidden Flags
COMMON_FORBIDDEN_ENABLED_FLAGS: Tuple[str, ...] = (
    "STRATA_KV_FP8",
    "STRATA_HC_Q8",
)
COMMON_FORBIDDEN_SET_FLAGS: Tuple[str, ...] = (
    "STRATA_DRIVE_TEMP",
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
)

# Truthy values for env flags
_TRUTHY_VALUES = {"1", "true", "yes", "on", "enable", "enabled"}


@dataclass(frozen=True)
class OSProfile:
    """Strictly separated OS-specific numeric & command profile (no cross-OS merging)."""

    profile_id: str
    os_family: str  # "windows" or "linux"
    display_name: str
    shell: str  # "pwsh" or "bash"
    vram_cap_mib: int
    vram_cap_gib: float
    ram_soft_cap_gib: float
    ram_hard_cap_gib: float
    hip_graph_allowed: bool
    enforce_tdr: bool
    repo_root: str
    bench_exe: str
    model_path: str
    telemetry_flag: str
    rocr_visible_devices: Optional[str] = None
    os_forbidden_enabled_flags: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        out["os_forbidden_enabled_flags"] = list(self.os_forbidden_enabled_flags)
        return out


OS_PROFILES: Dict[str, OSProfile] = {
    PROFILE_WIN11_WDDM: OSProfile(
        profile_id=PROFILE_WIN11_WDDM,
        os_family="windows",
        display_name="Windows 11 WDDM (RX 7800 XT gfx1101)",
        shell="pwsh",
        vram_cap_mib=14848,
        vram_cap_gib=14.50,
        ram_soft_cap_gib=24.50,
        ram_hard_cap_gib=25.50,
        hip_graph_allowed=False,
        enforce_tdr=True,
        repo_root=r"K:\Strata",
        bench_exe=r".\build\bin\strata-bench.exe",
        model_path=r"K:\Models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf",
        telemetry_flag="--telemetry-hwinfo",
        rocr_visible_devices=None,
        os_forbidden_enabled_flags=("STRATA_HIP_GRAPH",),
    ),
    PROFILE_LINUX_ROCM_DISPLAY: OSProfile(
        profile_id=PROFILE_LINUX_ROCM_DISPLAY,
        os_family="linux",
        display_name="Ubuntu 24.04.5 LTS + ROCm 10.2 Display-Attached (RX 7800 XT gfx1101)",
        shell="bash",
        vram_cap_mib=15360,
        vram_cap_gib=15.00,
        ram_soft_cap_gib=25.50,
        ram_hard_cap_gib=26.50,
        hip_graph_allowed=True,
        enforce_tdr=False,
        repo_root="~/Strata",
        bench_exe="./build/bin/strata-bench",
        model_path="/mnt/win_k/Models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf",
        telemetry_flag="--telemetry-sysfs",
        rocr_visible_devices="0",
        os_forbidden_enabled_flags=(),
    ),
    PROFILE_LINUX_ROCM_HEADLESS: OSProfile(
        profile_id=PROFILE_LINUX_ROCM_HEADLESS,
        os_family="linux",
        display_name="Ubuntu 24.04.5 LTS + ROCm 10.2 Headless Compute (RX 7800 XT gfx1101)",
        shell="bash",
        vram_cap_mib=15872,
        vram_cap_gib=15.50,
        ram_soft_cap_gib=25.50,
        ram_hard_cap_gib=26.50,
        hip_graph_allowed=True,
        enforce_tdr=False,
        repo_root="~/Strata",
        bench_exe="./build/bin/strata-bench",
        model_path="/mnt/win_k/Models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf",
        telemetry_flag="--telemetry-sysfs",
        rocr_visible_devices="0",
        os_forbidden_enabled_flags=(),
    ),
}


def validate_os_profiles(
    profiles: Mapping[str, OSProfile] = OS_PROFILES,
) -> Tuple[bool, List[str]]:
    """Verify strict separation of OS numeric profiles (no unified/shared caps)."""
    errors: List[str] = []
    for required_id in SUPPORTED_OS_PROFILES:
        if required_id not in profiles:
            errors.append(f"Missing required OS profile: {required_id}.")
    if errors:
        return (False, errors)

    win = profiles[PROFILE_WIN11_WDDM]
    ldisp = profiles[PROFILE_LINUX_ROCM_DISPLAY]
    lhead = profiles[PROFILE_LINUX_ROCM_HEADLESS]

    # Exact VRAM caps (strictly distinct)
    if win.vram_cap_mib != 14848 or win.vram_cap_gib != 14.50:
        errors.append("win11_wddm VRAM cap must be 14,848 MiB (14.50 GiB).")
    if ldisp.vram_cap_mib != 15360 or ldisp.vram_cap_gib != 15.00:
        errors.append("linux_rocm_display VRAM cap must be 15,360 MiB (15.00 GiB).")
    if lhead.vram_cap_mib != 15872 or lhead.vram_cap_gib != 15.50:
        errors.append("linux_rocm_headless VRAM cap must be 15,872 MiB (15.50 GiB).")
    if not (win.vram_cap_mib < ldisp.vram_cap_mib < lhead.vram_cap_mib):
        errors.append("OS VRAM caps must be strictly separated: win11 < linux_display < linux_headless.")

    # Exact RAM caps (Windows vs Linux separated)
    if (win.ram_soft_cap_gib, win.ram_hard_cap_gib) != (24.50, 25.50):
        errors.append("win11_wddm RAM caps must be 24.50 GiB soft / 25.50 GiB hard.")
    for lp in (ldisp, lhead):
        if (lp.ram_soft_cap_gib, lp.ram_hard_cap_gib) != (25.50, 26.50):
            errors.append(f"{lp.profile_id} RAM caps must be 25.50 GiB soft / 26.50 GiB hard.")

    # HIP Graph policy separation
    if win.hip_graph_allowed or "STRATA_HIP_GRAPH" not in win.os_forbidden_enabled_flags:
        errors.append("win11_wddm must forbid STRATA_HIP_GRAPH=1.")
    for lp in (ldisp, lhead):
        if not lp.hip_graph_allowed or "STRATA_HIP_GRAPH" in lp.os_forbidden_enabled_flags:
            errors.append(f"{lp.profile_id} must allow STRATA_HIP_GRAPH=1 as opt-in.")

    # TDR & shell & telemetry checks
    if not win.enforce_tdr or win.shell != "pwsh" or win.telemetry_flag != "--telemetry-hwinfo":
        errors.append("win11_wddm must enforce TDR, use pwsh, and emit --telemetry-hwinfo.")
    for lp in (ldisp, lhead):
        if lp.enforce_tdr or lp.shell != "bash" or lp.telemetry_flag != "--telemetry-sysfs":
            errors.append(f"{lp.profile_id} must use bash, --telemetry-sysfs, and disable WDDM TDR.")
        if lp.rocr_visible_devices is None:
            errors.append(f"{lp.profile_id} must pin ROCR_VISIBLE_DEVICES for gfx1101.")

    return (len(errors) == 0, errors)


def _probe_linux_drm_connected(drm_root: Path = Path("/sys/class/drm")) -> Optional[bool]:
    """Return True if any DRM connector reports 'connected', False if none, None if unreadable."""
    if not drm_root.exists():
        return None
    try:
        status_files = sorted(drm_root.glob("card*-*/status"))
    except OSError:
        return None
    if not status_files:
        return None
    for status_file in status_files:
        try:
            text = status_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
        except OSError:
            continue
        if text == "connected":
            return True
    return False


def detect_os_profile(
    *,
    platform_system: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    display_attached: Optional[bool] = None,
    drm_root: Optional[Path] = None,
) -> OSProfile:
    """Auto-detect the active OS profile without merging numeric limits.

    Detection order:
      1. Windows (`platform.system()` starting with 'win') -> `win11_wddm`
      2. Linux:
         - If `display_attached` is explicitly provided, honor it directly.
         - Else check `DISPLAY` / `WAYLAND_DISPLAY` / `XDG_SESSION_TYPE` in env.
         - Else inspect `/sys/class/drm/card*-*/status` when readable.
         - Display detected -> `linux_rocm_display`; otherwise -> `linux_rocm_headless`.
      3. Other POSIX/fallback -> `linux_rocm_headless`.
    """
    sys_name = (platform_system if platform_system is not None else platform.system()).strip().lower()
    if sys_name.startswith("win") or sys_name in {"cygwin", "msys"}:
        return OS_PROFILES[PROFILE_WIN11_WDDM]

    env_map: Mapping[str, str] = env if env is not None else os.environ
    if display_attached is not None:
        has_display = bool(display_attached)
    else:
        has_env_display = bool(
            str(env_map.get("DISPLAY", "")).strip()
            or str(env_map.get("WAYLAND_DISPLAY", "")).strip()
            or str(env_map.get("XDG_SESSION_TYPE", "")).strip().lower() in {"x11", "wayland"}
        )
        if has_env_display:
            has_display = True
        else:
            drm_probe = _probe_linux_drm_connected(drm_root or Path("/sys/class/drm"))
            has_display = bool(drm_probe) if drm_probe is not None else False

    if has_display:
        return OS_PROFILES[PROFILE_LINUX_ROCM_DISPLAY]
    return OS_PROFILES[PROFILE_LINUX_ROCM_HEADLESS]


def resolve_os_profile(
    os_arg: str = OS_AUTO,
    *,
    platform_system: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    display_attached: Optional[bool] = None,
    drm_root: Optional[Path] = None,
) -> OSProfile:
    """Resolve an explicit OS profile ID or 'auto' into a concrete OSProfile."""
    key = str(os_arg).strip().lower()
    if key == OS_AUTO:
        return detect_os_profile(
            platform_system=platform_system,
            env=env,
            display_attached=display_attached,
            drm_root=drm_root,
        )
    if key not in OS_PROFILES:
        raise ValueError(
            f"Unsupported OS profile '{os_arg}'. Expected one of: {', '.join(CLI_OS_CHOICES)}."
        )
    return OS_PROFILES[key]


@dataclass(frozen=True)
class LadderStep:
    """Single step in the Phase-2 1-flag-per-PR activation ladder."""

    step_index: int
    flag_id: str
    env_var: str
    round_id: str
    layer: str  # "hip", "runtime_optin", or "linux_optin"
    tier: str
    expected_delta_kld: float
    supported_os: Tuple[str, ...] = SUPPORTED_OS_PROFILES
    mutex_group: Optional[str] = None
    description: str = ""

    def is_supported_on(self, profile_id: str) -> bool:
        return profile_id in self.supported_os

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        out["supported_os"] = list(self.supported_os)
        return out


def _build_phase2_ladder() -> Tuple[LadderStep, ...]:
    """Build the canonical Dual-OS Phase-2 1-flag-per-PR activation ladder.

    Ordering invariant:
      1. FOUNDATION_ZERO_KLD (delta_kld == 0.0) first
      2. MALL_SPEC (MALL residency & speculative decoding) second
      3. KV_QUANT (KV cache quantization, mutually exclusive codecs) third
      4. RUNTIME_OPTIN (Python/Node opt-in flags) fourth
      5. LINUX_ROCM_OPTIN (Linux ROCm-only opt-in flags such as STRATA_HIP_GRAPH) last

    Contains:
      - 16 HIP prototypes: R31 (9) + R32 (2) + R33 (4) + R34 Linux KFD Fastpath (1)
      - 2 Runtime Opt-in flags (R33)
      - 1 Linux-only STRATA_HIP_GRAPH opt-in flag (excluded/forbidden on Windows)
    """
    raw_specs: List[Dict[str, Any]] = [
        # --- Tier 1: FOUNDATION_ZERO_KLD (delta_kld == 0.0) ---
        {
            "flag_id": "W32_SWIZZLE_LDS_GEMV",
            "env_var": "STRATA_W32_SWIZZLE_LDS_GEMV",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "Wave32 bank-conflict-free LDS swizzled GEMV microkernel.",
        },
        {
            "flag_id": "W32_DPP_RMSNORM_FUSED",
            "env_var": "STRATA_W32_DPP_RMSNORM_FUSED",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "Wave32 DPP reduction fused RMSNorm kernel.",
        },
        {
            "flag_id": "W32_SUBWARP_MOE_ROUTER",
            "env_var": "STRATA_W32_SUBWARP_MOE_ROUTER",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "Wave32 sub-warp top-k MoE router dispatch without LDS stalls.",
        },
        {
            "flag_id": "W32_ASYNC_WEIGHT_PREFETCH",
            "env_var": "STRATA_W32_ASYNC_WEIGHT_PREFETCH",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "Double-buffered global-to-VGPR weight prefetch for gfx1101.",
        },
        {
            "flag_id": "GDN_RECURRENCE_MMA_W32",
            "env_var": "STRATA_GDN_RECURRENCE_MMA_W32",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "Wave32 WMMA-assisted GDN linear recurrence update.",
        },
        {
            "flag_id": "W32_PLE_ZERO_COPY_STREAM",
            "env_var": "STRATA_W32_PLE_ZERO_COPY_STREAM",
            "round_id": "R32",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "Pinned DDR5 PLE zero-copy streaming with strict 0-SSD.",
        },
        {
            "flag_id": "W32_FUSED_GATE_PREFETCH",
            "env_var": "STRATA_W32_FUSED_GATE_PREFETCH",
            "round_id": "R33",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "Wave32 fused SiLU gate-up projection with next-tile prefetch.",
        },
        {
            "flag_id": "ZRGDN_RADIX_STATETIER",
            "env_var": "STRATA_ZRGDN_RADIX_STATETIER",
            "round_id": "R33",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "Zero-redundancy GDN radix prefix state tiering across VRAM/RAM.",
        },
        {
            "flag_id": "LINUX_KFD_FASTPATH",
            "env_var": "STRATA_LINUX_KFD_FASTPATH",
            "round_id": "R34",
            "layer": "hip",
            "tier": TIER_FOUNDATION_ZERO_KLD,
            "expected_delta_kld": 0.0,
            "supported_os": LINUX_OS_PROFILES,
            "description": "Linux ROCm 10.2 native KFD doorbell & SDMA zero-WDDM fastpath (gfx1101).",
        },
        # --- Tier 2: MALL_SPEC (MALL residency & speculative decoding) ---
        {
            "flag_id": "MALL_PINNED_HOT_EXPERTS",
            "env_var": "STRATA_MALL_PINNED_HOT_EXPERTS",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_MALL_SPEC,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "64 MiB MALL residency pinning for hot MoE experts.",
        },
        {
            "flag_id": "MALL_SPEC_DRAFT_TREE",
            "env_var": "STRATA_MALL_SPEC_DRAFT_TREE",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_MALL_SPEC,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "MALL-resident speculative draft tree verification kernel.",
        },
        {
            "flag_id": "MALL_QSA_PHOTON_INDEX",
            "env_var": "STRATA_MALL_QSA_PHOTON_INDEX",
            "round_id": "R32",
            "layer": "hip",
            "tier": TIER_MALL_SPEC,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "MALL-cached QSA Photon int8 sparse attention indexer.",
        },
        {
            "flag_id": "MRCS_COUPLED_SPEC",
            "env_var": "STRATA_MRCS_COUPLED_SPEC",
            "round_id": "R33",
            "layer": "hip",
            "tier": TIER_MALL_SPEC,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "MALL-resident coupled speculative decode and target verification.",
        },
        # --- Tier 3: KV_QUANT (KV cache quantization, mutually exclusive codecs) ---
        {
            "flag_id": "OCTAVE_K3V4",
            "env_var": "STRATA_OCTAVE_K3V4",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_KV_QUANT,
            "expected_delta_kld": 0.0006,
            "supported_os": SUPPORTED_OS_PROFILES,
            "mutex_group": "kv_quant_codec",
            "description": "Octave K3/V4 asymmetric KV cache quantization kernel.",
        },
        {
            "flag_id": "TURBOQUANT_POLAR_QJL",
            "env_var": "STRATA_TURBOQUANT_POLAR_QJL",
            "round_id": "R31",
            "layer": "hip",
            "tier": TIER_KV_QUANT,
            "expected_delta_kld": 0.0005,
            "supported_os": SUPPORTED_OS_PROFILES,
            "mutex_group": "kv_quant_codec",
            "description": "TurboQuant Polar + QJL residual KV cache quantization kernel.",
        },
        {
            "flag_id": "SBKV_SPECTRAL_TURBO",
            "env_var": "STRATA_SBKV_SPECTRAL_TURBO",
            "round_id": "R33",
            "layer": "hip",
            "tier": TIER_KV_QUANT,
            "expected_delta_kld": 0.0004,
            "supported_os": SUPPORTED_OS_PROFILES,
            "mutex_group": "kv_quant_codec",
            "description": "Spectral-basis KV turbo compression with bounded KLD.",
        },
        # --- Tier 4: RUNTIME_OPTIN (Python / Node opt-in flags) ---
        {
            "flag_id": "STRATA_THINKING_BUDGET_V2",
            "env_var": "STRATA_THINKING_BUDGET_V2",
            "round_id": "R33",
            "layer": "runtime_optin",
            "tier": TIER_RUNTIME_OPTIN,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "Adaptive thinking-token budget controller v2 (Python/Node).",
        },
        {
            "flag_id": "STRATA_EG_STCS",
            "env_var": "STRATA_EG_STCS",
            "round_id": "R33",
            "layer": "runtime_optin",
            "tier": TIER_RUNTIME_OPTIN,
            "expected_delta_kld": 0.0,
            "supported_os": SUPPORTED_OS_PROFILES,
            "description": "Entropy-guided speculative token commitment scheduler (Python/Node).",
        },
        # --- Tier 5: LINUX_ROCM_OPTIN (Linux ROCm-only opt-in; forbidden on Win11 WDDM) ---
        {
            "flag_id": "STRATA_HIP_GRAPH",
            "env_var": "STRATA_HIP_GRAPH",
            "round_id": "R34",
            "layer": "linux_optin",
            "tier": TIER_LINUX_ROCM_OPTIN,
            "expected_delta_kld": 0.0,
            "supported_os": LINUX_OS_PROFILES,
            "description": "HIP Graph decode capture/replay (opt-in on Linux ROCm; HARD ROLLBACK on Win11 WDDM).",
        },
    ]

    steps: List[LadderStep] = []
    for idx, spec in enumerate(raw_specs, start=1):
        steps.append(
            LadderStep(
                step_index=idx,
                flag_id=spec["flag_id"],
                env_var=spec["env_var"],
                round_id=spec["round_id"],
                layer=spec["layer"],
                tier=spec["tier"],
                expected_delta_kld=float(spec["expected_delta_kld"]),
                supported_os=tuple(spec["supported_os"]),
                mutex_group=spec.get("mutex_group"),
                description=spec.get("description", ""),
            )
        )
    return tuple(steps)


PHASE2_LADDER: Tuple[LadderStep, ...] = _build_phase2_ladder()
STEP_BY_FLAG: Dict[str, LadderStep] = {}
for _step in PHASE2_LADDER:
    STEP_BY_FLAG[_step.flag_id] = _step
    STEP_BY_FLAG[_step.env_var] = _step


def get_ladder_for_os(profile_id: str) -> Tuple[LadderStep, ...]:
    """Return the ordered Phase-2 ladder steps permitted on the given OS profile."""
    if profile_id not in OS_PROFILES:
        raise ValueError(f"Unknown OS profile: {profile_id}")
    return tuple(step for step in PHASE2_LADDER if step.is_supported_on(profile_id))


def get_excluded_steps_for_os(profile_id: str) -> Tuple[LadderStep, ...]:
    """Return master ladder steps excluded on the given OS profile."""
    if profile_id not in OS_PROFILES:
        raise ValueError(f"Unknown OS profile: {profile_id}")
    return tuple(step for step in PHASE2_LADDER if not step.is_supported_on(profile_id))


@dataclass(frozen=True)
class RunMetrics:
    """Measured or simulated telemetry from a single A/B run on RX 7800 XT."""

    effective_answer_tok_s: float
    avg_power_w: float
    kld: float = 0.0
    kld_p99_9: float = 0.0
    top1: float = 1.0
    vgpr_count: int = 96
    vgpr_spill_count: int = 0
    vram_mib: float = 14100.0
    ram_gib: float = 19.5
    pagefile_mib: float = 0.0
    swap_used_mib: float = 0.0
    io_read_mib: float = 0.0
    t_mem_c: float = 76.0
    tdr_count: int = 0
    active_flags: Tuple[str, ...] = field(default_factory=tuple)
    env_vars: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunMetrics":
        raw_flags = data.get("active_flags") or ()
        if isinstance(raw_flags, str):
            active_flags = (raw_flags,)
        else:
            active_flags = tuple(str(f) for f in raw_flags)
        raw_env = data.get("env_vars", {})
        env_vars = (
            {str(k): str(v) for k, v in raw_env.items()}
            if isinstance(raw_env, Mapping)
            else {}
        )
        return cls(
            effective_answer_tok_s=float(data["effective_answer_tok_s"]),
            avg_power_w=float(data["avg_power_w"]),
            kld=float(data.get("kld", 0.0)),
            kld_p99_9=float(data.get("kld_p99_9", 0.0)),
            top1=float(data.get("top1", 1.0)),
            vgpr_count=int(data.get("vgpr_count", 96)),
            vgpr_spill_count=int(data.get("vgpr_spill_count", 0)),
            vram_mib=float(data.get("vram_mib", 14100.0)),
            ram_gib=float(data.get("ram_gib", 19.5)),
            pagefile_mib=float(data.get("pagefile_mib", 0.0)),
            swap_used_mib=float(data.get("swap_used_mib", 0.0)),
            io_read_mib=float(data.get("io_read_mib", 0.0)),
            t_mem_c=float(data.get("t_mem_c", 76.0)),
            tdr_count=int(data.get("tdr_count", 0)),
            active_flags=active_flags,
            env_vars=env_vars,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        out["active_flags"] = list(self.active_flags)
        return out


@dataclass(frozen=True)
class GateViolation:
    """Structured record for a hard or soft gate violation."""

    code: str
    severity: str  # "HARD" or "SOFT"
    message: str
    observed: Any = None
    limit: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class EconomicsReport:
    """Throughput, efficiency (tok/s/W), and electricity cost (JPY/20-turn task)."""

    turns_per_task: int
    tokens_per_turn: int
    electricity_rate_jpy_per_kwh: float
    effective_answer_tok_s_baseline: float
    effective_answer_tok_s_candidate: float
    effective_answer_tok_s_delta: float
    effective_answer_tok_s_delta_pct: float
    tok_per_s_per_w_baseline: float
    tok_per_s_per_w_candidate: float
    tok_per_s_per_w_delta: float
    tok_per_s_per_w_delta_pct: float
    jpy_per_20_turn_task_baseline: float
    jpy_per_20_turn_task_candidate: float
    jpy_per_20_turn_task_delta: float

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ABVerdictReport:
    """Composite Dual-OS A/B gate verdict for a candidate run vs Base_W9 baseline."""

    os_profile: str
    flag_id: str
    verdict: str
    hard_violations: Tuple[GateViolation, ...]
    soft_violations: Tuple[GateViolation, ...]
    economics: EconomicsReport
    baseline: RunMetrics
    candidate: RunMetrics
    commands: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "os_profile": self.os_profile,
            "flag_id": self.flag_id,
            "verdict": self.verdict,
            "hard_violations": [v.to_dict() for v in self.hard_violations],
            "soft_violations": [v.to_dict() for v in self.soft_violations],
            "economics": self.economics.to_dict(),
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "commands": dict(self.commands),
        }


def is_flag_enabled(value: Any) -> bool:
    """Return True if an environment flag value represents an enabled state."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUTHY_VALUES


def collect_active_flag_ids(
    active_flags: Iterable[str],
    env_vars: Mapping[str, str],
) -> List[str]:
    """Normalize active flag identifiers from both active_flags and env_vars."""
    seen: List[str] = []

    def _add(flag_name: str) -> None:
        step = STEP_BY_FLAG.get(flag_name)
        canonical = step.flag_id if step is not None else flag_name
        if canonical not in seen:
            seen.append(canonical)

    for flag in active_flags:
        cleaned = str(flag).strip()
        if cleaned:
            _add(cleaned)

    for key, val in env_vars.items():
        if is_flag_enabled(val):
            cleaned_key = str(key).strip()
            if cleaned_key in STEP_BY_FLAG:
                _add(cleaned_key)

    return seen


def check_forbidden_flags(
    env_vars: Mapping[str, str],
    active_flags: Iterable[str] = (),
    *,
    profile: OSProfile,
) -> List[GateViolation]:
    """Check all-OS and OS-specific forbidden flags."""
    violations: List[GateViolation] = []
    active_set = {str(f).strip() for f in active_flags}

    # 1. All-OS forbidden enabled flags (STRATA_KV_FP8, STRATA_HC_Q8)
    for flag in COMMON_FORBIDDEN_ENABLED_FLAGS:
        env_val = env_vars.get(flag)
        if is_flag_enabled(env_val) or flag in active_set:
            violations.append(
                GateViolation(
                    code="FORBIDDEN_FLAG_ACTIVE",
                    severity="HARD",
                    message=f"All-OS forbidden flag {flag}=1 is active.",
                    observed=env_val if env_val is not None else "active",
                    limit="0 / unset",
                )
            )

    # 2. All-OS forbidden set flags (STRATA_DRIVE_TEMP, GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION)
    for flag in COMMON_FORBIDDEN_SET_FLAGS:
        if flag in env_vars and str(env_vars[flag]).strip() != "":
            violations.append(
                GateViolation(
                    code="FORBIDDEN_FLAG_ACTIVE",
                    severity="HARD",
                    message=f"All-OS forbidden flag {flag} must be unset.",
                    observed=env_vars[flag],
                    limit="unset",
                )
            )
        elif flag in active_set:
            violations.append(
                GateViolation(
                    code="FORBIDDEN_FLAG_ACTIVE",
                    severity="HARD",
                    message=f"All-OS forbidden flag {flag} must be unset.",
                    observed="active",
                    limit="unset",
                )
            )

    # 3. OS-specific forbidden enabled flags (e.g. STRATA_HIP_GRAPH on win11_wddm)
    for flag in profile.os_forbidden_enabled_flags:
        env_val = env_vars.get(flag)
        if is_flag_enabled(env_val) or flag in active_set:
            violations.append(
                GateViolation(
                    code="OS_FORBIDDEN_FLAG_ACTIVE",
                    severity="HARD",
                    message=(
                        f"Flag {flag}=1 is strictly forbidden (HARD ROLLBACK) on "
                        f"profile '{profile.profile_id}'."
                    ),
                    observed=env_val if env_val is not None else "active",
                    limit=f"0 / unset on {profile.profile_id}",
                )
            )

    return violations


def check_os_step_compatibility(
    flag_id: str,
    profile: OSProfile,
) -> List[GateViolation]:
    """Ensure a targeted ladder step is permitted on the active OS profile."""
    step = STEP_BY_FLAG.get(flag_id)
    if step is not None and not step.is_supported_on(profile.profile_id):
        return [
            GateViolation(
                code="OS_UNSUPPORTED_STEP",
                severity="HARD",
                message=(
                    f"Step '{step.flag_id}' ({step.env_var}) is not supported on "
                    f"profile '{profile.profile_id}' (supported: {', '.join(step.supported_os)})."
                ),
                observed=profile.profile_id,
                limit=list(step.supported_os),
            )
        ]
    return []


def check_mutual_exclusion(
    active_flags: Iterable[str],
    env_vars: Optional[Mapping[str, str]] = None,
) -> List[GateViolation]:
    """Detect mutually exclusive prototypes simultaneously active."""
    env_map: Mapping[str, str] = env_vars if isinstance(env_vars, Mapping) else {}
    normalized = collect_active_flag_ids(active_flags, env_map)
    groups: Dict[str, List[str]] = {}
    for flag_id in normalized:
        step = STEP_BY_FLAG.get(flag_id)
        if step is not None and step.mutex_group:
            groups.setdefault(step.mutex_group, []).append(step.flag_id)

    violations: List[GateViolation] = []
    for group_name, members in sorted(groups.items()):
        if len(members) > 1:
            violations.append(
                GateViolation(
                    code="MUTUAL_EXCLUSION_CONFLICT",
                    severity="HARD",
                    message=(
                        f"Mutually exclusive flags in group '{group_name}' "
                        f"are simultaneously active: {', '.join(members)}."
                    ),
                    observed=members,
                    limit=f"<= 1 active flag in {group_name}",
                )
            )
    return violations


def validate_ladder_order(
    ladder: Sequence[LadderStep] = PHASE2_LADDER,
) -> Tuple[bool, List[str]]:
    """Verify strict Dual-OS Phase-2 1-flag-per-PR ladder ordering invariants."""
    errors: List[str] = []
    seen_flags = set()
    seen_envs = set()
    last_tier_rank = -1

    for expected_idx, step in enumerate(ladder, start=1):
        if step.step_index != expected_idx:
            errors.append(
                f"Step {step.flag_id} has step_index={step.step_index}, expected {expected_idx}."
            )
        if step.flag_id in seen_flags:
            errors.append(f"Duplicate flag_id in ladder: {step.flag_id}.")
        seen_flags.add(step.flag_id)

        if step.env_var in seen_envs:
            errors.append(f"Duplicate env_var in ladder: {step.env_var}.")
        seen_envs.add(step.env_var)

        if step.tier not in TIER_RANK:
            errors.append(f"Unknown tier '{step.tier}' for {step.flag_id}.")
            continue

        rank = TIER_RANK[step.tier]
        if rank < last_tier_rank:
            errors.append(
                f"Ladder order violation: {step.flag_id} (tier {step.tier}) appears after higher tier."
            )
        last_tier_rank = rank

        if step.tier == TIER_FOUNDATION_ZERO_KLD and step.expected_delta_kld != 0.0:
            errors.append(
                f"Foundation step {step.flag_id} must have expected_delta_kld == 0.0, "
                f"got {step.expected_delta_kld}."
            )

    hip_steps = [s for s in ladder if s.layer == "hip"]
    if len(hip_steps) != 16:
        errors.append(f"Expected 16 HIP prototypes in ladder, found {len(hip_steps)}.")

    hip_by_round: Dict[str, int] = {}
    for s in hip_steps:
        hip_by_round[s.round_id] = hip_by_round.get(s.round_id, 0) + 1
    expected_rounds = {"R31": 9, "R32": 2, "R33": 4, "R34": 1}
    if hip_by_round != expected_rounds:
        errors.append(
            f"Expected HIP prototype breakdown {expected_rounds}, found {hip_by_round}."
        )

    runtime_steps = [s for s in ladder if s.layer == "runtime_optin"]
    if len(runtime_steps) != 2:
        errors.append(f"Expected 2 runtime_optin steps in ladder, found {len(runtime_steps)}.")

    hip_graph_step = STEP_BY_FLAG.get("STRATA_HIP_GRAPH")
    if hip_graph_step is None:
        errors.append("Missing Linux-only STRATA_HIP_GRAPH step in ladder.")
    elif PROFILE_WIN11_WDDM in hip_graph_step.supported_os:
        errors.append("STRATA_HIP_GRAPH must be excluded from win11_wddm.")

    return (len(errors) == 0, errors)


def compute_economics(
    baseline: RunMetrics,
    candidate: RunMetrics,
    *,
    turns_per_task: int = DEFAULT_TURNS_PER_TASK,
    tokens_per_turn: int = DEFAULT_TOKENS_PER_TURN,
    electricity_rate_jpy_per_kwh: float = ELECTRICITY_RATE_JPY_PER_KWH,
) -> EconomicsReport:
    """Compute effective_answer_tok_s delta, tok/s/W, and JPY/20-turn task."""
    if (
        not math.isfinite(baseline.effective_answer_tok_s)
        or not math.isfinite(candidate.effective_answer_tok_s)
        or baseline.effective_answer_tok_s <= 0
        or candidate.effective_answer_tok_s <= 0
    ):
        raise ValueError("effective_answer_tok_s must be finite and > 0 for baseline and candidate.")
    if (
        not math.isfinite(baseline.avg_power_w)
        or not math.isfinite(candidate.avg_power_w)
        or baseline.avg_power_w <= 0
        or candidate.avg_power_w <= 0
    ):
        raise ValueError("avg_power_w must be finite and > 0 for baseline and candidate.")
    if not math.isfinite(electricity_rate_jpy_per_kwh) or electricity_rate_jpy_per_kwh < 0:
        raise ValueError("electricity_rate_jpy_per_kwh must be finite and >= 0.")
    if turns_per_task < 0 or tokens_per_turn < 0:
        raise ValueError("turns_per_task and tokens_per_turn must be >= 0.")

    tok_delta = candidate.effective_answer_tok_s - baseline.effective_answer_tok_s
    tok_delta_pct = (tok_delta / baseline.effective_answer_tok_s) * 100.0

    tsw_base = baseline.effective_answer_tok_s / baseline.avg_power_w
    tsw_cand = candidate.effective_answer_tok_s / candidate.avg_power_w
    tsw_delta = tsw_cand - tsw_base
    tsw_delta_pct = (tsw_delta / tsw_base) * 100.0 if tsw_base > 0.0 else 0.0

    total_tokens = turns_per_task * tokens_per_turn
    base_hours = (total_tokens / baseline.effective_answer_tok_s) / 3600.0
    cand_hours = (total_tokens / candidate.effective_answer_tok_s) / 3600.0

    base_jpy = (baseline.avg_power_w / 1000.0) * base_hours * electricity_rate_jpy_per_kwh
    cand_jpy = (candidate.avg_power_w / 1000.0) * cand_hours * electricity_rate_jpy_per_kwh
    jpy_delta = cand_jpy - base_jpy

    return EconomicsReport(
        turns_per_task=turns_per_task,
        tokens_per_turn=tokens_per_turn,
        electricity_rate_jpy_per_kwh=electricity_rate_jpy_per_kwh,
        effective_answer_tok_s_baseline=round(baseline.effective_answer_tok_s, 4),
        effective_answer_tok_s_candidate=round(candidate.effective_answer_tok_s, 4),
        effective_answer_tok_s_delta=round(tok_delta, 4),
        effective_answer_tok_s_delta_pct=round(tok_delta_pct, 4),
        tok_per_s_per_w_baseline=round(tsw_base, 6),
        tok_per_s_per_w_candidate=round(tsw_cand, 6),
        tok_per_s_per_w_delta=round(tsw_delta, 6),
        tok_per_s_per_w_delta_pct=round(tsw_delta_pct, 4),
        jpy_per_20_turn_task_baseline=round(base_jpy, 6),
        jpy_per_20_turn_task_candidate=round(cand_jpy, 6),
        jpy_per_20_turn_task_delta=round(jpy_delta, 6),
    )


def build_os_commands(
    flag_id: str,
    profile: OSProfile,
    *,
    baseline_tag: str = "Base_W9",
    rocr_visible_devices: Optional[str] = None,
) -> Dict[str, str]:
    """Emit OS-specific PowerShell 7 (Win11) or Bash (Linux ROCm) A/B commands."""
    step = STEP_BY_FLAG.get(flag_id)
    env_var = step.env_var if step is not None else flag_id
    active_ladder = get_ladder_for_os(profile.profile_id)

    if profile.os_family == "windows":
        cleanup_prefix = (
            f"Set-Location '{profile.repo_root}'; "
            "$env:STRATA_HIP_GRAPH='0'; "
            "$env:STRATA_KV_FP8='0'; "
            "$env:STRATA_HC_Q8='0'; "
            "Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue; "
            "Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue; "
            "Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue"
        )
        reset_all_flags = "; ".join(f"$env:{s.env_var}='0'" for s in active_ladder)

        baseline_cmd = (
            f"pwsh -NoProfile -Command \"{cleanup_prefix}; {reset_all_flags}; "
            f"& '{profile.bench_exe}' --model '{profile.model_path}' --kv k8v4 --ctx 262144 "
            f"--baseline '{baseline_tag}' {profile.telemetry_flag} "
            f"--json-out 'artifacts\\ab_{profile.profile_id}_{baseline_tag}.json'\""
        )
        candidate_cmd = (
            f"pwsh -NoProfile -Command \"{cleanup_prefix}; {reset_all_flags}; "
            f"$env:{env_var}='1'; "
            f"& '{profile.bench_exe}' --model '{profile.model_path}' --kv k8v4 --ctx 262144 "
            f"--baseline '{baseline_tag}' --candidate-flag '{env_var}' {profile.telemetry_flag} "
            f"--json-out 'artifacts\\ab_{profile.profile_id}_{flag_id}.json'\""
        )
        evaluate_cmd = (
            f"pwsh -NoProfile -Command \"Set-Location '{profile.repo_root}'; "
            f"python tools\\rx7800xt_dual_os_ab.py --os '{profile.profile_id}' "
            f"--baseline-json 'artifacts\\ab_{profile.profile_id}_{baseline_tag}.json' "
            f"--candidate-json 'artifacts\\ab_{profile.profile_id}_{flag_id}.json' "
            f"--step '{flag_id}' --json\""
        )
        return {
            "shell": "pwsh",
            "baseline": baseline_cmd,
            "candidate": candidate_cmd,
            "evaluate": evaluate_cmd,
        }

    # Linux ROCm (display-attached or headless)
    pinned_dev = (
        rocr_visible_devices
        if rocr_visible_devices is not None
        else (profile.rocr_visible_devices or "0")
    )
    rocm_root = os.environ.get("ROCM_PATH", "").strip()
    if not rocm_root:
        rocm_root = "/opt/rocm"
        opt_dir = Path("/opt")
        if opt_dir.is_dir():
            try:
                cands = sorted(opt_dir.glob("rocm-10.2*"), reverse=True)
            except OSError:
                cands = []
            found = next((c for c in cands if c.is_dir()), None)
            if found is not None:
                rocm_root = str(found)
    cleanup_prefix = (
        f"cd {profile.repo_root} && "
        "unset STRATA_DRIVE_TEMP GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION && "
        f"export ROCM_PATH=\"${{ROCM_PATH:-{rocm_root}}}\" "
        f"ROCR_VISIBLE_DEVICES={pinned_dev} "
        "STRATA_KV_FP8=0 STRATA_HC_Q8=0 STRATA_HIP_GRAPH=0"
    )
    reset_all_flags = " ".join(f"{s.env_var}=0" for s in active_ladder)

    baseline_cmd = (
        f"bash -lc \"{cleanup_prefix} && export {reset_all_flags} && "
        f"{profile.bench_exe} --model '{profile.model_path}' --kv k8v4 --ctx 262144 "
        f"--baseline '{baseline_tag}' {profile.telemetry_flag} "
        f"--json-out 'artifacts/ab_{profile.profile_id}_{baseline_tag}.json'\""
    )
    candidate_cmd = (
        f"bash -lc \"{cleanup_prefix} && export {reset_all_flags} && "
        f"export {env_var}=1 && "
        f"{profile.bench_exe} --model '{profile.model_path}' --kv k8v4 --ctx 262144 "
        f"--baseline '{baseline_tag}' --candidate-flag '{env_var}' {profile.telemetry_flag} "
        f"--json-out 'artifacts/ab_{profile.profile_id}_{flag_id}.json'\""
    )
    evaluate_cmd = (
        f"bash -lc \"cd {profile.repo_root} && "
        f"python3 tools/rx7800xt_dual_os_ab.py --os '{profile.profile_id}' "
        f"--baseline-json 'artifacts/ab_{profile.profile_id}_{baseline_tag}.json' "
        f"--candidate-json 'artifacts/ab_{profile.profile_id}_{flag_id}.json' "
        f"--step '{flag_id}' --json\""
    )
    return {
        "shell": "bash",
        "baseline": baseline_cmd,
        "candidate": candidate_cmd,
        "evaluate": evaluate_cmd,
    }


def evaluate_ab_run(
    flag_id: str,
    baseline: RunMetrics,
    candidate: RunMetrics,
    *,
    profile: OSProfile,
    promote_min_gain_pct: float = DEFAULT_PROMOTE_MIN_GAIN_PCT,
    rollback_regression_pct: float = DEFAULT_ROLLBACK_REGRESSION_PCT,
    turns_per_task: int = DEFAULT_TURNS_PER_TASK,
    tokens_per_turn: int = DEFAULT_TOKENS_PER_TURN,
    electricity_rate_jpy_per_kwh: float = ELECTRICITY_RATE_JPY_PER_KWH,
) -> ABVerdictReport:
    """Evaluate a candidate A/B run against all-OS and OS-specific hard/soft invariants."""
    hard_violations: List[GateViolation] = []
    soft_violations: List[GateViolation] = []

    # 0. Non-finite metric guard (prevents NaN bypass of hard gates)
    for _mname, _mval in (
        ("kld", candidate.kld),
        ("kld_p99_9", candidate.kld_p99_9),
        ("top1", candidate.top1),
        ("vram_mib", candidate.vram_mib),
        ("ram_gib", candidate.ram_gib),
        ("pagefile_mib", candidate.pagefile_mib),
        ("swap_used_mib", candidate.swap_used_mib),
        ("io_read_mib", candidate.io_read_mib),
        ("t_mem_c", candidate.t_mem_c),
        ("avg_power_w", candidate.avg_power_w),
        ("effective_answer_tok_s", candidate.effective_answer_tok_s),
    ):
        if not math.isfinite(_mval):
            hard_violations.append(
                GateViolation(
                    code="NON_FINITE_METRIC",
                    severity="HARD",
                    message=f"Candidate metric {_mname} is non-finite ({_mval!r}).",
                    observed=str(_mval),
                    limit="finite",
                )
            )

    # 1. Base_W9 Gold KLD gates (All-OS)
    if candidate.kld > GOLD_KLD_MAX:
        hard_violations.append(
            GateViolation(
                code="KLD_GOLD_EXCEEDED",
                severity="HARD",
                message=f"Gold KLD {candidate.kld:.6f} exceeds limit {GOLD_KLD_MAX}.",
                observed=candidate.kld,
                limit=GOLD_KLD_MAX,
            )
        )
    if candidate.kld_p99_9 > GOLD_KLD_P999_MAX:
        hard_violations.append(
            GateViolation(
                code="KLD_P999_EXCEEDED",
                severity="HARD",
                message=f"KLD p99.9 {candidate.kld_p99_9:.4f} exceeds limit {GOLD_KLD_P999_MAX}.",
                observed=candidate.kld_p99_9,
                limit=GOLD_KLD_P999_MAX,
            )
        )
    if candidate.top1 < GOLD_TOP1_MIN:
        hard_violations.append(
            GateViolation(
                code="TOP1_ACCURACY_BELOW_FLOOR",
                severity="HARD",
                message=f"Top-1 agreement {candidate.top1:.4f} below floor {GOLD_TOP1_MIN}.",
                observed=candidate.top1,
                limit=GOLD_TOP1_MIN,
            )
        )

    # 2. gfx1101 Wave32 VGPR gates (All-OS)
    if candidate.vgpr_count > VGPR_COUNT_MAX:
        hard_violations.append(
            GateViolation(
                code="VGPR_COUNT_EXCEEDED",
                severity="HARD",
                message=f"VGPR count {candidate.vgpr_count} exceeds limit {VGPR_COUNT_MAX}.",
                observed=candidate.vgpr_count,
                limit=VGPR_COUNT_MAX,
            )
        )
    if candidate.vgpr_spill_count > VGPR_SPILL_MAX:
        hard_violations.append(
            GateViolation(
                code="VGPR_SPILL_NONZERO",
                severity="HARD",
                message=f"VGPR spill count {candidate.vgpr_spill_count} must be 0.",
                observed=candidate.vgpr_spill_count,
                limit=VGPR_SPILL_MAX,
            )
        )

    # 3. OS-Separated VRAM / RAM caps & All-OS strict 0-SSD gates
    if candidate.vram_mib > profile.vram_cap_mib:
        hard_violations.append(
            GateViolation(
                code="VRAM_CAP_EXCEEDED",
                severity="HARD",
                message=(
                    f"VRAM usage {candidate.vram_mib:.1f} MiB exceeds {profile.profile_id} cap "
                    f"{profile.vram_cap_mib} MiB ({profile.vram_cap_gib:.2f} GiB)."
                ),
                observed=candidate.vram_mib,
                limit=profile.vram_cap_mib,
            )
        )
    if candidate.ram_gib > profile.ram_hard_cap_gib:
        hard_violations.append(
            GateViolation(
                code="RAM_HARD_CAP_EXCEEDED",
                severity="HARD",
                message=(
                    f"RAM usage {candidate.ram_gib:.2f} GiB exceeds {profile.profile_id} "
                    f"hard cap {profile.ram_hard_cap_gib:.2f} GiB."
                ),
                observed=candidate.ram_gib,
                limit=profile.ram_hard_cap_gib,
            )
        )
    elif candidate.ram_gib > profile.ram_soft_cap_gib:
        soft_violations.append(
            GateViolation(
                code="RAM_SOFT_CAP_EXCEEDED",
                severity="SOFT",
                message=(
                    f"RAM usage {candidate.ram_gib:.2f} GiB exceeds {profile.profile_id} "
                    f"soft target {profile.ram_soft_cap_gib:.2f} GiB "
                    f"(hard cap {profile.ram_hard_cap_gib:.2f} GiB)."
                ),
                observed=candidate.ram_gib,
                limit=profile.ram_soft_cap_gib,
            )
        )

    if candidate.pagefile_mib > PAGEFILE_MAX_MIB:
        hard_violations.append(
            GateViolation(
                code="PAGEFILE_NONZERO",
                severity="HARD",
                message=f"Pagefile usage {candidate.pagefile_mib:.2f} MiB violates 0-SSD invariant.",
                observed=candidate.pagefile_mib,
                limit=PAGEFILE_MAX_MIB,
            )
        )
    if candidate.swap_used_mib > SWAP_USED_MAX_MIB:
        hard_violations.append(
            GateViolation(
                code="SWAP_USED_NONZERO",
                severity="HARD",
                message=f"Swap usage {candidate.swap_used_mib:.2f} MiB violates 0-SSD invariant.",
                observed=candidate.swap_used_mib,
                limit=SWAP_USED_MAX_MIB,
            )
        )
    if candidate.io_read_mib > IO_READ_MAX_MIB:
        hard_violations.append(
            GateViolation(
                code="IO_READ_NONZERO",
                severity="HARD",
                message=f"Disk IO Read {candidate.io_read_mib:.2f} MiB violates 0-SSD invariant.",
                observed=candidate.io_read_mib,
                limit=IO_READ_MAX_MIB,
            )
        )

    # 4. Thermal, Power (PPT 212W), & Win11 TDR stability gates
    if candidate.t_mem_c > T_MEM_MAX_C:
        hard_violations.append(
            GateViolation(
                code="T_MEM_EXCEEDED",
                severity="HARD",
                message=f"Memory junction temperature {candidate.t_mem_c:.1f} C exceeds {T_MEM_MAX_C:.1f} C.",
                observed=candidate.t_mem_c,
                limit=T_MEM_MAX_C,
            )
        )
    if candidate.avg_power_w > AVG_POWER_MAX_W:
        hard_violations.append(
            GateViolation(
                code="POWER_CAP_EXCEEDED",
                severity="HARD",
                message=f"Average GPU power {candidate.avg_power_w:.1f} W exceeds PPT cap {AVG_POWER_MAX_W:.1f} W.",
                observed=candidate.avg_power_w,
                limit=AVG_POWER_MAX_W,
            )
        )
    if profile.enforce_tdr and candidate.tdr_count > TDR_COUNT_MAX:
        hard_violations.append(
            GateViolation(
                code="TDR_DETECTED",
                severity="HARD",
                message=f"Win11 WDDM TDR count {candidate.tdr_count} must be 0.",
                observed=candidate.tdr_count,
                limit=TDR_COUNT_MAX,
            )
        )

    # 5. Forbidden flags, OS step compatibility, & mutual exclusion
    hard_violations.extend(
        check_forbidden_flags(candidate.env_vars, candidate.active_flags, profile=profile)
    )
    hard_violations.extend(check_os_step_compatibility(flag_id, profile))
    hard_violations.extend(check_mutual_exclusion(candidate.active_flags, candidate.env_vars))

    # 6. Economics & composite verdict
    economics = compute_economics(
        baseline,
        candidate,
        turns_per_task=turns_per_task,
        tokens_per_turn=tokens_per_turn,
        electricity_rate_jpy_per_kwh=electricity_rate_jpy_per_kwh,
    )

    if hard_violations:
        verdict = VERDICT_ROLLBACK
    elif economics.effective_answer_tok_s_delta_pct < rollback_regression_pct:
        hard_violations.append(
            GateViolation(
                code="THROUGHPUT_REGRESSION",
                severity="HARD",
                message=(
                    f"effective_answer_tok_s delta {economics.effective_answer_tok_s_delta_pct:.2f}% "
                    f"regressed below {rollback_regression_pct:.2f}%."
                ),
                observed=economics.effective_answer_tok_s_delta_pct,
                limit=rollback_regression_pct,
            )
        )
        verdict = VERDICT_ROLLBACK
    elif soft_violations or economics.effective_answer_tok_s_delta_pct < promote_min_gain_pct:
        verdict = VERDICT_HOLD
    else:
        verdict = VERDICT_PROMOTE

    return ABVerdictReport(
        os_profile=profile.profile_id,
        flag_id=flag_id,
        verdict=verdict,
        hard_violations=tuple(hard_violations),
        soft_violations=tuple(soft_violations),
        economics=economics,
        baseline=baseline,
        candidate=candidate,
        commands=build_os_commands(flag_id, profile),
    )


def build_hardware_free_simulation(
    *,
    profile: OSProfile,
    target_step: Optional[str] = None,
) -> Dict[str, Any]:
    """Run deterministic hardware-free simulation across the OS-filtered Phase-2 ladder."""
    profiles_valid, profile_errors = validate_os_profiles(OS_PROFILES)
    ladder_valid, ladder_errors = validate_ladder_order(PHASE2_LADDER)
    os_ladder = get_ladder_for_os(profile.profile_id)
    excluded_steps = get_excluded_steps_for_os(profile.profile_id)

    if target_step:
        if target_step not in STEP_BY_FLAG:
            raise ValueError(f"Unknown ladder step/flag: {target_step}")
        chosen = STEP_BY_FLAG[target_step]
        selected_steps = [chosen]
    else:
        selected_steps = list(os_ladder)

    # OS-specific synthetic baseline telemetry staying safely inside each OS cap
    if profile.profile_id == PROFILE_WIN11_WDDM:
        base_tok_s = 48.0
        base_power_w = 198.0
        base_vram_mib = 14120.0
        base_ram_gib = 19.8
    elif profile.profile_id == PROFILE_LINUX_ROCM_DISPLAY:
        base_tok_s = 50.5
        base_power_w = 195.0
        base_vram_mib = 14680.0
        base_ram_gib = 20.2
    else:  # PROFILE_LINUX_ROCM_HEADLESS
        base_tok_s = 52.0
        base_power_w = 194.0
        base_vram_mib = 15120.0
        base_ram_gib = 20.2

    base_env = {
        "STRATA_HIP_GRAPH": "0",
        "STRATA_KV_FP8": "0",
        "STRATA_HC_Q8": "0",
    }
    if profile.rocr_visible_devices is not None:
        base_env["ROCR_VISIBLE_DEVICES"] = profile.rocr_visible_devices

    base_metrics = RunMetrics(
        effective_answer_tok_s=base_tok_s,
        avg_power_w=base_power_w,
        kld=0.0,
        kld_p99_9=0.0,
        top1=1.0,
        vgpr_count=96,
        vgpr_spill_count=0,
        vram_mib=base_vram_mib,
        ram_gib=base_ram_gib,
        pagefile_mib=0.0,
        swap_used_mib=0.0,
        io_read_mib=0.0,
        t_mem_c=76.0,
        tdr_count=0,
        active_flags=(),
        env_vars=base_env,
    )

    ab_results: List[Dict[str, Any]] = []
    step_commands: Dict[str, Dict[str, str]] = {}

    for step in selected_steps:
        if step.tier == TIER_FOUNDATION_ZERO_KLD:
            gain = 1.0 + 0.025 + (step.step_index * 0.002)
            power_w = base_power_w - 2.0
            vram_mib = base_vram_mib
            kld = 0.0
            p999 = 0.0
            top1 = 1.0
        elif step.tier == TIER_MALL_SPEC:
            gain = 1.0 + 0.065 + ((step.step_index - 9) * 0.005)
            power_w = base_power_w + 1.0
            vram_mib = base_vram_mib + 120.0
            kld = 0.0
            p999 = 0.0
            top1 = 1.0
        elif step.tier == TIER_KV_QUANT:
            gain = 1.0 + 0.045
            power_w = base_power_w - 4.0
            vram_mib = base_vram_mib - 440.0
            kld = step.expected_delta_kld
            p999 = 0.08
            top1 = 0.998
        elif step.tier == TIER_RUNTIME_OPTIN:
            gain = 1.0 + 0.055
            power_w = base_power_w - 6.0
            vram_mib = base_vram_mib
            kld = 0.0
            p999 = 0.0
            top1 = 1.0
        else:  # TIER_LINUX_ROCM_OPTIN (STRATA_HIP_GRAPH)
            gain = 1.0 + 0.042
            power_w = base_power_w - 3.0
            vram_mib = base_vram_mib + 96.0
            kld = 0.0
            p999 = 0.0
            top1 = 1.0

        cand_env = dict(base_env)
        cand_env[step.env_var] = "1"

        cand_metrics = RunMetrics(
            effective_answer_tok_s=round(base_metrics.effective_answer_tok_s * gain, 3),
            avg_power_w=power_w,
            kld=kld,
            kld_p99_9=p999,
            top1=top1,
            vgpr_count=108,
            vgpr_spill_count=0,
            vram_mib=vram_mib,
            ram_gib=round(base_ram_gib + 0.3, 2),
            pagefile_mib=0.0,
            swap_used_mib=0.0,
            io_read_mib=0.0,
            t_mem_c=77.5,
            tdr_count=0,
            active_flags=(step.flag_id,),
            env_vars=cand_env,
        )
        verdict = evaluate_ab_run(step.flag_id, base_metrics, cand_metrics, profile=profile)
        ab_results.append(verdict.to_dict())
        step_commands[step.flag_id] = verdict.commands

    hip_by_round: Dict[str, int] = {}
    for s in PHASE2_LADDER:
        if s.layer == "hip":
            hip_by_round[s.round_id] = hip_by_round.get(s.round_id, 0) + 1

    all_promoted = all(r["verdict"] == VERDICT_PROMOTE for r in ab_results)
    status = "PASS" if (profiles_valid and ladder_valid and all_promoted) else "FAIL"

    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "task_date": TASK_DATE,
        "mode": "hardware_free",
        "status": status,
        "os_profile": profile.to_dict(),
        "os_profiles_valid": profiles_valid,
        "os_profile_errors": profile_errors,
        "hardware_target": {
            "gpu": GPU_NAME,
            "arch": GPU_ARCH,
            "vram_total_gib": VRAM_TOTAL_GIB,
            "vram_cap_gib": profile.vram_cap_gib,
            "vram_cap_mib": profile.vram_cap_mib,
            "ram_total_gb": RAM_TOTAL_GB,
            "ram_soft_cap_gib": profile.ram_soft_cap_gib,
            "ram_hard_cap_gib": profile.ram_hard_cap_gib,
            "zero_ssd": True,
            "electricity_rate_jpy_per_kwh": ELECTRICITY_RATE_JPY_PER_KWH,
        },
        "invariants": {
            "base_w9_gold_kld_max": GOLD_KLD_MAX,
            "kld_p99_9_max": GOLD_KLD_P999_MAX,
            "top1_min": GOLD_TOP1_MIN,
            "vgpr_count_max": VGPR_COUNT_MAX,
            "vgpr_spill_max": VGPR_SPILL_MAX,
            "vram_cap_mib": profile.vram_cap_mib,
            "ram_soft_cap_gib": profile.ram_soft_cap_gib,
            "ram_hard_cap_gib": profile.ram_hard_cap_gib,
            "pagefile_mib_max": PAGEFILE_MAX_MIB,
            "swap_used_mib_max": SWAP_USED_MAX_MIB,
            "io_read_mib_max": IO_READ_MAX_MIB,
            "t_mem_max_c": T_MEM_MAX_C,
            "avg_power_max_w": AVG_POWER_MAX_W,
            "enforce_tdr": profile.enforce_tdr,
            "tdr_count_max": TDR_COUNT_MAX if profile.enforce_tdr else None,
            "hip_graph_allowed": profile.hip_graph_allowed,
            "common_forbidden_enabled_flags": list(COMMON_FORBIDDEN_ENABLED_FLAGS),
            "common_forbidden_set_flags": list(COMMON_FORBIDDEN_SET_FLAGS),
            "os_forbidden_enabled_flags": list(profile.os_forbidden_enabled_flags),
        },
        "ladder_summary": {
            "valid": ladder_valid,
            "errors": ladder_errors,
            "master_total_steps": len(PHASE2_LADDER),
            "master_hip_prototypes": sum(1 for s in PHASE2_LADDER if s.layer == "hip"),
            "master_hip_by_round": hip_by_round,
            "master_runtime_optin": sum(1 for s in PHASE2_LADDER if s.layer == "runtime_optin"),
            "master_linux_optin": sum(1 for s in PHASE2_LADDER if s.layer == "linux_optin"),
            "os_active_steps": len(os_ladder),
            "excluded_steps": [s.flag_id for s in excluded_steps],
            "tier_order": list(TIER_ORDER),
        },
        "ladder": [s.to_dict() for s in os_ladder],
        "ab_results": ab_results,
        "command_plan": {
            "shell": profile.shell,
            "baseline_command": build_os_commands(selected_steps[0].flag_id, profile)["baseline"],
            "step_commands": step_commands,
        },
    }


def _load_metrics_json(path: Path) -> RunMetrics:
    data = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return RunMetrics.from_dict(data)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Dual-OS RX 7800 XT First-Boot Automated A/B & 1-Flag-Per-PR Gate Runner (R34-T2)."
        )
    )
    parser.add_argument(
        "--os",
        dest="os_profile",
        choices=CLI_OS_CHOICES,
        default=OS_AUTO,
        help="Target OS profile (auto, win11_wddm, linux_rocm_display, linux_rocm_headless).",
    )
    parser.add_argument(
        "--hardware-free",
        action="store_true",
        help="Run deterministic hardware-free simulation across the OS-filtered Phase-2 ladder.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry-run mode without invoking real RX 7800 XT binaries.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit structured JSON output to stdout.",
    )
    parser.add_argument(
        "--list-ladder",
        action="store_true",
        help="List all steps in the OS-filtered Phase-2 1-flag-per-PR activation ladder.",
    )
    parser.add_argument(
        "--step",
        type=str,
        default=None,
        help="Target a specific flag_id or env_var from the Phase-2 ladder.",
    )
    parser.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Path to Base_W9 baseline telemetry JSON file.",
    )
    parser.add_argument(
        "--candidate-json",
        type=Path,
        default=None,
        help="Path to candidate run telemetry JSON file.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    profile = resolve_os_profile(args.os_profile)

    if args.list_ladder:
        os_ladder = get_ladder_for_os(profile.profile_id)
        excluded = get_excluded_steps_for_os(profile.profile_id)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": TASK_ID,
            "os_profile": profile.profile_id,
            "master_total_steps": len(PHASE2_LADDER),
            "os_active_steps": len(os_ladder),
            "excluded_steps": [s.flag_id for s in excluded],
            "ladder": [s.to_dict() for s in os_ladder],
        }
        if args.emit_json:
            print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(f"OS Profile: {profile.profile_id} ({profile.display_name})")
            for s in os_ladder:
                print(
                    f"{s.step_index:2d}. [{s.round_id}] [{s.tier}] "
                    f"{s.flag_id} ({s.env_var}) dKLD={s.expected_delta_kld}"
                )
        return 0

    if (args.baseline_json is None) != (args.candidate_json is None):
        parser.error("Both --baseline-json and --candidate-json must be provided together.")

    if args.baseline_json is not None and args.candidate_json is not None:
        baseline = _load_metrics_json(args.baseline_json)
        candidate = _load_metrics_json(args.candidate_json)
        flag_id = args.step or (
            candidate.active_flags[0] if candidate.active_flags else "CUSTOM_CANDIDATE"
        )
        report = evaluate_ab_run(flag_id, baseline, candidate, profile=profile)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": TASK_ID,
            "os_profile": profile.profile_id,
            "mode": "evaluate",
            "status": "PASS" if report.verdict == VERDICT_PROMOTE else report.verdict,
            "result": report.to_dict(),
        }
        if args.emit_json:
            print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(
                f"[{report.verdict}] [{profile.profile_id}] {report.flag_id}: "
                f"delta={report.economics.effective_answer_tok_s_delta_pct:+.2f}% "
                f"({report.economics.tok_per_s_per_w_candidate:.4f} tok/s/W, "
                f"{report.economics.jpy_per_20_turn_task_candidate:.4f} JPY/20-turn)"
            )
        return 0 if report.verdict != VERDICT_ROLLBACK else 1

    # Default to hardware-free / dry-run simulation
    mode_name = "hardware_free" if args.hardware_free or not args.dry_run else "dry_run"
    result = build_hardware_free_simulation(profile=profile, target_step=args.step)
    result["mode"] = mode_name

    if args.emit_json:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(
            f"RX 7800 XT Dual-OS First-Boot A/B Runner ({TASK_ID}) — "
            f"os={profile.profile_id}, mode={mode_name}, status={result['status']}, "
            f"steps={len(result['ab_results'])}/{result['ladder_summary']['os_active_steps']}"
        )
        for item in result["ab_results"]:
            econ = item["economics"]
            print(
                f"  - {item['flag_id']}: {item['verdict']} "
                f"(+{econ['effective_answer_tok_s_delta_pct']:.2f}% tok/s, "
                f"{econ['tok_per_s_per_w_candidate']:.4f} tok/s/W, "
                f"{econ['jpy_per_20_turn_task_candidate']:.4f} JPY/20-turn)"
            )

    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
