#!/usr/bin/env python3
"""Dual-OS auto-detection and strictly separated profile generator for RX 7800 XT.

Target repository: pengin0503/Strata (branch: docs/reorganize-rx7800xt-blueprint)
Hardware target:
  - GPU: AMD Radeon RX 7800 XT 16 GB (gfx1101, 60 CUs, Wave32, 64 MiB MALL, 212 W PPT)
  - CPU: AMD Ryzen 7 9700X (8C/16T AVX-512, integrated GPU present)
  - RAM: 32 GB DDR5-5600 (strict 0-SSD invariant)
  - OS:  Windows 11 (WDDM) / Ubuntu 24.04.5 LTS + ROCm 10.2 (apt amdrocm10.2-gfx1101)
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Hardware & Policy Constants
# ---------------------------------------------------------------------------

HARDWARE_SPEC: dict[str, Any] = {
    "gpu": {
        "name": "AMD Radeon RX 7800 XT 16 GB",
        "arch": "gfx1101",
        "kfd_gfx_target_version": 110001,
        "pci_vendor_id": "0x1002",
        "pci_device_ids": ("0x747e",),
        "compute_units": 60,
        "wavefront_size": 32,
        "mall_mib": 64,
        "ppt_watts": 212,
        "vram_total_gib": 16.0,
    },
    "cpu": {
        "name": "AMD Ryzen 7 9700X",
        "cores": 8,
        "threads": 16,
        "isa": "AVX-512",
        "has_igpu": True,
    },
    "ram": {
        "total_gib": 32,
        "spec": "DDR5-5600",
        "zero_ssd_strict": True,
    },
    "linux_rocm": {
        "distro": "Ubuntu 24.04.5 LTS",
        "rocm_version": "10.2",
        "install_method": "apt",
        "packages": ("amdrocm10.2-gfx1101", "amdrocm-core-sdk10.2-gfx1101"),
        "amdgpu_install_supported": False,
    },
}

PROFILE_WIN11_WDDM = "win11_wddm"
PROFILE_LINUX_ROCM_DISPLAY = "linux_rocm_display"
PROFILE_LINUX_ROCM_HEADLESS = "linux_rocm_headless"

VALID_PROFILES: tuple[str, ...] = (
    PROFILE_WIN11_WDDM,
    PROFILE_LINUX_ROCM_DISPLAY,
    PROFILE_LINUX_ROCM_HEADLESS,
)

# Forbidden across ALL operating systems.
# Truthy-forbidden flags must never be enabled (=1 / true / yes / on).
FORBIDDEN_TRUTHY_FLAGS: frozenset[str] = frozenset(
    {
        "STRATA_KV_FP8",
        "STRATA_HC_Q8",
    }
)

# Presence-forbidden variables must never be set to any value.
FORBIDDEN_ANY_SET_VARS: frozenset[str] = frozenset(
    {
        "STRATA_DRIVE_TEMP",
        "GPU_MAX_HW_QUEUES",
        "HSA_OVERRIDE_GFX_VERSION",
    }
)

NTFS_FS_TYPES: frozenset[str] = frozenset(
    {
        "ntfs",
        "ntfs3",
        "fuseblk",
        "fuse.ntfs",
        "fuse.ntfs-3g",
        "ntfs-3g",
    }
)

TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProfileError(Exception):
    """Base error for RX 7800 XT dual-OS profile generation."""


class ForbiddenConfigError(ProfileError):
    """Raised when a globally or OS-specifically forbidden flag is requested."""


class GpuPinningError(ProfileError):
    """Raised when gfx1101 cannot be safely isolated from an iGPU."""


# ---------------------------------------------------------------------------
# Strictly Separated Immutable Profile Definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryBudget:
    """Immutable numeric memory limits for a single OS profile."""

    vram_gib: float
    vram_mib: int
    ram_soft_gib: float
    ram_soft_mib: int
    ram_hard_gib: float
    ram_hard_mib: int


@dataclass(frozen=True)
class OSProfile:
    """Strictly separated, immutable OS execution profile."""

    name: str
    os_family: str
    display_mode: str
    shell: str
    budget: MemoryBudget
    hip_graph_default: int
    hip_graph_opt_in_allowed: bool
    pal_disable_sdma: bool
    telemetry_backend: str
    default_model_dir: str
    requires_rocm_gpu_pinning: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "os_family": self.os_family,
            "display_mode": self.display_mode,
            "shell": self.shell,
            "budget": {
                "vram_gib": self.budget.vram_gib,
                "vram_mib": self.budget.vram_mib,
                "ram_soft_gib": self.budget.ram_soft_gib,
                "ram_soft_mib": self.budget.ram_soft_mib,
                "ram_hard_gib": self.budget.ram_hard_gib,
                "ram_hard_mib": self.budget.ram_hard_mib,
            },
            "hip_graph_default": self.hip_graph_default,
            "hip_graph_opt_in_allowed": self.hip_graph_opt_in_allowed,
            "pal_disable_sdma": self.pal_disable_sdma,
            "telemetry_backend": self.telemetry_backend,
            "default_model_dir": self.default_model_dir,
            "requires_rocm_gpu_pinning": self.requires_rocm_gpu_pinning,
        }


# Each profile owns its own independent MemoryBudget instance.
# Numeric values are NEVER shared across OS profiles.
_WIN11_WDDM_PROFILE = OSProfile(
    name=PROFILE_WIN11_WDDM,
    os_family="windows",
    display_mode="wddm_dgpu_display",
    shell="pwsh",
    budget=MemoryBudget(
        vram_gib=14.50,
        vram_mib=14848,
        ram_soft_gib=24.50,
        ram_soft_mib=25088,
        ram_hard_gib=25.50,
        ram_hard_mib=26112,
    ),
    hip_graph_default=0,
    hip_graph_opt_in_allowed=False,
    pal_disable_sdma=True,
    telemetry_backend="HWiNFO64",
    default_model_dir=r"K:\Models",
    requires_rocm_gpu_pinning=False,
)

_LINUX_ROCM_DISPLAY_PROFILE = OSProfile(
    name=PROFILE_LINUX_ROCM_DISPLAY,
    os_family="linux",
    display_mode="dgpu_display",
    shell="bash",
    budget=MemoryBudget(
        vram_gib=15.00,
        vram_mib=15360,
        ram_soft_gib=25.50,
        ram_soft_mib=26112,
        ram_hard_gib=26.50,
        ram_hard_mib=27136,
    ),
    hip_graph_default=0,
    hip_graph_opt_in_allowed=True,
    pal_disable_sdma=False,
    telemetry_backend="sysfs_hwmon+amd-smi",
    default_model_dir="/mnt/win_k/Models",
    requires_rocm_gpu_pinning=True,
)

_LINUX_ROCM_HEADLESS_PROFILE = OSProfile(
    name=PROFILE_LINUX_ROCM_HEADLESS,
    os_family="linux",
    display_mode="igpu_display_dgpu_compute",
    shell="bash",
    budget=MemoryBudget(
        vram_gib=15.50,
        vram_mib=15872,
        ram_soft_gib=25.50,
        ram_soft_mib=26112,
        ram_hard_gib=26.50,
        ram_hard_mib=27136,
    ),
    hip_graph_default=0,
    hip_graph_opt_in_allowed=True,
    pal_disable_sdma=False,
    telemetry_backend="sysfs_hwmon+amd-smi",
    default_model_dir="/mnt/win_k/Models",
    requires_rocm_gpu_pinning=True,
)


def get_profile(name: str) -> OSProfile:
    """Return the strictly separated OSProfile by canonical name."""
    mapping = {
        PROFILE_WIN11_WDDM: _WIN11_WDDM_PROFILE,
        PROFILE_LINUX_ROCM_DISPLAY: _LINUX_ROCM_DISPLAY_PROFILE,
        PROFILE_LINUX_ROCM_HEADLESS: _LINUX_ROCM_HEADLESS_PROFILE,
    }
    if name not in mapping:
        raise ProfileError(
            f"Unknown profile '{name}'. Valid profiles: {', '.join(VALID_PROFILES)}"
        )
    return mapping[name]


# ---------------------------------------------------------------------------
# GPU Pinning (Linux Dual-GPU Protection: gfx1101 vs Ryzen 7 9700X iGPU)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuPinResult:
    """Result of isolating RX 7800 XT (gfx1101) from integrated GPUs."""

    target_arch: str
    gpu_index: int | None
    agent_id: int | None
    source: str
    detected_gpus: tuple[dict[str, Any], ...]
    pinned: bool
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_arch": self.target_arch,
            "gpu_index": self.gpu_index,
            "agent_id": self.agent_id,
            "source": self.source,
            "detected_gpus": list(self.detected_gpus),
            "pinned": self.pinned,
            "note": self.note,
        }


def parse_rocminfo_gpus(rocminfo_text: str) -> list[dict[str, Any]]:
    """Parse GPU agents from `rocminfo` output in 0-based GPU enumeration order.

    CPU agents (Device Type: CPU) are excluded from the 0-based GPU index used
    by ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES.
    """
    agents: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    agent_re = re.compile(r"^\s*Agent\s+(\d+)\s*$")
    kv_re = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 /\-]*?):\s*(.+?)\s*$")

    for line in rocminfo_text.splitlines():
        m_agent = agent_re.match(line)
        if m_agent:
            if current is not None:
                agents.append(current)
            current = {"agent_id": int(m_agent.group(1))}
            continue
        if current is None:
            continue
        m_kv = kv_re.match(line)
        if not m_kv:
            continue
        key, val = m_kv.group(1).strip(), m_kv.group(2).strip()
        if key == "Name" and "name" not in current:
            current["name"] = val
        elif key == "Marketing Name" and "marketing_name" not in current:
            current["marketing_name"] = val
        elif key == "Device Type" and "device_type" not in current:
            current["device_type"] = val.upper()
        elif key == "Uuid" and "uuid" not in current:
            current["uuid"] = val

    if current is not None:
        agents.append(current)

    gpus: list[dict[str, Any]] = []
    gpu_idx = 0
    for ag in agents:
        if ag.get("device_type") == "GPU":
            gpus.append(
                {
                    "gpu_index": gpu_idx,
                    "agent_id": ag["agent_id"],
                    "name": ag.get("name", ""),
                    "marketing_name": ag.get("marketing_name", ""),
                    "uuid": ag.get("uuid", ""),
                }
            )
            gpu_idx += 1
    return gpus


def parse_kfd_sysfs_gpus(
    kfd_nodes_root: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
) -> list[dict[str, Any]]:
    """Inspect KFD sysfs topology nodes to enumerate GPU nodes and gfx versions."""
    if not kfd_nodes_root.is_dir():
        return []

    def _node_sort_key(p: Path) -> int:
        return int(p.name) if p.name.isdigit() else 10**9

    try:
        entries = list(kfd_nodes_root.iterdir())
    except OSError:
        return []

    gpus: list[dict[str, Any]] = []
    gpu_idx = 0
    for node_dir in sorted(entries, key=_node_sort_key):
        if not node_dir.is_dir():
            continue
        props_file = node_dir / "properties"
        if not props_file.is_file():
            continue
        try:
            text = props_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        props: dict[str, int] = {}
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                props[parts[0]] = int(parts[1])
        simd_count = props.get("simd_count", 0)
        if simd_count <= 0:
            # CPU-only KFD node
            continue
        gfx_ver = props.get("gfx_target_version", 0)
        major = gfx_ver // 10000
        minor = (gfx_ver % 10000) // 100
        stepping = gfx_ver % 100
        arch = f"gfx{major}{minor:x}{stepping:x}" if gfx_ver > 0 else "unknown"
        gpus.append(
            {
                "gpu_index": gpu_idx,
                "agent_id": int(node_dir.name) if node_dir.name.isdigit() else None,
                "name": arch,
                "gfx_target_version": gfx_ver,
                "simd_count": simd_count,
                "drm_render_minor": props.get("drm_render_minor"),
            }
        )
        gpu_idx += 1
    return gpus


def _run_rocminfo() -> str | None:
    """Invoke `rocminfo` if present on the system."""
    exe = shutil.which("rocminfo")
    if exe is None:
        rocm_bin = Path("/opt/rocm/bin/rocminfo")
        if rocm_bin.is_file():
            exe = str(rocm_bin)
        else:
            exe = "rocminfo"
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")
    }
    try:
        proc = subprocess.run(
            [exe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
            env=clean_env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return proc.stdout


def resolve_gfx1101_pinning(
    *,
    rocminfo_text: str | None = None,
    kfd_nodes_root: Path | None = None,
    allow_unpinned_when_no_gpu: bool = True,
) -> GpuPinResult:
    """Locate gfx1101 and return safe ROCR/HIP_VISIBLE_DEVICES index.

    Never selects an integrated GPU (e.g. Ryzen 7 9700X iGPU / gfx1036).
    Raises GpuPinningError if GPUs are present but none matches gfx1101.
    """
    target_arch = HARDWARE_SPEC["gpu"]["arch"]

    # 1. Primary source: rocminfo
    text = rocminfo_text if rocminfo_text is not None else _run_rocminfo()
    if text:
        gpus = parse_rocminfo_gpus(text)
        for gpu in gpus:
            if gpu.get("name", "").lower() == target_arch:
                return GpuPinResult(
                    target_arch=target_arch,
                    gpu_index=gpu["gpu_index"],
                    agent_id=gpu["agent_id"],
                    source="rocminfo",
                    detected_gpus=tuple(gpus),
                    pinned=True,
                    note=(
                        f"Pinned {target_arch} (Agent {gpu['agent_id']}, "
                        f"GPU index {gpu['gpu_index']}) from rocminfo."
                    ),
                )
        if gpus:
            found_names = ", ".join(g.get("name", "unknown") for g in gpus)
            raise GpuPinningError(
                f"Refusing to pin non-{target_arch} GPU (found: {found_names}). "
                f"RX 7800 XT ({target_arch}) was not detected in rocminfo."
            )

    # 2. Secondary source: KFD sysfs topology
    kfd_root = (
        kfd_nodes_root
        if kfd_nodes_root is not None
        else Path("/sys/class/kfd/kfd/topology/nodes")
    )
    sysfs_gpus = parse_kfd_sysfs_gpus(kfd_root)
    for gpu in sysfs_gpus:
        if gpu.get("name", "").lower() == target_arch:
            return GpuPinResult(
                target_arch=target_arch,
                gpu_index=gpu["gpu_index"],
                agent_id=gpu["agent_id"],
                source="sysfs_kfd",
                detected_gpus=tuple(sysfs_gpus),
                pinned=True,
                note=(
                    f"Pinned {target_arch} (KFD node {gpu['agent_id']}, "
                    f"GPU index {gpu['gpu_index']}) from KFD sysfs."
                ),
            )
    if sysfs_gpus:
        found_names = ", ".join(g.get("name", "unknown") for g in sysfs_gpus)
        raise GpuPinningError(
            f"Refusing to pin non-{target_arch} GPU (found: {found_names}). "
            f"RX 7800 XT ({target_arch}) was not detected in KFD sysfs."
        )

    if not allow_unpinned_when_no_gpu:
        raise GpuPinningError(
            f"No ROCm GPU detected via rocminfo or KFD sysfs; cannot pin {target_arch}."
        )

    return GpuPinResult(
        target_arch=target_arch,
        gpu_index=None,
        agent_id=None,
        source="unavailable",
        detected_gpus=(),
        pinned=False,
        note=(
            "Neither rocminfo nor KFD sysfs exposed any GPU in this environment "
            "(e.g. CI/sandbox). No iGPU was selected; re-run on target Linux host "
            "to bind ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES."
        ),
    )


# ---------------------------------------------------------------------------
# Display Output & OS Auto-Detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectionResult:
    """Outcome of automatic OS and display-output detection."""

    profile_name: str
    platform_id: str
    dgpu_drm_card: str | None
    dgpu_connectors: Mapping[str, str]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "platform_id": self.platform_id,
            "dgpu_drm_card": self.dgpu_drm_card,
            "dgpu_connectors": dict(self.dgpu_connectors),
            "reason": self.reason,
        }


def inspect_drm_dgpu_connectors(
    drm_root: Path = Path("/sys/class/drm"),
) -> tuple[str | None, dict[str, str]]:
    """Find the RX 7800 XT DRM card and read its connector statuses.

    Matches vendor 0x1002 and Navi 32 / RX 7800 XT PCI device ID (0x747e).
    Returns (card_name, {connector_name: status}).
    """
    if not drm_root.is_dir():
        return None, {}

    target_vendor = HARDWARE_SPEC["gpu"]["pci_vendor_id"].lower()
    target_devices = {d.lower() for d in HARDWARE_SPEC["gpu"]["pci_device_ids"]}

    try:
        drm_entries = list(drm_root.iterdir())
    except OSError:
        return None, {}

    card_re = re.compile(r"^card(\d+)$")

    def _card_sort_key(p: Path) -> tuple[int, str]:
        m = card_re.match(p.name)
        return (int(m.group(1)), p.name) if m else (10**9, p.name)

    dgpu_card: str | None = None

    for entry in sorted(drm_entries, key=_card_sort_key):
        if not card_re.match(entry.name):
            continue
        vendor_file = entry / "device" / "vendor"
        device_file = entry / "device" / "device"
        if not (vendor_file.is_file() and device_file.is_file()):
            continue
        try:
            vendor = vendor_file.read_text(encoding="utf-8", errors="replace").strip().lower()
            dev_id = device_file.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            continue
        if vendor == target_vendor and dev_id in target_devices:
            dgpu_card = entry.name
            break

    if dgpu_card is None:
        return None, {}

    connectors: dict[str, str] = {}
    prefix = f"{dgpu_card}-"
    for entry in sorted(drm_entries, key=lambda p: p.name):
        if not entry.name.startswith(prefix):
            continue
        status_file = entry / "status"
        if not status_file.is_file():
            continue
        try:
            status = status_file.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            continue
        connectors[entry.name] = status

    return dgpu_card, connectors


def detect_os_profile(
    *,
    platform_override: str | None = None,
    drm_root: Path = Path("/sys/class/drm"),
) -> DetectionResult:
    """Automatically detect Windows 11 WDDM vs Linux ROCm display/headless."""
    plat = (platform_override if platform_override is not None else sys.platform).lower()

    if plat.startswith("win") or plat in {"cygwin", "msys"}:
        return DetectionResult(
            profile_name=PROFILE_WIN11_WDDM,
            platform_id=plat,
            dgpu_drm_card=None,
            dgpu_connectors={},
            reason="Detected Windows host; selected win11_wddm profile.",
        )

    if plat.startswith("linux"):
        card, connectors = inspect_drm_dgpu_connectors(drm_root)
        if card is None:
            return DetectionResult(
                profile_name=PROFILE_LINUX_ROCM_DISPLAY,
                platform_id=plat,
                dgpu_drm_card=None,
                dgpu_connectors={},
                reason=(
                    "Detected Linux host, but RX 7800 XT DRM card was not visible in "
                    "sysfs; conservatively defaulting to linux_rocm_display (15.00 GiB)."
                ),
            )
        if not connectors:
            return DetectionResult(
                profile_name=PROFILE_LINUX_ROCM_DISPLAY,
                platform_id=plat,
                dgpu_drm_card=card,
                dgpu_connectors={},
                reason=(
                    f"Detected Linux host with RX 7800 XT ({card}), but no connector "
                    "status files found; conservatively defaulting to linux_rocm_display."
                ),
            )
        connected = [name for name, st in connectors.items() if st == "connected"]
        if connected:
            return DetectionResult(
                profile_name=PROFILE_LINUX_ROCM_DISPLAY,
                platform_id=plat,
                dgpu_drm_card=card,
                dgpu_connectors=connectors,
                reason=(
                    f"Detected Linux host with active dGPU display output on {card} "
                    f"({', '.join(connected)}); selected linux_rocm_display (15.00 GiB)."
                ),
            )
        return DetectionResult(
            profile_name=PROFILE_LINUX_ROCM_HEADLESS,
            platform_id=plat,
            dgpu_drm_card=card,
            dgpu_connectors=connectors,
            reason=(
                f"Detected Linux host with all connectors on {card} disconnected "
                "(iGPU display / dGPU compute-only); selected linux_rocm_headless (15.50 GiB)."
            ),
        )

    raise ProfileError(
        f"Unsupported platform '{plat}'. Only Windows 11 and Linux (Ubuntu 24.04.5 LTS) are supported."
    )


# ---------------------------------------------------------------------------
# NTFS Read-Only Model Allowance vs Writable Path Warning
# ---------------------------------------------------------------------------


def parse_proc_mounts(mounts_text: str) -> list[tuple[str, str, str]]:
    """Parse /proc/mounts lines into (device, mountpoint, fstype) tuples."""
    entries: list[tuple[str, str, str]] = []
    for raw_line in mounts_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        device = parts[0]
        mountpoint = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), parts[1])
        fstype = parts[2].lower()
        entries.append((device, mountpoint, fstype))
    return entries


def _read_proc_mounts() -> str:
    mounts_path = Path("/proc/mounts")
    if not mounts_path.is_file():
        return ""
    try:
        return mounts_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def detect_filesystem_type(
    target_path: str,
    mounts: Sequence[tuple[str, str, str]],
) -> tuple[str | None, str | None]:
    """Return (fstype, mountpoint) for the longest matching mount prefix."""
    normalized = os.path.normpath(target_path) if target_path.startswith("/") else os.path.abspath(target_path)
    best_mp: str | None = None
    best_fs: str | None = None
    best_len = -1

    for _dev, mp, fstype in mounts:
        norm_mp = os.path.normpath(mp)
        if norm_mp == "/":
            matched = normalized.startswith("/")
        else:
            matched = normalized == norm_mp or normalized.startswith(norm_mp + "/")
        if matched and len(norm_mp) > best_len:
            best_len = len(norm_mp)
            best_mp = norm_mp
            best_fs = fstype

    return best_fs, best_mp


def evaluate_ntfs_paths(
    profile: OSProfile,
    *,
    model_path: str | None = None,
    repo_path: str | None = None,
    build_path: str | None = None,
    cache_path: str | None = None,
    mounts_text: str | None = None,
) -> dict[str, Any]:
    """Enforce NTFS path policy.

    - Read-only model path on NTFS (e.g. /mnt/win_k/Models/...) is ALLOWED with NO warning.
    - Writable paths (repo, build, cache) on NTFS on Linux emit warnings.
    """
    warnings: list[str] = []
    checked: dict[str, dict[str, Any]] = {}

    if profile.os_family != "linux":
        for role, path_val in (
            ("model_read_only", model_path or profile.default_model_dir),
            ("repo_writable", repo_path),
            ("build_writable", build_path),
            ("cache_writable", cache_path),
        ):
            if path_val:
                checked[role] = {
                    "path": path_val,
                    "fstype": "ntfs_native_windows",
                    "allowed": True,
                    "warning": None,
                }
        return {"checked_paths": checked, "warnings": warnings}

    raw_mounts = mounts_text if mounts_text is not None else _read_proc_mounts()
    mounts = parse_proc_mounts(raw_mounts)

    effective_model_path = model_path or profile.default_model_dir
    model_fs, model_mp = detect_filesystem_type(effective_model_path, mounts)
    checked["model_read_only"] = {
        "path": effective_model_path,
        "fstype": model_fs,
        "mountpoint": model_mp,
        "allowed": True,
        "warning": None,
    }

    writable_targets = (
        ("repo_writable", repo_path),
        ("build_writable", build_path),
        ("cache_writable", cache_path),
    )
    for role, path_val in writable_targets:
        if not path_val:
            continue
        fs_type, mp = detect_filesystem_type(path_val, mounts)
        is_ntfs = fs_type in NTFS_FS_TYPES if fs_type else False
        warn_msg: str | None = None
        if is_ntfs:
            warn_msg = (
                f"Writable path '{role}' ({path_val}) is on NTFS mount '{mp}' "
                f"(fstype={fs_type}). Move repo/build/cache to native Linux ext4; "
                "only read-only model storage (e.g. /mnt/win_k/Models) should reside on NTFS."
            )
            warnings.append(warn_msg)
        checked[role] = {
            "path": path_val,
            "fstype": fs_type,
            "mountpoint": mp,
            "allowed": not is_ntfs,
            "warning": warn_msg,
        }

    return {"checked_paths": checked, "warnings": warnings}


# ---------------------------------------------------------------------------
# Forbidden Flag Validation & Environment Assembly
# ---------------------------------------------------------------------------


def validate_forbidden_flags(
    env_map: Mapping[str, str],
    profile: OSProfile,
) -> None:
    """Reject globally forbidden flags and OS-specific policy violations."""
    violations: list[str] = []

    for key, raw_val in env_map.items():
        val = str(raw_val).strip()
        if key in FORBIDDEN_ANY_SET_VARS:
            violations.append(
                f"{key} is strictly forbidden on all OS profiles (attempted value: {raw_val!r})."
            )
        elif key in FORBIDDEN_TRUTHY_FLAGS and val.lower() in TRUTHY_VALUES:
            violations.append(
                f"{key}={raw_val} is strictly forbidden on all OS profiles."
            )
        elif (
            key == "STRATA_HIP_GRAPH"
            and not profile.hip_graph_opt_in_allowed
            and val.lower() in TRUTHY_VALUES
        ):
            violations.append(
                f"STRATA_HIP_GRAPH={raw_val} is forbidden on {profile.name} "
                "(must remain forced to 0 on Windows 11 WDDM)."
            )

    if violations:
        raise ForbiddenConfigError(" ".join(violations))


def build_environment(
    profile: OSProfile,
    *,
    hip_graph_opt_in: bool = False,
    gpu_pin: GpuPinResult | None = None,
    model_path: str | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build strictly OS-separated environment variables for the selected profile."""
    if hip_graph_opt_in and not profile.hip_graph_opt_in_allowed:
        raise ForbiddenConfigError(
            f"STRATA_HIP_GRAPH opt-in is forbidden on {profile.name} (forced to 0)."
        )

    if extra_env:
        validate_forbidden_flags(extra_env, profile)

    hip_graph_val = "1" if hip_graph_opt_in else str(profile.hip_graph_default)

    env: dict[str, str] = {
        "STRATA_OS_PROFILE": profile.name,
        "STRATA_GPU_ARCH": HARDWARE_SPEC["gpu"]["arch"],
        "STRATA_VRAM_BUDGET_MIB": str(profile.budget.vram_mib),
        "STRATA_RAM_SOFT_LIMIT_MIB": str(profile.budget.ram_soft_mib),
        "STRATA_RAM_HARD_LIMIT_MIB": str(profile.budget.ram_hard_mib),
        "STRATA_ZERO_SSD": "1",
        "STRATA_HIP_GRAPH": hip_graph_val,
        "STRATA_TELEMETRY_BACKEND": profile.telemetry_backend,
        "STRATA_MODEL_DIR": model_path or profile.default_model_dir,
    }

    if profile.os_family == "windows":
        if profile.pal_disable_sdma:
            env["PAL_DISABLE_SDMA"] = "1"
    else:
        if gpu_pin is not None and gpu_pin.pinned and gpu_pin.gpu_index is not None:
            idx = str(gpu_pin.gpu_index)
            env["ROCR_VISIBLE_DEVICES"] = idx
            env["HIP_VISIBLE_DEVICES"] = idx

    if extra_env:
        for k, v in extra_env.items():
            env[k] = str(v)

    # Final invariant guard over the assembled environment.
    validate_forbidden_flags(env, profile)
    return env


# ---------------------------------------------------------------------------
# Launch Script Generation (PowerShell 7 / Bash)
# ---------------------------------------------------------------------------


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def render_launch_script(
    profile: OSProfile,
    env: Mapping[str, str],
    *,
    command: Sequence[str] | None = None,
) -> str:
    """Generate a PowerShell 7 script (Windows) or Bash script (Linux)."""
    unset_vars = sorted(FORBIDDEN_ANY_SET_VARS)
    disabled_flags = sorted(FORBIDDEN_TRUTHY_FLAGS)

    if profile.shell == "pwsh":
        lines = [
            "# Requires -Version 7.0",
            f"# Auto-generated Strata launcher for profile: {profile.name}",
            f"# VRAM: {profile.budget.vram_gib:.2f} GiB ({profile.budget.vram_mib} MiB) | "
            f"RAM soft/hard: {profile.budget.ram_soft_gib:.2f}/{profile.budget.ram_hard_gib:.2f} GiB",
            "Set-StrictMode -Version Latest",
            "$ErrorActionPreference = 'Stop'",
            "",
            "# Clear globally forbidden variables",
        ]
        for var in unset_vars:
            lines.append(f"Remove-Item -Path Env:{var} -ErrorAction SilentlyContinue")
        for flag in disabled_flags:
            lines.append(f"Remove-Item -Path Env:{flag} -ErrorAction SilentlyContinue")
        lines.append("")
        lines.append("# Profile-specific environment")
        for key, val in env.items():
            lines.append(f"$env:{key} = {_ps_quote(val)}")
        if command:
            rendered_cmd = " ".join(_ps_quote(arg) for arg in command)
            lines.extend(["", f"& {rendered_cmd}"])
        return "\n".join(lines) + "\n"

    # Bash launcher for Ubuntu 24.04.5 LTS + ROCm 10.2
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"# Auto-generated Strata launcher for profile: {profile.name}",
        f"# VRAM: {profile.budget.vram_gib:.2f} GiB ({profile.budget.vram_mib} MiB) | "
        f"RAM soft/hard: {profile.budget.ram_soft_gib:.2f}/{profile.budget.ram_hard_gib:.2f} GiB",
        "",
        "# Clear globally forbidden variables",
        "unset " + " ".join(unset_vars + disabled_flags),
        "",
        "# Profile-specific environment",
    ]
    for key, val in env.items():
        lines.append(f"export {key}={shlex.quote(val)}")
    if command:
        rendered_cmd = " ".join(shlex.quote(arg) for arg in command)
        lines.extend(["", f"exec {rendered_cmd}"])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# High-Level Orchestrator & CLI
# ---------------------------------------------------------------------------


def generate_profile_bundle(
    *,
    requested_profile: str = "auto",
    hip_graph_opt_in: bool = False,
    model_path: str | None = None,
    repo_path: str | None = None,
    build_path: str | None = None,
    cache_path: str | None = None,
    extra_env: Mapping[str, str] | None = None,
    command: Sequence[str] | None = None,
    platform_override: str | None = None,
    drm_root: Path = Path("/sys/class/drm"),
    rocminfo_text: str | None = None,
    kfd_nodes_root: Path | None = None,
    mounts_text: str | None = None,
    strict_gpu_pinning: bool = False,
) -> dict[str, Any]:
    """Resolve profile, validate invariants, pin gfx1101 on Linux, and render outputs."""
    detection: DetectionResult | None = None
    if requested_profile == "auto":
        detection = detect_os_profile(
            platform_override=platform_override,
            drm_root=drm_root,
        )
        profile = get_profile(detection.profile_name)
    else:
        profile = get_profile(requested_profile)

    gpu_pin: GpuPinResult | None = None
    if profile.requires_rocm_gpu_pinning:
        gpu_pin = resolve_gfx1101_pinning(
            rocminfo_text=rocminfo_text,
            kfd_nodes_root=kfd_nodes_root,
            allow_unpinned_when_no_gpu=not strict_gpu_pinning,
        )

    env = build_environment(
        profile,
        hip_graph_opt_in=hip_graph_opt_in,
        gpu_pin=gpu_pin,
        model_path=model_path,
        extra_env=extra_env,
    )

    ntfs_report = evaluate_ntfs_paths(
        profile,
        model_path=model_path,
        repo_path=repo_path,
        build_path=build_path,
        cache_path=cache_path,
        mounts_text=mounts_text,
    )

    script = render_launch_script(profile, env, command=command)

    return {
        "schema_version": "1.0",
        "hardware": HARDWARE_SPEC,
        "requested_profile": requested_profile,
        "detection": detection.to_dict() if detection else None,
        "profile": profile.to_dict(),
        "gpu_pinning": gpu_pin.to_dict() if gpu_pin else None,
        "environment": env,
        "forbidden_policy": {
            "forbidden_truthy_flags": sorted(FORBIDDEN_TRUTHY_FLAGS),
            "forbidden_any_set_vars": sorted(FORBIDDEN_ANY_SET_VARS),
            "win11_wddm_hip_graph_forced_zero": True,
        },
        "ntfs_policy": ntfs_report,
        "launch_script": {
            "shell": profile.shell,
            "content": script,
        },
    }


def _parse_kv_pairs(pairs: Sequence[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ProfileError(f"Invalid --env argument '{item}'. Expected KEY=VALUE.")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            raise ProfileError(f"Invalid --env argument '{item}'. Invalid environment variable name '{k}'.")
        parsed[k] = v
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "RX 7800 XT dual-OS auto-detection & strictly separated profile generator "
            "(Windows 11 WDDM / Ubuntu 24.04.5 LTS + ROCm 10.2)."
        )
    )
    parser.add_argument(
        "--profile",
        choices=("auto",) + VALID_PROFILES,
        default="auto",
        help="Target OS profile or 'auto' for host/display auto-detection (default: auto).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit full profile, environment, pinning, NTFS policy, and launch script as JSON.",
    )
    parser.add_argument(
        "--script",
        action="store_true",
        help="Emit only the generated PowerShell 7 or Bash launch script.",
    )
    parser.add_argument(
        "--hip-graph",
        action="store_true",
        help="Opt-in to STRATA_HIP_GRAPH=1 (allowed on Linux profiles only; rejected on win11_wddm).",
    )
    parser.add_argument("--model-path", default=None, help="Read-only model directory or file path.")
    parser.add_argument("--repo-path", default=None, help="Writable repository directory path.")
    parser.add_argument("--build-path", default=None, help="Writable build directory path.")
    parser.add_argument("--cache-path", default=None, help="Writable cache directory path.")
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Additional environment variable override (validated against forbidden flags).",
    )
    parser.add_argument(
        "--strict-gpu-pinning",
        action="store_true",
        help="Fail on Linux if gfx1101 cannot be detected via rocminfo or KFD sysfs.",
    )
    parser.add_argument(
        "--command",
        nargs=argparse.REMAINDER,
        default=None,
        help="Optional command to execute at the end of the generated launch script.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        extra_env = _parse_kv_pairs(args.env)
        bundle = generate_profile_bundle(
            requested_profile=args.profile,
            hip_graph_opt_in=args.hip_graph,
            model_path=args.model_path,
            repo_path=args.repo_path,
            build_path=args.build_path,
            cache_path=args.cache_path,
            extra_env=extra_env,
            command=args.command if args.command else None,
            strict_gpu_pinning=args.strict_gpu_pinning,
        )
    except ProfileError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(bundle, indent=2, ensure_ascii=False))
        return 0

    if args.script:
        sys.stdout.write(bundle["launch_script"]["content"])
        return 0

    prof = bundle["profile"]
    b = prof["budget"]
    print(f"Profile:    {prof['name']} ({prof['os_family']} / {prof['display_mode']})")
    print(f"VRAM:       {b['vram_gib']:.2f} GiB ({b['vram_mib']} MiB)")
    print(
        f"RAM Limits: soft {b['ram_soft_gib']:.2f} GiB ({b['ram_soft_mib']} MiB) / "
        f"hard {b['ram_hard_gib']:.2f} GiB ({b['ram_hard_mib']} MiB)"
    )
    print(f"Telemetry:  {prof['telemetry_backend']}")
    print(f"Shell:      {prof['shell']}")
    if bundle["gpu_pinning"]:
        pin = bundle["gpu_pinning"]
        print(f"GPU Pin:    pinned={pin['pinned']} index={pin['gpu_index']} ({pin['note']})")
    for warn in bundle["ntfs_policy"]["warnings"]:
        print(f"WARNING:    {warn}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
