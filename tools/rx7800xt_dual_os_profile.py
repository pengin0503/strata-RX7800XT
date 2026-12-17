#!/usr/bin/env python3
"""Dual-OS auto-detection and strictly separated profile generator for RX 7800 XT.

Hardware: AMD Radeon RX 7800 XT 16 GB (gfx1101, 60 CUs, Wave32, 64 MiB MALL, 212 W PPT) +
          AMD Ryzen 7 9700X (8C/16T AVX-512, iGPU) + 32 GB DDR5-5600 (0-SSD).
OS:       Windows 11 (WDDM) / Ubuntu 24.04.5 LTS + ROCm 10.2 (apt amdrocm10.2-gfx1101).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any, Mapping, Sequence

HARDWARE_SPEC: dict[str, Any] = {
    "gpu": {
        "name": "AMD Radeon RX 7800 XT 16 GB", "arch": "gfx1101", "kfd_gfx_target_version": 110001,
        "pci_vendor_id": "0x1002", "pci_device_ids": ("0x747e",), "compute_units": 60,
        "wavefront_size": 32, "mall_mib": 64, "ppt_watts": 212, "vram_total_gib": 16.0,
    },
    "cpu": {"name": "AMD Ryzen 7 9700X", "cores": 8, "threads": 16, "isa": "AVX-512", "has_igpu": True},
    "ram": {"total_gib": 32, "spec": "DDR5-5600", "zero_ssd_strict": True},
    "linux_rocm": {
        "distro": "Ubuntu 24.04.5 LTS", "rocm_version": "10.2", "install_method": "apt",
        "packages": ("amdrocm10.2-gfx1101", "amdrocm-core-sdk10.2-gfx1101"), "amdgpu_install_supported": False,
    },
}

PROFILE_WIN11_WDDM = "win11_wddm"
PROFILE_LINUX_ROCM_DISPLAY = "linux_rocm_display"
PROFILE_LINUX_ROCM_HEADLESS = "linux_rocm_headless"
VALID_PROFILES: tuple[str, ...] = (PROFILE_WIN11_WDDM, PROFILE_LINUX_ROCM_DISPLAY, PROFILE_LINUX_ROCM_HEADLESS)

FORBIDDEN_TRUTHY_FLAGS: frozenset[str] = frozenset({"STRATA_KV_FP8", "STRATA_HC_Q8"})
FORBIDDEN_ANY_SET_VARS: frozenset[str] = frozenset({"STRATA_DRIVE_TEMP", "GPU_MAX_HW_QUEUES", "HSA_OVERRIDE_GFX_VERSION"})
NTFS_FS_TYPES: frozenset[str] = frozenset({"ntfs", "ntfs3", "fuseblk", "fuse.ntfs", "fuse.ntfs-3g", "ntfs-3g"})
TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})

_AGENT_RE = re.compile(r"^\s*Agent\s+(\d+)\s*$")
_KV_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 /\-]*?):\s*(.+?)\s*$")
_CARD_RE = re.compile(r"^card(\d+)$")
_MOUNT_OCTAL_RE = re.compile(r"\\([0-7]{3})")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ROCM_FIELD_MAP: dict[str, str] = {"Name": "name", "Marketing Name": "marketing_name", "Device Type": "device_type", "Uuid": "uuid"}


class ProfileError(Exception):
    """Base error for RX 7800 XT dual-OS profile generation."""


class ForbiddenConfigError(ProfileError):
    """Raised when a globally or OS-specifically forbidden flag is requested."""


class GpuPinningError(ProfileError):
    """Raised when gfx1101 cannot be safely isolated from an iGPU."""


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
        return asdict(self)


# Each profile owns its own independent MemoryBudget instance (never shared across OS profiles).
_WIN11_WDDM_PROFILE = OSProfile(
    PROFILE_WIN11_WDDM, "windows", "wddm_dgpu_display", "pwsh",
    MemoryBudget(14.50, 14848, 24.50, 25088, 25.50, 26112),
    0, False, True, "HWiNFO64", r"K:\Models", False,
)
_LINUX_ROCM_DISPLAY_PROFILE = OSProfile(
    PROFILE_LINUX_ROCM_DISPLAY, "linux", "dgpu_display", "bash",
    MemoryBudget(15.00, 15360, 25.50, 26112, 26.50, 27136),
    0, True, False, "sysfs_hwmon+amd-smi", "/mnt/win_k/Models", True,
)
_LINUX_ROCM_HEADLESS_PROFILE = OSProfile(
    PROFILE_LINUX_ROCM_HEADLESS, "linux", "igpu_display_dgpu_compute", "bash",
    MemoryBudget(15.50, 15872, 25.50, 26112, 26.50, 27136),
    0, True, False, "sysfs_hwmon+amd-smi", "/mnt/win_k/Models", True,
)
_PROFILES: dict[str, OSProfile] = {
    PROFILE_WIN11_WDDM: _WIN11_WDDM_PROFILE,
    PROFILE_LINUX_ROCM_DISPLAY: _LINUX_ROCM_DISPLAY_PROFILE,
    PROFILE_LINUX_ROCM_HEADLESS: _LINUX_ROCM_HEADLESS_PROFILE,
}


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None
    except OSError:
        return None


def get_profile(name: str) -> OSProfile:
    """Return the strictly separated OSProfile by canonical name."""
    if (profile := _PROFILES.get(name)) is None:
        raise ProfileError(f"Unknown profile '{name}'. Valid profiles: {', '.join(VALID_PROFILES)}")
    return profile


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
        d = asdict(self)
        d["detected_gpus"] = list(self.detected_gpus)
        return d


def parse_rocminfo_gpus(rocminfo_text: str) -> list[dict[str, Any]]:
    """Parse GPU agents from `rocminfo` output in 0-based GPU enumeration order."""
    agents: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in rocminfo_text.splitlines():
        if m_agent := _AGENT_RE.match(line):
            current = {"agent_id": int(m_agent.group(1))}
            agents.append(current)
        elif current is not None and (m_kv := _KV_RE.match(line)):
            fn = _ROCM_FIELD_MAP.get(m_kv.group(1).strip())
            if fn and fn not in current:
                val = m_kv.group(2).strip()
                current[fn] = val.upper() if fn == "device_type" else val
    gpus: list[dict[str, Any]] = []
    for ag in agents:
        if ag.get("device_type") == "GPU":
            gpus.append({
                "gpu_index": len(gpus), "agent_id": ag["agent_id"], "name": ag.get("name", ""),
                "marketing_name": ag.get("marketing_name", ""), "uuid": ag.get("uuid", ""),
            })
    return gpus


def parse_kfd_sysfs_gpus(kfd_nodes_root: Path = Path("/sys/class/kfd/kfd/topology/nodes")) -> list[dict[str, Any]]:
    """Inspect KFD sysfs topology nodes to enumerate GPU nodes and gfx versions."""
    if not kfd_nodes_root.is_dir():
        return []
    try:
        entries = sorted(kfd_nodes_root.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 10**9)
    except OSError:
        return []
    gpus: list[dict[str, Any]] = []
    for node_dir in entries:
        if not node_dir.is_dir() or (text := _read_text(node_dir / "properties")) is None:
            continue
        props: dict[str, int] = {}
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) == 2:
                try:
                    props[parts[0]] = int(parts[1])
                except ValueError:
                    pass
        if (simd := props.get("simd_count", 0)) <= 0:
            continue
        gv = props.get("gfx_target_version", 0)
        arch = f"gfx{gv // 10000}{(gv % 10000) // 100:x}{gv % 100:x}" if gv > 0 else "unknown"
        gpus.append({
            "gpu_index": len(gpus), "agent_id": int(node_dir.name) if node_dir.name.isdigit() else None,
            "name": arch, "gfx_target_version": gv, "simd_count": simd, "drm_render_minor": props.get("drm_render_minor"),
        })
    return gpus


def _run_rocminfo() -> str | None:
    """Invoke `rocminfo` if present on the system."""
    exe = shutil.which("rocminfo") or (str(p) if (p := Path("/opt/rocm/bin/rocminfo")).is_file() else "rocminfo")
    clean_env = {k: v for k, v in os.environ.items() if k not in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
    try:
        proc = subprocess.run([exe], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False, env=clean_env)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 and proc.stdout.strip() else None


def _match_target_gpu(
    gpus: Sequence[dict[str, Any]], target_arch: str, source: str, id_label: str, source_desc: str,
) -> GpuPinResult | None:
    for gpu in gpus:
        if gpu.get("name", "").lower() == target_arch:
            return GpuPinResult(
                target_arch, gpu["gpu_index"], gpu["agent_id"], source, tuple(gpus), True,
                f"Pinned {target_arch} ({id_label} {gpu['agent_id']}, GPU index {gpu['gpu_index']}) from {source_desc}.",
            )
    if gpus:
        found = ", ".join(g.get("name", "unknown") for g in gpus)
        raise GpuPinningError(f"Refusing to pin non-{target_arch} GPU (found: {found}). RX 7800 XT ({target_arch}) was not detected in {source_desc}.")
    return None


def resolve_gfx1101_pinning(
    *, rocminfo_text: str | None = None, kfd_nodes_root: Path | None = None, allow_unpinned_when_no_gpu: bool = True,
) -> GpuPinResult:
    """Locate gfx1101 and return safe ROCR/HIP_VISIBLE_DEVICES index."""
    target = HARDWARE_SPEC["gpu"]["arch"]
    text = rocminfo_text if rocminfo_text is not None else _run_rocminfo()
    if text and (res := _match_target_gpu(parse_rocminfo_gpus(text), target, "rocminfo", "Agent", "rocminfo")) is not None:
        return res
    kfd_root = kfd_nodes_root if kfd_nodes_root is not None else Path("/sys/class/kfd/kfd/topology/nodes")
    if (res := _match_target_gpu(parse_kfd_sysfs_gpus(kfd_root), target, "sysfs_kfd", "KFD node", "KFD sysfs")) is not None:
        return res
    if not allow_unpinned_when_no_gpu:
        raise GpuPinningError(f"No ROCm GPU detected via rocminfo or KFD sysfs; cannot pin {target}.")
    return GpuPinResult(
        target, None, None, "unavailable", (), False,
        "Neither rocminfo nor KFD sysfs exposed any GPU in this environment (e.g. CI/sandbox). No iGPU was selected; re-run on target Linux host to bind ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES.",
    )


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
            "profile_name": self.profile_name, "platform_id": self.platform_id,
            "dgpu_drm_card": self.dgpu_drm_card, "dgpu_connectors": dict(self.dgpu_connectors), "reason": self.reason,
        }


def inspect_drm_dgpu_connectors(drm_root: Path = Path("/sys/class/drm")) -> tuple[str | None, dict[str, str]]:
    """Find the RX 7800 XT DRM card (0x1002:0x747e) and read its connector statuses."""
    if not drm_root.is_dir():
        return None, {}
    try:
        drm_entries = list(drm_root.iterdir())
    except OSError:
        return None, {}
    target_vendor = HARDWARE_SPEC["gpu"]["pci_vendor_id"].lower()
    target_devices = {d.lower() for d in HARDWARE_SPEC["gpu"]["pci_device_ids"]}
    cards = sorted(((int(m.group(1)), e) for e in drm_entries if (m := _CARD_RE.match(e.name))), key=lambda p: p[0])
    dgpu_card: str | None = None
    for _, entry in cards:
        vendor, dev_id = _read_text(entry / "device" / "vendor"), _read_text(entry / "device" / "device")
        if vendor and dev_id and vendor.strip().lower() == target_vendor and dev_id.strip().lower() in target_devices:
            dgpu_card = entry.name
            break
    if dgpu_card is None:
        return None, {}
    prefix = f"{dgpu_card}-"
    connectors = {
        e.name: st.strip().lower()
        for e in sorted(drm_entries, key=lambda p: p.name)
        if e.name.startswith(prefix) and (st := _read_text(e / "status")) is not None
    }
    return dgpu_card, connectors


def detect_os_profile(*, platform_override: str | None = None, drm_root: Path = Path("/sys/class/drm")) -> DetectionResult:
    """Automatically detect Windows 11 WDDM vs Linux ROCm display/headless."""
    plat = (platform_override if platform_override is not None else sys.platform).lower()
    if plat.startswith("win") or plat in {"cygwin", "msys"}:
        return DetectionResult(PROFILE_WIN11_WDDM, plat, None, {}, "Detected Windows host; selected win11_wddm profile.")
    if plat.startswith("linux"):
        card, connectors = inspect_drm_dgpu_connectors(drm_root)
        if card is None:
            prof, reason = PROFILE_LINUX_ROCM_DISPLAY, "Detected Linux host, but RX 7800 XT DRM card was not visible in sysfs; conservatively defaulting to linux_rocm_display (15.00 GiB)."
        elif not connectors:
            prof, reason = PROFILE_LINUX_ROCM_DISPLAY, f"Detected Linux host with RX 7800 XT ({card}), but no connector status files found; conservatively defaulting to linux_rocm_display."
        elif connected := [n for n, st in connectors.items() if st == "connected"]:
            prof, reason = PROFILE_LINUX_ROCM_DISPLAY, f"Detected Linux host with active dGPU display output on {card} ({', '.join(connected)}); selected linux_rocm_display (15.00 GiB)."
        else:
            prof, reason = PROFILE_LINUX_ROCM_HEADLESS, f"Detected Linux host with all connectors on {card} disconnected (iGPU display / dGPU compute-only); selected linux_rocm_headless (15.50 GiB)."
        return DetectionResult(prof, plat, card, connectors, reason)
    raise ProfileError(f"Unsupported platform '{plat}'. Only Windows 11 and Linux (Ubuntu 24.04.5 LTS) are supported.")


def parse_proc_mounts(mounts_text: str) -> list[tuple[str, str, str]]:
    """Parse /proc/mounts lines into (device, mountpoint, fstype) tuples."""
    entries: list[tuple[str, str, str]] = []
    for raw in mounts_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or len(parts := line.split()) < 3:
            continue
        entries.append((parts[0], _MOUNT_OCTAL_RE.sub(lambda m: chr(int(m.group(1), 8)), parts[1]), parts[2].lower()))
    return entries


def _read_proc_mounts() -> str:
    return _read_text(Path("/proc/mounts")) or ""


def detect_filesystem_type(target_path: str, mounts: Sequence[tuple[str, str, str]]) -> tuple[str | None, str | None]:
    """Return (fstype, mountpoint) for the longest matching mount prefix."""
    norm = os.path.normpath(target_path) if target_path.startswith("/") else os.path.abspath(target_path)
    best_fs, best_mp, best_len = None, None, -1
    for _dev, mp, fstype in mounts:
        nmp = os.path.normpath(mp)
        matched = norm.startswith("/") if nmp == "/" else (norm == nmp or norm.startswith(nmp + "/"))
        if matched and len(nmp) > best_len:
            best_len, best_mp, best_fs = len(nmp), nmp, fstype
    return best_fs, best_mp


def evaluate_ntfs_paths(
    profile: OSProfile, *, model_path: str | None = None, repo_path: str | None = None,
    build_path: str | None = None, cache_path: str | None = None, mounts_text: str | None = None,
) -> dict[str, Any]:
    """Enforce NTFS path policy (allow read-only models on NTFS; warn on writable NTFS paths on Linux)."""
    warnings: list[str] = []
    checked: dict[str, dict[str, Any]] = {}
    eff_model = model_path or profile.default_model_dir
    writable = (("repo_writable", repo_path), ("build_writable", build_path), ("cache_writable", cache_path))

    if profile.os_family != "linux":
        for role, pval in (("model_read_only", eff_model), *writable):
            if pval:
                checked[role] = {"path": pval, "fstype": "ntfs_native_windows", "allowed": True, "warning": None}
        return {"checked_paths": checked, "warnings": warnings}

    mounts = parse_proc_mounts(mounts_text if mounts_text is not None else _read_proc_mounts())
    m_fs, m_mp = detect_filesystem_type(eff_model, mounts)
    checked["model_read_only"] = {"path": eff_model, "fstype": m_fs, "mountpoint": m_mp, "allowed": True, "warning": None}
    for role, pval in writable:
        if not pval:
            continue
        fs_type, mp = detect_filesystem_type(pval, mounts)
        is_ntfs = bool(fs_type and fs_type in NTFS_FS_TYPES)
        warn = (
            f"Writable path '{role}' ({pval}) is on NTFS mount '{mp}' (fstype={fs_type}). "
            "Move repo/build/cache to native Linux ext4; only read-only model storage (e.g. /mnt/win_k/Models) should reside on NTFS."
        ) if is_ntfs else None
        if warn:
            warnings.append(warn)
        checked[role] = {"path": pval, "fstype": fs_type, "mountpoint": mp, "allowed": not is_ntfs, "warning": warn}
    return {"checked_paths": checked, "warnings": warnings}


def validate_forbidden_flags(env_map: Mapping[str, str], profile: OSProfile) -> None:
    """Reject globally forbidden flags and OS-specific policy violations."""
    violations: list[str] = []
    for key, raw_val in env_map.items():
        val_low = str(raw_val).strip().lower()
        if key in FORBIDDEN_ANY_SET_VARS:
            violations.append(f"{key} is strictly forbidden on all OS profiles (attempted value: {raw_val!r}).")
        elif key in FORBIDDEN_TRUTHY_FLAGS and val_low in TRUTHY_VALUES:
            violations.append(f"{key}={raw_val} is strictly forbidden on all OS profiles.")
        elif key == "STRATA_HIP_GRAPH" and not profile.hip_graph_opt_in_allowed and val_low in TRUTHY_VALUES:
            violations.append(f"STRATA_HIP_GRAPH={raw_val} is forbidden on {profile.name} (must remain forced to 0 on Windows 11 WDDM).")
    if violations:
        raise ForbiddenConfigError(" ".join(violations))


def build_environment(
    profile: OSProfile, *, hip_graph_opt_in: bool = False, gpu_pin: GpuPinResult | None = None,
    model_path: str | None = None, extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build strictly OS-separated environment variables for the selected profile."""
    if hip_graph_opt_in and not profile.hip_graph_opt_in_allowed:
        raise ForbiddenConfigError(f"STRATA_HIP_GRAPH opt-in is forbidden on {profile.name} (forced to 0).")
    if extra_env:
        validate_forbidden_flags(extra_env, profile)
    env: dict[str, str] = {
        "STRATA_OS_PROFILE": profile.name,
        "STRATA_GPU_ARCH": HARDWARE_SPEC["gpu"]["arch"],
        "STRATA_VRAM_BUDGET_MIB": str(profile.budget.vram_mib),
        "STRATA_RAM_SOFT_LIMIT_MIB": str(profile.budget.ram_soft_mib),
        "STRATA_RAM_HARD_LIMIT_MIB": str(profile.budget.ram_hard_mib),
        "STRATA_ZERO_SSD": "1",
        "STRATA_HIP_GRAPH": "1" if hip_graph_opt_in else str(profile.hip_graph_default),
        "STRATA_TELEMETRY_BACKEND": profile.telemetry_backend,
        "STRATA_MODEL_DIR": model_path or profile.default_model_dir,
    }
    if profile.os_family == "windows":
        if profile.pal_disable_sdma:
            env["PAL_DISABLE_SDMA"] = "1"
    elif gpu_pin is not None and gpu_pin.pinned and gpu_pin.gpu_index is not None:
        env["ROCR_VISIBLE_DEVICES"] = env["HIP_VISIBLE_DEVICES"] = str(gpu_pin.gpu_index)
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    validate_forbidden_flags(env, profile)
    return env


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def render_launch_script(profile: OSProfile, env: Mapping[str, str], *, command: Sequence[str] | None = None) -> str:
    """Generate a PowerShell 7 script (Windows) or Bash script (Linux)."""
    clear_vars = sorted(FORBIDDEN_ANY_SET_VARS) + sorted(FORBIDDEN_TRUTHY_FLAGS)
    budget_comment = (
        f"# VRAM: {profile.budget.vram_gib:.2f} GiB ({profile.budget.vram_mib} MiB) | "
        f"RAM soft/hard: {profile.budget.ram_soft_gib:.2f}/{profile.budget.ram_hard_gib:.2f} GiB"
    )
    if profile.shell == "pwsh":
        lines = [
            "# Requires -Version 7.0", f"# Auto-generated Strata launcher for profile: {profile.name}",
            budget_comment, "Set-StrictMode -Version Latest", "$ErrorActionPreference = 'Stop'", "",
            "# Clear globally forbidden variables",
            *(f"Remove-Item -Path Env:{v} -ErrorAction SilentlyContinue" for v in clear_vars), "",
            "# Profile-specific environment", *(f"$env:{k} = {_ps_quote(v)}" for k, v in env.items()),
        ]
        if command:
            lines.extend(["", "& " + " ".join(_ps_quote(a) for a in command)])
    else:
        lines = [
            "#!/usr/bin/env bash", "set -euo pipefail",
            f"# Auto-generated Strata launcher for profile: {profile.name}", budget_comment, "",
            "# Clear globally forbidden variables", "unset " + " ".join(clear_vars), "",
            "# Profile-specific environment", *(f"export {k}={shlex.quote(v)}" for k, v in env.items()),
        ]
        if command:
            lines.extend(["", "exec " + " ".join(shlex.quote(a) for a in command)])
    return "\n".join(lines) + "\n"


def generate_profile_bundle(
    *, requested_profile: str = "auto", hip_graph_opt_in: bool = False,
    model_path: str | None = None, repo_path: str | None = None, build_path: str | None = None,
    cache_path: str | None = None, extra_env: Mapping[str, str] | None = None,
    command: Sequence[str] | None = None, platform_override: str | None = None,
    drm_root: Path = Path("/sys/class/drm"), rocminfo_text: str | None = None,
    kfd_nodes_root: Path | None = None, mounts_text: str | None = None, strict_gpu_pinning: bool = False,
) -> dict[str, Any]:
    """Resolve profile, validate invariants, pin gfx1101 on Linux, and render outputs."""
    detection = detect_os_profile(platform_override=platform_override, drm_root=drm_root) if requested_profile == "auto" else None
    profile = get_profile(detection.profile_name if detection else requested_profile)
    gpu_pin = resolve_gfx1101_pinning(
        rocminfo_text=rocminfo_text, kfd_nodes_root=kfd_nodes_root, allow_unpinned_when_no_gpu=not strict_gpu_pinning,
    ) if profile.requires_rocm_gpu_pinning else None
    env = build_environment(profile, hip_graph_opt_in=hip_graph_opt_in, gpu_pin=gpu_pin, model_path=model_path, extra_env=extra_env)
    ntfs_report = evaluate_ntfs_paths(profile, model_path=model_path, repo_path=repo_path, build_path=build_path, cache_path=cache_path, mounts_text=mounts_text)
    return {
        "schema_version": "1.0", "hardware": HARDWARE_SPEC, "requested_profile": requested_profile,
        "detection": detection.to_dict() if detection else None, "profile": profile.to_dict(),
        "gpu_pinning": gpu_pin.to_dict() if gpu_pin else None, "environment": env,
        "forbidden_policy": {
            "forbidden_truthy_flags": sorted(FORBIDDEN_TRUTHY_FLAGS),
            "forbidden_any_set_vars": sorted(FORBIDDEN_ANY_SET_VARS),
            "win11_wddm_hip_graph_forced_zero": True,
        },
        "ntfs_policy": ntfs_report,
        "launch_script": {"shell": profile.shell, "content": render_launch_script(profile, env, command=command)},
    }


def _parse_kv_pairs(pairs: Sequence[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ProfileError(f"Invalid --env argument '{item}'. Expected KEY=VALUE.")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k or not _ENV_KEY_RE.match(k):
            raise ProfileError(f"Invalid --env argument '{item}'. Invalid environment variable name '{k}'.")
        parsed[k] = v
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RX 7800 XT dual-OS auto-detection & strictly separated profile generator (Windows 11 WDDM / Ubuntu 24.04.5 LTS + ROCm 10.2).")
    p.add_argument("--profile", choices=("auto",) + VALID_PROFILES, default="auto", help="Target OS profile or 'auto' for host/display auto-detection (default: auto).")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit full profile, environment, pinning, NTFS policy, and launch script as JSON.")
    p.add_argument("--script", action="store_true", help="Emit only the generated PowerShell 7 or Bash launch script.")
    p.add_argument("--hip-graph", action="store_true", help="Opt-in to STRATA_HIP_GRAPH=1 (allowed on Linux profiles only; rejected on win11_wddm).")
    p.add_argument("--model-path", default=None, help="Read-only model directory or file path.")
    p.add_argument("--repo-path", default=None, help="Writable repository directory path.")
    p.add_argument("--build-path", default=None, help="Writable build directory path.")
    p.add_argument("--cache-path", default=None, help="Writable cache directory path.")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="Additional environment variable override (validated against forbidden flags).")
    p.add_argument("--strict-gpu-pinning", action="store_true", help="Fail on Linux if gfx1101 cannot be detected via rocminfo or KFD sysfs.")
    p.add_argument("--command", nargs=argparse.REMAINDER, default=None, help="Optional command to execute at the end of the generated launch script.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        bundle = generate_profile_bundle(
            requested_profile=args.profile, hip_graph_opt_in=args.hip_graph, model_path=args.model_path,
            repo_path=args.repo_path, build_path=args.build_path, cache_path=args.cache_path,
            extra_env=_parse_kv_pairs(args.env), command=args.command or None, strict_gpu_pinning=args.strict_gpu_pinning,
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
    print(f"RAM Limits: soft {b['ram_soft_gib']:.2f} GiB ({b['ram_soft_mib']} MiB) / hard {b['ram_hard_gib']:.2f} GiB ({b['ram_hard_mib']} MiB)")
    print(f"Telemetry:  {prof['telemetry_backend']}")
    print(f"Shell:      {prof['shell']}")
    if pin := bundle["gpu_pinning"]:
        print(f"GPU Pin:    pinned={pin['pinned']} index={pin['gpu_index']} ({pin['note']})")
    for warn in bundle["ntfs_policy"]["warnings"]:
        print(f"WARNING:    {warn}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
