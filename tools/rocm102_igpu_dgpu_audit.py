#!/usr/bin/env python3
"""Preflight audit tool for pengin0503/Strata on Ubuntu 24.04.5 LTS + ROCm 10.2.

Audits:
  1. Direct apt installation of ROCm 10.2 packages via dpkg-query
     (amdrocm10.2-gfx1101, amdrocm-core-sdk10.2-gfx1101; amdgpu-install is NOT used).
  2. rocminfo agent topology (Agent 2 = gfx1101 / AMD Radeon RX 7800 XT / KERNEL_DISPATCH)
     and exact ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES excluding the Ryzen 7 9700X iGPU.
  3. /sys/class/drm/card*/ display state -> linux_rocm_display (15360 MiB) vs
     linux_rocm_headless (15872 MiB).
  4. /proc/mounts read-only (ro) NTFS mount of Windows K:\\Models (nvme1n1).
  5. Kernel/runtime invariants: vm.swappiness=0, THP, RLIMIT_MEMLOCK>=16 GiB,
     /dev/kfd R/W access, and render/video group membership.

Pure Python standard library only; supports --hardware-free --json and --mock-* overrides.
"""

from __future__ import annotations

import argparse
import grp
import json
import os
import re
import resource
import shutil
import signal
import stat
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "1.0.0"
GIB = 1024 * 1024 * 1024
MIB = 1024 * 1024

REQUIRED_ROCM_PACKAGES: tuple[str, ...] = ("amdrocm10.2-gfx1101", "amdrocm-core-sdk10.2-gfx1101")
TARGET_GFX_ARCH = "gfx1101"
TARGET_GPU_MARKETING = "AMD Radeon RX 7800 XT"
AMD_PCI_VENDOR_ID = "0x1002"
RX7800XT_PCI_DEVICE_ID = "0x747e"
AMD_IGPU_PCI_DEVICE_IDS: frozenset[str] = frozenset({"0x164e", "0x15bf", "0x15c8"})
NVIDIA_PCI_VENDOR_ID = "0x10de"
RTX3060_PCI_DEVICE_IDS: frozenset[str] = frozenset({"0x2503", "0x2504", "0x2487"})
MEMLOCK_MIN_BYTES = 16 * GIB
NTFS_FSTYPES: frozenset[str] = frozenset({"ntfs", "ntfs3", "fuseblk"})
REQUIRED_GPU_GROUPS: tuple[str, ...] = ("render", "video")

STRATA_LINUX_PROFILES: dict[str, dict[str, Any]] = {
    "linux_rocm_display": {
        "profile_name": "linux_rocm_display",
        "display_mode": "dgpu_display",
        "vram_cap_gib": 15.0,
        "vram_cap_mib": 15360,
    },
    "linux_rocm_headless": {
        "profile_name": "linux_rocm_headless",
        "display_mode": "igpu_headless",
        "vram_cap_gib": 15.5,
        "vram_cap_mib": 15872,
    },
}

# Precompiled regexes
_DPKG_LINE_RE = re.compile(r"^([a-zA-Z]{2})\s+(\S+)\s+(\S+)")
_AGENT_HEADER_RE = re.compile(r"^\s*Agent\s+(\d+)\s*$")
_ROCMINFO_KV_RE = re.compile(r"^\s{1,4}([A-Za-z0-9 _/()-]+?):\s*(.*)$")
_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")
_CC_RE = re.compile(r"^(\d+)\.(\d+)$")
_DRM_CARD_RE = re.compile(r"^card(\d+)$")
_THP_BRACKET_RE = re.compile(r"\[([a-zA-Z0-9_-]+)\]")

HARDWARE_FREE_DPKG_OUTPUT = (
    "amdrocm10.2-gfx1101\tinstall ok installed\t10.2.0.100200-1~24.04\n"
    "amdrocm-core-sdk10.2-gfx1101\tinstall ok installed\t10.2.0.100200-1~24.04\n"
)

HARDWARE_FREE_ROCMINFO_OUTPUT = """\
ROCk module version 6.12.12 is loaded
=====================
HSA System Attributes
=====================
Runtime Version:         1.15
Runtime Ext Version:     1.7

==========
HSA Agents
==========
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 9700X 8-Core Processor
  Uuid:                    CPU-XX
  Marketing Name:          AMD Ryzen 7 9700X 8-Core Processor
  Vendor Name:             CPU
  Feature:                 None specified
  Profile:                 FULL_PROFILE
  Device Type:             CPU
  Compute Unit:            16
*******
Agent 2
*******
  Name:                    gfx1101
  Uuid:                    GPU-7800XT0000000001
  Marketing Name:          AMD Radeon RX 7800 XT
  Vendor Name:             AMD
  Feature:                 KERNEL_DISPATCH
  Profile:                 BASE_PROFILE
  Device Type:             GPU
  Compute Unit:            60
  SIMDs per CU:            2
  Wavefront Size:          32(0x20)
*******
Agent 3
*******
  Name:                    gfx1036
  Uuid:                    GPU-9700XIGPU0000002
  Marketing Name:          AMD Radeon Graphics
  Vendor Name:             AMD
  Feature:                 KERNEL_DISPATCH
  Profile:                 BASE_PROFILE
  Device Type:             GPU
  Compute Unit:            2
  SIMDs per CU:            2
  Wavefront Size:          32(0x20)
*** Done ***
"""

HARDWARE_FREE_PROC_MOUNTS = """\
/dev/nvme0n1p2 / ext4 rw,relatime,errors=remount-ro 0 0
proc /proc proc rw,nosuid,nodev,noexec,relatime 0 0
sysfs /sys sysfs rw,nosuid,nodev,noexec,relatime 0 0
/dev/nvme1n1p2 /mnt/models ntfs3 ro,relatime,uid=1000,gid=1000,iocharset=utf8 0 0
"""


@dataclass
class CheckResult:
    name: str
    status: str  # "PASS", "WARN", "FAIL"
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    remediation: list[str] = field(default_factory=list)


@dataclass
class RocmAgent:
    agent_id: int
    name: str
    marketing_name: str
    device_type: str
    uuid: str = ""
    feature: str = ""
    has_kernel_dispatch: bool = False
    compute_units: int | None = None
    gpu_ordinal: int | None = None


@dataclass
class DrmCardInfo:
    card: str
    vendor: str
    device: str
    vram_total_bytes: int | None
    role: str
    connectors: list[dict[str, str]]
    connected_connectors: list[str]


@dataclass
class NvidiaGpuInfo:
    index: int
    name: str
    vram_total_mib: int | None
    compute_cap: str
    sm_arch: str


@dataclass
class MountEntry:
    device: str
    mountpoint: str
    fstype: str
    options: list[str]


@dataclass
class AuditConfig:
    hardware_free: bool = False
    hardware_free_profile: str = "display"  # "display" or "headless"
    mock_dpkg_text: str | None = None
    mock_rocminfo_text: str | None = None
    mock_drm_root: Path | None = None
    mock_drm_cards: list[DrmCardInfo] | None = None
    mock_proc_mounts_text: str | None = None
    mock_swappiness: int | None = None
    mock_thp_enabled: str | None = None
    mock_memlock_soft: int | None = None
    mock_memlock_hard: int | None = None
    mock_kfd_exists: bool | None = None
    mock_kfd_rw: bool | None = None
    mock_kfd_mode: str | None = None
    mock_kfd_group: str | None = None
    mock_groups: list[str] | None = None
    mock_env: dict[str, str] | None = None
    mock_nvidia_smi_text: str | None = None
    models_device_substr: str = "nvme1n1"
    models_mount_hint: str | None = None
    strict: bool = False


def _resolve_rocminfo(env: Mapping[str, str] | None = None) -> str:
    env_map = os.environ if env is None else env
    candidates: list[Path] = []
    rocm_env = (env_map.get("ROCM_PATH") or "").strip()
    if rocm_env:
        candidates.append(Path(rocm_env) / "bin" / "rocminfo")
    candidates.append(Path("/opt/rocm/bin/rocminfo"))
    try:
        candidates.extend(p / "bin" / "rocminfo" for p in sorted(Path("/opt").glob("rocm-*"), reverse=True))
    except OSError:
        pass
    for cand in candidates:
        try:
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        except OSError:
            continue
    return shutil.which("rocminfo") or "rocminfo"


def _kill_proc(proc: subprocess.Popen[bytes]) -> None:
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _run_command(cmd: Sequence[str], timeout: float = 10.0, max_bytes: int = 4 << 20) -> tuple[int, str, str]:
    kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    if os.name != "nt":
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(list(cmd), **kwargs)
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except OSError as exc:
        return 1, "", str(exc)
    try:
        out_b, err_b = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_proc(proc)
        try:
            proc.communicate(timeout=2)
        except (OSError, subprocess.SubprocessError):
            pass
        return 124, "", f"command timed out: {' '.join(cmd)}"
    except OSError as exc:
        if proc.poll() is None:
            _kill_proc(proc)
            try:
                proc.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                pass
        return 1, "", str(exc)
    return (
        proc.returncode,
        (out_b or b"")[:max_bytes].decode("utf-8", errors="replace"),
        (err_b or b"")[:max_bytes].decode("utf-8", errors="replace"),
    )


def _read_text_file(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def parse_dpkg_query(text: str) -> dict[str, dict[str, str]]:
    """Parse tab-separated dpkg-query -W or tabular dpkg -l output."""
    packages: dict[str, dict[str, str]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "\t" in line:
            parts = line.split("\t")
            pkg = parts[0].strip()
            if pkg:
                status = parts[1].strip() if len(parts) > 1 else ""
                version = parts[2].strip() if len(parts) > 2 else ""
                packages[pkg] = {"status": status, "version": version, "installed": str(status == "install ok installed").lower()}
            continue
        match = _DPKG_LINE_RE.match(line)
        if match:
            state_code, pkg, version = match.group(1), match.group(2), match.group(3)
            installed = state_code == "ii"
            packages[pkg.split(":", 1)[0]] = {
                "status": "install ok installed" if installed else f"dpkg:{state_code}",
                "version": version,
                "installed": str(installed).lower(),
            }
    return packages


def audit_rocm_packages(dpkg_text: str | None, error: str | None = None) -> CheckResult:
    if dpkg_text is None:
        return CheckResult(
            name="rocm102_apt_packages", status="FAIL",
            summary="Failed to query ROCm 10.2 apt packages via dpkg-query.",
            details={"error": error or "dpkg-query unavailable", "required_packages": list(REQUIRED_ROCM_PACKAGES)},
            remediation=[
                "Verify Ubuntu/Debian dpkg-query is available.",
                "Install ROCm 10.2 directly via apt (do NOT use amdgpu-install): "
                "sudo apt install amdrocm10.2-gfx1101 amdrocm-core-sdk10.2-gfx1101",
            ],
        )

    parsed = parse_dpkg_query(dpkg_text)
    pkg_report: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for pkg in REQUIRED_ROCM_PACKAGES:
        entry = parsed.get(pkg)
        is_installed = bool(entry and entry.get("installed") == "true")
        pkg_report[pkg] = {
            "installed": is_installed,
            "status": entry["status"] if entry else "not-installed",
            "version": entry["version"] if entry else None,
        }
        if not is_installed:
            missing.append(pkg)

    amdgpu_install = bool("amdgpu-install" in parsed and parsed["amdgpu-install"].get("installed") == "true")
    details = {
        "packages": pkg_report, "missing": missing,
        "amdgpu_install_detected": amdgpu_install,
        "installer_policy": "apt_direct_only_no_amdgpu_install",
    }
    if missing:
        return CheckResult(
            name="rocm102_apt_packages", status="FAIL",
            summary=f"Missing required ROCm 10.2 apt package(s): {', '.join(missing)}.",
            details=details,
            remediation=[
                "Do NOT use amdgpu-install (amdrocm-gfx1101 does not exist and fails).",
                f"Install directly via apt: sudo apt update && sudo apt install {' '.join(missing)}",
            ],
        )

    return CheckResult(
        name="rocm102_apt_packages",
        status="WARN" if amdgpu_install else "PASS",
        summary=(
            "Required ROCm 10.2 apt packages are installed, but legacy amdgpu-install package was also detected."
            if amdgpu_install else
            "ROCm 10.2 apt packages installed directly (amdrocm10.2-gfx1101, amdrocm-core-sdk10.2-gfx1101)."
        ),
        details=details,
        remediation=(
            ["Avoid running amdgpu-install on ROCm 10.2; manage amdrocm10.2-gfx1101 directly via apt."]
            if amdgpu_install else []
        ),
    )


def parse_rocminfo(text: str) -> list[RocmAgent]:
    """Parse rocminfo output into ordered HSA Agent records with 0-based GPU ordinals."""
    agents: list[RocmAgent] = []
    current_id: int | None = None
    fields: dict[str, str] = {}
    gpu_ordinal_counter = 0

    def _flush() -> None:
        nonlocal gpu_ordinal_counter
        if current_id is None:
            return
        device_type = fields.get("device type", "").strip().upper()
        feature = fields.get("feature", "").strip()
        cu_raw = fields.get("compute unit", "").strip()
        gpu_ordinal: int | None = None
        if device_type == "GPU":
            gpu_ordinal = gpu_ordinal_counter
            gpu_ordinal_counter += 1
        agents.append(RocmAgent(
            agent_id=current_id,
            name=fields.get("name", "").strip(),
            marketing_name=fields.get("marketing name", "").strip(),
            device_type=device_type,
            uuid=fields.get("uuid", "").strip(),
            feature=feature,
            has_kernel_dispatch="KERNEL_DISPATCH" in feature.upper(),
            compute_units=int(cu_raw) if cu_raw.isdigit() else None,
            gpu_ordinal=gpu_ordinal,
        ))

    for line in text.splitlines():
        header_match = _AGENT_HEADER_RE.match(line)
        if header_match:
            _flush()
            current_id = int(header_match.group(1))
            fields = {}
            continue
        if current_id is None:
            continue
        if line.strip().startswith("*** Done ***"):
            _flush()
            current_id = None
            fields = {}
            continue
        kv_match = _ROCMINFO_KV_RE.match(line)
        if kv_match:
            key = kv_match.group(1).strip().lower()
            if key not in fields:
                fields[key] = kv_match.group(2).strip()
    _flush()
    return agents


def _is_rx7800xt_agent(agent: RocmAgent) -> bool:
    if agent.device_type != "GPU" or agent.name.lower() != TARGET_GFX_ARCH:
        return False
    lower_mkt = agent.marketing_name.lower()
    if "raphael" in lower_mkt or "integrated" in lower_mkt:
        return False
    return "7800 xt" in lower_mkt or agent.compute_units == 60


def audit_rocminfo_and_visibility(
    rocminfo_text: str | None,
    env: Mapping[str, str],
    error: str | None = None,
) -> tuple[CheckResult, dict[str, Any]]:
    rec_env: dict[str, Any] = {"ROCR_VISIBLE_DEVICES": None, "HIP_VISIBLE_DEVICES": None, "HSA_OVERRIDE_GFX_VERSION": None}
    if rocminfo_text is None:
        return CheckResult(
            name="rocminfo_gpu_visibility", status="FAIL",
            summary="Failed to execute or read rocminfo output.",
            details={"error": error or "rocminfo unavailable"},
            remediation=["Ensure ROCm 10.2 runtime is installed and rocminfo is in PATH (/opt/rocm/bin/rocminfo)."],
        ), rec_env

    agents = parse_rocminfo(rocminfo_text)
    gpu_agents = [a for a in agents if a.device_type == "GPU"]
    dgpu_matches = [a for a in gpu_agents if _is_rx7800xt_agent(a)]
    if not dgpu_matches:
        return CheckResult(
            name="rocminfo_gpu_visibility", status="FAIL",
            summary="Target dGPU (gfx1101 / AMD Radeon RX 7800 XT) not found in rocminfo output.",
            details={"agent_count": len(agents), "gpu_agents": [asdict(a) for a in gpu_agents]},
            remediation=[
                "Check /dev/kfd permissions, amdgpu kernel driver, and ROCm 10.2 installation.",
                "Confirm rocminfo lists gfx1101 / AMD Radeon RX 7800 XT with KERNEL_DISPATCH.",
            ],
        ), rec_env

    dgpu = dgpu_matches[0]
    igpu_agents = [a for a in gpu_agents if a.agent_id != dgpu.agent_id]
    if not dgpu.has_kernel_dispatch:
        return CheckResult(
            name="rocminfo_gpu_visibility", status="FAIL",
            summary=f"Agent {dgpu.agent_id} ({dgpu.name} / {dgpu.marketing_name}) lacks KERNEL_DISPATCH.",
            details={"target_agent": asdict(dgpu), "excluded_igpu_agents": [asdict(a) for a in igpu_agents]},
            remediation=["Verify ROCm 10.2 KFD driver and amdrocm10.2-gfx1101 runtime support KERNEL_DISPATCH."],
        ), rec_env

    rec_idx = str(dgpu.gpu_ordinal if dgpu.gpu_ordinal is not None else 0)
    rec_env["ROCR_VISIBLE_DEVICES"] = rec_idx
    rec_env["HIP_VISIBLE_DEVICES"] = rec_idx

    cur_rocr = env.get("ROCR_VISIBLE_DEVICES")
    cur_hip = env.get("HIP_VISIBLE_DEVICES")
    cur_override = env.get("HSA_OVERRIDE_GFX_VERSION")

    warnings: list[str] = []
    remediation: list[str] = []
    if dgpu.agent_id != 2:
        warnings.append(f"RX 7800 XT enumerated as Agent {dgpu.agent_id} instead of Agent 2 (GPU ordinal {dgpu.gpu_ordinal}).")
    if igpu_agents and (cur_rocr != rec_idx or cur_hip != rec_idx):
        warnings.append(
            f"iGPU+dGPU coexistence detected ({len(igpu_agents)} iGPU agent(s)); "
            f"current env ROCR_VISIBLE_DEVICES={cur_rocr!r}, HIP_VISIBLE_DEVICES={cur_hip!r} "
            f"does not pin dGPU ordinal {rec_idx!r}."
        )
        remediation.extend([f"export ROCR_VISIBLE_DEVICES={rec_idx}", f"export HIP_VISIBLE_DEVICES={rec_idx}"])
    if cur_override and cur_override.strip():
        warnings.append(f"HSA_OVERRIDE_GFX_VERSION={cur_override!r} is set; native gfx1101 should leave it unset.")
        remediation.append("unset HSA_OVERRIDE_GFX_VERSION")

    summary = (
        f"Agent {dgpu.agent_id} ({dgpu.name} / {dgpu.marketing_name} / KERNEL_DISPATCH) verified "
        f"with visibility recommendation ROCR_VISIBLE_DEVICES={rec_idx}, HIP_VISIBLE_DEVICES={rec_idx}; "
        + " ".join(warnings)
        if warnings else
        f"Agent {dgpu.agent_id} = {dgpu.name} / {dgpu.marketing_name} / KERNEL_DISPATCH verified; "
        f"ROCR_VISIBLE_DEVICES={rec_idx}, HIP_VISIBLE_DEVICES={rec_idx} (iGPU excluded)."
    )
    return CheckResult(
        name="rocminfo_gpu_visibility",
        status="WARN" if warnings else "PASS",
        summary=summary,
        details={
            "target_agent": asdict(dgpu), "is_agent_2": dgpu.agent_id == 2,
            "igpu_coexistence": bool(igpu_agents),
            "excluded_igpu_agents": [asdict(a) for a in igpu_agents],
            "recommended_env": dict(rec_env),
            "current_env": {
                "ROCR_VISIBLE_DEVICES": cur_rocr, "HIP_VISIBLE_DEVICES": cur_hip,
                "HSA_OVERRIDE_GFX_VERSION": cur_override,
            },
            "warnings": warnings,
        },
        remediation=remediation,
    ), rec_env


def _classify_drm_card(vendor: str, device: str, vram_total_bytes: int | None) -> str:
    vendor_l, device_l = vendor.lower().strip(), device.lower().strip()
    if vendor_l == AMD_PCI_VENDOR_ID:
        if device_l == RX7800XT_PCI_DEVICE_ID:
            return "dgpu_rx7800xt"
        if device_l in AMD_IGPU_PCI_DEVICE_IDS:
            return "igpu_amd"
        if vram_total_bytes is not None:
            if vram_total_bytes >= 12 * GIB:
                return "dgpu_rx7800xt"
            if vram_total_bytes <= 4 * GIB:
                return "igpu_amd"
    elif vendor_l == NVIDIA_PCI_VENDOR_ID:
        return "dgpu_nvidia_rtx3060" if device_l in RTX3060_PCI_DEVICE_IDS else "dgpu_nvidia"
    return "other_gpu"


def parse_nvidia_smi_csv(text: str) -> list[NvidiaGpuInfo]:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader,nounits`."""
    gpus: list[NvidiaGpuInfo] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        vram_mib: int | None = None
        if len(parts) >= 3:
            m_vram = _NUM_RE.search(parts[2])
            if m_vram:
                try:
                    vram_mib = int(round(float(m_vram.group(1))))
                except ValueError:
                    vram_mib = None
        compute_cap = parts[3] if len(parts) >= 4 else ""
        m_cc = _CC_RE.match(compute_cap)
        sm_arch = f"sm_{m_cc.group(1)}{m_cc.group(2)}" if m_cc else ""
        gpus.append(NvidiaGpuInfo(idx, parts[1], vram_mib, compute_cap, sm_arch))
    return gpus


def probe_secondary_nvidia_gpus(timeout: float = 5.0) -> list[NvidiaGpuInfo]:
    """Non-blocking probe for optional secondary NVIDIA CUDA GPUs (e.g., RTX 3060 12 GiB sm_86)."""
    nv_bin = shutil.which("nvidia-smi")
    if not nv_bin:
        return []
    rc, out, _ = _run_command(
        [nv_bin, "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
        timeout=timeout,
    )
    return parse_nvidia_smi_csv(out) if (rc == 0 and out.strip()) else []


def _parse_sysfs_nonneg_int(raw: str) -> int | None:
    s = raw.strip()
    if not s:
        return None
    try:
        val = int(s, 0)
        return val if val >= 0 else None
    except ValueError:
        return None


def scan_drm_cards(drm_root: Path) -> list[DrmCardInfo]:
    """Scan /sys/class/drm (or mock directory) for card* devices and connector statuses."""
    if not drm_root.exists() or not drm_root.is_dir():
        return []
    try:
        all_entries = sorted(drm_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return []

    card_dirs: list[tuple[int, Path]] = []
    connectors_by_card: dict[str, list[Path]] = {}
    for entry in all_entries:
        if not entry.is_dir():
            continue
        m = _DRM_CARD_RE.match(entry.name)
        if m:
            card_dirs.append((int(m.group(1)), entry))
        elif "-" in entry.name:
            card_prefix = entry.name.split("-", 1)[0]
            connectors_by_card.setdefault(card_prefix, []).append(entry)
    card_dirs.sort(key=lambda item: item[0])

    results: list[DrmCardInfo] = []
    for _, card_dir in card_dirs:
        card_name = card_dir.name
        dev_dir = card_dir / "device"
        vendor = (_read_text_file(dev_dir / "vendor") or "").strip().lower()
        device = (_read_text_file(dev_dir / "device") or "").strip().lower()
        vram_total_bytes = _parse_sysfs_nonneg_int(_read_text_file(dev_dir / "mem_info_vram_total") or "")

        connectors: list[dict[str, str]] = []
        connected: list[str] = []
        for sub in connectors_by_card.get(card_name, ()):
            status_txt = (_read_text_file(sub / "status") or "unknown").strip().lower()
            enabled_txt = (_read_text_file(sub / "enabled") or "").strip().lower() or "unknown"
            connectors.append({"name": sub.name, "status": status_txt, "enabled": enabled_txt})
            if status_txt == "connected":
                connected.append(sub.name)

        results.append(DrmCardInfo(
            card=card_name, vendor=vendor, device=device,
            vram_total_bytes=vram_total_bytes,
            role=_classify_drm_card(vendor, device, vram_total_bytes),
            connectors=connectors, connected_connectors=connected,
        ))
    return results


def build_hardware_free_drm_cards(profile: str) -> list[DrmCardInfo]:
    headless = profile == "headless"
    dgpu_st, dgpu_en = ("disconnected", "disabled") if headless else ("connected", "enabled")
    igpu_st, igpu_en = ("connected", "enabled") if headless else ("disconnected", "disabled")
    return [
        DrmCardInfo(
            card="card0", vendor=AMD_PCI_VENDOR_ID, device=RX7800XT_PCI_DEVICE_ID,
            vram_total_bytes=16 * GIB, role="dgpu_rx7800xt",
            connectors=[
                {"name": "card0-DP-1", "status": dgpu_st, "enabled": dgpu_en},
                {"name": "card0-HDMI-A-1", "status": "disconnected", "enabled": "disabled"},
            ],
            connected_connectors=[] if headless else ["card0-DP-1"],
        ),
        DrmCardInfo(
            card="card1", vendor=AMD_PCI_VENDOR_ID, device="0x164e",
            vram_total_bytes=512 * MIB, role="igpu_amd",
            connectors=[{"name": "card1-HDMI-A-1", "status": igpu_st, "enabled": igpu_en}],
            connected_connectors=["card1-HDMI-A-1"] if headless else [],
        ),
    ]


def audit_drm_display_profile(
    cards: Sequence[DrmCardInfo],
    drm_source: str,
) -> tuple[CheckResult, dict[str, Any] | None]:
    dgpu_cards = [c for c in cards if c.role == "dgpu_rx7800xt"]
    igpu_cards = [c for c in cards if c.role == "igpu_amd"]
    nvidia_cards = [c for c in cards if c.role in ("dgpu_nvidia_rtx3060", "dgpu_nvidia")]
    if not dgpu_cards:
        return CheckResult(
            name="drm_display_and_vram_profile", status="FAIL",
            summary=f"RX 7800 XT DRM card not found under {drm_source}.",
            details={"drm_source": drm_source, "cards": [asdict(c) for c in cards]},
            remediation=["Verify amdgpu driver is loaded and /sys/class/drm/card*/device/{vendor,device} is readable."],
        ), None

    dgpu = dgpu_cards[0]
    igpu_connected = [conn for c in igpu_cards for conn in c.connected_connectors]
    if dgpu.connected_connectors:
        profile = dict(STRATA_LINUX_PROFILES["linux_rocm_display"])
        summary = (
            f"dGPU ({dgpu.card}) is driving display ({', '.join(dgpu.connected_connectors)}); "
            f"selected Strata profile '{profile['profile_name']}' "
            f"({profile['vram_cap_gib']:.2f} GiB / {profile['vram_cap_mib']} MiB)."
        )
        remediation = [
            "Optional: move monitor cable to Ryzen 7 9700X motherboard output (iGPU) "
            "to switch to 'linux_rocm_headless' (15.50 GiB / 15872 MiB)."
        ]
    else:
        profile = dict(STRATA_LINUX_PROFILES["linux_rocm_headless"])
        igpu_note = (
            f"iGPU driving display ({', '.join(igpu_connected)})"
            if igpu_connected else "no active iGPU/dGPU display detected (fully headless)"
        )
        summary = (
            f"dGPU ({dgpu.card}) has no connected displays ({igpu_note}); "
            f"selected Strata profile '{profile['profile_name']}' "
            f"({profile['vram_cap_gib']:.2f} GiB / {profile['vram_cap_mib']} MiB)."
        )
        remediation = []

    return CheckResult(
        name="drm_display_and_vram_profile", status="PASS", summary=summary,
        details={
            "drm_source": drm_source, "dgpu_card": dgpu.card,
            "dgpu_connected_connectors": dgpu.connected_connectors,
            "igpu_connected_connectors": igpu_connected,
            "secondary_nvidia_cards": [asdict(c) for c in nvidia_cards],
            "selected_profile": profile, "cards": [asdict(c) for c in cards],
        },
        remediation=remediation,
    ), profile


def parse_proc_mounts(text: str) -> list[MountEntry]:
    entries: list[MountEntry] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 4:
            entries.append(MountEntry(
                device=parts[0], mountpoint=parts[1], fstype=parts[2].lower(),
                options=[o.strip() for o in parts[3].split(",") if o.strip()],
            ))
    return entries


def audit_models_ntfs_mount(
    mounts_text: str | None,
    device_substr: str = "nvme1n1",
    mount_hint: str | None = None,
) -> CheckResult:
    if mounts_text is None:
        return CheckResult(
            name="models_ntfs_ro_mount", status="FAIL",
            summary="Could not read /proc/mounts.",
            details={"device_substr": device_substr, "mount_hint": mount_hint},
            remediation=["Ensure /proc/mounts is readable."],
        )

    dev_sub_l = device_substr.lower()
    candidates = [
        e for e in parse_proc_mounts(mounts_text)
        if e.fstype in NTFS_FSTYPES and (dev_sub_l in e.device.lower() or (mount_hint and e.mountpoint == mount_hint))
    ]
    if not candidates:
        return CheckResult(
            name="models_ntfs_ro_mount", status="FAIL",
            summary=f"No NTFS mount matching '{device_substr}' (K:\\Models) found in /proc/mounts.",
            details={"device_substr": device_substr, "mount_hint": mount_hint, "matched_mounts": []},
            remediation=[
                "Mount Windows K:\\Models NTFS partition read-only on Linux, e.g.: "
                "sudo mount -t ntfs3 -o ro,uid=$(id -u),gid=$(id -g) /dev/nvme1n1p2 /mnt/models"
            ],
        )

    rw_mounts = [m for m in candidates if "rw" in m.options or "ro" not in m.options]
    if rw_mounts:
        bad = rw_mounts[0]
        return CheckResult(
            name="models_ntfs_ro_mount", status="FAIL",
            summary=f"NTFS K:\\Models mount {bad.device} on {bad.mountpoint} ({bad.fstype}) is NOT strictly read-only (options: {','.join(bad.options)}).",
            details={"device_substr": device_substr, "matched_mounts": [asdict(m) for m in candidates], "read_only": False},
            remediation=[
                f"Remount read-only immediately to protect Windows NTFS volume: sudo mount -o remount,ro {bad.mountpoint}",
                "Add 'ro' to the /etc/fstab entry for nvme1n1 NTFS.",
            ],
        )

    ok = candidates[0]
    return CheckResult(
        name="models_ntfs_ro_mount", status="PASS",
        summary=f"NTFS K:\\Models mount verified read-only (ro): {ok.device} -> {ok.mountpoint} ({ok.fstype}).",
        details={"device_substr": device_substr, "matched_mounts": [asdict(m) for m in candidates], "read_only": True},
    )


def audit_swappiness(swappiness_val: int | None, error: str | None = None) -> CheckResult:
    if swappiness_val is None:
        return CheckResult(
            name="vm_swappiness", status="FAIL",
            summary="Could not read /proc/sys/vm/swappiness.",
            details={"error": error or "unreadable"},
            remediation=["Check /proc/sys/vm/swappiness and set vm.swappiness=0."],
        )
    if swappiness_val == 0:
        return CheckResult(
            name="vm_swappiness", status="PASS",
            summary="vm.swappiness is 0 (0-SSD swap invariant satisfied).",
            details={"swappiness": swappiness_val, "target": 0},
        )
    return CheckResult(
        name="vm_swappiness", status="FAIL",
        summary=f"vm.swappiness is {swappiness_val}; expected 0 for Strata 0-SSD invariant.",
        details={"swappiness": swappiness_val, "target": 0},
        remediation=[
            "Set immediately: sudo sysctl -w vm.swappiness=0",
            "Persist in /etc/sysctl.d/99-strata.conf: vm.swappiness = 0",
        ],
    )


def parse_thp_enabled(text: str) -> str | None:
    match = _THP_BRACKET_RE.search(text)
    if match:
        return match.group(1).lower()
    cleaned = text.strip().lower()
    return cleaned if cleaned in {"always", "madvise", "never"} else None


def audit_thp(thp_text: str | None, error: str | None = None) -> CheckResult:
    if thp_text is None:
        return CheckResult(
            name="transparent_hugepages", status="FAIL",
            summary="Could not read /sys/kernel/mm/transparent_hugepage/enabled.",
            details={"error": error or "unreadable"},
            remediation=["Verify kernel transparent hugepage sysfs support."],
        )
    mode = parse_thp_enabled(thp_text)
    details = {"mode": mode, "raw": thp_text.strip()}
    if mode in {"madvise", "always"}:
        return CheckResult(
            name="transparent_hugepages", status="PASS",
            summary=f"Transparent HugePages enabled mode is '{mode}' (2 MiB HugePages ready).",
            details=details,
        )
    if mode == "never":
        return CheckResult(
            name="transparent_hugepages", status="WARN",
            summary="Transparent HugePages is set to 'never'; 'madvise' or 'always' is recommended.",
            details=details,
            remediation=["Enable madvise THP: echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled"],
        )
    return CheckResult(
        name="transparent_hugepages", status="FAIL",
        summary=f"Unrecognized Transparent HugePages value: {thp_text.strip()!r}.",
        details=details,
        remediation=["Inspect /sys/kernel/mm/transparent_hugepage/enabled."],
    )


def _is_unlimited(limit_val: int) -> bool:
    return limit_val < 0 or limit_val == resource.RLIM_INFINITY


def audit_memlock(soft_bytes: int | None, hard_bytes: int | None) -> CheckResult:
    if soft_bytes is None or hard_bytes is None:
        return CheckResult(
            name="rlimit_memlock", status="FAIL",
            summary="Could not query RLIMIT_MEMLOCK.",
            details={"soft_bytes": soft_bytes, "hard_bytes": hard_bytes},
            remediation=["Verify Python resource.getrlimit(RLIMIT_MEMLOCK) works on Linux."],
        )

    soft_unlim, hard_unlim = _is_unlimited(soft_bytes), _is_unlimited(hard_bytes)
    details = {
        "soft_bytes": -1 if soft_unlim else soft_bytes,
        "hard_bytes": -1 if hard_unlim else hard_bytes,
        "soft_gib": None if soft_unlim else round(soft_bytes / GIB, 3),
        "hard_gib": None if hard_unlim else round(hard_bytes / GIB, 3),
        "soft_unlimited": soft_unlim, "hard_unlimited": hard_unlim,
        "required_min_bytes": MEMLOCK_MIN_BYTES, "required_min_gib": 16.0,
    }
    if soft_unlim or soft_bytes >= MEMLOCK_MIN_BYTES:
        label = "unlimited" if soft_unlim else f"{soft_bytes / GIB:.2f} GiB"
        return CheckResult(
            name="rlimit_memlock", status="PASS",
            summary=f"RLIMIT_MEMLOCK soft limit is {label} (>= 16.00 GiB requirement satisfied).",
            details=details,
        )
    return CheckResult(
        name="rlimit_memlock", status="FAIL",
        summary=f"RLIMIT_MEMLOCK soft limit is {soft_bytes / GIB:.2f} GiB (< 16.00 GiB required for mlock).",
        details=details,
        remediation=[
            "Configure /etc/security/limits.d/99-strata-memlock.conf with:",
            "  * soft memlock unlimited",
            "  * hard memlock unlimited",
            "Re-login (or set LimitMEMLOCK=infinity in systemd user unit) and re-run audit.",
        ],
    )


def _probe_live_kfd() -> dict[str, Any]:
    kfd_path = Path("/dev/kfd")
    if not kfd_path.exists():
        return {"exists": False, "is_char_device": False, "rw_accessible": False, "mode": None, "group": None}
    try:
        st = os.stat(kfd_path)
        try:
            group_name = grp.getgrgid(st.st_gid).gr_name
        except KeyError:
            group_name = str(st.st_gid)
        return {
            "exists": True, "is_char_device": stat.S_ISCHR(st.st_mode),
            "rw_accessible": os.access(kfd_path, os.R_OK | os.W_OK),
            "mode": stat.filemode(st.st_mode), "group": group_name,
        }
    except OSError as exc:
        return {"exists": True, "is_char_device": False, "rw_accessible": False, "mode": None, "group": None, "error": str(exc)}


def _probe_live_groups() -> list[str]:
    names: list[str] = []
    for gid in sorted(set(os.getgroups()) | {os.getgid()}):
        try:
            names.append(grp.getgrgid(gid).gr_name)
        except KeyError:
            names.append(str(gid))
    return names


def audit_kfd_and_groups(kfd_info: Mapping[str, Any], user_groups: Sequence[str]) -> CheckResult:
    group_set = {g.strip() for g in user_groups if g.strip()}
    missing_groups = [g for g in REQUIRED_GPU_GROUPS if g not in group_set]
    issues: list[str] = []
    remediation: list[str] = []

    if not kfd_info.get("exists"):
        issues.append("/dev/kfd does not exist")
        remediation.append("Ensure amdgpu/kfd kernel module is loaded and ROCm 10.2 is installed.")
    elif not kfd_info.get("rw_accessible"):
        issues.append("/dev/kfd is not read/write accessible by the current user")
        remediation.append("Verify /dev/kfd permissions (group render/video, mode 0660) and re-login.")

    if missing_groups:
        issues.append(f"current user missing group(s): {', '.join(missing_groups)}")
        remediation.append(f"sudo usermod -aG {','.join(missing_groups)} $USER && newgrp render")

    details = {
        "kfd": dict(kfd_info), "user_groups": sorted(group_set),
        "required_groups": list(REQUIRED_GPU_GROUPS), "missing_groups": missing_groups,
    }
    if issues:
        return CheckResult(
            name="kfd_and_gpu_groups", status="FAIL",
            summary="KFD/group permission check failed: " + "; ".join(issues) + ".",
            details=details, remediation=remediation,
        )
    return CheckResult(
        name="kfd_and_gpu_groups", status="PASS",
        summary="/dev/kfd is R/W accessible and user belongs to render and video groups.",
        details=details,
    )


def run_audit(config: AuditConfig) -> dict[str, Any]:
    """Execute all preflight checks using live system probes or mock/hardware-free inputs."""
    dpkg_err = rocminfo_err = swap_err = thp_err = None

    if config.mock_dpkg_text is not None:
        dpkg_text: str | None = config.mock_dpkg_text
    elif config.hardware_free:
        dpkg_text = HARDWARE_FREE_DPKG_OUTPUT
    else:
        rc, out, err = _run_command(["dpkg-query", "-W", "-f=${Package}\t${Status}\t${Version}\n", *REQUIRED_ROCM_PACKAGES, "amdgpu-install"])
        dpkg_text = out if (rc in (0, 1) and out.strip()) else ("" if rc == 1 else None)
        dpkg_err = err.strip() or None

    if config.mock_rocminfo_text is not None:
        rocminfo_text: str | None = config.mock_rocminfo_text
    elif config.hardware_free:
        rocminfo_text = HARDWARE_FREE_ROCMINFO_OUTPUT
    else:
        rc, out, err = _run_command([_resolve_rocminfo(config.mock_env or os.environ)])
        rocminfo_text = out if rc == 0 else None
        rocminfo_err = err.strip() or None

    env_map = (
        dict(config.mock_env) if config.mock_env is not None else
        {"ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"} if config.hardware_free else
        dict(os.environ)
    )

    if config.mock_drm_cards is not None:
        drm_cards, drm_source = list(config.mock_drm_cards), "mock_cards"
    elif config.mock_drm_root is not None:
        drm_cards, drm_source = scan_drm_cards(config.mock_drm_root), str(config.mock_drm_root)
    elif config.hardware_free:
        drm_cards = build_hardware_free_drm_cards(config.hardware_free_profile)
        drm_source = f"hardware_free:{config.hardware_free_profile}"
    else:
        drm_root = Path("/sys/class/drm")
        drm_cards, drm_source = scan_drm_cards(drm_root), str(drm_root)

    mounts_text = (
        config.mock_proc_mounts_text if config.mock_proc_mounts_text is not None else
        HARDWARE_FREE_PROC_MOUNTS if config.hardware_free else
        _read_text_file(Path("/proc/mounts"))
    )

    if config.mock_swappiness is not None:
        swappiness_val: int | None = config.mock_swappiness
    elif config.hardware_free:
        swappiness_val = 0
    else:
        raw_swap = _read_text_file(Path("/proc/sys/vm/swappiness"))
        if raw_swap is not None and raw_swap.strip().isdigit():
            swappiness_val = int(raw_swap.strip())
        else:
            swappiness_val, swap_err = None, "could not parse /proc/sys/vm/swappiness"

    if config.mock_thp_enabled is not None:
        thp_text: str | None = config.mock_thp_enabled
    elif config.hardware_free:
        thp_text = "always [madvise] never"
    else:
        thp_text = _read_text_file(Path("/sys/kernel/mm/transparent_hugepage/enabled"))
        if thp_text is None:
            thp_err = "could not read /sys/kernel/mm/transparent_hugepage/enabled"

    if config.mock_memlock_soft is not None or config.mock_memlock_hard is not None:
        soft_memlock: int | None = config.mock_memlock_soft if config.mock_memlock_soft is not None else -1
        hard_memlock: int | None = config.mock_memlock_hard if config.mock_memlock_hard is not None else soft_memlock
    elif config.hardware_free:
        soft_memlock, hard_memlock = -1, -1
    else:
        try:
            soft_memlock, hard_memlock = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        except (OSError, ValueError):
            soft_memlock, hard_memlock = None, None

    if config.mock_kfd_exists is not None or config.mock_kfd_rw is not None:
        exists = True if config.mock_kfd_exists is None else config.mock_kfd_exists
        rw = exists if config.mock_kfd_rw is None else (exists and config.mock_kfd_rw)
        kfd_info: dict[str, Any] = {
            "exists": exists, "is_char_device": exists, "rw_accessible": rw,
            "mode": config.mock_kfd_mode or ("crw-rw----" if exists else None),
            "group": config.mock_kfd_group or ("render" if exists else None),
        }
    elif config.hardware_free:
        kfd_info = {"exists": True, "is_char_device": True, "rw_accessible": True, "mode": "crw-rw----", "group": "render"}
    else:
        kfd_info = _probe_live_kfd()

    user_groups = (
        list(config.mock_groups) if config.mock_groups is not None else
        ["strata", "render", "video"] if config.hardware_free else
        _probe_live_groups()
    )

    check_rocm, recommended_env = audit_rocminfo_and_visibility(rocminfo_text, env_map, error=rocminfo_err)
    check_drm, strata_profile = audit_drm_display_profile(drm_cards, drm_source=drm_source)
    checks = [
        audit_rocm_packages(dpkg_text, error=dpkg_err),
        check_rocm,
        check_drm,
        audit_models_ntfs_mount(mounts_text, device_substr=config.models_device_substr, mount_hint=config.models_mount_hint),
        audit_swappiness(swappiness_val, error=swap_err),
        audit_thp(thp_text, error=thp_err),
        audit_memlock(soft_memlock, hard_memlock),
        audit_kfd_and_groups(kfd_info, user_groups),
    ]

    secondary_nvidia_gpus = (
        parse_nvidia_smi_csv(config.mock_nvidia_smi_text) if config.mock_nvidia_smi_text is not None else
        [] if config.hardware_free else probe_secondary_nvidia_gpus()
    )
    if secondary_nvidia_gpus:
        recommended_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g.index) for g in secondary_nvidia_gpus)

    secondary_vram_gib = round(sum((g.vram_total_mib or 0) for g in secondary_nvidia_gpus) / 1024.0, 2)
    primary_vram_gib = 16.0 if strata_profile is not None else 0.0
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for chk in checks:
        counts[chk.status] = counts.get(chk.status, 0) + 1

    overall_status = "FAIL" if counts["FAIL"] > 0 else ("WARN" if counts["WARN"] > 0 else "PASS")
    exit_code = 1 if (overall_status == "FAIL" or (config.strict and overall_status == "WARN")) else 0

    return {
        "schema_version": SCHEMA_VERSION, "target_repo": "pengin0503/Strata",
        "target_os": "Ubuntu 24.04.5 LTS", "target_rocm": "10.2",
        "hardware_free": config.hardware_free, "status": overall_status, "exit_code": exit_code,
        "summary": {"total_checks": len(checks), "pass": counts["PASS"], "warn": counts["WARN"], "fail": counts["FAIL"]},
        "strata_profile": strata_profile,
        "recommended_env": recommended_env,
        "heterogeneous_gpu_pool": {
            "primary_rocm_gpu": TARGET_GPU_MARKETING if strata_profile is not None else None,
            "primary_vram_gib": primary_vram_gib,
            "secondary_cuda_gpus": [asdict(g) for g in secondary_nvidia_gpus],
            "secondary_vram_gib": secondary_vram_gib,
            "combined_physical_vram_gib": round(primary_vram_gib + secondary_vram_gib, 2),
            "dream_team_ready": bool(strata_profile is not None and secondary_nvidia_gpus),
        },
        "checks": [asdict(c) for c in checks],
    }


def _parse_bool(value: str) -> bool:
    v = value.strip().lower()
    if v in {"1", "true", "yes", "on"}:
        return True
    if v in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean (true/false), got {value!r}")


def _parse_env_overrides(items: Sequence[str] | None) -> dict[str, str] | None:
    if items is None:
        return None
    result: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --mock-env entry (expected KEY=VALUE): {item!r}")
        key, val = item.split("=", 1)
        result[key.strip()] = val
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Strata Ubuntu 24.04.5 LTS + ROCm 10.2 iGPU/dGPU + NTFS K:\\Models preflight audit."
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON report to stdout.")
    parser.add_argument("--hardware-free", action="store_true", help="Run using built-in mock fixtures (no host probing).")
    parser.add_argument("--hardware-free-profile", choices=("display", "headless"), default="display", help="DRM display topology for --hardware-free mode.")
    parser.add_argument("--strict", action="store_true", help="Return exit code 1 on WARN in addition to FAIL.")
    parser.add_argument("--models-device", default="nvme1n1", help="Block device substring for K:\\Models NTFS mount check.")
    parser.add_argument("--models-mount", default=None, help="Optional exact mountpoint hint for K:\\Models NTFS check.")
    parser.add_argument("--mock-dpkg-file", type=Path, default=None, help="Mock dpkg-query output file.")
    parser.add_argument("--mock-rocminfo-file", type=Path, default=None, help="Mock rocminfo output file.")
    parser.add_argument("--mock-drm-root", type=Path, default=None, help="Mock /sys/class/drm directory.")
    parser.add_argument("--mock-proc-mounts-file", type=Path, default=None, help="Mock /proc/mounts file.")
    parser.add_argument("--mock-nvidia-smi-file", type=Path, default=None, help="Mock nvidia-smi CSV output file.")
    parser.add_argument("--mock-swappiness", type=int, default=None, help="Mock vm.swappiness integer.")
    parser.add_argument("--mock-thp-enabled", type=str, default=None, help="Mock THP enabled sysfs content.")
    parser.add_argument("--mock-memlock-soft", type=int, default=None, help="Mock RLIMIT_MEMLOCK soft limit in bytes (-1 for unlimited).")
    parser.add_argument("--mock-memlock-hard", type=int, default=None, help="Mock RLIMIT_MEMLOCK hard limit in bytes (-1 for unlimited).")
    parser.add_argument("--mock-kfd-exists", type=_parse_bool, default=None, help="Mock /dev/kfd existence.")
    parser.add_argument("--mock-kfd-rw", type=_parse_bool, default=None, help="Mock /dev/kfd R/W access.")
    parser.add_argument("--mock-kfd-mode", type=str, default=None, help="Mock /dev/kfd mode string.")
    parser.add_argument("--mock-kfd-group", type=str, default=None, help="Mock /dev/kfd group name.")
    parser.add_argument("--mock-groups", type=str, default=None, help="Comma-separated mock user groups.")
    parser.add_argument("--mock-env", action="append", default=None, help="Mock environment variable KEY=VALUE (repeatable).")
    return parser


def format_human_report(report: Mapping[str, Any]) -> str:
    lines = [f"Strata ROCm 10.2 Preflight Audit [{report['status']}] (hardware_free={report['hardware_free']})"]
    profile = report.get("strata_profile")
    if profile:
        lines.append(f"  Profile: {profile['profile_name']} ({profile['vram_cap_gib']:.2f} GiB / {profile['vram_cap_mib']} MiB, mode={profile['display_mode']})")
    rec_env = report.get("recommended_env") or {}
    if rec_env.get("ROCR_VISIBLE_DEVICES") is not None:
        lines.append(
            f"  Recommended Env: ROCR_VISIBLE_DEVICES={rec_env['ROCR_VISIBLE_DEVICES']} "
            f"HIP_VISIBLE_DEVICES={rec_env['HIP_VISIBLE_DEVICES']} (HSA_OVERRIDE_GFX_VERSION unset)"
        )
    lines.append("")
    for chk in report["checks"]:
        lines.append(f"[{chk['status']}] {chk['name']}: {chk['summary']}")
        lines.extend(f"       -> {rem}" for rem in chk.get("remediation", []))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = AuditConfig(
        hardware_free=args.hardware_free,
        hardware_free_profile=args.hardware_free_profile,
        mock_dpkg_text=_read_text_file(args.mock_dpkg_file) if args.mock_dpkg_file else None,
        mock_rocminfo_text=_read_text_file(args.mock_rocminfo_file) if args.mock_rocminfo_file else None,
        mock_drm_root=args.mock_drm_root,
        mock_proc_mounts_text=_read_text_file(args.mock_proc_mounts_file) if args.mock_proc_mounts_file else None,
        mock_swappiness=args.mock_swappiness,
        mock_thp_enabled=args.mock_thp_enabled,
        mock_memlock_soft=args.mock_memlock_soft,
        mock_memlock_hard=args.mock_memlock_hard,
        mock_kfd_exists=args.mock_kfd_exists,
        mock_kfd_rw=args.mock_kfd_rw,
        mock_kfd_mode=args.mock_kfd_mode,
        mock_kfd_group=args.mock_kfd_group,
        mock_groups=[g.strip() for g in args.mock_groups.split(",") if g.strip()] if args.mock_groups is not None else None,
        mock_env=_parse_env_overrides(args.mock_env),
        mock_nvidia_smi_text=_read_text_file(args.mock_nvidia_smi_file) if args.mock_nvidia_smi_file else None,
        models_device_substr=args.models_device,
        models_mount_hint=args.models_mount,
        strict=args.strict,
    )
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    report = run_audit(config)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) if args.json else format_human_report(report))
    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
