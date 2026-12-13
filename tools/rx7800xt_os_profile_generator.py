#!/usr/bin/env python3
"""Dual-OS Profile & Launch Config Generator for AMD RX 7800 XT (gfx1101) Strata.

Generates validated, 0-SSD compliant environment profiles, launch scripts
(PowerShell `.ps1` for Win11 WDDM, Bash `.sh` for Native Linux ROCm), and
machine-readable JSON configs for:

  1. `win11_wddm` (Windows 11 24H2/25H2 WDDM):
       - Hard caps: VRAM <= 14.50 GiB (14,848 MiB), RAM <= 25.50 GiB (26,112 MiB), 0-SSD
       - Mandatory env: STRATA_HIP_GRAPH=0, STRATA_HIP_VMM=0, STRATA_HC_Q8=0,
         STRATA_VERIFY_ASYNC_LAUNCH=0, PAL_DISABLE_SDMA=1, STRATA_NO_QWEN4_MEMORY_GUARD=1
       - Strictly UNSET: GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION,
         PR #8737 MTP flags (STRATA_MTP_COND_GRAPH, STRATA_MTP_DUAL_STREAM,
         STRATA_MTP_FAST_PROB_SAMPLE), STRATA_KV_FP8, etc.
       - Blocks PR #8737 MTP CLI/env flags and STRATA_HIP_GRAPH=1.

  2. `linux_rocm_native` (Bare-Metal Ubuntu 24.04 / 26.04 + ROCm 10.2.0 gfx1101):
       - Hard caps: VRAM <= 15.40 GiB (15,769.6 MiB), RAM <= 26.50 GiB (27,136 MiB), 0-SSD
       - Opt-in STRATA_HIP_GRAPH=1 (default 0 unless --enable-hip-graph), STRATA_HIP_VMM=0
       - Strictly UNSET: GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION, STRATA_KV_FP8
       - Host readiness checks: memlock (>= 16 GiB / unlimited), THP (madvise),
         vm.swappiness=1, Ubuntu 24.04/26.04 & ROCm 10.2.0 detection
       - Explicit warnings on WSL2 (`/proc/version`) or `/mnt/` NTFS paths.

Pure Python 3.11+ standard library only; integrates with `tools/universal_rx7800xt_packer.py`
and mirrors tuning invariants from `tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import shlex
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import resource  # POSIX only
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import universal_rx7800xt_packer as packer_mod

# ---------------------------------------------------------------------------
# Profile Constants & Guardrails
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

PROFILE_WIN11_WDDM = "win11_wddm"
PROFILE_LINUX_ROCM_NATIVE = "linux_rocm_native"
SUPPORTED_PROFILES = (PROFILE_WIN11_WDDM, PROFILE_LINUX_ROCM_NATIVE)

# Memory caps (GiB)
WIN11_VRAM_CAP_GIB = 14.50
WIN11_RAM_CAP_GIB = 25.50
WIN11_OS_BASELINE_RAM_GIB = 2.45

LINUX_VRAM_CAP_GIB = 15.40
LINUX_RAM_CAP_GIB = 26.50
LINUX_OS_BASELINE_RAM_GIB = 1.45

# Linux ROCm 10.2.0 host targets (aligned with SETUP-UBUNTU2404-ROCM102-RX7800XT.sh)
SUPPORTED_UBUNTU_VERSIONS = ("24.04", "26.04")
TARGET_ROCM_VERSION = "10.2.0"
MIN_MEMLOCK_KIB = 16 * 1024 * 1024  # 16 GiB (>= 14.31 GiB Q5_1 PLE)
TARGET_THP_MODE = "madvise"
TARGET_SWAPPINESS = 1

# Guardrail env var sets
NEVER_SET_COMMON: Tuple[str, ...] = (
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
    "STRATA_KV_FP8",
)

PR8737_MTP_ENV_FLAGS: Tuple[str, ...] = (
    "STRATA_MTP_COND_GRAPH",
    "STRATA_MTP_DUAL_STREAM",
    "STRATA_MTP_FAST_PROB_SAMPLE",
)

PR8737_MTP_CLI_FLAGS: Tuple[str, ...] = (
    "--mtp-cond-graph",
    "--mtp-dual-stream",
    "--mtp-fast-prob-sample",
)

WIN11_EXTRA_UNSET: Tuple[str, ...] = (
    "STRATA_RDNA23_NO_PLE_MMAP",
    "STRATA_RDNA23_SPEC",
    "STRATA_DRIVE_TEMP",
)

WIN11_UNSET_GUARDRAILS: Tuple[str, ...] = tuple(
    dict.fromkeys((*NEVER_SET_COMMON, *PR8737_MTP_ENV_FLAGS, *WIN11_EXTRA_UNSET))
)

LINUX_UNSET_GUARDRAILS: Tuple[str, ...] = tuple(
    dict.fromkeys((*NEVER_SET_COMMON, "PAL_DISABLE_SDMA"))
)

_RE_WSL2 = re.compile(r"(microsoft|wsl)", re.IGNORECASE)
_RE_THP_ACTIVE = re.compile(r"\[([^\]]+)\]")
_RE_NTFS_MNT = re.compile(r"^/mnt/[a-zA-Z](?:/|$)")


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OSProfileSpec:
    profile_id: str
    os_family: str          # "windows" or "linux"
    display_name: str
    vram_cap_gib: float
    ram_cap_gib: float
    os_baseline_ram_gib: float
    zero_ssd_required: bool
    hip_graph_allowed: bool
    hip_vmm_allowed: bool
    unset_env_vars: Tuple[str, ...]


OS_PROFILES: Dict[str, OSProfileSpec] = {
    PROFILE_WIN11_WDDM: OSProfileSpec(
        profile_id=PROFILE_WIN11_WDDM,
        os_family="windows",
        display_name="Windows 11 WDDM 0-SSD (RX 7800 XT gfx1101)",
        vram_cap_gib=WIN11_VRAM_CAP_GIB,
        ram_cap_gib=WIN11_RAM_CAP_GIB,
        os_baseline_ram_gib=WIN11_OS_BASELINE_RAM_GIB,
        zero_ssd_required=True,
        hip_graph_allowed=False,
        hip_vmm_allowed=False,
        unset_env_vars=WIN11_UNSET_GUARDRAILS,
    ),
    PROFILE_LINUX_ROCM_NATIVE: OSProfileSpec(
        profile_id=PROFILE_LINUX_ROCM_NATIVE,
        os_family="linux",
        display_name="Native Ubuntu 24.04/26.04 + ROCm 10.2.0 (RX 7800 XT gfx1101)",
        vram_cap_gib=LINUX_VRAM_CAP_GIB,
        ram_cap_gib=LINUX_RAM_CAP_GIB,
        os_baseline_ram_gib=LINUX_OS_BASELINE_RAM_GIB,
        zero_ssd_required=True,
        hip_graph_allowed=True,
        hip_vmm_allowed=False,
        unset_env_vars=LINUX_UNSET_GUARDRAILS,
    ),
}


@dataclass(frozen=True)
class LinuxHostState:
    """Observed or mocked Linux host environment state for readiness checks."""

    proc_version: str = ""
    os_id: str = ""
    os_version_id: str = ""
    rocm_version: str = ""
    memlock_soft_kib: Optional[int] = None   # -1 means unlimited
    memlock_hard_kib: Optional[int] = None   # -1 means unlimited
    thp_enabled_raw: str = ""
    swappiness: Optional[int] = None
    has_dev_kfd: bool = False


class LinuxHostProbe:
    """Read-only probe for Linux /proc, /sys, ROCm, and rlimit state (mockable in CI)."""

    def __init__(self, rocm_path: Path = Path("/opt/rocm")) -> None:
        self.rocm_path = rocm_path

    def probe(self) -> LinuxHostState:
        proc_version = self._read_text(Path("/proc/version"))
        os_rel = self._read_text(Path("/etc/os-release"))
        os_id = self._parse_os_release_field(os_rel, "ID")
        os_ver = self._parse_os_release_field(os_rel, "VERSION_ID")

        rocm_ver = (
            self._read_text(self.rocm_path / ".info" / "version").strip()
            or self._read_text(self.rocm_path / ".info" / "version-rocm").strip()
        )
        if not rocm_ver and self.rocm_path == Path("/opt/rocm"):
            try:
                opt_dir = Path("/opt")
                if opt_dir.is_dir():
                    for cand in sorted(opt_dir.glob("rocm-*"), reverse=True):
                        ver = (
                            self._read_text(cand / ".info" / "version").strip()
                            or self._read_text(cand / ".info" / "version-rocm").strip()
                        )
                        if ver:
                            rocm_ver = ver
                            break
            except OSError:
                pass

        soft_kib: Optional[int] = None
        hard_kib: Optional[int] = None
        if resource is not None and hasattr(resource, "RLIMIT_MEMLOCK"):
            try:
                soft_b, hard_b = resource.getrlimit(resource.RLIMIT_MEMLOCK)
                soft_kib = -1 if soft_b == resource.RLIM_INFINITY else int(soft_b // 1024)
                hard_kib = -1 if hard_b == resource.RLIM_INFINITY else int(hard_b // 1024)
            except OSError:
                pass

        thp_raw = self._read_text(Path("/sys/kernel/mm/transparent_hugepage/enabled")).strip()
        swap_raw = self._read_text(Path("/proc/sys/vm/swappiness")).strip()
        swappiness = int(swap_raw) if swap_raw.isdigit() else None

        try:
            has_kfd = Path("/dev/kfd").exists()
        except OSError:
            has_kfd = False

        return LinuxHostState(
            proc_version=proc_version.strip(),
            os_id=os_id,
            os_version_id=os_ver,
            rocm_version=rocm_ver,
            memlock_soft_kib=soft_kib,
            memlock_hard_kib=hard_kib,
            thp_enabled_raw=thp_raw,
            swappiness=swappiness,
            has_dev_kfd=has_kfd,
        )

    @staticmethod
    def _read_text(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    @staticmethod
    def _parse_os_release_field(text: str, key: str) -> str:
        for line in text.splitlines():
            if line.startswith(f"{key}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
        return ""


# ---------------------------------------------------------------------------
# 1. Host & Path Auditors (WSL2, /mnt/ NTFS, Memlock, THP, Env Guardrails)
# ---------------------------------------------------------------------------


def detect_wsl2(proc_version: str) -> bool:
    """Return True if `/proc/version` indicates WSL / WSL2."""
    return bool(proc_version and _RE_WSL2.search(proc_version))


def find_ntfs_mnt_paths(paths: Sequence[str]) -> List[str]:
    """Return any paths pointing to `/mnt/<drive>/...` (or `/mnt/...`) NTFS mounts."""
    hits: List[str] = []
    for raw in paths:
        if not raw:
            continue
        p = raw.strip()
        if _RE_NTFS_MNT.match(p) or p.startswith("/mnt/"):
            hits.append(p)
    return hits


def parse_thp_mode(raw: str) -> str:
    """Extract active THP mode from `/sys/kernel/mm/transparent_hugepage/enabled`."""
    m = _RE_THP_ACTIVE.search(raw or "")
    return m.group(1).strip() if m else (raw.strip() if raw else "unknown")


def audit_linux_host(
    state: LinuxHostState,
    *,
    paths_to_check: Sequence[str] = (),
) -> Dict[str, Any]:
    """Audit Linux bare-metal ROCm 10.2.0 host readiness (WSL2, /mnt/, memlock, THP)."""
    warnings: List[str] = []
    checks: Dict[str, Any] = {}

    # 1. WSL2 detection
    is_wsl2 = detect_wsl2(state.proc_version)
    checks["wsl2_detected"] = is_wsl2
    if is_wsl2:
        warnings.append(
            "WSL2_DETECTED: /proc/version indicates WSL/WSL2; native bare-metal ROCm 10.2.0 "
            "KFD (/dev/kfd), memlock PLE, and STRATA_HIP_GRAPH=1 require bare-metal Linux."
        )

    # 2. /mnt/ NTFS path detection
    ntfs_hits = find_ntfs_mnt_paths(paths_to_check)
    checks["ntfs_mnt_paths"] = ntfs_hits
    if ntfs_hits:
        warnings.append(
            f"NTFS_MNT_PATH_DETECTED: Paths under /mnt/ ({', '.join(ntfs_hits)}) traverse "
            "NTFS/9p/drvfs; move GGUF/PLE/binary to native ext4/NVMe to preserve mmap & 0-SSD performance."
        )

    # 3. Ubuntu 24.04 / 26.04 check
    ubuntu_ok = (state.os_id.lower() == "ubuntu") and (state.os_version_id in SUPPORTED_UBUNTU_VERSIONS)
    checks["ubuntu_supported"] = ubuntu_ok
    if state.os_id and not ubuntu_ok:
        warnings.append(
            f"OS_UNVERIFIED: Detected {state.os_id} {state.os_version_id}; "
            f"validated targets are Ubuntu {' / '.join(SUPPORTED_UBUNTU_VERSIONS)}."
        )

    # 4. ROCm 10.2.0 check
    rocm_ok = state.rocm_version.startswith(TARGET_ROCM_VERSION)
    checks["rocm_10_2_detected"] = rocm_ok
    if state.rocm_version and not rocm_ok:
        warnings.append(
            f"ROCM_VERSION_MISMATCH: Detected ROCm '{state.rocm_version}', expected '{TARGET_ROCM_VERSION}' for gfx1101."
        )

    # 5. Memlock check (>= 16 GiB or unlimited)
    if state.memlock_soft_kib is None:
        memlock_ok = False
        warnings.append("MEMLOCK_UNKNOWN: Unable to read RLIMIT_MEMLOCK; configure /etc/security/limits.d/99-strata-memlock.conf.")
    elif state.memlock_soft_kib == -1 or state.memlock_soft_kib >= MIN_MEMLOCK_KIB:
        memlock_ok = True
    else:
        memlock_ok = False
        warnings.append(
            f"MEMLOCK_TOO_LOW: soft memlock={state.memlock_soft_kib} KiB < {MIN_MEMLOCK_KIB} KiB (16 GiB); "
            "run tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply."
        )
    checks["memlock_ok"] = memlock_ok

    # 6. THP check (madvise)
    thp_mode = parse_thp_mode(state.thp_enabled_raw)
    thp_ok = thp_mode == TARGET_THP_MODE
    checks["thp_mode"] = thp_mode
    checks["thp_madvise_ok"] = thp_ok
    if not thp_ok:
        warnings.append(
            f"THP_NOT_MADVISE: Active THP mode is '{thp_mode}' (recommended '{TARGET_THP_MODE}'); "
            "run 'echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled'."
        )

    # 7. vm.swappiness check (1)
    swappiness_ok = state.swappiness == TARGET_SWAPPINESS
    checks["swappiness"] = state.swappiness
    checks["swappiness_ok"] = swappiness_ok
    if state.swappiness is not None and not swappiness_ok:
        warnings.append(
            f"SWAPPINESS_HIGH: vm.swappiness={state.swappiness} (recommended {TARGET_SWAPPINESS} for 0-SSD)."
        )

    checks["has_dev_kfd"] = state.has_dev_kfd
    return {
        "checks": checks,
        "warnings": warnings,
        "ready_for_bare_metal": (not is_wsl2) and (not ntfs_hits) and memlock_ok and thp_ok,
    }


def audit_user_overrides(
    profile_id: str,
    *,
    existing_env: Optional[Mapping[str, str]] = None,
    extra_cli_args: Sequence[str] = (),
    enable_hip_graph: bool = False,
    enable_hip_vmm: bool = False,
) -> Tuple[List[str], List[str]]:
    """Validate user env/CLI flags against OS profile guardrails.

    Returns (violations, warnings).
    """
    violations: List[str] = []
    warnings: List[str] = []
    env = existing_env or {}

    # Common forbidden env vars on both OSes
    for var in NEVER_SET_COMMON:
        if var in env and str(env[var]).strip() != "":
            violations.append(
                f"FORBIDDEN_ENV_{var}: '{var}={env[var]}' must NEVER be set on RX 7800 XT (gfx1101)."
            )

    if enable_hip_vmm or str(env.get("STRATA_HIP_VMM", "0")).strip() == "1":
        violations.append("FORBIDDEN_HIP_VMM: STRATA_HIP_VMM=1 is forbidden on gfx1101; keep STRATA_HIP_VMM=0.")

    if str(env.get("STRATA_HC_Q8", "0")).strip() == "1":
        violations.append("FORBIDDEN_HC_Q8: STRATA_HC_Q8=1 regresses reasoning on gfx11 (#8345); keep STRATA_HC_Q8=0.")

    if profile_id == PROFILE_WIN11_WDDM:
        if enable_hip_graph or str(env.get("STRATA_HIP_GRAPH", "0")).strip() == "1":
            violations.append(
                "WIN11_HIP_GRAPH_BLOCKED: STRATA_HIP_GRAPH=1 is forbidden on Win11 WDDM (TheRock#9241); "
                "use linux_rocm_native for opt-in HIP Graph."
            )
        if str(env.get("STRATA_VERIFY_ASYNC_LAUNCH", "0")).strip() == "1":
            violations.append(
                "WIN11_VERIFY_ASYNC_BLOCKED: STRATA_VERIFY_ASYNC_LAUNCH must be 0 on Win11 WDDM."
            )
        # Block PR #8737 MTP env flags
        for var in PR8737_MTP_ENV_FLAGS:
            if var in env and str(env[var]).strip() != "":
                violations.append(
                    f"PR8737_MTP_ENV_BLOCKED: '{var}={env[var]}' is blocked on Win11 WDDM (PR #8737)."
                )
        # Block PR #8737 MTP CLI flags
        for tok in extra_cli_args:
            flag = tok.split("=", 1)[0].strip()
            if flag in PR8737_MTP_CLI_FLAGS:
                violations.append(
                    f"PR8737_MTP_CLI_BLOCKED: CLI flag '{flag}' is blocked on Win11 WDDM (PR #8737)."
                )
    elif profile_id == PROFILE_LINUX_ROCM_NATIVE:
        if enable_hip_graph:
            warnings.append(
                "LINUX_HIP_GRAPH_OPT_IN: STRATA_HIP_GRAPH=1 enabled (opt-in on bare-metal ROCm 10.2.0); "
                "verify KLD gate <= 0.001 after enabling."
            )

    return violations, warnings


# ---------------------------------------------------------------------------
# 2. Profile & Launch Config Builder
# ---------------------------------------------------------------------------


def build_os_profile_config(
    profile_id: str,
    *,
    model_key: str = "qwen4-35b-a3b",
    quant: str = "IQ3_XXS",
    ctx: str = "256K",
    kv_format: str = "k8v4",
    ple_quant: Optional[str] = None,
    binary_path: Optional[str] = None,
    model_path: Optional[str] = None,
    ple_path: Optional[str] = None,
    extra_cli_args: Sequence[str] = (),
    enable_hip_graph: bool = False,
    enable_hip_vmm: bool = False,
    existing_env: Optional[Mapping[str, str]] = None,
    linux_host_state: Optional[LinuxHostState] = None,
    gemma5_total_b: float = 35.0,
    gemma5_active_b: float = 3.5,
    gemma5_kv_mode: str = "hybrid_swa",
    gemma5_ple_b: float = 0.0,
    strict_kld_gate: bool = False,
) -> Dict[str, Any]:
    """Build a complete Dual-OS profile, packed memory verdict, env vars, and launch scripts."""
    if profile_id not in OS_PROFILES:
        raise ValueError(f"Unsupported profile {profile_id!r}; choose from {SUPPORTED_PROFILES}")

    os_spec = OS_PROFILES[profile_id]
    ctx_tokens = packer_mod.parse_ctx_tokens(ctx)

    hw = packer_mod.HardwareBudget(
        vram_cap_gib=os_spec.vram_cap_gib,
        ram_cap_gib=os_spec.ram_cap_gib,
        os_baseline_ram_gib=os_spec.os_baseline_ram_gib,
    )

    if model_key == "gemma5-moe-template":
        for _pname, _pval in (
            ("gemma5_total_b", gemma5_total_b),
            ("gemma5_active_b", gemma5_active_b),
            ("gemma5_ple_b", gemma5_ple_b),
        ):
            if isinstance(_pval, bool) or not isinstance(_pval, (int, float)) or not math.isfinite(_pval) or _pval < 0:
                raise ValueError(f"{_pname} must be a finite non-negative number, got {_pval!r}")
        model_spec = packer_mod.build_gemma5_moe_spec(
            total_params_b=gemma5_total_b,
            active_params_b=gemma5_active_b,
            kv_mode=gemma5_kv_mode,
            ple_params_b=gemma5_ple_b,
            native_ctx=max(131072, min(1048576, ctx_tokens)),
        )
    else:
        if model_key not in packer_mod.MODEL_CATALOG:
            raise ValueError(f"Unknown model {model_key!r}. Available: {sorted(packer_mod.MODEL_CATALOG)}")
        model_spec = packer_mod.MODEL_CATALOG[model_key]

    pack_verdict = packer_mod.pack_model(
        model_spec,
        quant,
        ctx_tokens,
        kv_format=kv_format,
        ple_quant=ple_quant,
        hw=hw,
        strict_kld_gate=strict_kld_gate,
    )
    pack_dict = packer_mod.verdict_to_dict(pack_verdict)

    # Validate user overrides & OS guardrails
    violations, warnings = audit_user_overrides(
        profile_id,
        existing_env=existing_env,
        extra_cli_args=extra_cli_args,
        enable_hip_graph=enable_hip_graph,
        enable_hip_vmm=enable_hip_vmm,
    )
    violations.extend(pack_verdict.violations)
    warnings.extend(pack_verdict.warnings)

    # Default paths per OS
    if profile_id == PROFILE_WIN11_WDDM:
        resolved_bin = binary_path or r"K:\Strata\build\Release\strata.exe"
        resolved_model = model_path or rf"K:\Strata\models\{model_key}-{quant}.gguf"
        resolved_ple = ple_path or (rf"K:\Strata\models\{model_key}-ple-{pack_verdict.ple_quant}.gguf" if pack_verdict.ple_quant else "")
    else:
        resolved_bin = binary_path or "/opt/strata/build-rocm102-gfx1101/strata"
        resolved_model = model_path or f"/srv/strata/models/{model_key}-{quant}.gguf"
        resolved_ple = ple_path or (f"/srv/strata/models/{model_key}-ple-{pack_verdict.ple_quant}.gguf" if pack_verdict.ple_quant else "")

    # Linux host audit (WSL2, /mnt/ NTFS, memlock, THP, swappiness)
    linux_audit: Optional[Dict[str, Any]] = None
    if profile_id == PROFILE_LINUX_ROCM_NATIVE:
        host_state = linux_host_state if linux_host_state is not None else LinuxHostProbe().probe()
        linux_audit = audit_linux_host(
            host_state,
            paths_to_check=[p for p in (resolved_bin, resolved_model, resolved_ple) if p],
        )
        warnings.extend(linux_audit["warnings"])

    # Construct OS-specific environment map
    env_vars: Dict[str, str] = dict(pack_verdict.recommended_env)
    env_vars["HIP_VISIBLE_DEVICES"] = "0"
    env_vars["STRATA_HIP_VMM"] = "0"
    env_vars["STRATA_HC_Q8"] = "0"

    if profile_id == PROFILE_WIN11_WDDM:
        env_vars["STRATA_HIP_GRAPH"] = "0"
        env_vars["STRATA_VERIFY_ASYNC_LAUNCH"] = "0"
        env_vars["PAL_DISABLE_SDMA"] = "1"
        env_vars["STRATA_NO_QWEN4_MEMORY_GUARD"] = "1"
        env_vars["STRATA_VRAM_CAP_MIB"] = str(int(round(WIN11_VRAM_CAP_GIB * 1024)))
        env_vars["STRATA_RAM_CAP_MIB"] = str(int(round(WIN11_RAM_CAP_GIB * 1024)))
    else:
        env_vars["STRATA_HIP_GRAPH"] = "1" if enable_hip_graph else "0"
        env_vars.pop("STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB", None)
        env_vars["STRATA_VRAM_CAP_MIB"] = str(int(round(LINUX_VRAM_CAP_GIB * 1024)))
        env_vars["STRATA_RAM_CAP_MIB"] = str(int(round(LINUX_RAM_CAP_GIB * 1024)))
        if pack_verdict.ple_quant is not None:
            memlock_ok = bool(linux_audit and linux_audit["checks"].get("memlock_ok"))
            env_vars["STRATA_LINUX_PLE_MLOCK"] = "1" if memlock_ok else "0"

    # Guarantee unset guardrails are never present in env_vars
    for forbidden in os_spec.unset_env_vars:
        env_vars.pop(forbidden, None)

    # Build launch arguments
    cli_args: List[str] = [
        "--model", resolved_model,
        "--ctx-size", str(ctx_tokens),
        "--kv-format", packer_mod.KV_FORMATS[pack_verdict.kv_format].cli_value,
        "--n-gpu-layers", "999",
    ]
    if resolved_ple:
        cli_args.extend(["--ple-model", resolved_ple])
    cli_args.extend(extra_cli_args)

    # Render native launch script
    if profile_id == PROFILE_WIN11_WDDM:
        script_ext = ".ps1"
        launch_script = render_powershell_script(
            os_spec=os_spec,
            env_vars=env_vars,
            unset_vars=os_spec.unset_env_vars,
            binary_path=resolved_bin,
            cli_args=cli_args,
            pack_verdict=pack_verdict,
        )
    else:
        script_ext = ".sh"
        launch_script = render_bash_script(
            os_spec=os_spec,
            env_vars=env_vars,
            unset_vars=os_spec.unset_env_vars,
            binary_path=resolved_bin,
            cli_args=cli_args,
            pack_verdict=pack_verdict,
            warnings=warnings,
        )

    compliant = (len(violations) == 0) and pack_verdict.zero_ssd_ok
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "profile": asdict(os_spec),
        "verdict": {
            "compliant": compliant,
            "zero_ssd_ok": pack_verdict.zero_ssd_ok,
            "violations": violations,
            "warnings": warnings,
        },
        "packer": pack_dict,
        "linux_host_audit": linux_audit,
        "launch": {
            "script_format": script_ext,
            "binary_path": resolved_bin,
            "model_path": resolved_model,
            "ple_path": resolved_ple or None,
            "env_vars": env_vars,
            "unset_env_vars": list(os_spec.unset_env_vars),
            "cli_args": cli_args,
            "script": launch_script,
        },
    }


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text (LF newlines) via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _ps_quote(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def render_powershell_script(
    *,
    os_spec: OSProfileSpec,
    env_vars: Mapping[str, str],
    unset_vars: Sequence[str],
    binary_path: str,
    cli_args: Sequence[str],
    pack_verdict: packer_mod.PackVerdict,
) -> str:
    lines = [
        "# Auto-generated by tools/rx7800xt_os_profile_generator.py",
        f"# Profile : {os_spec.display_name}",
        f"# Budget  : VRAM {pack_verdict.vram_used_gib:.2f} / {os_spec.vram_cap_gib:.2f} GiB | "
        f"RAM {pack_verdict.ram_used_gib:.2f} / {os_spec.ram_cap_gib:.2f} GiB | 0-SSD={pack_verdict.zero_ssd_ok}",
        "$ErrorActionPreference = 'Stop'",
        "",
        "# 1. Strictly UNSET forbidden Win11 WDDM / PR #8737 / gfx1101 env vars",
    ]
    for var in unset_vars:
        lines.append(f"Remove-Item Env:{var} -ErrorAction SilentlyContinue")
    lines.append("")
    lines.append("# 2. Set validated Win11 WDDM 0-SSD environment variables")
    for k, v in sorted(env_vars.items()):
        lines.append(f"$env:{k} = {_ps_quote(v)}")
    lines.append("")
    lines.append("# 3. Launch Strata")
    arg_list = " ".join(_ps_quote(a) for a in cli_args)
    lines.append(f"& {_ps_quote(binary_path)} {arg_list}")
    return "\n".join(lines) + "\n"


def render_bash_script(
    *,
    os_spec: OSProfileSpec,
    env_vars: Mapping[str, str],
    unset_vars: Sequence[str],
    binary_path: str,
    cli_args: Sequence[str],
    pack_verdict: packer_mod.PackVerdict,
    warnings: Sequence[str],
) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "# Auto-generated by tools/rx7800xt_os_profile_generator.py",
        f"# Profile : {os_spec.display_name}",
        f"# Budget  : VRAM {pack_verdict.vram_used_gib:.2f} / {os_spec.vram_cap_gib:.2f} GiB | "
        f"RAM {pack_verdict.ram_used_gib:.2f} / {os_spec.ram_cap_gib:.2f} GiB | 0-SSD={pack_verdict.zero_ssd_ok}",
        "set -euo pipefail",
        "",
        "# Runtime WSL2 guard",
        'if [[ -r /proc/version ]] && grep -qiE "(microsoft|wsl)" /proc/version; then',
        '  echo "[WARN] WSL2 detected in /proc/version; linux_rocm_native requires bare-metal Ubuntu + ROCm 10.2.0." >&2',
        "fi",
        "",
        "# 1. Strictly UNSET forbidden gfx1101 / WDDM env vars",
    ]
    for var in unset_vars:
        lines.append(f"unset {var} || true")
    lines.append("")
    lines.append("# 2. Export validated Native Linux ROCm 10.2.0 environment variables")
    for k, v in sorted(env_vars.items()):
        lines.append(f"export {k}={shlex.quote(v)}")
    if warnings:
        lines.append("")
        lines.append("# Host / Profile Warnings at generation time:")
        for w in warnings:
            lines.append(f"#   WARN: {w}")
    lines.append("")
    lines.append("# 3. Launch Strata")
    arg_list = " ".join(shlex.quote(a) for a in cli_args)
    lines.append(f"exec {shlex.quote(binary_path)} {arg_list}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 3. CLI Entrypoint & Self-Test
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rx7800xt_os_profile_generator.py",
        description="Dual-OS Profile & Launch Config Generator (Win11 WDDM vs Native Ubuntu ROCm 10.2.0) for RX 7800 XT.",
    )
    p.add_argument("--profile", choices=SUPPORTED_PROFILES, default=PROFILE_WIN11_WDDM)
    p.add_argument("--model", choices=sorted(packer_mod.MODEL_CATALOG.keys()), default="qwen4-35b-a3b")
    p.add_argument("--quant", default="IQ3_XXS")
    p.add_argument("--ctx", default="256K")
    p.add_argument("--kv", default="k8v4")
    p.add_argument("--ple", default=None, help="PLE quant (Q4, Q5_1, Q8_0, or none)")
    p.add_argument("--binary-path", default=None)
    p.add_argument("--model-path", default=None)
    p.add_argument("--ple-path", default=None)
    p.add_argument("--extra-arg", action="append", default=[], help="Extra CLI argument passed to Strata (repeatable).")
    p.add_argument("--enable-hip-graph", action="store_true", help="Opt-in STRATA_HIP_GRAPH=1 (allowed ONLY on linux_rocm_native).")
    p.add_argument("--enable-hip-vmm", action="store_true", help="Request STRATA_HIP_VMM=1 (blocked on gfx1101 for guardrail test).")
    p.add_argument("--check-current-env", action="store_true", help="Audit current process os.environ against OS guardrails.")
    p.add_argument("--strict-kld-gate", action="store_true")
    p.add_argument("--gemma5-total-b", type=float, default=35.0)
    p.add_argument("--gemma5-active-b", type=float, default=3.5)
    p.add_argument("--gemma5-kv-mode", choices=("hybrid_swa", "gqa"), default="hybrid_swa")
    p.add_argument("--gemma5-ple-b", type=float, default=0.0)
    p.add_argument("--out-json", type=Path, help="Write JSON profile config to this path.")
    p.add_argument("--out-script", type=Path, help="Write native launch script (.ps1 or .sh) to this path.")
    p.add_argument("--json", action="store_true", help="Print JSON config to stdout instead of launch script.")
    p.add_argument("--fail-on-violation", action="store_true", help="Exit 1 if any OS guardrail or 0-SSD violation occurs.")
    p.add_argument("--quiet", action="store_true")
    return p


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    linux_host_state: Optional[LinuxHostState] = None,
    env_override: Optional[Mapping[str, str]] = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    env_to_audit = env_override if env_override is not None else (os.environ if args.check_current_env else {})

    try:
        cfg = build_os_profile_config(
            args.profile,
            model_key=args.model,
            quant=args.quant,
            ctx=args.ctx,
            kv_format=args.kv,
            ple_quant=args.ple,
            binary_path=args.binary_path,
            model_path=args.model_path,
            ple_path=args.ple_path,
            extra_cli_args=args.extra_arg,
            enable_hip_graph=args.enable_hip_graph,
            enable_hip_vmm=args.enable_hip_vmm,
            existing_env=env_to_audit,
            linux_host_state=linux_host_state,
            gemma5_total_b=args.gemma5_total_b,
            gemma5_active_b=args.gemma5_active_b,
            gemma5_kv_mode=args.gemma5_kv_mode,
            gemma5_ple_b=args.gemma5_ple_b,
            strict_kld_gate=args.strict_kld_gate,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    json_text = json.dumps(cfg, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    script_text = cfg["launch"]["script"]

    if args.out_json is not None:
        _atomic_write_text(args.out_json, json_text)
    if args.out_script is not None:
        _atomic_write_text(args.out_script, script_text)

    if not args.quiet:
        sys.stdout.write(json_text if args.json else script_text)

    if args.fail_on_violation and not cfg["verdict"]["compliant"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
