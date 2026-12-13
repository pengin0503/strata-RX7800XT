#!/usr/bin/env python3
"""Strata Guard — RX 7800 XT (gfx1101) Win11 25H2 runtime & build safety guard.

Subcommands:
  preflight     Verify environment invariants, VRAM/RAM/Pagefile/IO/SDMA gates.
  audit-spills  Parse llvm-readelf --notes NT_AMDGPU_METADATA YAML for gfx1101 spills/VGPRs.
  watch         Evaluate HWiNFO64 CSV rows or JSON health snapshots against the 4-state ladder.
  rollback      Atomically swap ACTIVE.json from LAST_KNOWN_GOOD.json or v000_golden_base_w9.
  audit-args    Audit strata / strata-q4-lite CLI flags for Round 25 0-SSD & MTP invariants.
  batch-ram     Estimate B>=1 host RAM using Round 25 Track 10's (1 + B) session formula.
  doctor        Run unified v0.2.29 preflight, optional launch-args, and batch-ram summary.

Python 3.11+ standard library only; cross-platform testable on Linux and Windows 11.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

DEFAULT_VRAM_LIMIT_MIB: float = 14848.0   # 14.50 GiB hard WDDM ceiling
DEFAULT_RAM_LIMIT_MIB: float = 26112.0    # 25.50 GiB host RAM ceiling
DEFAULT_SDMA_MIN_MBPS: float = 6000.0
DEFAULT_MAX_VGPR: int = 128
DEFAULT_TARGET_ARCH: str = "gfx1101"
DEFAULT_RAM_LIMIT_GIB: float = DEFAULT_RAM_LIMIT_MIB / 1024.0  # 25.50 GiB

# Round 25 P0 CLI & B=2 0-SSD guardrails
DEFAULT_CONVERSATION_SPILL_MIB: int = 0
DEFAULT_PLE_IO_MODE: str = "ram"
MIN_CONVERSATION_CACHE_FREE_MIB: int = 6656
Q4_LITE_MTP_VOCAB_REQUIRED: int = 0
Q4_LITE_MTP_CONF_MAX: float = 0.35
DEFAULT_NO_QWEN4_MEMORY_GUARD: str = "1"
DEFAULT_GATEWAY_HEADERS_TIMEOUT_MS: int = 900000
QWEN4_NATIVE_ORIG_CTX: int = 1048576

# Round 27 v0.2.29 / PR #8737 / #8132 / #8719 guardrails
BLOCKED_MTP_ENV_WIN11_HIP: dict[str, str] = {
    "STRATA_MTP_COND_GRAPH": "Violates STRATA_HIP_GRAPH=0 & WDDM 3.2 (HIP lacks hipGraphConditionalHandle)",
    "STRATA_MTP_DUAL_STREAM": "CUDA-only no-op on HIP; conflicts with Win11 WDDM single-queue serialization",
    "STRATA_MTP_FAST_PROB_SAMPLE": "CUDA-only (#if !defined(__HIPCC__)); block until Wave32 HIP port lands",
}
WINDOWS_PATH_FLAGS: tuple[str, ...] = (
    "--model",
    "--model-path",
    "--native",
    "--native-dense-gguf",
    "--native-head-gguf",
    "--ple-gguf",
    "--mtp",
    "--mtp-sidecar",
    "--mtp-draft-vocab",
    "--draft-vocab",
    "--draft-model",
    "--pack",
    "--mmproj",
    "--lora",
    "--data-dir",
)
PLE_NON_PATH_FLAGS: frozenset[str] = frozenset({"--ple-io"})
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_PREPARED_SEG_RE = re.compile(r"(?:^|[\\/])prepared[\\/]([^\\/]+)(?:[\\/]|$)", re.IGNORECASE)

QWEN4_GLOBAL_KV_LAYERS: int = 10
QWEN4_GLOBAL_KV_HEADS: int = 2
QWEN4_GLOBAL_HEAD_DIM: int = 256
GDN_STATE_MIB_PER_SESSION: float = 62.81
DEFAULT_BATCH_BASE_RAM_GIB: float = 18.0

SHARED_YELLOW_MIB: float = 32.0
SHARED_ORANGE_MIB: float = 64.0
SHARED_RED_MIB: float = 128.0

TMEM_YELLOW_C: float = 86.0
TMEM_ORANGE_C: float = 90.0
TMEM_RED_C: float = 94.0
TMEM_EMERGENCY_C: float = 96.0

POWER_PRESETS: dict[str, dict[str, float]] = {
    "210w": {"tbp_w": 210.0, "tolerance_w": 5.0},
    "180w": {"tbp_w": 180.0, "tolerance_w": 5.0},
}

SENTINEL_FILENAME: str = "REBOOT_REQUIRED.sentinel"
ACTIVE_PROFILE_FILENAME: str = "ACTIVE.json"
LKG_PROFILE_FILENAME: str = "LAST_KNOWN_GOOD.json"
GOLDEN_PROFILE_FILENAME: str = "v000_golden_base_w9.json"

MOVEFILE_REPLACE_EXISTING: int = 0x1
MOVEFILE_WRITE_THROUGH: int = 0x8


class WatchState(IntEnum):
    S0_GREEN = 0
    S1_YELLOW = 1
    S2_ORANGE = 2
    S3_RED = 3

    @property
    def label(self) -> str:
        return {
            WatchState.S0_GREEN: "S0 GREEN",
            WatchState.S1_YELLOW: "S1 YELLOW",
            WatchState.S2_ORANGE: "S2 ORANGE",
            WatchState.S3_RED: "S3 RED",
        }[self]


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # "PASS" | "FAIL" | "SKIP"
    detail: str
    value: Any = None
    threshold: Any = None


@dataclass
class PreflightReport:
    ok: bool
    checks: list[CheckResult]
    sentinel_written: bool = False
    sentinel_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "sentinel_written": self.sentinel_written,
            "sentinel_path": self.sentinel_path,
            "checks": [dataclasses.asdict(c) for c in self.checks],
        }


@dataclass
class LaunchArgsAuditReport:
    ok: bool
    binary_kind: str
    checks: list[CheckResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "binary_kind": self.binary_kind,
            "checks": [dataclasses.asdict(c) for c in self.checks],
        }


@dataclass
class DoctorReport:
    ok: bool
    version: str
    summary: dict[str, int]
    preflight: PreflightReport
    launch_args: LaunchArgsAuditReport | None = None
    batch_ram: BatchRamBudgetReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "version": self.version,
            "summary": dict(self.summary),
            "preflight": self.preflight.to_dict(),
            "launch_args": self.launch_args.to_dict() if self.launch_args is not None else None,
            "batch_ram": self.batch_ram.to_dict() if self.batch_ram is not None else None,
        }


@dataclass(frozen=True)
class BatchRamBudgetReport:
    ok: bool
    status: str  # "PASS" | "FAIL"
    ctx_k: float
    kv_bits: float
    batch_size: int
    sessions: int
    base_ram_gib: float
    kv_per_session_gib: float
    gdn_state_per_session_gib: float
    total_ram_gib: float
    ram_limit_gib: float
    headroom_gib: float
    requires_4bit_kv: bool
    required_env: dict[str, str]
    reasons: tuple[str, ...]
    requirements: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class KernelMetadata:
    name: str
    symbol: str
    target: str | None
    private_segment_fixed_size: int
    vgpr_count: int


@dataclass(frozen=True)
class SpillViolation:
    kernel: KernelMetadata
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.kernel.name,
            "symbol": self.kernel.symbol,
            "target": self.kernel.target,
            "private_segment_fixed_size": self.kernel.private_segment_fixed_size,
            "vgpr_count": self.kernel.vgpr_count,
            "reasons": list(self.reasons),
        }


@dataclass
class SpillAuditReport:
    ok: bool
    target: str
    max_vgpr: int
    total_kernels: int
    audited_kernels: int
    skipped_other_target: int
    violations: list[SpillViolation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "target": self.target,
            "max_vgpr": self.max_vgpr,
            "total_kernels": self.total_kernels,
            "audited_kernels": self.audited_kernels,
            "skipped_other_target": self.skipped_other_target,
            "violations": [v.to_dict() for v in self.violations],
        }


@dataclass(frozen=True)
class HealthSnapshot:
    dedicated_vram_mib: float = 0.0
    shared_vram_mib: float = 0.0
    t_mem_c: float = 0.0
    pagefile_mib: float = 0.0
    io_read_mbps: float = 0.0
    timestamp: str | None = None
    row_index: int = 0
    gpu_power_w: float | None = None


@dataclass(frozen=True)
class WatchEvaluation:
    state: WatchState
    emergency: bool
    reasons: tuple[str, ...]
    snapshot: HealthSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.label,
            "state_level": int(self.state),
            "emergency": self.emergency,
            "reasons": list(self.reasons),
            "snapshot": dataclasses.asdict(self.snapshot),
        }


@dataclass
class WatchReport:
    ok: bool
    worst_state: WatchState
    emergency: bool
    fail_on: WatchState
    total_samples: int
    state_counts: dict[str, int]
    evaluations: list[WatchEvaluation] = field(default_factory=list)
    power_preset: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "worst_state": self.worst_state.label,
            "worst_state_level": int(self.worst_state),
            "emergency": self.emergency,
            "fail_on": self.fail_on.label,
            "power_preset": self.power_preset,
            "total_samples": self.total_samples,
            "state_counts": dict(self.state_counts),
            "evaluations": [e.to_dict() for e in self.evaluations],
        }


@dataclass(frozen=True)
class RollbackResult:
    ok: bool
    source_kind: str
    source_path: str
    active_path: str
    sha256: str
    replace_method: str
    golden_preserved: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _win32_move_file_ex(src: Path, dst: Path) -> None:
    if not hasattr(ctypes, "WinDLL"):
        raise OSError("Win32 MoveFileExW unavailable")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    move_fn = kernel32.MoveFileExW
    move_fn.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32)
    move_fn.restype = ctypes.c_int
    if not move_fn(str(src), str(dst), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH):
        raise ctypes.WinError(ctypes.get_last_error())


def atomic_replace(
    src: Path,
    dst: Path,
    *,
    max_retries: int = 5,
    retry_delay_s: float = 0.05,
    replace_fn: Callable[[Path, Path], None] | None = None,
    win32_fallback_fn: Callable[[Path, Path], None] | None = None,
    is_windows: bool | None = None,
) -> str:
    do_replace = replace_fn or os.replace
    win_platform = (os.name == "nt") if is_windows is None else is_windows
    fallback = win32_fallback_fn or (_win32_move_file_ex if win_platform else None)
    last_exc: BaseException | None = None
    for attempt in range(max(1, max_retries)):
        try:
            do_replace(src, dst)
            return "os.replace"
        except OSError as exc:
            last_exc = exc
            if fallback is not None:
                try:
                    fallback(src, dst)
                    return "MoveFileExW"
                except OSError as fb_exc:
                    last_exc = fb_exc
            if attempt + 1 < max_retries and retry_delay_s > 0:
                time.sleep(retry_delay_s)
    if last_exc is not None:
        raise last_exc
    raise OSError(f"atomic_replace failed for {dst}")


def atomic_write_bytes(dst: Path, data: bytes, **kwargs: Any) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        handle = os.fdopen(fd, "wb")
        fd_owned = False
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        return atomic_replace(tmp_path, dst, **kwargs)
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


def run_preflight(
    *,
    env: Mapping[str, str] | None = None,
    vram_mib: float | None = None,
    ram_mib: float | None = None,
    pagefile_mib: float | None = None,
    io_read_mbps: float | None = None,
    sdma_mbps: float | None = None,
    vram_limit_mib: float = DEFAULT_VRAM_LIMIT_MIB,
    ram_limit_mib: float = DEFAULT_RAM_LIMIT_MIB,
    sdma_min_mbps: float = DEFAULT_SDMA_MIN_MBPS,
    sentinel_path: Path | None = None,
    require_metrics: bool = False,
    require_v0229_env: bool = False,
) -> PreflightReport:
    env_map = os.environ if env is None else env
    checks: list[CheckResult] = []
    sentinel_written = False
    resolved_sentinel = sentinel_path or Path(SENTINEL_FILENAME)

    hw_queues = env_map.get("GPU_MAX_HW_QUEUES")
    if not hw_queues:
        checks.append(CheckResult("GPU_MAX_HW_QUEUES", "PASS", "Unset (nominal)", None, "unset"))
    elif hw_queues.strip() == "1":
        checks.append(CheckResult("GPU_MAX_HW_QUEUES", "FAIL", "GPU_MAX_HW_QUEUES=1 degrades p16k -38%; unset it", hw_queues, "unset"))
    elif hw_queues.strip() == "6":
        checks.append(CheckResult("GPU_MAX_HW_QUEUES", "FAIL", "GPU_MAX_HW_QUEUES=6 triggers TheRock #9306 hang; unset it", hw_queues, "unset"))
    else:
        checks.append(CheckResult("GPU_MAX_HW_QUEUES", "FAIL", f"GPU_MAX_HW_QUEUES={hw_queues!r} must be unset", hw_queues, "unset"))

    hc_q8 = env_map.get("STRATA_HC_Q8")
    checks.append(CheckResult("STRATA_HC_Q8", "PASS" if hc_q8 == "0" else "FAIL", f"STRATA_HC_Q8={hc_q8!r} (#8345 requires '0')", hc_q8, "0"))

    hip_graph = env_map.get("STRATA_HIP_GRAPH")
    checks.append(CheckResult("STRATA_HIP_GRAPH", "PASS" if hip_graph == "0" else "FAIL", f"STRATA_HIP_GRAPH={hip_graph!r} (requires '0')", hip_graph, "0"))

    hip_vmm = env_map.get("STRATA_HIP_VMM")
    checks.append(CheckResult("STRATA_HIP_VMM", "PASS" if hip_vmm == "0" else "FAIL", f"STRATA_HIP_VMM={hip_vmm!r} (#8720/#8666 requires '0' on Win11)", hip_vmm, "0"))

    verify_async = env_map.get("STRATA_VERIFY_ASYNC_LAUNCH")
    checks.append(CheckResult("STRATA_VERIFY_ASYNC_LAUNCH", "PASS" if verify_async == "0" else "FAIL", f"STRATA_VERIFY_ASYNC_LAUNCH={verify_async!r} (rocm-systems#17667 requires '0')", verify_async, "0"))

    pal_sdma = env_map.get("PAL_DISABLE_SDMA")
    checks.append(CheckResult("PAL_DISABLE_SDMA", "PASS" if pal_sdma == "1" else "FAIL", f"PAL_DISABLE_SDMA={pal_sdma!r} (#12571 requires '1' for CP-DMA)", pal_sdma, "1"))

    no_ple_mmap = env_map.get("STRATA_RDNA23_NO_PLE_MMAP")
    checks.append(CheckResult("STRATA_RDNA23_NO_PLE_MMAP", "PASS" if not no_ple_mmap else "FAIL", f"STRATA_RDNA23_NO_PLE_MMAP={no_ple_mmap!r} (must be unset to avoid SSD fallback)", no_ple_mmap, "unset"))

    rdna23_spec = env_map.get("STRATA_RDNA23_SPEC")
    checks.append(
        CheckResult(
            "STRATA_RDNA23_SPEC",
            "PASS" if not (rdna23_spec and rdna23_spec.strip()) else "FAIL",
            f"STRATA_RDNA23_SPEC={rdna23_spec!r} (must be unset to prevent silent --spec-min-p clamp to 0.20)",
            rdna23_spec,
            "unset",
        )
    )

    hsa_ovr = env_map.get("HSA_OVERRIDE_GFX_VERSION")
    checks.append(CheckResult("HSA_OVERRIDE_GFX_VERSION", "PASS" if not hsa_ovr else "FAIL", f"HSA_OVERRIDE_GFX_VERSION={hsa_ovr!r} (must be unset)", hsa_ovr, "unset"))

    drive_temp = env_map.get("STRATA_DRIVE_TEMP")
    checks.append(
        CheckResult(
            "STRATA_DRIVE_TEMP",
            "PASS" if not (drive_temp and drive_temp.strip()) else "FAIL",
            f"STRATA_DRIVE_TEMP={drive_temp!r} (#7682 must remain unset on Win11 to prevent NVMe/SMART probe & 0-SSD wakeup)",
            drive_temp,
            "unset",
        )
    )

    no_qwen4_guard = env_map.get("STRATA_NO_QWEN4_MEMORY_GUARD")
    if no_qwen4_guard is None or not no_qwen4_guard.strip():
        checks.append(
            CheckResult(
                "STRATA_NO_QWEN4_MEMORY_GUARD",
                "FAIL" if require_v0229_env else "SKIP",
                "STRATA_NO_QWEN4_MEMORY_GUARD not set (#8676/#8413 requires '1' to avoid false Qwen4 memory guard trip)",
                None,
                DEFAULT_NO_QWEN4_MEMORY_GUARD,
            )
        )
    else:
        val_norm = no_qwen4_guard.strip()
        checks.append(
            CheckResult(
                "STRATA_NO_QWEN4_MEMORY_GUARD",
                "PASS" if val_norm == DEFAULT_NO_QWEN4_MEMORY_GUARD else "FAIL",
                f"STRATA_NO_QWEN4_MEMORY_GUARD={no_qwen4_guard!r} (#8676/#8413 requires '1')",
                no_qwen4_guard,
                DEFAULT_NO_QWEN4_MEMORY_GUARD,
            )
        )

    gw_timeout = env_map.get("STRATA_GATEWAY_HEADERS_TIMEOUT_MS")
    if gw_timeout is None or not gw_timeout.strip():
        checks.append(
            CheckResult(
                "STRATA_GATEWAY_HEADERS_TIMEOUT_MS",
                "FAIL" if require_v0229_env else "SKIP",
                f"STRATA_GATEWAY_HEADERS_TIMEOUT_MS not set (#8711 requires {DEFAULT_GATEWAY_HEADERS_TIMEOUT_MS} ms to prevent 300s 502 on long prefill)",
                None,
                f">= {DEFAULT_GATEWAY_HEADERS_TIMEOUT_MS}",
            )
        )
    else:
        try:
            gw_ms = int(gw_timeout.strip())
            ok_gw = gw_ms >= DEFAULT_GATEWAY_HEADERS_TIMEOUT_MS
            checks.append(
                CheckResult(
                    "STRATA_GATEWAY_HEADERS_TIMEOUT_MS",
                    "PASS" if ok_gw else "FAIL",
                    f"STRATA_GATEWAY_HEADERS_TIMEOUT_MS={gw_ms} (#8711 requires >= {DEFAULT_GATEWAY_HEADERS_TIMEOUT_MS} ms)",
                    gw_ms,
                    f">= {DEFAULT_GATEWAY_HEADERS_TIMEOUT_MS}",
                )
            )
        except ValueError:
            checks.append(
                CheckResult(
                    "STRATA_GATEWAY_HEADERS_TIMEOUT_MS",
                    "FAIL",
                    f"Invalid integer for STRATA_GATEWAY_HEADERS_TIMEOUT_MS: {gw_timeout!r} (#8711 requires {DEFAULT_GATEWAY_HEADERS_TIMEOUT_MS})",
                    gw_timeout,
                    f">= {DEFAULT_GATEWAY_HEADERS_TIMEOUT_MS}",
                )
            )

    for mtp_key, mtp_reason in BLOCKED_MTP_ENV_WIN11_HIP.items():
        val = env_map.get(mtp_key)
        blocked_active = bool(val and val.strip() not in ("", "0", "false", "off"))
        checks.append(
            CheckResult(
                mtp_key,
                "FAIL" if blocked_active else "PASS",
                f"{mtp_key}={val!r} ({mtp_reason})" if blocked_active else f"{mtp_key} unset/0 (nominal)",
                val,
                "unset or 0",
            )
        )

    for tau_key in ("STRATA_MTP_STOCH_TAU", "STRATA_MTP_CONF_TAU"):
        tau_raw = env_map.get(tau_key)
        if tau_raw and tau_raw.strip():
            try:
                tau_val = float(tau_raw)
            except ValueError:
                tau_val = -1.0
            if not (0.0 <= tau_val <= 1.0):
                checks.append(
                    CheckResult(
                        tau_key,
                        "FAIL",
                        f"{tau_key}={tau_raw!r} must be a float in [0.0, 1.0] (PR #8737)",
                        tau_raw,
                        "[0.0, 1.0]",
                    )
                )
            elif tau_val > 0.0 and env_map.get("STRATA_SPEC_PROB") == "1":
                gate_val = (env_map.get("STRATA_SPEC_PROB_GATE") or "").strip().lower()
                checks.append(
                    CheckResult(
                        tau_key,
                        "PASS" if gate_val == "top" else "FAIL",
                        f"{tau_key}={tau_val:g} with STRATA_SPEC_PROB_GATE={gate_val!r} (PR #8737 requires 'top' for ΔKLD=0.0)",
                        gate_val,
                        "top",
                    )
                )

    if env_map.get("STRATA_MTP_2TIER_VOCAB") == "1" and env_map.get("STRATA_MTP_Q8_SM60") == "1":
        checks.append(
            CheckResult(
                "STRATA_MTP_2TIER_VOCAB",
                "FAIL",
                "STRATA_MTP_2TIER_VOCAB=1 is disabled when STRATA_MTP_Q8_SM60=1 (PR #8737 mtp.cpp:1168)",
                {"STRATA_MTP_2TIER_VOCAB": "1", "STRATA_MTP_Q8_SM60": "1"},
                "STRATA_MTP_Q8_SM60 unset/0",
            )
        )

    def _check_max(name: str, val: float | None, limit: float, unit: str) -> None:
        if val is None:
            checks.append(CheckResult(name, "FAIL" if require_metrics else "SKIP", f"{name} not provided", None, f"<= {limit} {unit}"))
        elif not math.isfinite(val):
            checks.append(CheckResult(name, "FAIL", f"{name} is non-finite ({val!r})", str(val), f"<= {limit} {unit}"))
        elif val <= limit:
            checks.append(CheckResult(name, "PASS", f"{val:.1f} {unit} <= {limit:.1f} {unit}", val, limit))
        else:
            checks.append(CheckResult(name, "FAIL", f"{val:.1f} {unit} > {limit:.1f} {unit}", val, limit))

    _check_max("vram_mib", vram_mib, vram_limit_mib, "MiB")
    _check_max("ram_mib", ram_mib, ram_limit_mib, "MiB")
    _check_max("pagefile_mib", pagefile_mib, 0.0, "MiB")
    _check_max("io_read_mbps", io_read_mbps, 0.0, "MB/s")

    if sdma_mbps is None:
        checks.append(CheckResult("sdma_mbps", "FAIL" if require_metrics else "SKIP", "SDMA not provided", None, f">= {sdma_min_mbps} MB/s"))
    elif not math.isfinite(sdma_mbps):
        checks.append(CheckResult("sdma_mbps", "FAIL", f"SDMA is non-finite ({sdma_mbps!r})", str(sdma_mbps), f">= {sdma_min_mbps} MB/s"))
    elif sdma_mbps >= sdma_min_mbps:
        checks.append(CheckResult("sdma_mbps", "PASS", f"SDMA {sdma_mbps:.1f} MB/s >= {sdma_min_mbps:.1f} MB/s", sdma_mbps, sdma_min_mbps))
    else:
        payload = {"reason": "SDMA_DEGRADED", "sdma_mbps": sdma_mbps, "threshold_mbps": sdma_min_mbps, "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        atomic_write_bytes(resolved_sentinel, (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        sentinel_written = True
        checks.append(CheckResult("sdma_mbps", "FAIL", f"SDMA {sdma_mbps:.1f} MB/s < {sdma_min_mbps:.1f} MB/s; wrote {resolved_sentinel}", sdma_mbps, sdma_min_mbps))

    return PreflightReport(ok=all(c.status != "FAIL" for c in checks), checks=checks, sentinel_written=sentinel_written, sentinel_path=str(resolved_sentinel) if sentinel_written else None)


_GFX_RE = re.compile(r"\b(gfx[0-9a-z]+)\b", re.IGNORECASE)
_KV_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<dash>-\s+)?(?P<key>\.?[A-Za-z0-9_.-]+)\s*:\s*(?P<val>.*)$")


def _strip_yaml_scalar(raw: str) -> str:
    val = raw.strip()
    if val and val[0] not in ("'", '"') and " #" in val:
        val = val.split(" #", 1)[0].strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def parse_amdgpu_metadata_yaml(text: str) -> list[KernelMetadata]:
    kernels: list[KernelMetadata] = []
    current_target: str | None = None
    in_kernels = False
    kernels_indent = -1
    entry_indent: int | None = None
    field_indent: int | None = None
    current: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        name = str(current.get("name") or current.get("symbol") or "<unnamed>")
        kernels.append(KernelMetadata(
            name=name,
            symbol=str(current.get("symbol") or name),
            target=current.get("target"),
            private_segment_fixed_size=int(current.get("private_segment_fixed_size", 0)),
            vgpr_count=int(current.get("vgpr_count", 0)),
        ))
        current = None

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped in ("---", "..."):
            flush()
            in_kernels = False
            kernels_indent = -1
            entry_indent = field_indent = None
            continue
        lower = stripped.lower()
        if any(tok in lower for tok in ("amdhsa.target", "ef_amdgpu_mach", "amdgcn-amd-amdhsa")) or lower.startswith(("file:", "target:")):
            m_gfx = _GFX_RE.search(stripped)
            if m_gfx:
                current_target = m_gfx.group(1).lower()
        m = _KV_RE.match(raw_line)
        if not m:
            continue
        indent = len(m.group("indent").expandtabs(2))
        has_dash = m.group("dash") is not None
        norm_key = m.group("key").lstrip(".").lower()
        val = m.group("val")
        if norm_key == "amdhsa.kernels":
            flush()
            in_kernels = True
            kernels_indent = indent
            entry_indent = field_indent = None
            continue
        if not in_kernels:
            continue
        if indent <= kernels_indent and not has_dash:
            flush()
            in_kernels = False
            continue
        if has_dash and (entry_indent is None or indent <= entry_indent):
            flush()
            entry_indent = indent
            field_indent = indent + len(m.group("dash").expandtabs(2))
            current = {"target": current_target}
        if current is None:
            continue
        if (has_dash and entry_indent is not None and indent > entry_indent) or (not has_dash and field_indent is not None and indent > field_indent):
            continue
        if norm_key == "name" and "name" not in current:
            current["name"] = _strip_yaml_scalar(val)
        elif norm_key == "symbol" and "symbol" not in current:
            current["symbol"] = _strip_yaml_scalar(val)
        elif norm_key in ("private_segment_fixed_size", "privatesegmentfixedsize"):
            try:
                current["private_segment_fixed_size"] = int(_strip_yaml_scalar(val), 0)
            except ValueError:
                pass
        elif norm_key in ("vgpr_count", "numvgprs"):
            try:
                current["vgpr_count"] = int(_strip_yaml_scalar(val), 0)
            except ValueError:
                pass
    flush()
    return kernels


def audit_spills_text(text: str, *, target: str = DEFAULT_TARGET_ARCH, max_vgpr: int = DEFAULT_MAX_VGPR) -> SpillAuditReport:
    kernels = parse_amdgpu_metadata_yaml(text)
    target_l = target.lower()
    audited = 0
    skipped = 0
    violations: list[SpillViolation] = []
    for k in kernels:
        if k.target is not None and k.target.lower() != target_l:
            skipped += 1
            continue
        audited += 1
        reasons: list[str] = []
        if k.private_segment_fixed_size > 0:
            reasons.append(f"private_segment_fixed_size={k.private_segment_fixed_size} > 0 (VGPR spill)")
        if k.vgpr_count > max_vgpr:
            reasons.append(f"vgpr_count={k.vgpr_count} > {max_vgpr}")
        if reasons:
            violations.append(SpillViolation(kernel=k, reasons=tuple(reasons)))
    return SpillAuditReport(ok=not violations, target=target_l, max_vgpr=max_vgpr, total_kernels=len(kernels), audited_kernels=audited, skipped_other_target=skipped, violations=violations)


def evaluate_health_snapshot(
    snap: HealthSnapshot,
    *,
    vram_limit_mib: float = DEFAULT_VRAM_LIMIT_MIB,
    power_preset: str | None = None,
) -> WatchEvaluation:
    state = WatchState.S0_GREEN
    emergency = False
    reasons: list[str] = []

    for _metric_name, _metric_val in (
        ("dedicated_vram_mib", snap.dedicated_vram_mib),
        ("shared_vram_mib", snap.shared_vram_mib),
        ("t_mem_c", snap.t_mem_c),
        ("pagefile_mib", snap.pagefile_mib),
        ("io_read_mbps", snap.io_read_mbps),
        ("gpu_power_w", snap.gpu_power_w),
    ):
        if _metric_val is not None and not math.isfinite(_metric_val):
            state = max(state, WatchState.S3_RED)
            reasons.append(f"{_metric_name} is non-finite ({_metric_val!r})")

    if snap.dedicated_vram_mib > vram_limit_mib:
        state = max(state, WatchState.S3_RED)
        reasons.append(f"Dedicated VRAM {snap.dedicated_vram_mib:.1f} > {vram_limit_mib:.1f} MiB")
    if snap.pagefile_mib > 0:
        state = max(state, WatchState.S3_RED)
        reasons.append(f"Pagefile {snap.pagefile_mib:.2f} MiB > 0 (0-SSD violated)")
    if snap.io_read_mbps > 0:
        state = max(state, WatchState.S3_RED)
        reasons.append(f"IO Read {snap.io_read_mbps:.2f} MB/s > 0 (0-SSD violated)")

    if snap.shared_vram_mib > SHARED_RED_MIB:
        state = max(state, WatchState.S3_RED)
        reasons.append(f"Shared VRAM {snap.shared_vram_mib:.1f} > {SHARED_RED_MIB:.0f} MiB")
    elif snap.shared_vram_mib > SHARED_ORANGE_MIB:
        state = max(state, WatchState.S2_ORANGE)
        reasons.append(f"Shared VRAM {snap.shared_vram_mib:.1f} > {SHARED_ORANGE_MIB:.0f} MiB")
    elif snap.shared_vram_mib > SHARED_YELLOW_MIB:
        state = max(state, WatchState.S1_YELLOW)
        reasons.append(f"Shared VRAM {snap.shared_vram_mib:.1f} > {SHARED_YELLOW_MIB:.0f} MiB")

    if snap.t_mem_c >= TMEM_EMERGENCY_C:
        state = max(state, WatchState.S3_RED)
        emergency = True
        reasons.append(f"T_mem {snap.t_mem_c:.1f}C >= {TMEM_EMERGENCY_C:.0f}C INSTANT ABORT")
    elif snap.t_mem_c >= TMEM_RED_C:
        state = max(state, WatchState.S3_RED)
        reasons.append(f"T_mem {snap.t_mem_c:.1f}C >= {TMEM_RED_C:.0f}C")
    elif snap.t_mem_c >= TMEM_ORANGE_C:
        state = max(state, WatchState.S2_ORANGE)
        reasons.append(f"T_mem {snap.t_mem_c:.1f}C >= {TMEM_ORANGE_C:.0f}C (SUMMER_COOL)")
    elif snap.t_mem_c >= TMEM_YELLOW_C:
        state = max(state, WatchState.S1_YELLOW)
        reasons.append(f"T_mem {snap.t_mem_c:.1f}C >= {TMEM_YELLOW_C:.0f}C")

    if power_preset is not None:
        if power_preset not in POWER_PRESETS:
            raise ValueError(f"Unknown power_preset: {power_preset!r}")
        cfg = POWER_PRESETS[power_preset]
        cap = cfg["tbp_w"] + cfg["tolerance_w"]
        if snap.gpu_power_w is not None and snap.gpu_power_w > cap:
            state = max(state, WatchState.S1_YELLOW)
            reasons.append(f"GPU TBP {snap.gpu_power_w:.1f}W > {cap:.1f}W ({power_preset} preset)")

    return WatchEvaluation(state=state, emergency=emergency, reasons=tuple(reasons), snapshot=snap)


def parse_watch_text(text: str) -> list[HealthSnapshot]:
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith(("{", "[")):
        data = json.loads(stripped)
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = [data]
        else:
            raise ValueError(f"Watch JSON must be object or array, got {type(data).__name__}")
        snaps_json: list[HealthSnapshot] = []
        def _jfloat(val: Any, default: float = 0.0) -> float:
            if val is None:
                return default
            if isinstance(val, bool):
                raise ValueError(f"Watch JSON numeric field must not be bool: {val!r}")
            f = float(val)
            if not math.isfinite(f):
                raise ValueError(f"Watch JSON numeric field must be finite: {val!r}")
            return f

        for i, d in enumerate(items):
            if not isinstance(d, dict):
                raise ValueError(f"Watch JSON entry #{i} must be an object, got {type(d).__name__}")
            raw_vram = d.get("dedicated_vram_mib")
            if raw_vram is None:
                raw_vram = d.get("vram_mib")
            raw_pwr = d.get("gpu_power_w")
            if raw_pwr is None:
                raw_pwr = d.get("tbp_watts")
            snaps_json.append(HealthSnapshot(
                dedicated_vram_mib=_jfloat(raw_vram, 0.0),
                shared_vram_mib=_jfloat(d.get("shared_vram_mib"), 0.0),
                t_mem_c=_jfloat(d.get("t_mem_c"), 0.0),
                pagefile_mib=_jfloat(d.get("pagefile_mib"), 0.0),
                io_read_mbps=_jfloat(d.get("io_read_mbps"), 0.0),
                timestamp=d.get("timestamp"),
                row_index=i,
                gpu_power_w=(_jfloat(raw_pwr) if raw_pwr is not None else None),
            ))
        return snaps_json

    reader = csv.DictReader(io.StringIO(stripped))
    snaps: list[HealthSnapshot] = []

    def _pick(row: dict[str, str], keys: Sequence[str], default: float | None = 0.0) -> float | None:
        for k, v in row.items():
            if not k or v is None or v == "":
                continue
            kl = k.lower()
            if any(tok in kl for tok in keys):
                try:
                    parsed = float(str(v).replace(",", "").strip())
                    if math.isfinite(parsed):
                        return parsed
                except ValueError:
                    pass
        return default

    for idx, row in enumerate(reader):
        snaps.append(HealthSnapshot(
            dedicated_vram_mib=_pick(row, ("gpu memory allocated", "dedicated", "vram_mib"), 0.0) or 0.0,
            shared_vram_mib=_pick(row, ("shared", "dynamic"), 0.0) or 0.0,
            t_mem_c=_pick(row, ("memory junction", "t_mem", "vram temp"), 0.0) or 0.0,
            pagefile_mib=_pick(row, ("pagefile", "paging file"), 0.0) or 0.0,
            io_read_mbps=_pick(row, ("read rate", "io_read", "disk read"), 0.0) or 0.0,
            timestamp=row.get("Time") or row.get("Timestamp"),
            row_index=idx,
            gpu_power_w=_pick(row, ("total board power", "gpu power", "tbp_watts", "gpu_power_w"), None),
        ))
    return snaps


def run_watch(
    text: str,
    *,
    fail_on: WatchState = WatchState.S3_RED,
    power_preset: str | None = None,
) -> WatchReport:
    snaps = parse_watch_text(text)
    evals = [evaluate_health_snapshot(s, power_preset=power_preset) for s in snaps]
    counts = {st.label: 0 for st in WatchState}
    worst = WatchState.S0_GREEN
    emerg = False
    for ev in evals:
        counts[ev.state.label] += 1
        if ev.state > worst:
            worst = ev.state
        if ev.emergency:
            emerg = True
    return WatchReport(
        ok=(worst < fail_on),
        worst_state=worst,
        emergency=emerg,
        fail_on=fail_on,
        total_samples=len(evals),
        state_counts=counts,
        evaluations=evals,
        power_preset=power_preset,
    )


def run_rollback(profiles_dir: Path, *, target: str = "lkg") -> RollbackResult:
    active_path = profiles_dir / ACTIVE_PROFILE_FILENAME
    lkg_path = profiles_dir / LKG_PROFILE_FILENAME
    golden_path = profiles_dir / GOLDEN_PROFILE_FILENAME

    if target == "golden":
        src_path, kind = golden_path, "golden"
    elif target == "lkg":
        if lkg_path.exists():
            src_path, kind = lkg_path, "lkg"
        elif golden_path.exists():
            src_path, kind = golden_path, "golden"
        else:
            raise FileNotFoundError(f"Neither {lkg_path} nor {golden_path} exists")
    else:
        raise ValueError(f"Unknown rollback target: {target!r}")

    if not src_path.exists():
        raise FileNotFoundError(f"Rollback source missing: {src_path}")

    golden_before = golden_path.read_bytes() if golden_path.exists() else None
    data = src_path.read_bytes()
    parsed_profile = json.loads(data.decode("utf-8-sig"))
    if not isinstance(parsed_profile, dict):
        raise ValueError(f"Rollback profile must be a JSON object: {src_path}")
    method = atomic_write_bytes(active_path, data)
    golden_preserved = (golden_before is None) or (golden_path.exists() and golden_path.read_bytes() == golden_before)
    return RollbackResult(
        ok=True,
        source_kind=kind,
        source_path=str(src_path),
        active_path=str(active_path),
        sha256=hashlib.sha256(data).hexdigest(),
        replace_method=method,
        golden_preserved=golden_preserved,
    )


def _normalize_binary_kind(binary_kind: str) -> str:
    norm = binary_kind.strip().lower()
    if norm.endswith(".exe"):
        norm = norm[:-4]
    norm = norm.replace("_", "-")
    if norm in ("strata", "strata-engine"):
        return "strata"
    if norm in ("strata-q4-lite", "q4-lite", "q4lite"):
        return "strata-q4-lite"
    raise ValueError(f"Unknown binary_kind: {binary_kind!r}; expected 'strata' or 'strata-q4-lite'")


def _parse_cli_flag_values(args: Sequence[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    i = 0
    n = len(args)
    while i < n:
        tok = str(args[i])
        if tok.startswith("--") and len(tok) > 2:
            if "=" in tok:
                flag, val = tok.split("=", 1)
                parsed[flag.lower()] = val
                i += 1
                continue
            flag = tok.lower()
            if i + 1 < n and not str(args[i + 1]).startswith("--"):
                parsed[flag] = str(args[i + 1])
                i += 2
                continue
            parsed[flag] = ""
        i += 1
    return parsed


def _is_windows_platform(platform: str | None) -> bool:
    plat = (platform if platform is not None else sys.platform).strip().lower()
    return plat.startswith("win") or plat in ("cygwin", "msys")


def _normalize_path_str(raw: str) -> str:
    cleaned = raw.strip().strip('"').strip("'")
    if _WIN_DRIVE_RE.match(cleaned) or "\\" in cleaned:
        return str(PureWindowsPath(cleaned)).rstrip("\\/").lower()
    return str(PurePosixPath(cleaned)).rstrip("/")


def _sanitize_label_slug(label: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", label.strip().lower()).strip("-")


def check_windows_ascii_paths(
    flags: Mapping[str, str],
    *,
    platform: str | None = None,
) -> CheckResult:
    """Reject non-ASCII --model / --ple-* / path flags on Windows (Issue #8132)."""
    inspected: list[tuple[str, str]] = []
    for flag, val in flags.items():
        if not val:
            continue
        is_ple_path = flag.startswith("--ple-") and flag not in PLE_NON_PATH_FLAGS
        if flag in WINDOWS_PATH_FLAGS or is_ple_path:
            inspected.append((flag, val))
        elif flag == "--gguf-file":
            path_part = val.split("=", 1)[1] if "=" in val else val
            inspected.append((flag, path_part))

    has_win_path = any(_WIN_DRIVE_RE.match(v.strip()) or "\\" in v for _, v in inspected)
    if not _is_windows_platform(platform) and not has_win_path:
        return CheckResult("windows-ascii-paths", "SKIP", "Non-Windows platform and no Windows drive paths (Issue #8132)", platform or sys.platform, "ASCII-only paths on Windows")

    offenders = [f"{flag}={val!r}" for flag, val in inspected if not val.isascii()]
    if offenders:
        return CheckResult(
            "windows-ascii-paths",
            "FAIL",
            "Non-ASCII path detected on Windows (Issue #8132 PLE DirectFile error 3): " + "; ".join(offenders),
            offenders,
            "ASCII-only paths on Windows",
        )
    return CheckResult("windows-ascii-paths", "PASS", f"All {len(inspected)} inspected model/PLE path flag(s) are strictly ASCII (Issue #8132)", [f for f, _ in inspected], "ASCII-only paths on Windows")


def check_custom_label_prepared_isolation(
    flags: Mapping[str, str],
    *,
    default_data_dir: str | Path | None = None,
) -> CheckResult:
    """Prevent --custom-label from sharing default prepared/<quant>/trunk40.gguf (Issue #8719)."""
    raw_label = flags.get("--custom-label")
    if raw_label is None or not raw_label.strip():
        return CheckResult("custom-label-prepared-isolation", "SKIP", "No --custom-label specified (Issue #8719 not applicable)", None, "isolated --data-dir per --custom-label")

    label = raw_label.strip()
    slug = _sanitize_label_slug(label)
    raw_data_dir = flags.get("--data-dir", "").strip()

    effective_slug = slug or hashlib.sha256(label.encode("utf-8")).hexdigest()[:8]
    for path_flag in ("--model", "--native", "--native-dense-gguf", "--ple-gguf", "--native-head-gguf"):
        pval = flags.get(path_flag, "").strip()
        if pval:
            m = _PREPARED_SEG_RE.search(pval)
            if m and effective_slug not in m.group(1).lower():
                return CheckResult(
                    "custom-label-prepared-isolation",
                    "FAIL",
                    f"--custom-label {label!r} references shared prepared/{m.group(1)}/ via {path_flag}={pval!r} (Issue #8719)",
                    {path_flag: pval, "--custom-label": label},
                    f"prepared/ path isolated for {slug!r}",
                )

    if not raw_data_dir:
        return CheckResult(
            "custom-label-prepared-isolation",
            "FAIL",
            f"--custom-label {label!r} without explicit --data-dir shares default prepared/<quant>/trunk40.gguf (Issue #8719)",
            {"--custom-label": label, "--data-dir": None},
            "explicit isolated --data-dir",
        )

    norm_data = _normalize_path_str(raw_data_dir)
    if default_data_dir is not None and norm_data == _normalize_path_str(str(default_data_dir)):
        return CheckResult(
            "custom-label-prepared-isolation",
            "FAIL",
            f"--custom-label {label!r} reuses default --data-dir {raw_data_dir!r} (Issue #8719)",
            {"--custom-label": label, "--data-dir": raw_data_dir},
            f"--data-dir != {str(default_data_dir)!r}",
        )

    parts = [p.lower() for p in re.split(r"[\\/]+", norm_data) if p]
    slug_re = re.compile(rf"(?:^|[^a-z0-9]){re.escape(effective_slug)}(?:$|[^a-z0-9])")
    if not any(slug_re.search(part) for part in parts):
        return CheckResult(
            "custom-label-prepared-isolation",
            "FAIL",
            f"--custom-label {label!r} uses --data-dir {raw_data_dir!r} without isolated label token {effective_slug!r} in path (Issue #8719)",
            {"--custom-label": label, "--data-dir": raw_data_dir},
            f"--data-dir path containing {effective_slug!r}",
        )

    return CheckResult(
        "custom-label-prepared-isolation",
        "PASS",
        f"--custom-label {label!r} uses isolated --data-dir {raw_data_dir!r} (Issue #8719)",
        {"--custom-label": label, "--data-dir": raw_data_dir},
        f"--data-dir isolated for {slug!r}",
    )


def audit_launch_args(
    args: Sequence[str],
    binary_kind: str = "strata",
    *,
    platform: str | None = None,
    default_data_dir: str | Path | None = None,
) -> LaunchArgsAuditReport:
    """Audit CLI launch flags against Round 25 P0 0-SSD & MTP guardrails."""
    kind = _normalize_binary_kind(binary_kind)
    flags = _parse_cli_flag_values(args)
    checks: list[CheckResult] = []

    raw_spill = flags.get("--conversation-spill-mib")
    if raw_spill is None or raw_spill == "":
        checks.append(CheckResult("--conversation-spill-mib", "FAIL", "Missing --conversation-spill-mib 0 (default -1 auto-enables SSD spill)", None, DEFAULT_CONVERSATION_SPILL_MIB))
    else:
        try:
            spill_val = int(raw_spill)
            ok_spill = spill_val == DEFAULT_CONVERSATION_SPILL_MIB
            checks.append(CheckResult("--conversation-spill-mib", "PASS" if ok_spill else "FAIL", f"--conversation-spill-mib={spill_val} (must be 0 to prevent SSD spill)", spill_val, DEFAULT_CONVERSATION_SPILL_MIB))
        except ValueError:
            checks.append(CheckResult("--conversation-spill-mib", "FAIL", f"Invalid integer for --conversation-spill-mib: {raw_spill!r}", raw_spill, DEFAULT_CONVERSATION_SPILL_MIB))

    raw_ple_io = flags.get("--ple-io")
    ple_ok = raw_ple_io is not None and raw_ple_io.strip().lower() == DEFAULT_PLE_IO_MODE
    checks.append(CheckResult("--ple-io", "PASS" if ple_ok else "FAIL", f"--ple-io={raw_ple_io!r} (must be 'ram' for strict 0-SSD)", raw_ple_io, DEFAULT_PLE_IO_MODE))

    raw_min_free = flags.get("--conversation-cache-min-free-mib")
    if raw_min_free is None or raw_min_free == "":
        checks.append(CheckResult("--conversation-cache-min-free-mib", "FAIL", f"Missing --conversation-cache-min-free-mib >= {MIN_CONVERSATION_CACHE_FREE_MIB}", None, f">= {MIN_CONVERSATION_CACHE_FREE_MIB}"))
    else:
        try:
            min_free_val = float(raw_min_free)
            ok_free = math.isfinite(min_free_val) and min_free_val >= MIN_CONVERSATION_CACHE_FREE_MIB
            safe_free_val: Any = min_free_val if math.isfinite(min_free_val) else raw_min_free
            checks.append(CheckResult("--conversation-cache-min-free-mib", "PASS" if ok_free else "FAIL", f"--conversation-cache-min-free-mib={min_free_val:g} (must be >= {MIN_CONVERSATION_CACHE_FREE_MIB} MiB for 25.50 GiB RAM cap)", safe_free_val, f">= {MIN_CONVERSATION_CACHE_FREE_MIB}"))
        except ValueError:
            checks.append(CheckResult("--conversation-cache-min-free-mib", "FAIL", f"Invalid number for --conversation-cache-min-free-mib: {raw_min_free!r}", raw_min_free, f">= {MIN_CONVERSATION_CACHE_FREE_MIB}"))

    if kind == "strata-q4-lite":
        draft_vocab_path = (flags.get("--draft-vocab") or flags.get("--mtp-draft-vocab") or "").strip()
        raw_mtp_vocab = flags.get("--mtp-vocab")
        if draft_vocab_path:
            if "--mtp-screen" in flags:
                checks.append(CheckResult("--draft-vocab", "FAIL", "PR #8282: --draft-vocab/--mtp-draft-vocab cannot be combined with --mtp-screen (exits 2)", draft_vocab_path, "no --mtp-screen"))
            else:
                embed_host = flags.get("--embed-host", "").strip().lower()
                if embed_host != "off":
                    checks.append(CheckResult("--embed-host", "FAIL", "PR #8282: <20 GiB GPUs (RX 7800 XT 14.50 GiB) require '--embed-host off' with --draft-vocab to avoid clamping tokens >= 65536", embed_host or "<default-on>", "off"))
                else:
                    checks.append(CheckResult("--draft-vocab", "PASS", f"Sparse --draft-vocab={draft_vocab_path!r} with --embed-host off", draft_vocab_path, "valid --draft-vocab"))
        elif raw_mtp_vocab is None or raw_mtp_vocab == "":
            checks.append(CheckResult("--mtp-vocab", "FAIL", "Missing --mtp-vocab 0 (default 65536 cuts off Japanese BPE tokens >= 65536)", None, Q4_LITE_MTP_VOCAB_REQUIRED))
        else:
            try:
                vocab_val = int(raw_mtp_vocab)
                ok_vocab = vocab_val == Q4_LITE_MTP_VOCAB_REQUIRED
                checks.append(CheckResult("--mtp-vocab", "PASS" if ok_vocab else "FAIL", f"--mtp-vocab={vocab_val} (must be 0 on strata-q4-lite to preserve Japanese BPE >= 65536)", vocab_val, Q4_LITE_MTP_VOCAB_REQUIRED))
            except ValueError:
                checks.append(CheckResult("--mtp-vocab", "FAIL", f"Invalid integer for --mtp-vocab: {raw_mtp_vocab!r}", raw_mtp_vocab, Q4_LITE_MTP_VOCAB_REQUIRED))

        raw_mtp_conf = flags.get("--mtp-conf")
        if raw_mtp_conf is None or raw_mtp_conf == "":
            checks.append(CheckResult("--mtp-conf", "FAIL", f"Missing --mtp-conf <= {Q4_LITE_MTP_CONF_MAX:.2f} (cumulative product threshold; 0.30 optimal)", None, f"<= {Q4_LITE_MTP_CONF_MAX:.2f}"))
        else:
            try:
                conf_val = float(raw_mtp_conf)
                ok_conf = math.isfinite(conf_val) and 0.0 <= conf_val <= Q4_LITE_MTP_CONF_MAX
                safe_conf_val: Any = conf_val if math.isfinite(conf_val) else raw_mtp_conf
                checks.append(CheckResult("--mtp-conf", "PASS" if ok_conf else "FAIL", f"--mtp-conf={conf_val:g} (must be in [0.0, {Q4_LITE_MTP_CONF_MAX:.2f}]; cumulative product)", safe_conf_val, f"<= {Q4_LITE_MTP_CONF_MAX:.2f}"))
            except ValueError:
                checks.append(CheckResult("--mtp-conf", "FAIL", f"Invalid float for --mtp-conf: {raw_mtp_conf!r}", raw_mtp_conf, f"<= {Q4_LITE_MTP_CONF_MAX:.2f}"))

    raw_yarn_orig = flags.get("--yarn-orig-ctx")
    raw_ctx = flags.get("--ctx-size") or flags.get("--ctx")
    ctx_val: int | None = None
    if raw_ctx is not None and raw_ctx.strip():
        try:
            ctx_val = int(raw_ctx.strip())
        except ValueError:
            ctx_val = None
    if raw_yarn_orig is not None:
        if not raw_yarn_orig.strip():
            checks.append(CheckResult("--yarn-orig-ctx", "FAIL", "#8373: --yarn-orig-ctx requires 1048576 for native-1M Qwen4", raw_yarn_orig, QWEN4_NATIVE_ORIG_CTX))
        else:
            try:
                yarn_val = int(raw_yarn_orig.strip())
                ok_yarn = yarn_val == QWEN4_NATIVE_ORIG_CTX
                checks.append(CheckResult("--yarn-orig-ctx", "PASS" if ok_yarn else "FAIL", f"#8373: --yarn-orig-ctx={yarn_val} (must be {QWEN4_NATIVE_ORIG_CTX} for native-1M Qwen4)", yarn_val, QWEN4_NATIVE_ORIG_CTX))
            except ValueError:
                checks.append(CheckResult("--yarn-orig-ctx", "FAIL", f"#8373: Invalid integer for --yarn-orig-ctx: {raw_yarn_orig!r}", raw_yarn_orig, QWEN4_NATIVE_ORIG_CTX))
    elif ctx_val is not None and ctx_val > 262144:
        checks.append(CheckResult("--yarn-orig-ctx", "FAIL", f"#8373: ctx={ctx_val} > 262144 requires --yarn-orig-ctx {QWEN4_NATIVE_ORIG_CTX} to prevent false YaRN scaling", None, QWEN4_NATIVE_ORIG_CTX))
    else:
        checks.append(CheckResult("--yarn-orig-ctx", "SKIP", f"--yarn-orig-ctx not specified (#8373 requires {QWEN4_NATIVE_ORIG_CTX} for >256K / longctx512k)", None, QWEN4_NATIVE_ORIG_CTX))

    checks.append(check_windows_ascii_paths(flags, platform=platform))
    checks.append(check_custom_label_prepared_isolation(flags, default_data_dir=default_data_dir))
    return LaunchArgsAuditReport(ok=all(c.status != "FAIL" for c in checks), binary_kind=kind, checks=checks)


def estimate_batch_ram_gib(
    ctx_k: float,
    kv_bits: float,
    batch_size: int = 2,
    base_ram_gib: float = DEFAULT_BATCH_BASE_RAM_GIB,
    *,
    ram_limit_gib: float = DEFAULT_RAM_LIMIT_GIB,
    env: Mapping[str, str] | None = None,
) -> BatchRamBudgetReport:
    """Estimate host RAM for B>=1 using Round 25 Track 10's (1 + B) session formula."""
    if not math.isfinite(ctx_k) or ctx_k <= 0:
        raise ValueError(f"ctx_k must be finite and > 0, got {ctx_k}")
    if not math.isfinite(kv_bits) or kv_bits <= 0:
        raise ValueError(f"kv_bits must be finite and > 0, got {kv_bits}")
    if isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not math.isfinite(base_ram_gib) or base_ram_gib < 0:
        raise ValueError(f"base_ram_gib must be finite and >= 0, got {base_ram_gib}")
    if not math.isfinite(ram_limit_gib) or ram_limit_gib <= 0:
        raise ValueError(f"ram_limit_gib must be finite and > 0, got {ram_limit_gib}")

    sessions = 1 + int(batch_size)
    eff_bits = float(kv_bits) + (0.5 if kv_bits < 16.0 else 0.0)
    bytes_per_tok_head = (2.0 * QWEN4_GLOBAL_HEAD_DIM * eff_bits) / 8.0
    kv_bytes_per_session = float(ctx_k) * 1024.0 * QWEN4_GLOBAL_KV_LAYERS * QWEN4_GLOBAL_KV_HEADS * bytes_per_tok_head
    kv_per_session_gib = kv_bytes_per_session / (1024.0 ** 3)
    gdn_per_session_gib = GDN_STATE_MIB_PER_SESSION / 1024.0
    total_ram_gib = float(base_ram_gib) + sessions * (kv_per_session_gib + gdn_per_session_gib)
    headroom_gib = float(ram_limit_gib) - total_ram_gib

    requires_4bit_kv = batch_size >= 2 and ctx_k >= 256.0
    required_env: dict[str, str] = {"STRATA_BATCH_MTP": "1"} if batch_size >= 2 else {}
    reasons: list[str] = []
    requirements: list[str] = []

    if batch_size >= 2:
        requirements.append("STRATA_BATCH_MTP=1 (Issue #8700)")
    if requires_4bit_kv:
        requirements.append("4-bit (Q4_0) KV cache")

    if total_ram_gib > ram_limit_gib:
        reasons.append(f"Estimated RAM {total_ram_gib:.2f} GiB > {ram_limit_gib:.2f} GiB 0-SSD cap (1 + B={batch_size} => {sessions} sessions at {ctx_k:g}K / {kv_bits:g}-bit KV)")
    if requires_4bit_kv and kv_bits > 4.0:
        reasons.append(f"{ctx_k:g}K with B={batch_size} requires 4-bit (Q4_0) KV cache (got {kv_bits:g}-bit)")
    if env is not None and batch_size >= 2 and env.get("STRATA_BATCH_MTP") != "1":
        reasons.append(f"STRATA_BATCH_MTP={env.get('STRATA_BATCH_MTP')!r} (B={batch_size} requires STRATA_BATCH_MTP=1 per Issue #8700)")

    ok = not reasons
    return BatchRamBudgetReport(
        ok=ok,
        status="PASS" if ok else "FAIL",
        ctx_k=float(ctx_k),
        kv_bits=float(kv_bits),
        batch_size=int(batch_size),
        sessions=sessions,
        base_ram_gib=round(float(base_ram_gib), 4),
        kv_per_session_gib=round(kv_per_session_gib, 4),
        gdn_state_per_session_gib=round(gdn_per_session_gib, 4),
        total_ram_gib=round(total_ram_gib, 4),
        ram_limit_gib=round(float(ram_limit_gib), 4),
        headroom_gib=round(headroom_gib, 4),
        requires_4bit_kv=requires_4bit_kv,
        required_env=required_env,
        reasons=tuple(reasons),
        requirements=tuple(requirements),
    )


def run_doctor(
    *,
    env: Mapping[str, str] | None = None,
    vram_mib: float | None = None,
    ram_mib: float | None = None,
    pagefile_mib: float | None = None,
    io_read_mbps: float | None = None,
    sdma_mbps: float | None = None,
    sentinel_path: Path | None = None,
    require_metrics: bool = False,
    require_v0229_env: bool = True,
    launch_args: Sequence[str] | None = None,
    binary_kind: str = "strata-q4-lite",
    platform: str | None = None,
    default_data_dir: str | Path | None = None,
    ctx_k: float | None = None,
    kv_bits: float | None = None,
    batch_size: int = 2,
    base_ram_gib: float = DEFAULT_BATCH_BASE_RAM_GIB,
) -> DoctorReport:
    """Unified v0.2.29 preflight, optional launch-args audit, and batch-RAM summary."""
    pre = run_preflight(
        env=env,
        vram_mib=vram_mib,
        ram_mib=ram_mib,
        pagefile_mib=pagefile_mib,
        io_read_mbps=io_read_mbps,
        sdma_mbps=sdma_mbps,
        sentinel_path=sentinel_path,
        require_metrics=require_metrics,
        require_v0229_env=require_v0229_env,
    )
    la = (
        audit_launch_args(
            launch_args,
            binary_kind=binary_kind,
            platform=platform,
            default_data_dir=default_data_dir,
        )
        if launch_args is not None
        else None
    )
    br = (
        estimate_batch_ram_gib(
            ctx_k,
            kv_bits,
            batch_size=batch_size,
            base_ram_gib=base_ram_gib,
            env=env,
        )
        if (ctx_k is not None and kv_bits is not None)
        else None
    )
    all_checks = list(pre.checks) + (list(la.checks) if la is not None else [])
    counts = {
        "pass": sum(1 for c in all_checks if c.status == "PASS"),
        "fail": sum(1 for c in all_checks if c.status == "FAIL"),
        "skip": sum(1 for c in all_checks if c.status == "SKIP"),
    }
    if br is not None:
        counts["pass" if br.ok else "fail"] += 1
    counts["total"] = counts["pass"] + counts["fail"] + counts["skip"]
    ok = pre.ok and (la is None or la.ok) and (br is None or br.ok)
    return DoctorReport(
        ok=ok,
        version="v0.2.29",
        summary=counts,
        preflight=pre,
        launch_args=la,
        batch_ram=br,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="strata_guard.py", description="RX 7800 XT Win11 25H2 safety guard")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--vram-mib", type=float, default=None)
    p_pre.add_argument("--ram-mib", type=float, default=None)
    p_pre.add_argument("--pagefile-mib", type=float, default=None)
    p_pre.add_argument("--io-read-mbps", type=float, default=None)
    p_pre.add_argument("--sdma-mbps", type=float, default=None)
    p_pre.add_argument("--sentinel", type=Path, default=Path(SENTINEL_FILENAME))
    p_pre.add_argument("--require-metrics", action="store_true")
    p_pre.add_argument("--require-v0229-env", action="store_true")
    p_pre.add_argument("--json", action="store_true", help="Emit JSON output (default)")

    p_sp = sub.add_parser("audit-spills")
    p_sp.add_argument("input", nargs="?", type=Path, default=None)
    p_sp.add_argument("--target", default=DEFAULT_TARGET_ARCH)
    p_sp.add_argument("--max-vgpr", type=int, default=DEFAULT_MAX_VGPR)

    p_wa = sub.add_parser("watch")
    p_wa.add_argument("input", nargs="?", type=Path, default=None)
    p_wa.add_argument("--power-preset", choices=tuple(POWER_PRESETS.keys()), default=None)

    p_rb = sub.add_parser("rollback")
    p_rb.add_argument("--profiles-dir", type=Path, required=True)
    p_rb.add_argument("--target", choices=("lkg", "golden"), default="lkg")

    p_args = sub.add_parser("audit-args")
    p_args.add_argument("--binary-kind", default="strata")
    p_args.add_argument("launch_args", nargs=argparse.REMAINDER)

    p_br = sub.add_parser("batch-ram")
    p_br.add_argument("--ctx-k", type=float, required=True)
    p_br.add_argument("--kv-bits", type=float, required=True)
    p_br.add_argument("--batch-size", type=int, default=2)
    p_br.add_argument("--base-ram-gib", type=float, default=DEFAULT_BATCH_BASE_RAM_GIB)
    p_br.add_argument("--check-env", action="store_true")

    p_doc = sub.add_parser("doctor")
    p_doc.add_argument("--vram-mib", type=float, default=None)
    p_doc.add_argument("--ram-mib", type=float, default=None)
    p_doc.add_argument("--pagefile-mib", type=float, default=None)
    p_doc.add_argument("--io-read-mbps", type=float, default=None)
    p_doc.add_argument("--sdma-mbps", type=float, default=None)
    p_doc.add_argument("--sentinel", type=Path, default=Path(SENTINEL_FILENAME))
    p_doc.add_argument("--require-metrics", action="store_true")
    p_doc.add_argument("--no-require-v0229-env", action="store_true")
    p_doc.add_argument("--binary-kind", default="strata-q4-lite")
    p_doc.add_argument("--ctx-k", type=float, default=None)
    p_doc.add_argument("--kv-bits", type=float, default=None)
    p_doc.add_argument("--batch-size", type=int, default=2)
    p_doc.add_argument("--base-ram-gib", type=float, default=DEFAULT_BATCH_BASE_RAM_GIB)
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output (default)")
    p_doc.add_argument("launch_args", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        rep = run_preflight(vram_mib=args.vram_mib, ram_mib=args.ram_mib, pagefile_mib=args.pagefile_mib, io_read_mbps=args.io_read_mbps, sdma_mbps=args.sdma_mbps, sentinel_path=args.sentinel, require_metrics=args.require_metrics, require_v0229_env=args.require_v0229_env)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if rep.ok else 1
    if args.cmd == "audit-spills":
        raw = args.input.read_text(encoding="utf-8-sig", errors="replace") if args.input else sys.stdin.read()
        rep = audit_spills_text(raw, target=args.target, max_vgpr=args.max_vgpr)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if rep.ok else 1
    if args.cmd == "watch":
        raw = args.input.read_text(encoding="utf-8-sig", errors="replace") if args.input else sys.stdin.read()
        rep = run_watch(raw, power_preset=args.power_preset)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if rep.ok else 1
    if args.cmd == "rollback":
        res = run_rollback(args.profiles_dir, target=args.target)
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if res.ok else 1
    if args.cmd == "audit-args":
        raw_args = list(args.launch_args)
        if raw_args and raw_args[0] == "--":
            raw_args = raw_args[1:]
        rep = audit_launch_args(raw_args, binary_kind=args.binary_kind)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if rep.ok else 1
    if args.cmd == "batch-ram":
        rep = estimate_batch_ram_gib(
            args.ctx_k,
            args.kv_bits,
            args.batch_size,
            args.base_ram_gib,
            env=(os.environ if args.check_env else None),
        )
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if rep.ok else 1
    if args.cmd == "doctor":
        raw_args = list(args.launch_args)
        if raw_args and raw_args[0] == "--":
            raw_args = raw_args[1:]
        rep = run_doctor(
            vram_mib=args.vram_mib,
            ram_mib=args.ram_mib,
            pagefile_mib=args.pagefile_mib,
            io_read_mbps=args.io_read_mbps,
            sdma_mbps=args.sdma_mbps,
            sentinel_path=args.sentinel,
            require_metrics=args.require_metrics,
            require_v0229_env=not args.no_require_v0229_env,
            launch_args=(raw_args if raw_args else None),
            binary_kind=args.binary_kind,
            ctx_k=args.ctx_k,
            kv_bits=args.kv_bits,
            batch_size=args.batch_size,
            base_ram_gib=args.base_ram_gib,
        )
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if rep.ok else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
