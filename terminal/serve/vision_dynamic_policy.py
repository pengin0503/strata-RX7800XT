# SPDX-FileCopyrightText: 2026 MistVVK and the Strata / XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Opt-in RX 7800 XT Dynamic Vision Loan (``--vision dynamic``) policy module.

Ported from XeStrata commits ``c2f0c25`` and ``a257b0f`` as a standalone,
strictly opt-in (default OFF) controller and CLI/environment resolver aligned
with ``terminal/serve/mix_serve_adapter.py``:

- Dual-OS RX 7800 XT 16 GiB VRAM caps minus a hard 512 MiB safety margin:
  - ``ubuntu_2404_display`` (``linux-display``): 15360 MiB -> 14848 MiB ceiling
  - ``ubuntu_2404_headless`` (``linux-headless``): 15872 MiB -> 15360 MiB ceiling
  - ``windows_11_wddm`` (``win11-wddm``): 14848 MiB -> 14336 MiB ceiling
- Hard safety & 0-SSD invariants on all resolved environments:
  - ``STRATA_HC_Q8=0``
  - ``STRATA_KV_FP8=0``
  - ``STRATA_DRIVE_TEMP`` unset
- In-engine Dynamic Vision Loan (``ENCM``/``ENCMB`` + ``SVM1`` media-cache
  manifests, 0 MiB idle VRAM reserve, epoch/handle invalidation, transparent
  ``SVM1`` -> ``SVE1`` fallback on media cache miss, and automatic CPU sidecar
  fallback on ``no_room`` / unavailable dynamic vision).
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import queue
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    from terminal.serve.mix_serve_adapter import (
        OS_PROFILE_ALIASES,
        OS_VRAM_CAPS_MIB,
        PEAK_VRAM_SAFETY_MARGIN_MIB,
        get_safe_cap_mib,
        normalize_os_profile,
    )
except ImportError:  # pragma: no cover - direct script import fallback
    from mix_serve_adapter import (  # type: ignore[no-redef]
        OS_PROFILE_ALIASES,
        OS_VRAM_CAPS_MIB,
        PEAK_VRAM_SAFETY_MARGIN_MIB,
        get_safe_cap_mib,
        normalize_os_profile,
    )

# Strictly opt-in: Dynamic Vision Loan is OFF unless explicitly requested.
DEFAULT_VISION_DYNAMIC_ENABLED: bool = False
VISION_VRAM_SAFETY_MARGIN_MIB: int = int(PEAK_VRAM_SAFETY_MARGIN_MIB)  # 512 MiB
VISION_ENCODE_TIMEOUT_S: float = 60.0
VISION_HIGH_MIN_CTX: int = 131072
VISION_EXE_NAME: str = "strata-vision"

# Idle VRAM reservation by mode (XeStrata setup.py VISION table).
VISION_MODE_DEFAULTS: Dict[str, Dict[str, int]] = {
    "gpu": {"max_tokens": 1024, "reserve_mib": 700},
    "dynamic": {"max_tokens": 1024, "reserve_mib": 0},
    "cpu": {"max_tokens": 300, "reserve_mib": 700},
    "none": {"max_tokens": 0, "reserve_mib": 0},
}

# Image detail presets: (max_tokens, min_tokens) per reader kind.
VISION_DETAIL_TIERS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "low": {"gpu": (1024, 256), "cpu": (300, 64)},
    "high": {"gpu": (4096, 256), "cpu": (1024, 64)},
    "xhigh": {"gpu": (8192, 256), "cpu": (1024, 64)},
}

# Conservative RX 7800 XT vision loan memory model (MiB).
VISION_LOAN_BASE_MIB: float = 900.0
VISION_LOAN_SCRATCH_MIB_PER_1K_TOKENS: float = 160.0

# Error substrings that trigger automatic CPU sidecar fallback (XeStrata c2f0c25).
CPU_FALLBACK_TRIGGERS: Tuple[str, ...] = (
    "no_room",
    "not loaded",
    "cannot lend",
    "not available",
)


class EngineDiedError(RuntimeError):
    """Raised when the text engine process terminates or times out during ENC."""


class ClientGoneError(RuntimeError):
    """Raised when a client cancels an in-flight vision encode request."""


class ImageTokenLimitError(ValueError):
    """Raised when new image tokens in one request exceed ``max_new_tokens``."""


@dataclass(frozen=True)
class VisionLoanBudget:
    """RX 7800 XT VRAM loan feasibility decision for a single encode batch."""

    os_profile: str
    safe_cap_mib: int
    margin_mib: int
    usable_ceiling_mib: int
    resident_vram_mib: float
    requested_loan_mib: float
    borrowable_tail_mib: float
    borrowed_tail_mib: float
    projected_peak_mib: float
    can_loan: bool
    reason: str


@dataclass(frozen=True)
class VisionDynamicLaunchPlan:
    """Resolved CLI flags and sanitized RX 7800 XT environment for ``--vision dynamic``."""

    enabled: bool
    mode: str
    os_profile: str
    safe_cap_mib: int
    usable_ceiling_mib: int
    reserve_mib: int
    args: List[str]
    env: Dict[str, str]
    unset_env: Tuple[str, ...]


def is_vision_dynamic_enabled(
    cfg: Optional[Mapping[str, Any]] = None,
    *,
    cli_vision: Optional[str] = None,
    opt_in: bool = DEFAULT_VISION_DYNAMIC_ENABLED,
) -> bool:
    """Return True only when ``--vision dynamic`` is explicitly opted in.

    Default is strictly OFF:
    - ``cli_vision`` explicitly set to ``"dynamic"`` enables it.
    - ``opt_in=True`` with ``cfg["vision"]["mode"] == "dynamic"`` (or top-level
      ``cfg["mode"] == "dynamic"``) enables it.
    - Any other combination (including ``cli_vision="yes"``, ``"gpu"``, ``"cpu"``,
      ``"none"``, or ``opt_in=False`` with no explicit CLI flag) returns False.
    """
    if cli_vision is not None:
        return cli_vision.strip().lower() == "dynamic"
    if not opt_in:
        return False
    if not isinstance(cfg, Mapping):
        return False
    vision = cfg.get("vision") if isinstance(cfg.get("vision"), Mapping) else cfg
    return str(vision.get("mode", "")).strip().lower() == "dynamic"


def vision_label(cfg: Mapping[str, Any]) -> str:
    """Human-readable encoder label matching XeStrata ``serve/server.py``."""
    if cfg.get("mode") == "dynamic":
        return "the dynamic GPU encoder"
    return "the GPU encoder" if cfg.get("gpu") else "the CPU encoder"


def vram_elastic_on(cfg: Mapping[str, Any]) -> bool:
    """Return whether external VMM-based elastic VRAM is needed.

    Dynamic Vision Loan borrows ExpertCache tail slots inside the engine without
    VMM, so ``vision.mode == "dynamic"`` does NOT turn on ``vram_elastic``.
    """
    v = cfg.get("vram_elastic")
    if isinstance(v, bool):
        return v
    vision = cfg.get("vision")
    sidecar_gpu_vision = (
        isinstance(vision, Mapping)
        and vision.get("gpu") is True
        and vision.get("mode") != "dynamic"
    )
    return isinstance(cfg.get("images"), Mapping) or sidecar_gpu_vision


def vision_elastic_on(cfg: Mapping[str, Any]) -> bool:
    """Return whether sidecar elastic vision start/stop is active.

    Always False for ``vision.mode == "dynamic"`` (0 idle VRAM is handled
    in-engine by Dynamic Vision Loan).
    """
    vision = cfg.get("vision")
    if not isinstance(vision, Mapping) or vision.get("mode") == "dynamic":
        return False
    v = vision.get("elastic")
    return v if isinstance(v, bool) else (vision.get("gpu") is True and vram_elastic_on(cfg))


def resolve_vision_budget(
    asked_detail: Optional[str],
    asked_tokens: Optional[int],
    vision_mode: str,
    ctx: int,
) -> Dict[str, Any]:
    """Resolve image token budget matching XeStrata ``setup.py`` semantics."""
    mode = (vision_mode or "none").strip().lower()
    if mode not in VISION_MODE_DEFAULTS:
        raise ValueError(f"Unsupported vision mode: {vision_mode!r}")

    tier_key = "cpu" if mode == "cpu" else "gpu"
    detail_arg = (asked_detail or "").strip().lower()

    if asked_tokens is not None:
        if asked_tokens <= 0:
            raise ValueError("asked_tokens must be positive when provided.")
        cpu_max, cpu_min = VISION_DETAIL_TIERS["low"]["cpu"]
        return {
            "detail": None,
            "max_tokens": int(asked_tokens),
            "min_tokens": None,
            "cpu_max_tokens": cpu_max,
            "cpu_min_tokens": cpu_min,
        }

    if detail_arg in VISION_DETAIL_TIERS:
        max_tok, min_tok = VISION_DETAIL_TIERS[detail_arg][tier_key]
        cpu_max, cpu_min = VISION_DETAIL_TIERS[detail_arg]["cpu"]
        return {
            "detail": detail_arg,
            "max_tokens": max_tok,
            "min_tokens": min_tok,
            "cpu_max_tokens": cpu_max,
            "cpu_min_tokens": cpu_min,
        }

    detail = "high" if ctx >= VISION_HIGH_MIN_CTX else "low"
    max_tok, min_tok = VISION_DETAIL_TIERS[detail][tier_key]
    cpu_max, cpu_min = VISION_DETAIL_TIERS[detail]["cpu"]
    return {
        "detail": detail,
        "max_tokens": max_tok,
        "min_tokens": min_tok,
        "cpu_max_tokens": cpu_max,
        "cpu_min_tokens": cpu_min,
    }


def build_vision_config(
    engine_dir: Path | str,
    mmproj: Path | str,
    model_path: Path | str,
    vision_mode: str,
    gpu: Optional[Mapping[str, Any]],
    budget: Mapping[str, Any],
) -> Dict[str, Any]:
    """Construct a vision config dict matching XeStrata ``build_vision_config``."""
    mode = (vision_mode or "none").strip().lower()
    if mode not in ("gpu", "dynamic", "cpu"):
        raise ValueError(f"build_vision_config requires 'gpu', 'dynamic', or 'cpu', got {vision_mode!r}")

    eng = Path(engine_dir)
    exe_path = str(eng / VISION_EXE_NAME)
    if mode == "cpu":
        out: Dict[str, Any] = {
            "mmproj": str(mmproj),
            "model": str(model_path),
            "exe": exe_path,
            "gpu": False,
            "max_tokens": int(budget["cpu_max_tokens"]),
        }
        if budget.get("cpu_min_tokens") is not None:
            out["min_tokens"] = int(budget["cpu_min_tokens"])
        if budget.get("detail") is not None:
            out["detail"] = budget["detail"]
        return out

    out = {
        "mmproj": str(mmproj),
        "model": str(model_path),
        "exe": exe_path,
        "gpu": True,
        "gpu_pci": str((gpu or {}).get("pci", "")),
        "max_tokens": int(budget["max_tokens"]),
        "reserve_mib": VISION_MODE_DEFAULTS[mode]["reserve_mib"],
        "fallback": {
            "exe": exe_path,
            "gpu": False,
            "max_tokens": int(budget["cpu_max_tokens"]),
        },
    }
    if budget.get("cpu_min_tokens") is not None:
        out["fallback"]["min_tokens"] = int(budget["cpu_min_tokens"])
    if mode == "dynamic":
        out["mode"] = "dynamic"
    if budget.get("min_tokens") is not None:
        out["min_tokens"] = int(budget["min_tokens"])
    if budget.get("detail") is not None:
        out["detail"] = budget["detail"]
    return out


def build_rx7800xt_vision_env(
    os_profile: str = "ubuntu_2404_display",
    *,
    base_env: Optional[Mapping[str, str]] = None,
    dynamic_enabled: bool = DEFAULT_VISION_DYNAMIC_ENABLED,
) -> Tuple[Dict[str, str], Tuple[str, ...]]:
    """Build sanitized RX 7800 XT environment enforcing 0-SSD and precision invariants.

    Always enforces:
    - ``STRATA_HC_Q8=0``
    - ``STRATA_KV_FP8=0``
    - ``STRATA_DRIVE_TEMP`` unset (stripped from ``base_env`` and listed in ``unset_env``)
    - ``STRATA_HIP_SAFE_CAP_MIB`` set to the OS profile's safe cap
    - ``STRATA_VISION_VRAM_MARGIN_MIB=512``
    - ``STRATA_VISION_DYNAMIC="1"`` only when ``dynamic_enabled=True``, else ``"0"``
    """
    safe_cap_mib = get_safe_cap_mib(os_profile)
    env: Dict[str, str] = {}
    if base_env:
        for k, v in base_env.items():
            if k != "STRATA_DRIVE_TEMP":
                env[str(k)] = str(v)

    env["STRATA_HC_Q8"] = "0"
    env["STRATA_KV_FP8"] = "0"
    env["STRATA_HIP_SAFE_CAP_MIB"] = str(safe_cap_mib)
    env["STRATA_VISION_VRAM_MARGIN_MIB"] = str(VISION_VRAM_SAFETY_MARGIN_MIB)
    env["STRATA_VISION_DYNAMIC"] = "1" if dynamic_enabled else "0"

    if os.name != "nt":
        rocm_path = env.get("ROCM_PATH") or os.environ.get("ROCM_PATH")
        rocm_lib = os.path.join(rocm_path, "lib") if rocm_path else ("/opt/rocm/lib" if os.path.isdir("/opt/rocm/lib") else "")
        if rocm_lib:
            existing_ld = env.get("LD_LIBRARY_PATH", "")
            ld_parts = [p for p in existing_ld.split(":") if p]
            if rocm_lib not in ld_parts:
                env["LD_LIBRARY_PATH"] = ":".join([rocm_lib, *ld_parts])

    return env, ("STRATA_DRIVE_TEMP",)


def resolve_dynamic_cli_flags(
    cfg: Mapping[str, Any],
    *,
    cli_vision: Optional[str] = None,
    opt_in: bool = DEFAULT_VISION_DYNAMIC_ENABLED,
    os_profile: str = "ubuntu_2404_display",
    base_env: Optional[Mapping[str, str]] = None,
) -> VisionDynamicLaunchPlan:
    """Resolve engine CLI flags and RX 7800 XT environment for ``--vision dynamic``.

    Strictly opt-in: when dynamic vision is not explicitly enabled, no
    ``--vision-mmproj`` / dynamic loan flags are appended and
    ``STRATA_VISION_DYNAMIC=0`` is enforced.
    """
    canonical_profile = normalize_os_profile(os_profile)
    safe_cap_mib = OS_VRAM_CAPS_MIB[canonical_profile]
    usable_ceiling_mib = safe_cap_mib - VISION_VRAM_SAFETY_MARGIN_MIB
    args = list(cfg.get("args") or [])
    vision = cfg.get("vision") if isinstance(cfg.get("vision"), Mapping) else None

    dynamic_on = is_vision_dynamic_enabled(cfg, cli_vision=cli_vision, opt_in=opt_in)

    if dynamic_on:
        mode = "dynamic"
        reserve_mib = VISION_MODE_DEFAULTS["dynamic"]["reserve_mib"]  # 0 MiB idle
        if "--vision" not in args:
            args.append("--vision")
        if vision is not None and vision.get("mmproj") and "--vision-mmproj" not in args:
            mm = str(vision["mmproj"])
            if not os.path.isabs(mm):
                mm = os.path.abspath(os.path.join(str(cfg.get("cwd") or "."), mm))
            args += ["--vision-mmproj", mm]
        if vision is not None:
            mt = vision.get("max_tokens")
            if isinstance(mt, int) and mt > 0 and "--vision-max-tokens" not in args:
                args += ["--vision-max-tokens", str(mt)]
            mn = vision.get("min_tokens")
            if isinstance(mn, int) and mn > 0 and "--vision-min-tokens" not in args:
                args += ["--vision-min-tokens", str(mn)]
    else:
        if vision is None:
            mode = "none"
            reserve_mib = 0
        elif vision.get("gpu") is True and vision.get("mode") != "dynamic":
            mode = "gpu"
            reserve_mib = VISION_MODE_DEFAULTS["gpu"]["reserve_mib"]
            if "--vision" not in args:
                args.append("--vision")
            if "--vram-reserve-mib" not in args:
                args += ["--vram-reserve-mib", str(reserve_mib)]
        elif vision.get("gpu") is False:
            mode = "cpu"
            reserve_mib = VISION_MODE_DEFAULTS["cpu"]["reserve_mib"]
            if "--vision" not in args:
                args.append("--vision")
        else:
            # vision.mode == "dynamic" in cfg, but opt-in is OFF -> stay disabled.
            mode = "off"
            reserve_mib = 0

    env, unset_env = build_rx7800xt_vision_env(
        canonical_profile,
        base_env=base_env,
        dynamic_enabled=dynamic_on,
    )

    return VisionDynamicLaunchPlan(
        enabled=dynamic_on,
        mode=mode,
        os_profile=canonical_profile,
        safe_cap_mib=safe_cap_mib,
        usable_ceiling_mib=usable_ceiling_mib,
        reserve_mib=reserve_mib,
        args=args,
        env=env,
        unset_env=unset_env,
    )


def estimate_vision_loan_mib(max_tokens: int, batch_size: int = 1) -> float:
    """Estimate transient GPU VRAM required by the in-engine vision encoder."""
    toks = max(256, int(max_tokens or 1024))
    n_imgs = max(1, int(batch_size))
    # Encoder weights stay fixed (~900 MiB); activation scratch scales with max_tokens
    # and mildly with batch size (images are encoded sequentially inside a single loan).
    scratch = (toks / 1024.0) * VISION_LOAN_SCRATCH_MIB_PER_1K_TOKENS + (n_imgs - 1) * 32.0
    return round(VISION_LOAN_BASE_MIB + scratch, 2)


def evaluate_vram_loan(
    *,
    os_profile: str,
    resident_vram_mib: float,
    requested_loan_mib: float,
    borrowable_tail_mib: float,
    margin_mib: int = VISION_VRAM_SAFETY_MARGIN_MIB,
) -> VisionLoanBudget:
    """Decide whether a Dynamic Vision Loan fits inside the RX 7800 XT safe ceiling.

    Ceiling is strictly ``OS_VRAM_CAPS_MIB[profile] - margin_mib`` (512 MiB).
    Any loan shortfall beyond free headroom must be covered by borrowing
    ExpertCache tail slots (which are refilled from RAM immediately after
    encoding).  If the resident footprint already exceeds the safe ceiling or
    borrowable tail slots are insufficient, ``can_loan`` is False with a
    ``no_room: ...`` reason so the controller cleanly falls back to CPU.
    """
    for _name, _val in (
        ("resident_vram_mib", resident_vram_mib),
        ("requested_loan_mib", requested_loan_mib),
        ("borrowable_tail_mib", borrowable_tail_mib),
        ("margin_mib", margin_mib),
    ):
        if not isinstance(_val, (int, float)) or isinstance(_val, bool) or not math.isfinite(_val):
            raise ValueError(f"{_name} must be a finite number.")
        if _val < 0:
            raise ValueError("VRAM quantities must be non-negative.")
    canonical = normalize_os_profile(os_profile)
    safe_cap = OS_VRAM_CAPS_MIB[canonical]
    usable_ceiling = safe_cap - int(margin_mib)

    headroom = float(usable_ceiling) - float(resident_vram_mib)
    if headroom < 0.0:
        return VisionLoanBudget(
            os_profile=canonical,
            safe_cap_mib=safe_cap,
            margin_mib=int(margin_mib),
            usable_ceiling_mib=usable_ceiling,
            resident_vram_mib=round(resident_vram_mib, 2),
            requested_loan_mib=round(requested_loan_mib, 2),
            borrowable_tail_mib=round(borrowable_tail_mib, 2),
            borrowed_tail_mib=0.0,
            projected_peak_mib=round(resident_vram_mib + requested_loan_mib, 2),
            can_loan=False,
            reason=(
                f"no_room: resident VRAM ({resident_vram_mib:.1f} MiB) exceeds "
                f"{canonical} safe ceiling ({usable_ceiling} MiB)"
            ),
        )

    needed_borrow = max(0.0, float(requested_loan_mib) - headroom)
    if needed_borrow > float(borrowable_tail_mib):
        return VisionLoanBudget(
            os_profile=canonical,
            safe_cap_mib=safe_cap,
            margin_mib=int(margin_mib),
            usable_ceiling_mib=usable_ceiling,
            resident_vram_mib=round(resident_vram_mib, 2),
            requested_loan_mib=round(requested_loan_mib, 2),
            borrowable_tail_mib=round(borrowable_tail_mib, 2),
            borrowed_tail_mib=0.0,
            projected_peak_mib=round(resident_vram_mib - borrowable_tail_mib + requested_loan_mib, 2),
            can_loan=False,
            reason=(
                f"no_room: cannot borrow {needed_borrow:.1f} MiB from ExpertCache tail "
                f"(only {borrowable_tail_mib:.1f} MiB borrowable under {canonical} "
                f"{usable_ceiling} MiB ceiling)"
            ),
        )

    projected_peak = float(resident_vram_mib) - needed_borrow + float(requested_loan_mib)
    return VisionLoanBudget(
        os_profile=canonical,
        safe_cap_mib=safe_cap,
        margin_mib=int(margin_mib),
        usable_ceiling_mib=usable_ceiling,
        resident_vram_mib=round(resident_vram_mib, 2),
        requested_loan_mib=round(requested_loan_mib, 2),
        borrowable_tail_mib=round(borrowable_tail_mib, 2),
        borrowed_tail_mib=round(needed_borrow, 2),
        projected_peak_mib=round(projected_peak, 2),
        can_loan=True,
        reason="ok",
    )


def format_svm1_manifest(handles: Sequence[str]) -> bytes:
    """Format an ``SVM1`` media-cache manifest payload for ``GENI``."""
    if not handles:
        raise ValueError("SVM1 manifest requires at least one media handle.")
    for h in handles:
        if not h or any(c in h for c in " \r\n\0"):
            raise ValueError(f"Invalid SVM1 media handle: {h!r}")
    return ("SVM1\n" + "\n".join(handles) + "\n").encode("ascii")


def write_concatenated_sve(target: Path, sources: Sequence[Path]) -> Path:
    """Atomically concatenate legacy ``SVE1`` embedding files into ``target``."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as dst:
            for src in sources:
                with Path(src).open("rb") as src_fh:
                    shutil.copyfileobj(src_fh, dst, length=1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    return target


def encode_images_wire(
    proc: Any,
    lines_queue: "queue.Queue[Optional[str]]",
    jobs: Sequence[Tuple[Path, Path]],
    *,
    register: bool = False,
    max_tokens: int = 0,
    min_tokens: int = 0,
    timeout: Optional[float] = VISION_ENCODE_TIMEOUT_S,
) -> List[str]:
    """Send an ``ENC``/``ENCM``/``ENCB``/``ENCMB`` batch over an engine pipe.

    Direct port of XeStrata ``StrataEngine.encode_images``:
    - Validates paths contain no spaces or control characters.
    - Returns one ``"OK <n> <nx> <ny> <ms>[ media=<handle>]"`` string per job.
    - Raises ``ValueError`` on ``ENC ERR ...`` or ``ERR ...``.
    - Raises ``EngineDiedError`` on closed pipe, EOF, or timeout.
    """
    if not jobs:
        return []
    for img, out in jobs:
        s = str(img) + str(out)
        if " " in s or any(c in s for c in "\r\n\0"):
            raise ValueError("invalid image encode paths")

    if proc is None or getattr(proc, "stdin", None) is None:
        raise EngineDiedError("the engine is not running")
    poll = getattr(proc, "poll", None)
    if callable(poll) and poll() is not None:
        raise EngineDiedError("the engine is not running")

    if max_tokens > 0:
        head = f"{'ENCMB' if register else 'ENCB'} {int(max_tokens)} {int(min_tokens)}"
    else:
        head = "ENCM" if register else "ENC"
    pairs = " ".join(f"{img} {out}" for img, out in jobs)
    try:
        proc.stdin.write(f"{head} {pairs}\n")
        proc.stdin.flush()
    except (OSError, ValueError) as exc:
        raise EngineDiedError("the engine pipe closed while sending ENC") from exc

    eff_timeout = float(timeout) if (isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and math.isfinite(timeout)) else 60.0
    deadline = time.monotonic() + max(10.0, eff_timeout) * max(1, len(jobs))
    replies: List[str] = []
    while len(replies) < len(jobs):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise EngineDiedError("the engine did not answer the ENC command")
        try:
            line = lines_queue.get(timeout=max(0.1, remaining))
        except queue.Empty:
            raise EngineDiedError("the engine did not answer the ENC command") from None
        if line is None:
            raise EngineDiedError("the engine ended")
        stripped = line.strip()
        if stripped.startswith("ENC ERR "):
            raise ValueError(stripped[8:].strip() or "the engine refused ENC")
        if stripped.startswith("ERR "):
            raise ValueError(stripped[4:].strip() or "the engine refused ENC")
        if stripped.startswith("ENC OK "):
            replies.append(stripped[4:])
    return replies


def _make_space_free_work_dir() -> Path:
    """Create a space-free temporary work directory without touching STRATA_DRIVE_TEMP."""
    candidates: List[Optional[Path]] = [None, Path.cwd()]
    for parent in candidates:
        try:
            d = Path(tempfile.mkdtemp(prefix="strata-vision-dyn-", dir=parent))
        except OSError:
            continue
        if " " not in str(d):
            return d
        with contextlib.suppress(OSError):
            d.rmdir()
    return Path(tempfile.mkdtemp(prefix="strata-vision-dyn-"))


def _default_popen(args: Sequence[str], **kwargs: Any) -> subprocess.Popen:
    return subprocess.Popen(list(args), **kwargs)


class DynamicVisionController:
    """Opt-in in-engine Dynamic Vision Loan controller for RX 7800 XT.

    Ports XeStrata's ``EngineVision`` lifecycle (attach, epoch sync, batched
    ``ENCM``/``ENCMB`` encoding, ``SVM1`` handle management, handle invalidation,
    transparent ``SVM1`` -> ``SVE1`` fallback, and automatic CPU sidecar fallback)
    while enforcing RX 7800 XT Dual-OS VRAM caps and 0-SSD invariants.
    """

    in_engine: bool = True

    def __init__(
        self,
        cfg: Mapping[str, Any],
        *,
        os_profile: str = "ubuntu_2404_display",
        opt_in: bool = DEFAULT_VISION_DYNAMIC_ENABLED,
        env: Optional[Mapping[str, str]] = None,
        popen_fn: Callable[..., subprocess.Popen] = _default_popen,
        work_dir: Optional[Path] = None,
        max_cache_entries: int = 64,
    ) -> None:
        self.cfg: Dict[str, Any] = dict(cfg)
        self.os_profile: str = normalize_os_profile(os_profile)
        self.safe_cap_mib: int = OS_VRAM_CAPS_MIB[self.os_profile]
        self.usable_ceiling_mib: int = self.safe_cap_mib - VISION_VRAM_SAFETY_MARGIN_MIB

        # Strictly opt-in: dynamic GPU loan activates only when opt_in=True and mode == "dynamic".
        self.enabled: bool = is_vision_dynamic_enabled(self.cfg, opt_in=opt_in)
        self.mode: str = "dynamic" if self.enabled else "off"
        self.elastic: bool = False
        self.reserve_mib: int = 0
        self.label: str = "in-engine dynamic vision (GPU loan)"
        self.gpu_label: str = self.label

        self.gpu_max_tokens: int = int(self.cfg.get("max_tokens") or 1024)
        self.gpu_min_tokens: int = int(self.cfg.get("min_tokens") or 0)
        self.max_tokens: int = self.gpu_max_tokens
        self.min_tokens: int = self.gpu_min_tokens

        fb = self.cfg.get("fallback")
        self.fallback_cfg: Optional[Dict[str, Any]] = dict(fb) if isinstance(fb, Mapping) else None
        self.cpu_max_tokens: int = int((self.fallback_cfg or {}).get("max_tokens") or 300)
        self.cpu_min_tokens: int = int((self.fallback_cfg or {}).get("min_tokens") or 0)

        self.env, self.unset_env = build_rx7800xt_vision_env(
            self.os_profile,
            base_env=env,
            dynamic_enabled=self.enabled,
        )
        self._popen = popen_fn
        self.dir: Path = Path(work_dir) if work_dir is not None else _make_space_free_work_dir()
        self.dir.mkdir(parents=True, exist_ok=True)

        self.lock = threading.RLock()
        self.engine: Any = None
        self._engine_proc: Any = None
        self.proc: Optional[subprocess.Popen] = None
        self.on_cpu: bool = False
        self._dynamic_fallback: bool = False
        self.fallback_why: Optional[str] = None
        self.cpu_note: Optional[str] = None

        # Embedding & SVM1 media-cache handle tables (LRU-bounded).
        self.max_cache_entries: int = max(1, int(max_cache_entries))
        self.cache: Dict[str, Tuple[Path, int]] = {}
        self._media_handles: Dict[str, str] = {}
        self._path_handles: Dict[str, str] = {}

        # Loan lifecycle telemetry (0 MiB idle invariant).
        self.loan_state: str = "idle"
        self.active_loan_mib: float = 0.0
        self.loan_count: int = 0
        self.refill_count: int = 0
        self.last_loan_budget: Optional[VisionLoanBudget] = None

    def attach(self, engine: Any) -> None:
        """Attach a running text engine and reset per-epoch handle/fallback state."""
        with self.lock:
            self._media_handles.clear()
            self._path_handles.clear()
            self.engine = engine
            self._engine_proc = getattr(engine, "proc", None)
            self._dynamic_fallback = False
            self.fallback_why = None
            self.cpu_note = None
            self.loan_state = "idle"
            self.active_loan_mib = 0.0
            if self.on_cpu:
                self.close_sidecar()
                self.on_cpu = False
                self.label = self.gpu_label
                self.max_tokens = self.gpu_max_tokens
                self.min_tokens = self.gpu_min_tokens

    def unload(self) -> None:
        """Explicitly unload/release vision resources and guarantee 0 idle VRAM."""
        with self.lock:
            self.close_sidecar()
            self._media_handles.clear()
            self._path_handles.clear()
            self.loan_state = "idle"
            self.active_loan_mib = 0.0
            self.engine = None
            self._engine_proc = None
            self._dynamic_fallback = False
            self.on_cpu = False

    @staticmethod
    def _reap_process_group(proc: Any, timeout: float = 3.0) -> None:
        pid = getattr(proc, "pid", None)
        if proc.poll() is None:
            with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
                if os.name != "nt" and isinstance(pid, int) and pid > 0:
                    os.killpg(pid, signal.SIGTERM)
                else:
                    proc.terminate()
            with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
                proc.wait(timeout=timeout)
        if proc.poll() is None:
            with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
                if os.name != "nt" and isinstance(pid, int) and pid > 0:
                    os.killpg(pid, signal.SIGKILL)
                else:
                    proc.kill()
            with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
                proc.wait(timeout=timeout)

    @staticmethod
    def _readline_bounded(stream: Any, *, timeout_s: float = 60.0, max_bytes: int = 65536) -> str:
        eff_timeout = (
            max(0.0, float(timeout_s))
            if isinstance(timeout_s, (int, float)) and not isinstance(timeout_s, bool) and math.isfinite(timeout_s)
            else 60.0
        )
        if os.name != "nt":
            fileno = getattr(stream, "fileno", None)
            if callable(fileno):
                try:
                    fd = fileno()
                except (OSError, ValueError, AttributeError):
                    fd = -1
                if isinstance(fd, int) and fd >= 0:
                    if hasattr(select, "poll"):
                        poller = select.poll()
                        poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
                        events = poller.poll(int(eff_timeout * 1000.0))
                        if not events:
                            raise TimeoutError(f"CPU vision sidecar timed out after {eff_timeout:.1f}s")
                    else:
                        ready, _, _ = select.select([fd], [], [], eff_timeout)
                        if not ready:
                            raise TimeoutError(f"CPU vision sidecar timed out after {eff_timeout:.1f}s")
        return str(stream.readline(max_bytes))

    def close_sidecar(self) -> None:
        """Terminate the CPU fallback sidecar process if running."""
        with self.lock:
            proc = self.proc
            self.proc = None
        if proc is None:
            return
        try:
            with contextlib.suppress(OSError, ValueError):
                if proc.stdin is not None and proc.poll() is None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                proc.wait(timeout=3.0)
            if proc.poll() is None:
                self._reap_process_group(proc, timeout=3.0)
        finally:
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    with contextlib.suppress(OSError, ValueError):
                        pipe.close()

    def shutdown(self) -> None:
        """Release all processes, handles, caches, and temporary work files."""
        with self.lock:
            self.unload()
            self.cache.clear()
            shutil.rmtree(self.dir, ignore_errors=True)

    def _sync_engine_epoch(self) -> None:
        proc = getattr(self.engine, "proc", None)
        if proc is not self._engine_proc:
            self._media_handles.clear()
            self._path_handles.clear()
            self._engine_proc = proc

    def _dynamic_available(self) -> bool:
        if not self.enabled or self._dynamic_fallback or self.on_cpu or self.engine is None:
            return False
        if not hasattr(self.engine, "encode_images"):
            return False
        info = getattr(self.engine, "info", None) or {}
        return str(info.get("vision_dynamic")) == "1"

    def alive(self) -> bool:
        with self.lock:
            if self._dynamic_available():
                return True
            if self.on_cpu:
                return self.proc is not None and self.proc.poll() is None
            return self.enabled and self.engine is not None

    def effective_budget(self, detail: Optional[str] = None) -> Tuple[int, int]:
        tier_key = "cpu" if self.on_cpu else "gpu"
        if detail and detail.strip().lower() in VISION_DETAIL_TIERS:
            return VISION_DETAIL_TIERS[detail.strip().lower()][tier_key]
        return self.max_tokens, self.min_tokens

    def _cache_key(self, data: bytes, eff_max: int, eff_min: int, device: str) -> Tuple[str, str]:
        digest = hashlib.sha256(data).hexdigest()[:32]
        stem = f"{digest}-{eff_max}-{eff_min}-{device}"
        return f"{device}:{eff_max}:{eff_min}:{digest}", stem

    def _ensure_dir(self) -> None:
        if not self.dir.is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)
            self.cache.clear()
            self._media_handles.clear()
            self._path_handles.clear()

    def _cache_put(self, key: str, path: Path, n_tok: int, protect: set[str] | None = None) -> None:
        if key in self.cache:
            self.cache.pop(key)
        self.cache[key] = (path, n_tok)
        protected = protect or set()
        while len(self.cache) > self.max_cache_entries:
            old_key = next((k for k in self.cache if k not in protected), None)
            if old_key is None:
                break
            old_path, _ = self.cache.pop(old_key)
            self._media_handles.pop(old_key, None)
            self._path_handles.pop(str(old_path), None)
            with contextlib.suppress(OSError):
                old_path.unlink(missing_ok=True)

    def _cpu_sidecar_args(self) -> List[str]:
        fb = self.fallback_cfg
        if not fb or not fb.get("exe"):
            raise ValueError("images are unavailable: no CPU fallback sidecar configured")
        exe = str(fb["exe"])
        args = [sys.executable, exe] if (os.name == "nt" and exe.lower().endswith(".py")) else [exe]
        if self.cfg.get("mmproj"):
            args += ["--mmproj", str(self.cfg["mmproj"])]
        if self.cfg.get("model"):
            args += ["--model", str(self.cfg["model"])]
        if self.cpu_max_tokens > 0:
            args += ["--max-tokens", str(self.cpu_max_tokens)]
        if self.cpu_min_tokens > 0:
            args += ["--min-tokens", str(self.cpu_min_tokens)]
        return args

    def _start_cpu_sidecar(self) -> None:
        self._ensure_dir()
        args = self._cpu_sidecar_args()
        # Re-assert RX 7800 XT 0-SSD & precision invariants before spawning sidecar.
        spawn_env, _ = build_rx7800xt_vision_env(
            self.os_profile,
            base_env=self.env,
            dynamic_enabled=False,
        )
        popen_kwargs: Dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "cwd": str(self.dir),
            "env": spawn_env,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        proc = self._popen(args, **popen_kwargs)
        try:
            if proc.stdout is None:
                raise RuntimeError("CPU vision sidecar has no stdout pipe")
            ready = self._readline_bounded(proc.stdout, timeout_s=60.0, max_bytes=65536).strip()
            if not ready.startswith("READY"):
                raise RuntimeError(f"CPU vision sidecar failed to start: {ready!r}")
        except BaseException:
            self._reap_process_group(proc, timeout=3.0)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
                        pipe.close()
            raise
        self.proc = proc

    def _activate_cpu_fallback(self, reason: str) -> None:
        self._dynamic_fallback = True
        self._media_handles.clear()
        self._path_handles.clear()
        self.loan_state = "idle"
        self.active_loan_mib = 0.0
        if not self.on_cpu:
            if not self.fallback_cfg or not self.fallback_cfg.get("exe"):
                raise ValueError("images are unavailable: " + reason)
            self.on_cpu = True
            self.label = "the CPU encoder"
            self.max_tokens = self.cpu_max_tokens
            self.min_tokens = self.cpu_min_tokens
            self.fallback_why = reason
            self.cpu_note = reason
        if self.proc is None or self.proc.poll() is not None:
            self._start_cpu_sidecar()

    def _encode_via_cpu_sidecar(
        self,
        sources: Sequence[bytes | Path],
        cancel: Optional[threading.Event] = None,
        *,
        details: Optional[Sequence[Optional[str]]] = None,
        max_new_tokens: Optional[int] = None,
    ) -> List[Tuple[Path, int]]:
        if self.proc is None or self.proc.poll() is not None:
            self._start_cpu_sidecar()
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("CPU vision sidecar pipes are unavailable")

        det_list = list(details) if details is not None else [None] * len(sources)
        out_list: List[Tuple[Path, int]] = []
        new_tokens = 0
        added_keys: List[str] = []
        batch_keys: set[str] = set()

        try:
            for src, det in zip(sources, det_list):
                if cancel is not None and cancel.is_set():
                    raise ClientGoneError("client cancelled vision encode")
                data = src if isinstance(src, bytes) else Path(src).read_bytes()
                eff_max, eff_min = self.effective_budget(det)
                key, stem = self._cache_key(data, eff_max, eff_min, "cpu")
                batch_keys.add(key)
                cached = self.cache.get(key)
                if cached is not None and cached[0].is_file():
                    self.cache[key] = self.cache.pop(key)
                    out_list.append(self.cache[key])
                    continue

                tag = uuid.uuid4().hex[:8]
                img = self.dir / f"{stem}-{tag}.img"
                part = self.dir / f"{stem}-{tag}.part"
                try:
                    img.write_bytes(data)
                    if eff_max > 0 and (eff_max, eff_min) != (self.cpu_max_tokens, self.cpu_min_tokens):
                        cmd = f"ENCB {eff_max} {eff_min} {img} {part}\n"
                    else:
                        cmd = f"ENC {img} {part}\n"
                    self.proc.stdin.write(cmd)
                    self.proc.stdin.flush()
                    reply = self._readline_bounded(self.proc.stdout, timeout_s=VISION_ENCODE_TIMEOUT_S, max_bytes=65536).strip()
                    if not reply.startswith("OK "):
                        raise ValueError(f"CPU vision sidecar failed: {reply!r}")
                    reply_parts = reply.split()
                    if len(reply_parts) < 2:
                        raise ValueError(f"CPU vision sidecar returned malformed reply: {reply!r}")
                    n_tok = int(reply_parts[1])
                    final_path = self.dir / f"{stem}.sve"
                    os.replace(part, final_path)
                    self._cache_put(key, final_path, n_tok, protect=batch_keys)
                    added_keys.append(key)
                    new_tokens += n_tok
                    if max_new_tokens is not None and new_tokens > max_new_tokens:
                        raise ImageTokenLimitError(
                            f"too many new image tokens in one request ({new_tokens} > {max_new_tokens})"
                        )
                    out_list.append((final_path, n_tok))
                finally:
                    with contextlib.suppress(OSError):
                        img.unlink(missing_ok=True)
                    with contextlib.suppress(OSError):
                        part.unlink(missing_ok=True)
        except ImageTokenLimitError:
            for k in added_keys:
                entry = self.cache.pop(k, None)
                if entry is not None:
                    with contextlib.suppress(OSError):
                        entry[0].unlink(missing_ok=True)
            raise
        return out_list

    def manifest_handles(self, paths: Sequence[Path]) -> Optional[List[str]]:
        """Return ordered SVM1 media-cache handles for ``paths``, or None if any is missing."""
        with self.lock:
            self._sync_engine_epoch()
            info = getattr(self.engine, "info", None) or {}
            if str(info.get("media_cache")) != "1":
                return None
            out: List[str] = []
            for p in paths:
                h = self._path_handles.get(str(p))
                if not h:
                    return None
                out.append(h)
            return out

    def invalidate_handles(self, handles: Iterable[str]) -> None:
        """Drop stale SVM1 media-cache handles after eviction or cache miss."""
        stale = set(handles)
        with self.lock:
            for k, h in list(self._media_handles.items()):
                if h in stale:
                    del self._media_handles[k]
            for p, h in list(self._path_handles.items()):
                if h in stale:
                    del self._path_handles[p]

    def handle_media_cache_miss(
        self,
        emb_path: Path,
        emb_sources: Sequence[Path],
        emb_handles: Sequence[str],
    ) -> bool:
        """Transparently fall back from SVM1 manifest to concatenated SVE1 bytes."""
        if not emb_handles or not emb_sources:
            return False
        self.invalidate_handles(emb_handles)
        write_concatenated_sve(emb_path, emb_sources)
        return True

    def encode_all(
        self,
        sources: Sequence[bytes | Path],
        cancel: Optional[threading.Event] = None,
        *,
        details: Optional[Sequence[Optional[str]]] = None,
        max_new_tokens: Optional[int] = None,
        resident_vram_mib: Optional[float] = None,
        borrowable_tail_mib: Optional[float] = None,
    ) -> List[Tuple[Path, int]]:
        """Encode images via in-engine Dynamic Vision Loan with automatic CPU fallback."""
        if not self.enabled:
            raise RuntimeError("Dynamic Vision Loan is disabled by default (opt-in required).")

        with self.lock:
            if not self._dynamic_available():
                if not self.on_cpu:
                    why = (
                        "the engine was started without dynamic vision support"
                        if not self._dynamic_fallback
                        else (self.fallback_why or "dynamic vision unavailable")
                    )
                    self._activate_cpu_fallback(why)
                return self._encode_via_cpu_sidecar(
                    sources, cancel, details=details, max_new_tokens=max_new_tokens
                )

            det_list = list(details) if details is not None else [None] * len(sources)
            items: List[Tuple[bytes, int, int, str, str]] = []
            for src, det in zip(sources, det_list):
                if cancel is not None and cancel.is_set():
                    raise ClientGoneError("client cancelled vision encode")
                data = src if isinstance(src, bytes) else Path(src).read_bytes()
                eff_max, eff_min = self.effective_budget(det)
                key, stem = self._cache_key(data, eff_max, eff_min, "gpu")
                items.append((data, eff_max, eff_min, key, stem))

            batch_keys: set[str] = {k for _, _, _, k, _ in items}
            added_keys: List[str] = []
            new_tokens = 0
            self._sync_engine_epoch()
            self._ensure_dir()
            results: Dict[str, Tuple[Path, int]] = {}
            by_budget: Dict[Tuple[int, int], List[Tuple[str, str, bytes]]] = {}
            seen_todo: set[str] = set()
            for data, eff_max, eff_min, key, stem in items:
                cached = self.cache.get(key)
                if cached is not None and cached[0].is_file():
                    self.cache[key] = self.cache.pop(key)
                    results[key] = self.cache[key]
                elif key not in seen_todo:
                    seen_todo.add(key)
                    by_budget.setdefault((eff_max, eff_min), []).append((key, stem, data))

            info = getattr(self.engine, "info", None) or {}
            register = str(info.get("media_cache")) == "1"
            start_max, start_min = self.max_tokens, self.min_tokens

            try:
                for (eff_max, eff_min), group in by_budget.items():
                    if cancel is not None and cancel.is_set():
                        raise ClientGoneError("client cancelled vision encode")

                    # RX 7800 XT pre-flight VRAM loan guard when VRAM telemetry is provided.
                    requested_loan = estimate_vision_loan_mib(eff_max, batch_size=len(group))
                    if resident_vram_mib is not None and borrowable_tail_mib is not None:
                        budget = evaluate_vram_loan(
                            os_profile=self.os_profile,
                            resident_vram_mib=resident_vram_mib,
                            requested_loan_mib=requested_loan,
                            borrowable_tail_mib=borrowable_tail_mib,
                        )
                        self.last_loan_budget = budget
                        if not budget.can_loan:
                            raise ValueError(budget.reason)

                    tag = uuid.uuid4().hex[:8]
                    jobs: List[Tuple[Path, Path]] = []
                    self.loan_state = "borrowing"
                    self.active_loan_mib = requested_loan
                    self.loan_count += 1
                    try:
                        for _, stem, data in group:
                            img = self.dir / f"{stem}-{tag}.img"
                            part = self.dir / f"{stem}-{tag}.part"
                            jobs.append((img, part))
                            img.write_bytes(data)
                        use_budget = eff_max > 0 and (eff_max, eff_min) != (start_max, start_min)
                        lines = self.engine.encode_images(
                            jobs,
                            register=register,
                            max_tokens=eff_max if use_budget else 0,
                            min_tokens=eff_min if use_budget else 0,
                        )
                        if len(lines) != len(group):
                            raise ValueError(f"ENC reply count mismatch: expected {len(group)}, got {len(lines)}")
                        for (key, stem, _), (_, part), line in zip(group, jobs, lines):
                            parts = line.split()
                            if len(parts) < 2:
                                raise ValueError(f"malformed ENC reply: {line!r}")
                            n = int(parts[1])
                            out = self.dir / f"{stem}.sve"
                            os.replace(part, out)
                            self._cache_put(key, out, n, protect=batch_keys)
                            handle = next((w[6:] for w in parts if w.startswith("media=")), None)
                            if register and handle:
                                self._media_handles[key] = handle
                                self._path_handles[str(out)] = handle
                            added_keys.append(key)
                            new_tokens += n
                            if max_new_tokens is not None and new_tokens > max_new_tokens:
                                raise ImageTokenLimitError(
                                    f"too many new image tokens in one request ({new_tokens} > {max_new_tokens})"
                                )
                            results[key] = (out, n)
                    finally:
                        # Unconditionally return borrowed ExpertCache slots -> 0 idle VRAM.
                        self.loan_state = "idle"
                        self.active_loan_mib = 0.0
                        self.refill_count += 1
                        for img, part in jobs:
                            with contextlib.suppress(OSError):
                                img.unlink(missing_ok=True)
                            with contextlib.suppress(OSError):
                                part.unlink(missing_ok=True)
            except ImageTokenLimitError:
                for k in added_keys:
                    entry = self.cache.pop(k, None)
                    self._media_handles.pop(k, None)
                    if entry is not None:
                        self._path_handles.pop(str(entry[0]), None)
                        with contextlib.suppress(OSError):
                            entry[0].unlink(missing_ok=True)
                raise
            except ValueError as e:
                msg = str(e)
                if any(tok in msg for tok in CPU_FALLBACK_TRIGGERS):
                    self._activate_cpu_fallback(msg)
                    return self._encode_via_cpu_sidecar(
                        sources, cancel, details=details, max_new_tokens=max_new_tokens
                    )
                raise ValueError("the image could not be read: " + msg) from None

            return [results[k] for _, _, _, k, _ in items]
