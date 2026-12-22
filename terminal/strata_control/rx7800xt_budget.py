"""Canonical RX 7800 XT (16 GiB VRAM + 32 GiB DDR5 RAM, 0-SSD) budget constants & helpers (SSOT).

All modules under `terminal/serve/`, `terminal/strata_control/`, `terminal/strata_cli/`,
and `tools/` must import shared memory-budget constants, context alignment, YaRN target
context validation, and ROCm env helpers from this module instead of hardcoding duplicate
copies.
See `docs/MODEL_DEDUP_ARCHITECTURE.md`.
"""
from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# Host DDR5 RAM & Glimmer 512K Context Constants (Ubuntu 24.04 + RX 7800 XT)
# ----------------------------------------------------------------------------
DEFAULT_TOTAL_RAM_MIB: int = 32768
DEFAULT_OS_RESERVE_MIB: int = 4096
DEFAULT_HOST_RUNTIME_MIB: int = 512
DEFAULT_PCACHE_MIB: int = 4096
DEFAULT_PCACHE_MAX_MIB: int = 8192

GLIMMER_DEFAULT_MAX_CTX: int = 524288
GLIMMER_BF16_EMBD_REF_BYTES: int = 2_689_662_976
GLIMMER_GLOBAL_PAGE_TOKENS: int = 64
GLIMMER_KV_BYTES_PER_TOK: dict[str, int] = {
    "q8_0": 7072,
    "k8v4": 5408,
    "q4_0": 3744,
}
TRACK14_YARN_TARGET_CTXS: tuple[int, ...] = (262144, 524288, 1048576)
_TRACK14_YARN_TARGET_CTX_SET: frozenset[int] = frozenset(TRACK14_YARN_TARGET_CTXS)
_DIGITS_RE = re.compile(r"\d+")


def align_ctx_64(ctx: int) -> int:
    """Round context length up to a multiple of kGlobalPageTokens (64)."""
    n = max(0, int(ctx))
    return ((n + GLIMMER_GLOBAL_PAGE_TOKENS - 1) // GLIMMER_GLOBAL_PAGE_TOKENS) * GLIMMER_GLOBAL_PAGE_TOKENS


def validate_yarn_target_ctx(raw: object) -> int:
    """Validate and parse a Track-14 YaRN target context (262144, 524288, or 1048576)."""
    if isinstance(raw, bool):
        raise ValueError("Invalid YaRN target context: boolean is not allowed.")
    if isinstance(raw, float) and (not math.isfinite(raw) or not raw.is_integer()):
        raise ValueError(
            f"Invalid YaRN target context {raw!r}; expected 262144, 524288, or 1048576."
        )
    try:
        ctx_val = int(raw.strip() if isinstance(raw, str) else raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Invalid YaRN target context {raw!r}; expected 262144, 524288, or 1048576."
        ) from exc
    if ctx_val not in _TRACK14_YARN_TARGET_CTX_SET:
        raise ValueError(
            f"Invalid YaRN target context {raw!r}; expected 262144, 524288, or 1048576."
        )
    return ctx_val


def compute_glimmer_ddr5_ram_budget(
    max_ctx: int | None = None,
    ram_gib: float = 32.0,
) -> dict[str, object]:
    """Compute canonical 0-SSD DDR5 RAM budget dictionary for Glimmer global KV + prefix cache."""
    eff_max_ctx = max(2048, min(int(max_ctx or GLIMMER_DEFAULT_MAX_CTX), GLIMMER_DEFAULT_MAX_CTX))
    eff_ram_gib = max(0.0, float(ram_gib or 0.0))
    recommended_kv_fmt = "k8v4" if eff_max_ctx >= 131072 else "q8_0"
    kv_bytes_per_tok = GLIMMER_KV_BYTES_PER_TOK[recommended_kv_fmt]
    aligned_max_ctx = align_ctx_64(eff_max_ctx)
    ram_kv_bytes = aligned_max_ctx * kv_bytes_per_tok
    ram_total_mib = int(eff_ram_gib * 1024)
    pcache_budget_mib = max(
        0,
        min(
            DEFAULT_PCACHE_MAX_MIB,
            max(DEFAULT_PCACHE_MIB, int(eff_ram_gib * 256)),
            ram_total_mib - DEFAULT_OS_RESERVE_MIB - DEFAULT_HOST_RUNTIME_MIB,
        ),
    )
    return {
        "ram_total_mib": ram_total_mib,
        "os_reserve_mib": DEFAULT_OS_RESERVE_MIB,
        "max_ctx": eff_max_ctx,
        "recommended_global_kv_fmt": recommended_kv_fmt,
        "global_kv_tier_bytes": ram_kv_bytes,
        "pcache_budget_mib": pcache_budget_mib,
        "vision_ram_loan_available": eff_ram_gib >= 32.0,
        "zero_ssd": True,
    }


def _rocm_version_sort_key(name: str) -> tuple[int, ...]:
    return tuple(int(part) for part in _DIGITS_RE.findall(name))


def preserve_rocm_env(
    env: dict[str, str] | None = None,
    *,
    inplace: bool = False,
    exe: str | None = None,
    prepend: bool = False,
    include_cuda: bool = False,
    scan_versioned_rocm: bool = False,
) -> dict[str, str]:
    """Ensure Linux ROCm `$ROCM_PATH/lib{,64}` (and optional CUDA / *exe* dir) are present in `LD_LIBRARY_PATH`."""
    if inplace and env is not None:
        out = env
    else:
        out = dict(os.environ if env is None else env)
    if os.name == "nt" or sys.platform == "darwin" or not sys.platform.startswith("linux"):
        return out
    rocm_root = (out.get("ROCM_PATH") or os.environ.get("ROCM_PATH") or "").strip()
    candidates: list[str] = []
    if rocm_root and ":" not in rocm_root and "\0" not in rocm_root and os.path.isabs(rocm_root):
        base = Path(rocm_root)
        lib_dir = str(base / "lib")
        if prepend or os.path.isdir(lib_dir):
            candidates.append(lib_dir)
        lib64_dir = str(base / "lib64")
        if os.path.isdir(lib64_dir):
            candidates.append(lib64_dir)
    else:
        fallback_root = "/opt/rocm"
        if scan_versioned_rocm and not os.path.isdir("/opt/rocm"):
            opt = Path("/opt")
            try:
                versioned = sorted(
                    (c for c in opt.glob("rocm-*") if c.is_dir()),
                    key=lambda c: (_rocm_version_sort_key(c.name), c.name),
                    reverse=True,
                )
            except OSError:
                versioned = []
            if versioned:
                fallback_root = str(versioned[0])
        for sub in ("lib", "lib64"):
            d = os.path.join(fallback_root, sub)
            if os.path.isdir(d):
                candidates.append(d)
    if include_cuda:
        cuda_root = (
            out.get("CUDA_HOME")
            or os.environ.get("CUDA_HOME")
            or out.get("CUDA_PATH")
            or os.environ.get("CUDA_PATH")
            or ""
        ).strip() or "/usr/local/cuda"
        for sub in ("lib64", "lib"):
            d = os.path.join(cuda_root, sub)
            if os.path.isdir(d) and d not in candidates:
                candidates.append(d)
    if exe:
        exe_dir = os.path.dirname(os.path.abspath(exe)) if os.path.sep in exe else ""
        if exe_dir and os.path.isdir(exe_dir):
            candidates.append(exe_dir)
    if not candidates:
        return out
    existing = [p for p in (out.get("LD_LIBRARY_PATH") or "").split(os.pathsep) if p]
    order = (*candidates, *existing) if prepend else (*existing, *candidates)
    merged: list[str] = []
    seen: set[str] = set()
    for p in order:
        if p and p not in seen:
            seen.add(p)
            merged.append(p)
    out["LD_LIBRARY_PATH"] = os.pathsep.join(merged)
    return out
