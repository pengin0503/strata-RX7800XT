"""Phase C Stage 4 adapter and wire-protocol contract for ``strata-mix --serve``.

Hardware-free module that provides:
- Safe ``strata-mix --serve`` command/environment construction enforcing RX 7800 XT
  invariants (0-SSD, ``STRATA_HC_Q8=0``, ``STRATA_KV_FP8=0``, Dual-OS VRAM caps).
- Dynamic prefill chunk capping for long contexts (96K/192K/256K) so peak VRAM
  stays below ``STRATA_HIP_SAFE_CAP_MIB - 512 MiB``.
- ``q4_serve.hpp``-compatible line-protocol parser and deterministic mock session
  for multi-turn ``RESUME n`` prefix reuse and ``temperature > 0`` MTP validation.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

OS_VRAM_CAPS_MIB: Dict[str, int] = {
    "win11-wddm": 14848,
    "linux-display": 15360,
    "linux-headless": 15872,
}

OS_PROFILE_ALIASES: Dict[str, str] = {
    "windows_11_wddm": "win11-wddm",
    "ubuntu_2404_display": "linux-display",
    "ubuntu_2404_headless": "linux-headless",
}

# Measured KV footprint rates from docs/MIX1_WAVE8_10_DESIGN.md (Stage 1-1):
# fp16: 20.0 MiB/1K, int8: 11.0 MiB/1K (~1.05 GiB @ 96K), k8v4: 7.68 MiB/1K (1.44 GiB @ 192K, 1.92 GiB @ 256K).
KV_MIB_PER_1K: Dict[str, float] = {
    "fp16": 20.0,
    "int8": 11.0,
    "k8v4": 7.68,
}

VALID_FRSPEC_PROFILES = ("default", "48k-ja", "ja", "balanced")

# Measured Qwen4-35B-A3B-mix-s resident weights (12.437 GiB) + fixed runtime/state (~0.44 GiB).
MIX_S_BASE_WEIGHTS_MIB: float = 12.437 * 1024.0
MIX_S_RUNTIME_FIXED_MIB: float = 0.44 * 1024.0
PEAK_VRAM_SAFETY_MARGIN_MIB: float = 512.0
PREFILL_SCRATCH_MIB_PER_TOKEN: float = 0.45
PREFILL_CHUNK_LADDER: Tuple[int, ...] = (2048, 1536, 1024, 512, 256)

# LoRA VRAM estimation bounds & filename heuristics (MiB).
LORA_VRAM_FILE_CAP_MIB: float = 2048.0
LORA_VRAM_DEFAULT_MIB: float = 64.0
# Exact Q8_0 quantization block byte ratio: 34 bytes per 32 weights vs 64 bytes FP16.
Q8_0_BYTES_RATIO: float = 34.0 / 64.0


@dataclass(frozen=True)
class MixServeBudget:
    os_profile: str
    safe_cap_mib: int
    n_ctx: int
    kv_format: str
    prefill_chunk: int
    resident_mib: float
    estimated_peak_mib: float
    fits_with_margin: bool
    lora_vram_mib: float = 0.0


MixVramBudget = MixServeBudget


@dataclass(frozen=True)
class LoraAdapterSpec:
    path: str
    scale: float = 1.0
    vram_mib: Optional[float] = None


# Curated +alpha LoRA stack presets for Qwen4-35B-A3B on RX 7800 XT (16 GiB).
LORA_ALPHA_STACK_PRESETS: Dict[str, Dict[str, object]] = {
    "ja_fix_plus_omp_v3": {
        "id": "ja_fix_plus_omp_v3",
        "estimated_vram_mib": 288.0,
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 1.0),
        ),
    },
    "ja_fix_omp_swiftfly_stem": {
        "id": "ja_fix_omp_swiftfly_stem",
        "estimated_vram_mib": 333.0,
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8),
            LoraAdapterSpec("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.7),
            LoraAdapterSpec("qwen4_stem_rft_v4.gguf", 0.5),
        ),
    },
    "ja_fix_omp_coding_max": {
        "id": "ja_fix_omp_coding_max",
        "estimated_vram_mib": 381.0,
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.7),
            LoraAdapterSpec("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.6),
            LoraAdapterSpec("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.5),
            LoraAdapterSpec("qwen4_stem_rft_v4.gguf", 0.5),
        ),
    },
    "ja_fix_omp_all_alpha": {
        "id": "ja_fix_omp_all_alpha",
        "estimated_vram_mib": 521.0,
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.6),
            LoraAdapterSpec("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.5),
            LoraAdapterSpec("qwen4_stem_rft_v4.gguf", 0.5),
            LoraAdapterSpec("qwen4_cot_compress_rft.gguf", 0.5),
            LoraAdapterSpec("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.4),
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-LoRA.gguf", 0.35),
        ),
    },
    "ja_lite_omp_antislop": {
        "id": "ja_lite_omp_antislop",
        "estimated_vram_mib": 110.0,
        "estimated_q8_0_vram_mib": round(110.0 * Q8_0_BYTES_RATIO, 2),
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8),
            LoraAdapterSpec("Qwen4-35B-A3B-AntiSlop-v2.gguf", 1.0),
            LoraAdapterSpec("qwen4_stem_rft_v4.gguf", 0.5),
            LoraAdapterSpec("qwen4_cot_compress_rft.gguf", 0.8),
        ),
    },
    "ja_heretic_v3_omp_antislop": {
        "id": "ja_heretic_v3_omp_antislop",
        "estimated_vram_mib": 300.4,
        "estimated_q8_0_vram_mib": round(300.4 * Q8_0_BYTES_RATIO, 2),
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8),
            LoraAdapterSpec("Qwen4-35B-A3B-AntiSlop-v2.gguf", 1.0),
            LoraAdapterSpec("qwen4_stem_rft_v4.gguf", 0.5),
            LoraAdapterSpec("qwen4_cot_compress_rft.gguf", 0.8),
        ),
    },
    "ja_cyber_coding_uncensored": {
        "id": "ja_cyber_coding_uncensored",
        "estimated_vram_mib": 242.94,
        "estimated_q8_0_vram_mib": round(242.94 * Q8_0_BYTES_RATIO, 2),
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-Cyber-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.7),
            LoraAdapterSpec("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.6, vram_mib=42.0),
            LoraAdapterSpec("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.5),
            LoraAdapterSpec("qwen4_stem_rft_v4.gguf", 0.5),
        ),
    },
    "ja_atomic_uncensored_repair": {
        "id": "ja_atomic_uncensored_repair",
        "estimated_vram_mib": 212.14,
        "estimated_q8_0_vram_mib": round(212.14 * Q8_0_BYTES_RATIO, 2),
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-LoRA.gguf", 1.0, vram_mib=102.32),
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8),
            LoraAdapterSpec("Qwen4-35B-A3B-AntiSlop-v2.gguf", 1.0),
        ),
    },
    "all_in_one_super_lora": {
        "id": "all_in_one_super_lora",
        "estimated_vram_mib": 394.22,
        "estimated_q8_0_vram_mib": round(394.22 * Q8_0_BYTES_RATIO, 2),
        "recommended_merge_method": "knots",
        "recommended_out_dtype": "q8_0",
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8),
            LoraAdapterSpec("Qwen4-35B-A3B-AntiSlop-v2.gguf", 1.0),
            LoraAdapterSpec("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.6),
            LoraAdapterSpec("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.5),
            LoraAdapterSpec("qwen4_stem_rft_v4.gguf", 0.5, vram_mib=1.0),
            LoraAdapterSpec("qwen4_cot_compress_rft.gguf", 0.8),
        ),
    },
}

# High-value vetted Qwen4-35B-A3B LoRA adapters with measured FP16 / Q8_0 VRAM footprints.
VETTED_LORA_ADAPTERS: Dict[str, Dict[str, object]] = {
    "japanese_fix_lite": {
        "id": "japanese_fix_lite",
        "filename": "Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf",
        "scale": 1.0,
        "estimated_vram_mib": 32.0,
        "estimated_q8_0_vram_mib": round(32.0 * Q8_0_BYTES_RATIO, 2),
    },
    "antislop_v2": {
        "id": "antislop_v2",
        "filename": "Qwen4-35B-A3B-AntiSlop-v2.gguf",
        "scale": 1.0,
        "estimated_vram_mib": 26.0,
        "estimated_q8_0_vram_mib": round(26.0 * Q8_0_BYTES_RATIO, 2),
    },
    "heretic_v3": {
        "id": "heretic_v3",
        "repo": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
        "filename": "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf",
        "hf_path": "lora/Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf",
        "scale": 1.0,
        "estimated_vram_mib": 190.4,
        "estimated_q8_0_vram_mib": round(190.4 * Q8_0_BYTES_RATIO, 2),
        "category": "uncensored",
        "notes": (
            "Flagship JA/EN Uncensored LoRA (2026-12-12). 44 2D projections only, "
            "0 routed experts, 0 MTP tensors touched. Refusals 2/208 (vs 17/208 v2), "
            "MMLU -0.07pt vs original (+0.96pt vs v2), KL 0.0465/0.0560."
        ),
    },
    "cyber_uncensored": {
        "id": "cyber_uncensored",
        "repo": "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
        "filename": "Qwen4-35B-A3B-Cyber-LoRA.gguf",
        "scale": 1.0,
        "estimated_vram_mib": 70.94,
        "estimated_q8_0_vram_mib": round(70.94 * Q8_0_BYTES_RATIO, 2),
        "category": "uncensored",
        "notes": (
            "Rank-2 directional projection orthogonalized against top-3 coding PCs "
            "(84 tensors, layers 8..35); coding-preserving uncensored/security LoRA."
        ),
    },
    "atomic_uncensored": {
        "id": "atomic_uncensored",
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "filename": "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
        "scale": 1.0,
        "estimated_vram_mib": 102.32,
        "estimated_q8_0_vram_mib": round(102.32 * Q8_0_BYTES_RATIO, 2),
        "category": "uncensored",
        "notes": "AtomicChat Qwen4-35B-A3B Uncensored GGUF LoRA (refusals 19/20 -> 0/20).",
    },
    "atomic_repair": {
        "id": "atomic_repair",
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "filename": "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
        "scale": 1.0,
        "estimated_vram_mib": 3.82,
        "estimated_q8_0_vram_mib": round(3.82 * Q8_0_BYTES_RATIO, 2),
        "category": "repair",
        "notes": (
            "Rank-8 output repair adapter (-19.1% tokens, -17.1% completion time, "
            "84.38% -> 86.13% accuracy)."
        ),
    },
    "uncensored_r2_gguf": {
        "id": "uncensored_r2_gguf",
        "repo": "ZeroWw/Qwen4-35B-A3B-Uncensored-LoRA-GGUF",
        "filename": "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
        "scale": 1.0,
        "estimated_vram_mib": 65.87,
        "estimated_q8_0_vram_mib": round(65.87 * Q8_0_BYTES_RATIO, 2),
        "category": "uncensored",
        "notes": "Ready-to-run GGUF build of OpenUncensored rank-2 LoRA.",
    },
}


@dataclass(frozen=True)
class MixServeLaunchPlan:
    argv: List[str]
    env: Dict[str, str]
    unset_env: Tuple[str, ...]
    budget: MixServeBudget
    loras: Tuple[LoraAdapterSpec, ...] = ()


def normalize_lora_specs(raw: object, default_scale: float = 1.0) -> Tuple[LoraAdapterSpec, ...]:
    """Normalize single or stacked LoRA specs (str, dict, LoraAdapterSpec, or list) for strata-mix."""
    if raw is None:
        return ()
    items: List[object]
    if isinstance(raw, (str, Mapping, LoraAdapterSpec)):
        items = [raw]
    elif isinstance(raw, Iterable):
        items = list(raw)
    else:
        raise ValueError(f"Unsupported loras value: {type(raw).__name__}")

    out: List[LoraAdapterSpec] = []
    for item in items:
        if item is None:
            continue
        vram_mib: Optional[float] = None
        if isinstance(item, LoraAdapterSpec):
            path = item.path.strip()
            scale = float(item.scale)
            vram_mib = item.vram_mib
            enabled = True
        elif isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            # Support semicolon-delimited STRATA_MIX_LORAS strings as well as single paths.
            if ";" in text:
                out.extend(normalize_lora_specs(text.split(";"), default_scale=default_scale))
                continue
            path = text
            scale = float(default_scale)
            if "@" in text:
                cand_path, cand_scale = text.rsplit("@", 1)
                if cand_path.strip():
                    try:
                        parsed = float(cand_scale.strip())
                        path = cand_path.strip()
                        scale = parsed
                    except ValueError:
                        pass
            enabled = True
        elif isinstance(item, Mapping):
            enabled = bool(item.get("enabled", True))
            path = str(item.get("path") or "").strip()
            scale = float(item.get("scale", default_scale))
            if item.get("vram_mib") is not None:
                vram_mib = float(item["vram_mib"])
        else:
            raise ValueError(f"Unsupported LoRA entry type: {type(item).__name__}")

        if not enabled or not path:
            continue
        if not math.isfinite(scale):
            raise ValueError(f"LoRA scale must be finite for {path!r}: {scale!r}")
        if vram_mib is not None:
            vram_mib = float(vram_mib)
            if not math.isfinite(vram_mib) or vram_mib < 0.0:
                raise ValueError(f"LoRA vram_mib must be finite and non-negative for {path!r}: {vram_mib!r}")
        out.append(LoraAdapterSpec(path=path, scale=scale, vram_mib=vram_mib))
    return tuple(out)


def estimate_lora_vram_mib(loras: object) -> float:
    """Estimate total resident VRAM (MiB) for active LoRA adapters."""
    specs = normalize_lora_specs(loras)
    if not specs:
        return 0.0

    total_mib = 0.0
    for spec in specs:
        if spec.scale == 0.0:
            continue
        if spec.vram_mib is not None:
            mib = float(spec.vram_mib)
        elif os.path.isfile(spec.path):
            size_mib = os.path.getsize(spec.path) / 1048576.0
            mib = min(max(0.0, size_mib), LORA_VRAM_FILE_CAP_MIB)
        else:
            fname = os.path.basename(spec.path).lower()
            if "heretic-v3" in fname or "heretic_v3" in fname:
                mib = 190.4
            elif "heretic" in fname:
                mib = 240.0
            elif "cyber-lora" in fname or "cyber_lora" in fname:
                mib = 70.94
            elif "repair-lora" in fname or "repair_lora" in fname:
                mib = 3.82
            elif "japanese-fix" in fname or "japanese_fix" in fname:
                mib = 32.0
            elif "antislop" in fname or "anti-slop" in fname or "anti_slop" in fname:
                mib = 26.0
            elif "omp-v3" in fname or "omp_v3" in fname:
                mib = 48.0
            elif "swiftfly" in fname:
                mib = 43.0
            elif (
                "stem_rft" in fname
                or "stem-rft" in fname
                or "cot_compress" in fname
                or "cot-compress" in fname
            ):
                mib = 2.0
            elif "uncensored-lora" in fname or "uncensored_lora" in fname:
                mib = 138.0
            elif "pi-lora" in fname or "pi_lora" in fname:
                mib = 48.0
            else:
                mib = LORA_VRAM_DEFAULT_MIB
        total_mib += mib
    return round(total_mib, 2)


def format_lora_env_specs(loras: Sequence[LoraAdapterSpec]) -> str:
    """Serialize LoRA specs to STRATA_MIX_LORAS format ('path@scale;...')."""
    return ";".join(f"{sp.path}@{sp.scale:g}" for sp in loras if sp.path)


def normalize_os_profile(os_profile: str) -> str:
    """Normalize Desktop/schema OS profile aliases to canonical adapter keys."""
    canonical = OS_PROFILE_ALIASES.get(os_profile, os_profile)
    return canonical if canonical in OS_VRAM_CAPS_MIB else "win11-wddm"


def get_safe_cap_mib(os_profile: str) -> int:
    """Return safe VRAM ceiling in MiB; fail-safe to strictest Win11 WDDM cap."""
    return OS_VRAM_CAPS_MIB[normalize_os_profile(os_profile)]


def select_kv_format(n_ctx: int, requested: str = "auto") -> str:
    """Select a valid KV format while strictly rejecting FP8."""
    fmt = (requested or "auto").strip().lower()
    if fmt == "fp8":
        raise ValueError("KV format 'fp8' is forbidden (STRATA_KV_FP8=0 invariant).")
    if fmt == "auto":
        if n_ctx <= 32768:
            return "fp16"
        if n_ctx <= 98304:
            return "int8"
        return "k8v4"
    if fmt not in KV_MIB_PER_1K:
        raise ValueError(f"Unsupported KV format: {requested!r}")
    return fmt


def compute_safe_prefill_chunk(
    n_ctx: int,
    kv_format: str,
    os_profile: str = "linux-display",
    requested_chunk: int = 2048,
    lora_vram_mib: float = 0.0,
) -> MixServeBudget:
    """Compute resident/peak VRAM and step down prefill chunk to preserve 512 MiB margin."""
    if n_ctx <= 0:
        raise ValueError("n_ctx must be positive.")
    lora_vram = float(lora_vram_mib)
    if not math.isfinite(lora_vram) or lora_vram < 0.0:
        raise ValueError(f"lora_vram_mib must be finite and non-negative: {lora_vram_mib!r}")
    fmt = select_kv_format(n_ctx, kv_format)
    canonical_profile = normalize_os_profile(os_profile)
    safe_cap = OS_VRAM_CAPS_MIB[canonical_profile]
    resident_mib = (
        MIX_S_BASE_WEIGHTS_MIB
        + MIX_S_RUNTIME_FIXED_MIB
        + (n_ctx / 1024.0) * KV_MIB_PER_1K[fmt]
        + lora_vram
    )
    ceiling_mib = float(safe_cap) - PEAK_VRAM_SAFETY_MARGIN_MIB

    candidates = [c for c in PREFILL_CHUNK_LADDER if c <= max(256, requested_chunk)]
    if not candidates:
        candidates = [PREFILL_CHUNK_LADDER[-1]]

    chosen_chunk = candidates[-1]
    chosen_peak = resident_mib + chosen_chunk * PREFILL_SCRATCH_MIB_PER_TOKEN
    fits = False
    for chunk in candidates:
        peak = resident_mib + chunk * PREFILL_SCRATCH_MIB_PER_TOKEN
        if peak <= ceiling_mib:
            chosen_chunk = chunk
            chosen_peak = peak
            fits = True
            break

    return MixServeBudget(
        os_profile=canonical_profile,
        safe_cap_mib=safe_cap,
        n_ctx=n_ctx,
        kv_format=fmt,
        prefill_chunk=chosen_chunk,
        resident_mib=round(resident_mib, 2),
        estimated_peak_mib=round(chosen_peak, 2),
        fits_with_margin=fits,
        lora_vram_mib=round(lora_vram, 2),
    )


compute_mix_vram_budget = compute_safe_prefill_chunk


def build_mix_serve_plan(
    binary_path: str,
    model_path: str,
    ple_path: str,
    *,
    n_ctx: int = 32768,
    kv_format: str = "auto",
    os_profile: str = "linux-display",
    frspec_profile: str = "default",
    temperature: float = 0.6,
    enable_mtp_rejection_sampling: bool = True,
    requested_prefill_chunk: int = 2048,
    use_hip_graph: bool = True,
    loras: object = None,
    base_env: Optional[Mapping[str, str]] = None,
) -> MixServeLaunchPlan:
    """Build ``strata-mix --serve`` argv and sanitized environment variables."""
    if frspec_profile not in VALID_FRSPEC_PROFILES:
        raise ValueError(f"Unsupported FR-Spec profile: {frspec_profile!r}")

    resolved_loras = normalize_lora_specs(loras)
    lora_vram_mib = estimate_lora_vram_mib(resolved_loras)

    budget = compute_mix_vram_budget(
        n_ctx=n_ctx,
        kv_format=kv_format,
        os_profile=os_profile,
        requested_chunk=requested_prefill_chunk,
        lora_vram_mib=lora_vram_mib,
    )

    argv: List[str] = [
        binary_path,
        "--serve",
        "--model",
        model_path,
        "--ple",
        ple_path,
        "--ctx",
        str(n_ctx),
        "--kv",
        budget.kv_format,
        "--graph",
        "1" if use_hip_graph else "0",
    ]

    # Auto-attach sibling MTP drafter if present beside model_path for 2x+ decode speedup.
    if model_path:
        _mdir = os.path.dirname(model_path)
        if _mdir and os.path.isdir(_mdir):
            _mtp_cands = sorted(
                f for f in os.listdir(_mdir)
                if f.endswith(".strata") and "mtp" in f.lower()
            )
            if _mtp_cands:
                _ptq = [f for f in _mtp_cands if "ptq" in f.lower()]
                _mtp_file = os.path.join(_mdir, _ptq[0] if _ptq else _mtp_cands[0])
                argv.extend(["--mtp", _mtp_file, "--spec", "auto"])

    for spec in resolved_loras:
        if abs(spec.scale - 1.0) < 1e-6:
            argv.extend(["--lora", spec.path])
        else:
            argv.extend(["--lora-scaled", spec.path, f"{spec.scale:g}"])

    env: Dict[str, str] = {}
    if base_env:
        for k, v in base_env.items():
            if k != "STRATA_DRIVE_TEMP":
                env[k] = v

    # Hard safety & precision invariants.
    env["STRATA_HC_Q8"] = "0"
    env["STRATA_KV_FP8"] = "0"
    env["STRATA_HIP_SAFE_CAP_MIB"] = str(budget.safe_cap_mib)
    env["STRATA_MIX_PREFILL_CHUNK"] = str(budget.prefill_chunk)

    # Zero-loss Linux/ROCm runtime winners (default ON; respect explicit =0 in base_env).
    if budget.os_profile.startswith("linux"):
        env.setdefault("HIP_FORCE_DEV_KERNARG", "1")
        env.setdefault("HSA_NO_SCRATCH_RECLAIM", "1")

    # Verified RX 7800 XT (gfx1101) fast decode & prefill flags (all ΔKLD=0 / <=0.005).
    for _k, _v in (
        ("STRATA_MIX_DEDUP_MOE", "1"),
        ("STRATA_MIX_FUSE_DENSE_PROJ", "1"),
        ("STRATA_Q4_SPEC_WAVE32", "1"),
        ("STRATA_GDN_CHUNK", "2"),
        ("STRATA_MIX_DPP_REDUCE", "1"),
        ("STRATA_MIX_MOE_DOWN_W2", "1"),
        ("STRATA_MIX_MICRO_FUSE", "1"),
        ("STRATA_GDN_STATE_VEC2", "1"),
        ("STRATA_QSA_DECODE_PERMLANE", "1"),
        ("STRATA_Q4_ROUTER_N", "1"),
        ("STRATA_MIX_PF_FUSE", "1"),
        ("STRATA_MIX_PF_WMMA_V2", "1"),
        ("STRATA_MIX_PF_WMMA_ROUTER", "1"),
        ("STRATA_MIX_PF_COMBINE", "1"),
        ("STRATA_QSA_PREFILL_FUSE_GFX11", "1"),
        ("STRATA_QSA_PATTN_W32", "1"),
        ("STRATA_QSA_ROWS", "1"),
        ("STRATA_GDN_FUSE_GFX11", "1"),
        ("STRATA_GDN_CHUNKED", "1"),
        ("STRATA_PA_FAST", "1"),
    ):
        env.setdefault(_k, _v)

    if frspec_profile == "default":
        env["STRATA_MTP_FRSPEC_48K"] = "1"
        env["STRATA_MTP_FRSPEC_PROFILE"] = "default"
    else:
        env["STRATA_MTP_FRSPEC_PROFILE"] = frspec_profile

    # Keep MTP active at temperature > 0 via rejection sampling instead of disabling MTP.
    if temperature > 0.0 and enable_mtp_rejection_sampling:
        env["STRATA_MTP_REJECTION_SAMPLING"] = "1"
    else:
        env["STRATA_MTP_REJECTION_SAMPLING"] = "0"

    return MixServeLaunchPlan(
        argv=argv,
        env=env,
        unset_env=("STRATA_DRIVE_TEMP",),
        budget=budget,
        loras=resolved_loras,
    )


def parse_mix_serve_line(line: str) -> Dict[str, object]:
    """Parse one stdout line from ``strata-mix --serve`` (q4_serve wire protocol)."""
    stripped = line.strip()
    if not stripped:
        return {"kind": "EMPTY"}
    parts = stripped.split()
    tag = parts[0]

    if tag == "INFO":
        kv: Dict[str, str] = {}
        for item in parts[1:]:
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k] = v
        return {"kind": "INFO", "fields": kv}
    if tag == "READY" and len(parts) >= 2:
        return {
            "kind": "READY",
            "max_ctx": int(parts[1]),
            "supports_stop": "stop" in parts[2:],
        }
    if tag == "RESUME" and len(parts) >= 2:
        return {"kind": "RESUME", "reused_tokens": int(parts[1])}
    if tag == "PP" and len(parts) >= 5:
        return {
            "kind": "PP",
            "done": int(parts[1]),
            "total": int(parts[2]),
            "ms": float(parts[3]),
            "tok_s": float(parts[4]),
        }
    if tag == "T" and len(parts) >= 2:
        return {"kind": "T", "token_id": int(parts[1])}
    if tag in ("STAT", "DONE"):
        kv = {}
        for item in parts[1:]:
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k] = v
        return {"kind": tag, "fields": kv}
    if tag == "OK" and len(parts) >= 2:
        kv = {}
        for item in parts[2:]:
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k] = v
        return {"kind": "OK", "command": parts[1], "fields": kv}
    if tag == "LORA" and len(parts) >= 2:
        try:
            idx = int(parts[1])
        except ValueError:
            return {"kind": "UNKNOWN", "raw": stripped}
        kv = {}
        for item in parts[2:]:
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k] = v
        return {"kind": "LORA", "index": idx, "fields": kv}
    if tag == "ERR":
        return {"kind": "ERR", "message": stripped[3:].strip()}
    return {"kind": "UNKNOWN", "raw": stripped}


@dataclass
class MockMixServeSession:
    """Hardware-free mock of ``engine/src/mix/mix_serve.hpp`` wire protocol."""

    max_ctx: int = 196608
    kv_format: str = "k8v4"
    loras: List[LoraAdapterSpec] = field(default_factory=list)
    last_tokens: List[int] = field(default_factory=list)
    closed: bool = False

    def __post_init__(self) -> None:
        self.loras = list(self.loras)

    def startup_lines(self) -> List[str]:
        return [
            f"INFO engine=strata-mix-serve-0 arch=qwen4exp_mix1 backend=hip kv={self.kv_format} loras={len(self.loras)}",
            f"READY {self.max_ctx} stop",
        ]

    def handle_command(self, cmd: str) -> List[str]:
        stripped = cmd.strip()
        if not stripped:
            return []
        if stripped == "STOP":
            return ["DONE reason=stop"]
        if stripped == "QUIT":
            self.closed = True
            return []

        parts = stripped.split()
        if parts[0] == "LORA_LIST":
            if len(parts) != 1:
                return ["ERR LORA_LIST takes no arguments"]
            lines = [
                f"LORA {idx} scale={spec.scale:g} path={spec.path}"
                for idx, spec in enumerate(self.loras)
            ]
            lines.append(f"OK LORA_LIST count={len(self.loras)}")
            return lines

        if parts[0] == "LORA_SCALE":
            if len(parts) != 3:
                return ["ERR LORA_SCALE requires <idx> <scale>"]
            try:
                idx = int(parts[1])
            except ValueError:
                return [f"ERR invalid lora index: {parts[1]}"]
            if idx < 0 or idx >= len(self.loras):
                return [f"ERR lora index out of range: {idx} (count={len(self.loras)})"]
            try:
                scale = float(parts[2])
            except ValueError:
                return [f"ERR invalid lora scale: {parts[2]}"]
            if not math.isfinite(scale):
                return [f"ERR lora scale must be finite: {parts[2]}"]
            old = self.loras[idx]
            self.loras[idx] = LoraAdapterSpec(
                path=old.path,
                scale=scale,
                vram_mib=old.vram_mib,
            )
            return [f"OK LORA_SCALE idx={idx} scale={scale:g}"]

        if not stripped.startswith("GEN "):
            raise ValueError(f"Unsupported command: {stripped!r}")
        if len(parts) < 3:
            raise ValueError("GEN requires <max_new> and comma-separated token IDs.")
        max_new = int(parts[1])
        token_str = parts[-1]
        prompt_tokens = [int(t) for t in token_str.split(",") if t]
        params: Dict[str, str] = {}
        for item in parts[2:-1]:
            if "=" in item:
                k, v = item.split("=", 1)
                params[k] = v

        temperature = float(params.get("temperature", "0.0"))
        can_resume = (
            len(self.last_tokens) > 0
            and len(prompt_tokens) >= len(self.last_tokens)
            and prompt_tokens[: len(self.last_tokens)] == self.last_tokens
        )
        reused = len(self.last_tokens) if can_resume else 0
        to_prefill = len(prompt_tokens) - reused

        out: List[str] = []
        if reused > 0:
            out.append(f"RESUME {reused}")
        out.append(f"PP {to_prefill} {len(prompt_tokens)} 12.50 1800.0")

        gen_count = min(max_new, 4)
        generated: List[int] = [1001 + i for i in range(gen_count)]
        for tok in generated:
            out.append(f"T {tok}")

        mtp_mode = "rejection" if temperature > 0.0 else "greedy"
        out.append(f"STAT gen={gen_count} reused={reused} mtp_mode={mtp_mode}")
        out.append("DONE reason=eos")
        self.last_tokens = list(prompt_tokens) + generated
        return out


# Task-aware dynamic LoRA routing profiles (Track 7).
# Maps task intent -> per-adapter role target scale.
TASK_LORA_ROUTE_PROFILES: Dict[str, Dict[str, float]] = {
    "vision": {
        "japanese_fix": 1.0,
        "omp_v3": 0.6,
        "antislop_v2": 0.7,
        "swiftfly": 0.5,
        "stem_rft_v4": 0.0,
        "cot_compress": 0.3,
        "pi_lora": 0.0,
        "uncensored": 0.0,
        "heretic_v3": 0.5,
        "cyber_uncensored": 0.0,
    },
    "coding": {
        "japanese_fix": 1.0,
        "omp_v3": 0.7,
        "antislop_v2": 0.8,
        "swiftfly": 0.6,
        "stem_rft_v4": 0.5,
        "cot_compress": 0.5,
        "pi_lora": 0.8,
        "uncensored": 0.2,
        "heretic_v3": 0.0,
        "cyber_uncensored": 1.0,
    },
    "math_stem": {
        "japanese_fix": 1.0,
        "omp_v3": 0.7,
        "antislop_v2": 0.6,
        "swiftfly": 0.7,
        "stem_rft_v4": 1.0,
        "cot_compress": 0.6,
        "pi_lora": 0.4,
        "uncensored": 0.0,
        "heretic_v3": 0.5,
        "cyber_uncensored": 0.0,
    },
    "japanese_chat": {
        "japanese_fix": 1.0,
        "omp_v3": 0.8,
        "antislop_v2": 1.0,
        "swiftfly": 0.5,
        "stem_rft_v4": 0.2,
        "cot_compress": 0.4,
        "pi_lora": 0.0,
        "uncensored": 0.3,
        "heretic_v3": 1.0,
        "cyber_uncensored": 0.0,
    },
    "uncensored_creative": {
        "japanese_fix": 1.0,
        "omp_v3": 0.6,
        "antislop_v2": 1.0,
        "swiftfly": 0.4,
        "stem_rft_v4": 0.0,
        "cot_compress": 0.2,
        "pi_lora": 0.0,
        "uncensored": 1.0,
        "heretic_v3": 1.0,
        "cyber_uncensored": 0.0,
    },
    "fast_reasoning": {
        "japanese_fix": 1.0,
        "omp_v3": 0.7,
        "antislop_v2": 0.9,
        "swiftfly": 0.8,
        "stem_rft_v4": 0.6,
        "cot_compress": 1.0,
        "pi_lora": 0.3,
        "uncensored": 0.0,
        "heretic_v3": 0.8,
        "cyber_uncensored": 0.0,
    },
    "full_synergy": {
        "japanese_fix": 1.0,
        "omp_v3": 0.6,
        "antislop_v2": 1.0,
        "swiftfly": 0.5,
        "stem_rft_v4": 0.5,
        "cot_compress": 0.5,
        "pi_lora": 0.4,
        "uncensored": 0.35,
        "heretic_v3": 1.0,
        "cyber_uncensored": 0.0,
    },
}

_RE_CODE_FENCE = re.compile(r"```|\b(?:def|class|function|import|from|const|let|var|return|async|await|struct|impl|fn)\s+\w+")
_RE_STACKTRACE = re.compile(
    r"Traceback \(most recent call last\):|\b(?:TypeError|ValueError|KeyError|AttributeError|NullPointerException|SyntaxError|Segmentation fault)\b"
    r"|\bgit\s+(?:diff|commit|rebase|merge|checkout|status|log)\b|diff --git",
    re.IGNORECASE,
)
_RE_CODING_TERMS = re.compile(
    r"\b(?:python|typescript|javascript|rust|c\+\+|cmake|pytest|unittest|refactor|stacktrace|compile|debug|endpoint|regex|sql)\b",
    re.IGNORECASE,
)
_RE_MATH_LATEX = re.compile(
    r"\$\$|\\\[|\\(?:frac|sum|int|sqrt|partial|nabla|forall|exists|begin\{(?:equation|align))\b"
)
_RE_MATH_TERMS = re.compile(
    r"\b(?:prove that|theorems?|lemmas?|corollar(?:y|ies)|integrals?|derivatives?|eigenvalues?|eigenvectors?|matrix|matrices|differential equations?|calculus|thermodynamics|stoichiometry|quantum|polynomials?|quadratic|probability|modulo|inequalit(?:y|ies))\b",
    re.IGNORECASE,
)
_RE_FAST_REASONING = re.compile(
    r"\b(?:think step by step|step-by-step|concise|briefly|tl;dr|cot|compress|quick answer|fast reasoning)\b",
    re.IGNORECASE,
)
_RE_CREATIVE = re.compile(
    r"\b(?:write a story|short story|novel|roleplay|screenplay|creative writing|worldbuilding|uncensored|fiction|poem)\b",
    re.IGNORECASE,
)
_RE_JAPANESE_KANA = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
_RE_CJK = re.compile(r"[\u4E00-\u9FFF]")


def _identify_lora_role(path: str) -> Optional[str]:
    fname = os.path.basename(path).lower()
    if "heretic-v3" in fname or "heretic_v3" in fname:
        return "heretic_v3"
    if "cyber-lora" in fname or "cyber_lora" in fname:
        return "cyber_uncensored"
    if "repair-lora" in fname or "repair_lora" in fname:
        return "repair"
    if "japanese-fix" in fname or "japanese_fix" in fname or "heretic" in fname:
        return "japanese_fix"
    if "antislop" in fname or "anti-slop" in fname or "anti_slop" in fname:
        return "antislop_v2"
    if "omp-v3" in fname or "omp_v3" in fname:
        return "omp_v3"
    if "swiftfly" in fname:
        return "swiftfly"
    if "stem_rft" in fname or "stem-rft" in fname:
        return "stem_rft_v4"
    if "cot_compress" in fname or "cot-compress" in fname:
        return "cot_compress"
    if "pi-lora" in fname or "pi_lora" in fname:
        return "pi_lora"
    if "uncensored-lora" in fname or "uncensored_lora" in fname or "uncensored" in fname:
        return "uncensored"
    return None


def _extract_prompt_text_and_images(messages: object) -> Tuple[str, bool]:
    if messages is None:
        return "", False
    if isinstance(messages, str):
        return messages, False

    texts: List[str] = []
    found_image = False
    if isinstance(messages, Mapping):
        seq: Sequence[object] = [messages]
    elif isinstance(messages, Sequence):
        seq = messages
    else:
        return str(messages), False

    for msg in seq:
        if isinstance(msg, str):
            texts.append(msg)
            continue
        if not isinstance(msg, Mapping):
            continue
        if msg.get("images"):
            found_image = True
        content = msg.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, Sequence):
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                btype = str(block.get("type") or "").lower()
                if btype in ("image_url", "image", "input_image") or "image_url" in block:
                    found_image = True
                elif "text" in block and isinstance(block["text"], str):
                    texts.append(block["text"])
    return "\n".join(texts), found_image


def classify_prompt_task_intent(
    messages: object,
    has_images: bool = False,
) -> str:
    """Fast deterministic task-intent classifier for dynamic LoRA routing."""
    text, msg_has_images = _extract_prompt_text_and_images(messages)
    if has_images or msg_has_images:
        return "vision"

    if not text.strip():
        return "full_synergy"

    if _RE_CODE_FENCE.search(text) or _RE_STACKTRACE.search(text) or _RE_CODING_TERMS.search(text):
        return "coding"

    if _RE_MATH_LATEX.search(text) or _RE_MATH_TERMS.search(text):
        return "math_stem"

    if _RE_FAST_REASONING.search(text):
        return "fast_reasoning"

    if _RE_CREATIVE.search(text):
        return "uncensored_creative"

    if _RE_JAPANESE_KANA.search(text) or _RE_CJK.search(text):
        return "japanese_chat"

    return "full_synergy"


def compute_routed_lora_scales(
    loras: object,
    task_intent: str,
    custom_overrides: Optional[Mapping[object, float]] = None,
) -> List[Tuple[int, float]]:
    """Compute ``(index, target_scale)`` updates for a LoRA stack given ``task_intent``."""
    if task_intent not in TASK_LORA_ROUTE_PROFILES:
        valid = ", ".join(sorted(TASK_LORA_ROUTE_PROFILES))
        raise ValueError(f"Unknown task_intent {task_intent!r}. Valid intents: {valid}")

    specs = normalize_lora_specs(loras)
    profile = TASK_LORA_ROUTE_PROFILES[task_intent]
    updates: List[Tuple[int, float]] = []

    for idx, spec in enumerate(specs):
        role = _identify_lora_role(spec.path)
        target_scale = float(profile[role]) if (role is not None and role in profile) else float(spec.scale)

        if custom_overrides:
            bname = os.path.basename(spec.path)
            if idx in custom_overrides:
                target_scale = float(custom_overrides[idx])
            elif spec.path in custom_overrides:
                target_scale = float(custom_overrides[spec.path])
            elif bname in custom_overrides:
                target_scale = float(custom_overrides[bname])
            elif role is not None and role in custom_overrides:
                target_scale = float(custom_overrides[role])

        if not math.isfinite(target_scale) or target_scale < 0.0:
            raise ValueError(
                f"Routed scale must be finite and non-negative for {spec.path!r}: {target_scale!r}"
            )
        updates.append((idx, round(target_scale, 4)))

    return updates


_UNCENSORING_ADAPTER_MARKERS: Tuple[str, ...] = (
    "heretic-v2",
    "heretic-v3",
    "uncensored-lora",
    "cyber-lora",
    "abliterated",
)

_DOUBLE_UNCENSORING_RECOMMENDATION: str = (
    "Keep one primary uncensored adapter (e.g., heretic_v3 at 1.0) "
    "and disable or lower secondary uncensored adapters to <= 0.35."
)


def detect_double_uncensoring_conflict(loras: object) -> Dict[str, object]:
    """Detect >= 2 distinct uncensoring LoRAs active with scale > 0.5."""
    specs = normalize_lora_specs(loras)
    matched: List[str] = []
    seen_paths: set[str] = set()

    for spec in specs:
        if spec.scale <= 0.5:
            continue
        norm_path = spec.path.strip().lower()
        if norm_path in seen_paths:
            continue
        bname = os.path.basename(spec.path)
        fname_norm = bname.lower().replace("_", "-")
        if "repair-lora" in fname_norm:
            continue
        if any(marker in fname_norm for marker in _UNCENSORING_ADAPTER_MARKERS):
            seen_paths.add(norm_path)
            matched.append(bname)

    if len(matched) >= 2:
        return {
            "has_conflict": True,
            "adapters": matched,
            "warning": (
                f"Double-uncensoring conflict detected: {len(matched)} uncensoring adapters "
                f"active with scale > 0.5 ({', '.join(matched)}). Stacking multiple refusal-ablation "
                "adapters risks quality degradation and representation drift."
            ),
            "recommendation": _DOUBLE_UNCENSORING_RECOMMENDATION,
        }

    return {
        "has_conflict": False,
        "adapters": matched,
        "warning": "",
        "recommendation": "",
    }


def compute_lora_synergy_metrics(
    loras: object,
    os_profile: str = "win11-wddm",
) -> Dict[str, object]:
    """Compute LoRA stack engineering metrics: VRAM, Q8_0 savings, headroom, interference risk, and recommendations."""
    specs = normalize_lora_specs(loras)
    canonical_os = normalize_os_profile(os_profile)
    safe_cap = get_safe_cap_mib(canonical_os)

    lora_vram_mib = estimate_lora_vram_mib(specs)
    q8_0_vram_mib = round(lora_vram_mib * Q8_0_BYTES_RATIO, 2) if lora_vram_mib > 0.0 else 0.0
    q8_0_savings_mib = round(lora_vram_mib - q8_0_vram_mib, 2)
    q8_0_savings_pct = round((q8_0_savings_mib / lora_vram_mib) * 100.0, 2) if lora_vram_mib > 0.0 else 0.0

    active_specs = [sp for sp in specs if sp.scale > 0.0]
    active_count = len(active_specs)
    scale_sum = round(sum(abs(float(sp.scale)) for sp in active_specs), 4)

    base_resident = MIX_S_BASE_WEIGHTS_MIB + MIX_S_RUNTIME_FIXED_MIB + lora_vram_mib
    vram_headroom_mib = round(float(safe_cap) - base_resident, 2)
    fits_vram = vram_headroom_mib >= PEAK_VRAM_SAFETY_MARGIN_MIB

    uncensored_conflict = detect_double_uncensoring_conflict(specs)
    ja_fix_count = sum(1 for sp in active_specs if _identify_lora_role(sp.path) == "japanese_fix")
    has_heretic = any("heretic" in os.path.basename(sp.path).lower() for sp in active_specs)
    has_standalone_uncensored = any(_identify_lora_role(sp.path) == "uncensored" for sp in active_specs)

    if active_count <= 1:
        interference_risk = "none"
    elif (
        ja_fix_count > 1
        or bool(uncensored_conflict["has_conflict"])
        or (has_heretic and has_standalone_uncensored)
        or active_count >= 6
        or scale_sum > 4.0
    ):
        interference_risk = "high"
    elif active_count >= 4 or scale_sum > 2.5:
        interference_risk = "medium"
    else:
        interference_risk = "low"

    recommended_method = (
        "orthogonal"
        if (interference_risk in ("medium", "high") or active_count >= 3)
        else "linear"
    )
    recommended_out_dtype = (
        "q8_0"
        if (
            not fits_vram
            or lora_vram_mib >= 128.0
            or (lora_vram_mib > 0.0 and vram_headroom_mib < PEAK_VRAM_SAFETY_MARGIN_MIB + 512.0)
        )
        else "f16"
    )

    warnings: List[str] = []
    if not fits_vram:
        warnings.append(
            f"Estimated LoRA stack ({lora_vram_mib:.1f} MiB) exceeds safe VRAM headroom margin "
            f"({PEAK_VRAM_SAFETY_MARGIN_MIB:.0f} MiB) on {canonical_os}; use --out-dtype q8_0 "
            f"({q8_0_vram_mib:.1f} MiB) or reduce active adapters."
        )
    if ja_fix_count > 1:
        warnings.append(
            "Multiple Japanese-Fix LoRAs are active simultaneously; use either japanese_fix_lite "
            "(32 MiB) or Heretic Japanese-Fix (240 MiB), not both."
        )
    if uncensored_conflict["has_conflict"]:
        warnings.append(str(uncensored_conflict["warning"]))
    elif has_heretic and has_standalone_uncensored:
        warnings.append(
            "Heretic Japanese-Fix and standalone Uncensored LoRA overlap in refusal-ablation "
            "subspace; consider dropping the standalone uncensored adapter."
        )
    if interference_risk == "high" and not (
        ja_fix_count > 1
        or bool(uncensored_conflict["has_conflict"])
        or (has_heretic and has_standalone_uncensored)
    ):
        warnings.append(
            f"High cross-adapter interference risk ({active_count} active adapters, scale sum "
            f"{scale_sum:.2f}); merge with --method orthogonal or reduce adapter scales."
        )
    if recommended_out_dtype == "q8_0" and fits_vram:
        warnings.append(
            f"Q8_0 LoRA quantization recommended: saves {q8_0_savings_mib:.1f} MiB "
            f"({q8_0_savings_pct:.1f}%) VRAM ({lora_vram_mib:.1f} -> {q8_0_vram_mib:.1f} MiB)."
        )

    # Backward-compatible derived fields for existing callers/tests.
    fused_kernel_gain = (
        round(1.0 + 0.08 * (active_count - 1), 4)
        if active_count > 1
        else 1.0
    )

    if active_count == 0:
        synergy_index = 1.0
    else:
        mult = 1.0
        for sp in active_specs:
            mult *= 1.0 + 0.15 * min(max(float(sp.scale), 0.0), 1.5)
        mult *= 1.0 + 0.05 * max(0, active_count - 1)
        synergy_index = round(mult, 4)

    return {
        "lora_vram_mib": lora_vram_mib,
        "q8_0_vram_mib": q8_0_vram_mib,
        "q8_0_savings_mib": q8_0_savings_mib,
        "q8_0_savings_pct": q8_0_savings_pct,
        "vram_headroom_mib": vram_headroom_mib,
        "interference_risk": interference_risk,
        "recommended_method": recommended_method,
        "recommended_out_dtype": recommended_out_dtype,
        "fits_vram": fits_vram,
        "warnings": warnings,
        "uncensored_conflict": uncensored_conflict,
        "os_profile": canonical_os,
        "safe_cap_mib": safe_cap,
        "total_adapters": len(specs),
        "active_adapters": active_count,
        "vram_mib": lora_vram_mib,
        "fused_kernel_gain": fused_kernel_gain,
        "multiplicative_synergy_index": synergy_index,
        "fits_with_margin": fits_vram,
    }


def build_super_lora_cli_command(
    preset_id: str = "all_in_one_super_lora",
    method: str = "knots",
    out_dtype: str = "q8_0",
    svd_energy: float = 0.99,
    norm_cap_ratio: float = 1.35,
    sparse_layer_boost: float = 1.15,
    rank_budget_mib: Optional[float] = None,
    output_path: Optional[str] = None,
    q8_refine_iters: int = 2,
    prune_threshold: float = 1e-4,
) -> str:
    """Build the ``scripts/mix_lora_tool.py build-super-lora`` CLI command string."""
    pid = str(preset_id or "").strip()
    if pid not in LORA_ALPHA_STACK_PRESETS:
        valid = ", ".join(sorted(LORA_ALPHA_STACK_PRESETS))
        raise ValueError(f"Unknown preset_id {preset_id!r}. Valid presets: {valid}")

    merge_method = str(method or "").strip().lower()
    valid_methods = ("linear", "additive", "ties", "dare", "orthogonal", "knots")
    if merge_method not in valid_methods:
        raise ValueError(
            f"Unsupported merge method: {method!r} (expected one of {', '.join(valid_methods)})"
        )

    dtype = str(out_dtype or "").strip().lower()
    if dtype not in ("f16", "q8_0"):
        raise ValueError(
            f"Unsupported out_dtype: {out_dtype!r} (expected 'f16' or 'q8_0')"
        )

    energy = float(svd_energy)
    if not math.isfinite(energy) or energy <= 0.0 or energy > 1.0:
        raise ValueError(f"svd_energy must be finite in (0.0, 1.0]: {svd_energy!r}")

    norm_cap = float(norm_cap_ratio)
    if not math.isfinite(norm_cap) or norm_cap <= 0.0:
        raise ValueError(f"norm_cap_ratio must be finite and > 0.0: {norm_cap_ratio!r}")

    sparse_boost = float(sparse_layer_boost)
    if not math.isfinite(sparse_boost) or sparse_boost <= 0.0:
        raise ValueError(f"sparse_layer_boost must be finite and > 0.0: {sparse_layer_boost!r}")

    if isinstance(q8_refine_iters, bool) or not isinstance(q8_refine_iters, int) or q8_refine_iters < 0:
        raise ValueError(f"q8_refine_iters must be a non-negative integer: {q8_refine_iters!r}")

    prune_thresh = float(prune_threshold)
    if not math.isfinite(prune_thresh) or prune_thresh < 0.0:
        raise ValueError(f"prune_threshold must be finite and >= 0.0: {prune_threshold!r}")

    parts: List[str] = [
        "python3",
        "scripts/mix_lora_tool.py",
        "build-super-lora",
        "--preset",
        pid,
        "--method",
        merge_method,
        "--norm-cap-ratio",
        f"{norm_cap:g}",
        "--sparse-layer-boost",
        f"{sparse_boost:g}",
        "--svd-energy",
        f"{energy:g}",
        "--out-dtype",
        dtype,
    ]
    if dtype == "q8_0":
        parts.extend(["--q8-refine-iters", str(q8_refine_iters)])
    parts.extend(["--prune-threshold", f"{prune_thresh:g}"])
    if rank_budget_mib is not None:
        rank_budget = float(rank_budget_mib)
        if not math.isfinite(rank_budget) or rank_budget <= 0.0:
            raise ValueError(f"rank_budget_mib must be finite and > 0.0: {rank_budget_mib!r}")
        parts.extend(["--rank-budget-mib", f"{rank_budget:g}"])
    if output_path is not None:
        out_str = str(output_path).strip()
        if out_str:
            parts.extend(["-o", out_str])
    return " ".join(parts)


def build_verify_super_lora_cli_command(
    merged_path: str,
    os_profile: str = "ubuntu_2404_display",
) -> str:
    """Build the ``scripts/mix_lora_tool.py verify-super-lora`` CLI command string."""
    path_str = str(merged_path or "").strip()
    if not path_str:
        raise ValueError(f"merged_path must be a non-empty path: {merged_path!r}")

    profile = str(os_profile or "").strip()
    valid_profiles = set(OS_PROFILE_ALIASES.keys()) | set(OS_VRAM_CAPS_MIB.keys())
    if profile not in valid_profiles:
        valid_str = ", ".join(sorted(valid_profiles))
        raise ValueError(f"Unknown os_profile {os_profile!r}. Valid profiles: {valid_str}")

    return " ".join(
        [
            "python3",
            "scripts/mix_lora_tool.py",
            "verify-super-lora",
            path_str,
            "--os-profile",
            profile,
        ]
    )


def build_auto_tune_super_lora_cli_command(
    preset_id: str = "all_in_one_super_lora",
    os_profile: str = "ubuntu_2404_display",
) -> str:
    """Build the ``scripts/bench_mix_lora.py --auto-tune-super-lora`` CLI command string."""
    pid = str(preset_id or "").strip()
    if pid not in LORA_ALPHA_STACK_PRESETS:
        valid = ", ".join(sorted(LORA_ALPHA_STACK_PRESETS))
        raise ValueError(f"Unknown preset_id {preset_id!r}. Valid presets: {valid}")

    profile = str(os_profile or "").strip()
    valid_profiles = set(OS_PROFILE_ALIASES.keys()) | set(OS_VRAM_CAPS_MIB.keys())
    if profile not in valid_profiles:
        valid_str = ", ".join(sorted(valid_profiles))
        raise ValueError(f"Unknown os_profile {os_profile!r}. Valid profiles: {valid_str}")

    return " ".join(
        [
            "python3",
            "scripts/bench_mix_lora.py",
            "--auto-tune-super-lora",
            "--preset",
            pid,
            "--os-profile",
            profile,
        ]
    )
