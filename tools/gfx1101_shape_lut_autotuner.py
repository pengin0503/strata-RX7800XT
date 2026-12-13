#!/usr/bin/env python3
"""kernel-anvil 60-CU Shape JSON LUT Autotuner & Multi-Model OS VRAM Budget Planner.

Stdlib-only CLI and library for AMD Radeon RX 7800 XT (gfx1101, 60 CUs / 30 WGPs,
ROCm 10.2) MIX1 kernel launch parameter selection and dual-OS VRAM/RAM budget
verification.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "1.0.0"
GFX1101_ARCH = "gfx1101"
GFX1101_CU_COUNT = 60
GFX1101_WGP_COUNT = 30
ROCM_VERSION = "10.2"
ENV_LUT_PATH = "STRATA_GFX1101_SHAPE_LUT"

VALID_NWARPS = (2, 4, 8)
VALID_ROWS_PER_BLOCK = (1, 2, 4, 8)
VALID_SPLIT_K = (1, 2, 4)

DEFAULT_LAUNCH = {
    "nwarps": 4,
    "rows_per_block": 4,
    "split_k": 1,
    "waves_per_eu": 0,
}

MIB_PER_GIB = 1024.0
KV_K8V4_MIB_PER_1K = 7.68

SWIFT_DISPLAY_CAP_MIB = 15360
SWIFT_HEADLESS_CAP_MIB = 15872
SWIFT_VALID_CAP_MIBS = (SWIFT_DISPLAY_CAP_MIB, SWIFT_HEADLESS_CAP_MIB)
SWIFT_MALL_SAFE_CAP_MIB = 52
SWIFT_KLD_MAX = 0.006
SWIFT_NEEDLE_REQUIRED = 3

SWIFT_PRESENCE_ONLY_FLAGS = frozenset({
    "STRATA_RDNA_KQ_ALL",
    "STRATA_KV_MAIN_OFF",
    "STRATA_MOE_DECOUPLED_K1",
    "STRATA_MOE_DECOUPLED_K2",
})
SWIFT_FORBIDDEN_UNSET_FLAGS = frozenset({
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
    "STRATA_DRIVE_TEMP",
})

# Key Swift Qwen4 Heretic GEMV/projection shapes for 60-CU launch search
SWIFT_Q4LITE_TARGET_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("swift_lm_head_vocab95k", 95324, 2048),
    ("swift_mlp_gate_up", 8192, 2048),
    ("swift_attn_qkv", 4096, 2048),
    ("swift_expert_ffn", 2048, 2048),
)


# ---------------------------------------------------------------------------
# 1. 60-CU Wave Efficiency & Tail Effect Classifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TailEffectReport:
    grid_x: int
    split_k: int
    total_workgroups: int
    cu_count: int
    wg_per_cu: float
    full_waves: int
    remainder: int
    total_waves: int
    wave_efficiency: float
    is_tail_effect: bool
    classification: str
    target_workgroups: int
    recommended_rows_per_block: int | None
    recommended_split_k: int | None
    recommendations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["recommendations"] = list(self.recommendations)
        return data


def classify_60cu_tail_effect(
    grid_x: int,
    cu_count: int = GFX1101_CU_COUNT,
    rows_per_block: int = 4,
    split_k: int = 1,
) -> TailEffectReport:
    """Classify 60-CU wave efficiency and Tail Effect for a launch grid.

    Tail Effect rule (60-CU RX 7800 XT):
      - `total_wg % cu_count` in `1..20` AND `total_wg < 180` (3 waves) triggers
        a Tail Effect classification.
      - Recommends halving `rows_per_block` (if > 1) or using `split_k=2`
        (or bumping split_k) to lift workgroups toward `120` or `180` WG.
    """
    for _name, _val in (
        ("grid_x", grid_x),
        ("cu_count", cu_count),
        ("rows_per_block", rows_per_block),
        ("split_k", split_k),
    ):
        if isinstance(_val, bool) or not isinstance(_val, int) or _val <= 0:
            raise ValueError(f"{_name} must be positive, got {_val!r}")

    total_wg = grid_x * split_k
    wg_per_cu = round(total_wg / cu_count, 4)
    full_waves = total_wg // cu_count
    remainder = total_wg % cu_count
    total_waves = math.ceil(total_wg / cu_count)
    wave_efficiency = round(total_wg / (total_waves * cu_count), 4)

    tail_limit = 3 * cu_count  # 180 for 60 CUs
    is_tail_effect = (1 <= remainder <= 20) and (total_wg < tail_limit)

    if is_tail_effect:
        classification = "tail_effect"
    elif total_wg < cu_count:
        classification = "underfilled"
    elif remainder == 0 or wave_efficiency >= 0.85:
        classification = "balanced"
    else:
        classification = "moderate_imbalance"

    # Target nearest 120 or 180 WG milestone (2x or 3x CU count)
    two_waves = 2 * cu_count  # 120
    three_waves = 3 * cu_count  # 180
    if total_wg < two_waves:
        target_wg = two_waves
    elif total_wg < three_waves:
        target_wg = three_waves
    else:
        target_wg = total_waves * cu_count

    rec_rows: int | None = None
    rec_split_k: int | None = None
    recommendations: list[str] = []

    if is_tail_effect or classification == "underfilled":
        if rows_per_block > 1:
            rec_rows = max(1, rows_per_block // 2)
            recommendations.append(
                f"Halve rows_per_block ({rows_per_block} -> {rec_rows}) to double grid_x toward {two_waves}/{three_waves} WG"
            )
        next_split_k = 2 if split_k == 1 else min(4, split_k * 2)
        if next_split_k != split_k:
            rec_split_k = next_split_k
            recommendations.append(
                f"Set split_k={rec_split_k} (total {grid_x * rec_split_k} WG) to amortize 60-CU tail toward {two_waves}/{three_waves} WG"
            )

    return TailEffectReport(
        grid_x=grid_x,
        split_k=split_k,
        total_workgroups=total_wg,
        cu_count=cu_count,
        wg_per_cu=wg_per_cu,
        full_waves=full_waves,
        remainder=remainder,
        total_waves=total_waves,
        wave_efficiency=wave_efficiency,
        is_tail_effect=is_tail_effect,
        classification=classification,
        target_workgroups=target_wg,
        recommended_rows_per_block=rec_rows,
        recommended_split_k=rec_split_k,
        recommendations=tuple(recommendations),
    )


# ---------------------------------------------------------------------------
# 2. Candidate Search Space Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateConfig:
    nwarps: int
    rows_per_block: int
    split_k: int
    grid_x: int
    total_workgroups: int
    wg_per_cu: float
    wave_efficiency: float
    is_tail_effect: bool
    k_per_split: int
    heuristic_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_candidate_space(
    n: int,
    k: int,
    cu_count: int = GFX1101_CU_COUNT,
    nwarps_space: Sequence[int] = VALID_NWARPS,
    rows_per_block_space: Sequence[int] = VALID_ROWS_PER_BLOCK,
    split_k_space: Sequence[int] = VALID_SPLIT_K,
    filter_tail_effect: bool = False,
) -> list[CandidateConfig]:
    """Generate and rank kernel-anvil launch candidates for a matrix shape (N, K)."""
    if (
        isinstance(n, bool)
        or isinstance(k, bool)
        or not isinstance(n, int)
        or not isinstance(k, int)
        or n <= 0
        or k <= 0
    ):
        raise ValueError(f"Matrix dimensions must be positive, got n={n!r}, k={k!r}")
    if isinstance(cu_count, bool) or not isinstance(cu_count, int) or cu_count <= 0:
        raise ValueError(f"cu_count must be positive, got {cu_count!r}")

    candidates: list[CandidateConfig] = []
    for nwarps, rows_per_block, split_k in itertools.product(
        nwarps_space, rows_per_block_space, split_k_space
    ):
        if (
            isinstance(nwarps, bool) or not isinstance(nwarps, int) or nwarps <= 0
            or isinstance(rows_per_block, bool) or not isinstance(rows_per_block, int) or rows_per_block <= 0
            or isinstance(split_k, bool) or not isinstance(split_k, int) or split_k <= 0
        ):
            raise ValueError(
                f"Candidate parameters must be positive integers, got "
                f"nwarps={nwarps!r}, rows_per_block={rows_per_block!r}, split_k={split_k!r}"
            )
        grid_x = math.ceil(n / rows_per_block)
        report = classify_60cu_tail_effect(
            grid_x=grid_x,
            cu_count=cu_count,
            rows_per_block=rows_per_block,
            split_k=split_k,
        )
        if filter_tail_effect and report.is_tail_effect:
            continue

        k_per_split = k // split_k
        # Heuristic score favors high wave_efficiency, penalizes severe tail effect,
        # underfilled grids, excessive split_k reduction overhead, and tiny k_per_split.
        score = report.wave_efficiency
        if report.is_tail_effect:
            score -= 0.35
        if report.total_workgroups < cu_count:
            score -= 0.25
        if split_k > 1:
            score -= 0.03 * (split_k - 1)
        if k_per_split < 256:
            score -= 0.15
        if nwarps == 4:
            score += 0.02  # Balanced Wave32 occupancy sweet spot on RDNA3 WGP

        candidates.append(
            CandidateConfig(
                nwarps=nwarps,
                rows_per_block=rows_per_block,
                split_k=split_k,
                grid_x=grid_x,
                total_workgroups=report.total_workgroups,
                wg_per_cu=report.wg_per_cu,
                wave_efficiency=report.wave_efficiency,
                is_tail_effect=report.is_tail_effect,
                k_per_split=k_per_split,
                heuristic_score=round(score, 4),
            )
        )

    candidates.sort(
        key=lambda c: (
            not c.is_tail_effect,
            c.heuristic_score,
            c.wave_efficiency,
            -c.split_k,
        ),
        reverse=True,
    )
    return candidates


# ---------------------------------------------------------------------------
# 3. Runtime LUT Loader & Validator (STRATA_GFX1101_SHAPE_LUT)
# ---------------------------------------------------------------------------


@dataclass
class RuntimeLUTResult:
    loaded: bool
    used_fallback: bool
    fallback_reason: str | None
    source_path: str | None
    arch: str
    cu_count: int
    rocm_version: str
    model_signature: str
    defaults: dict[str, int]
    shapes: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def lookup_launch(
        self,
        op_name: str | None = None,
        n: int | None = None,
        k: int | None = None,
        m: int = 1,
    ) -> dict[str, int]:
        """Find best matching launch config or return safe defaults."""
        for entry in self.shapes:
            if op_name is not None and entry.get("op_name") != op_name:
                continue
            if n is not None and entry.get("n") != n:
                continue
            if k is not None and entry.get("k") != k:
                continue
            m_range = entry.get("m_range")
            if isinstance(m_range, list) and len(m_range) == 2:
                lo, hi = m_range
                if (
                    isinstance(lo, bool) or isinstance(hi, bool)
                    or not isinstance(lo, (int, float)) or not isinstance(hi, (int, float))
                    or not (math.isfinite(lo) and math.isfinite(hi))
                    or not (lo <= m <= hi)
                ):
                    continue
            launch = entry.get("launch")
            if isinstance(launch, dict) and all(
                k_req in launch for k_req in ("nwarps", "rows_per_block", "split_k")
            ):
                try:
                    return {
                        "nwarps": int(launch["nwarps"]),
                        "rows_per_block": int(launch["rows_per_block"]),
                        "split_k": int(launch["split_k"]),
                        "waves_per_eu": int(launch.get("waves_per_eu", 0)),
                    }
                except (TypeError, ValueError):
                    continue
        return dict(self.defaults)


def validate_lut_data(
    data: Any,
    expected_arch: str = GFX1101_ARCH,
    expected_cu_count: int = GFX1101_CU_COUNT,
) -> tuple[bool, list[str]]:
    """Validate a parsed gfx1101 Shape JSON LUT payload against schema v1.0.0."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return False, ["LUT root must be a JSON object"]

    required_top = (
        "schema_version",
        "arch",
        "cu_count",
        "rocm_version",
        "model_signature",
        "shapes",
    )
    for key in required_top:
        if key not in data:
            errors.append(f"Missing required top-level key: '{key}'")

    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version: expected '{SCHEMA_VERSION}', got '{data.get('schema_version')}'"
        )

    if data.get("arch") != expected_arch:
        errors.append(
            f"arch_mismatch: expected '{expected_arch}', got '{data.get('arch')}'"
        )

    cu_val = data.get("cu_count")
    if isinstance(cu_val, bool) or cu_val != expected_cu_count:
        errors.append(
            f"cu_count_mismatch: expected {expected_cu_count}, got {cu_val}"
        )

    shapes = data.get("shapes")
    if not isinstance(shapes, list) or len(shapes) == 0:
        errors.append("'shapes' must be a non-empty list")
    else:
        for idx, entry in enumerate(shapes):
            if not isinstance(entry, dict):
                errors.append(f"shapes[{idx}] must be an object")
                continue
            for req in ("shape_id", "op_name", "kernel_family", "n", "k", "launch"):
                if req not in entry:
                    errors.append(f"shapes[{idx}] missing '{req}'")
            n_val = entry.get("n")
            if "n" in entry and (isinstance(n_val, bool) or not isinstance(n_val, int) or n_val <= 0):
                errors.append(f"shapes[{idx}].n must be a positive integer")
            k_val = entry.get("k")
            if "k" in entry and (isinstance(k_val, bool) or not isinstance(k_val, int) or k_val <= 0):
                errors.append(f"shapes[{idx}].k must be a positive integer")
            if "m_range" in entry:
                m_range = entry.get("m_range")
                if (
                    not isinstance(m_range, list)
                    or len(m_range) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in m_range)
                    or m_range[0] > m_range[1]
                ):
                    errors.append(
                        f"shapes[{idx}].m_range must be a 2-int list [min, max] with min <= max, got {m_range!r}"
                    )
            launch = entry.get("launch")
            if isinstance(launch, dict):
                nwarps = launch.get("nwarps")
                rpb = launch.get("rows_per_block")
                split_k = launch.get("split_k")
                if isinstance(nwarps, bool) or nwarps not in VALID_NWARPS:
                    errors.append(
                        f"shapes[{idx}].launch.nwarps={nwarps} not in {VALID_NWARPS}"
                    )
                if isinstance(rpb, bool) or rpb not in VALID_ROWS_PER_BLOCK:
                    errors.append(
                        f"shapes[{idx}].launch.rows_per_block={rpb} not in {VALID_ROWS_PER_BLOCK}"
                    )
                if isinstance(split_k, bool) or split_k not in VALID_SPLIT_K:
                    errors.append(
                        f"shapes[{idx}].launch.split_k={split_k} not in {VALID_SPLIT_K}"
                    )
                if "waves_per_eu" in launch:
                    wpe = launch.get("waves_per_eu")
                    if isinstance(wpe, bool) or not isinstance(wpe, int) or wpe < 0:
                        errors.append(
                            f"shapes[{idx}].launch.waves_per_eu must be a non-negative integer, got {wpe!r}"
                        )
            else:
                errors.append(f"shapes[{idx}].launch must be an object")

    return len(errors) == 0, errors


def load_runtime_lut(
    lut_path: str | Path | None = None,
    expected_arch: str = GFX1101_ARCH,
    expected_cu_count: int = GFX1101_CU_COUNT,
    env: Mapping[str, str] | None = None,
) -> RuntimeLUTResult:
    """Load and validate a runtime LUT from path or STRATA_GFX1101_SHAPE_LUT.

    Safely falls back to default launch parameters if the env var is unset, the
    file is missing or unreadable, JSON is invalid, or arch/cu_count mismatches.
    """
    env_map = os.environ if env is None else env
    resolved_path: str | None = (
        str(lut_path) if lut_path is not None else env_map.get(ENV_LUT_PATH)
    )

    def _fallback(reason: str, errors: list[str] | None = None) -> RuntimeLUTResult:
        return RuntimeLUTResult(
            loaded=False,
            used_fallback=True,
            fallback_reason=reason,
            source_path=resolved_path,
            arch=expected_arch,
            cu_count=expected_cu_count,
            rocm_version=ROCM_VERSION,
            model_signature="default-fallback",
            defaults=dict(DEFAULT_LAUNCH),
            shapes=[],
            errors=errors or [reason],
        )

    if not resolved_path:
        return _fallback(f"env_unset: {ENV_LUT_PATH} is not set")

    path_obj = Path(resolved_path)
    if not path_obj.is_file():
        return _fallback(f"file_not_found: {resolved_path}")

    try:
        raw = path_obj.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return _fallback(f"parse_error: {exc}")

    is_valid, errors = validate_lut_data(
        data, expected_arch=expected_arch, expected_cu_count=expected_cu_count
    )
    if not is_valid:
        reason = errors[0] if errors else "schema_invalid"
        return _fallback(reason, errors=errors)

    defaults = dict(DEFAULT_LAUNCH)
    if isinstance(data.get("defaults"), dict):
        for key in DEFAULT_LAUNCH:
            if key in data["defaults"]:
                val = data["defaults"][key]
                if isinstance(val, bool) or not isinstance(val, int):
                    return _fallback(f"invalid_default: defaults.{key}={val!r}")
                defaults[key] = val

    return RuntimeLUTResult(
        loaded=True,
        used_fallback=False,
        fallback_reason=None,
        source_path=str(path_obj),
        arch=str(data["arch"]),
        cu_count=int(data["cu_count"]),
        rocm_version=str(data["rocm_version"]),
        model_signature=str(data["model_signature"]),
        defaults=defaults,
        shapes=list(data["shapes"]),
        errors=[],
    )


# ---------------------------------------------------------------------------
# 4. Multi-Model OS VRAM/RAM Budget Planner (MULTI_MODEL_BUDGET_MATRIX.md)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OSProfile:
    name: str
    vram_cap_mib: int
    vram_safe_mib: int
    ram_total_gib: float
    ram_os_reserve_gib: float
    notes: str

    @property
    def ram_usable_gib(self) -> float:
        return round(self.ram_total_gib - self.ram_os_reserve_gib, 3)

    @property
    def vram_safe_gib(self) -> float:
        return round(self.vram_safe_mib / MIB_PER_GIB, 3)


OS_PROFILES: dict[str, OSProfile] = {
    "ubuntu_2404_display": OSProfile(
        name="ubuntu_2404_display",
        vram_cap_mib=15360,
        vram_safe_mib=14848,
        ram_total_gib=32.0,
        ram_os_reserve_gib=3.5,
        notes="Ubuntu 24.04.5 LTS desktop display on dGPU (default baseline).",
    ),
    "ubuntu_2404_headless": OSProfile(
        name="ubuntu_2404_headless",
        vram_cap_mib=15872,
        vram_safe_mib=15360,
        ram_total_gib=32.0,
        ram_os_reserve_gib=3.0,
        notes="Ubuntu 24.04.5 LTS with display cable on motherboard iGPU (+512 MiB VRAM).",
    ),
    "windows_11_wddm": OSProfile(
        name="windows_11_wddm",
        vram_cap_mib=14848,
        vram_safe_mib=14336,
        ram_total_gib=32.0,
        ram_os_reserve_gib=6.0,
        notes="Windows 11 WDDM driver & compositor overhead cap.",
    ),
}


@dataclass(frozen=True)
class ModelBudgetPlan:
    os_profile: str
    model_class: str
    variant: str
    vram_safe_mib: int
    vram_weights_mib: float
    vram_kv_and_runtime_mib: float
    vram_total_used_mib: float
    vram_headroom_mib: float
    ram_weights_gib: float
    ram_usable_gib: float
    ram_headroom_gib: float
    placement: str
    zero_ssd_status: str
    spill_warning: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data


def plan_mix_s_budget(
    os_profile_name: str,
    vram_core_gib: float = 12.437,
    ram_ple_gib: float = 14.31,
    context_k: int = 128,
    runtime_scratch_mib: float = 512.0,
) -> ModelBudgetPlan:
    """Compute VRAM/RAM placement and 0-SSD status for Qwen4-35B-A3B-mix-s."""
    _require_finite_nonneg("vram_core_gib", vram_core_gib)
    _require_finite_nonneg("ram_ple_gib", ram_ple_gib)
    _require_finite_nonneg("context_k", context_k)
    _require_finite_nonneg("runtime_scratch_mib", runtime_scratch_mib)
    profile = _get_os_profile(os_profile_name)
    vram_weights_mib = round(vram_core_gib * MIB_PER_GIB, 2)
    kv_mib = round(context_k * KV_K8V4_MIB_PER_1K, 2)
    vram_overhead_mib = round(kv_mib + runtime_scratch_mib, 2)
    vram_total_mib = round(vram_weights_mib + vram_overhead_mib, 2)
    vram_headroom_mib = round(profile.vram_safe_mib - vram_total_mib, 2)

    ram_headroom_gib = round(profile.ram_usable_gib - ram_ple_gib, 3)

    warnings: list[str] = []
    spill_warning = False
    if vram_headroom_mib < 0:
        max_ctx_k = max(
            0,
            int(
                (profile.vram_safe_mib - vram_weights_mib - runtime_scratch_mib)
                // KV_K8V4_MIB_PER_1K
            ),
        )
        warnings.append(
            f"Context {context_k}K exceeds {profile.name} safe VRAM cap ({profile.vram_safe_mib} MiB); "
            f"reduce context to <= {max_ctx_k}K to avoid VRAM spill."
        )
        spill_warning = True

    if ram_headroom_gib >= 0 and vram_weights_mib <= profile.vram_safe_mib:
        zero_ssd_status = "0-SSD"
        placement = "100%_vram_core_plus_ram_ple"
    else:
        zero_ssd_status = "PRAGMATIC_RELAXATION"
        placement = "partial_offload_or_nvme"
        warnings.append("Insufficient RAM/VRAM headroom for strict 0-SSD policy.")

    return ModelBudgetPlan(
        os_profile=profile.name,
        model_class="mix-s",
        variant=f"qwen4-35b-a3b-mix-s ({vram_core_gib} GiB + {ram_ple_gib} GiB Q5_1 PLE, {context_k}K k8v4)",
        vram_safe_mib=profile.vram_safe_mib,
        vram_weights_mib=vram_weights_mib,
        vram_kv_and_runtime_mib=vram_overhead_mib,
        vram_total_used_mib=vram_total_mib,
        vram_headroom_mib=vram_headroom_mib,
        ram_weights_gib=round(ram_ple_gib, 3),
        ram_usable_gib=profile.ram_usable_gib,
        ram_headroom_gib=ram_headroom_gib,
        placement=placement,
        zero_ssd_status=zero_ssd_status,
        spill_warning=spill_warning,
        warnings=tuple(warnings),
    )


def plan_qwen4_flash_budget(
    os_profile_name: str,
    total_model_gib: float = 40.0,
    kv_and_runtime_mib: float = 1536.0,
) -> ModelBudgetPlan:
    """Compute hybrid VRAM+DDR5 RAM placement & 0-SSD status for future Qwen4-Flash MoE.

    Thresholds (MULTI_MODEL_BUDGET_MATRIX.md):
      - `total_model_gib <= 42.0 GiB`: fits hybrid VRAM + DDR5 RAM (`0-SSD`).
      - `total_model_gib > 44.0 GiB`: physically exceeds 16 GiB VRAM + 32 GB RAM ->
        `PRAGMATIC_RELAXATION` (NVMe streaming fallback allowed).
      - `42.0 < total_model_gib <= 44.0 GiB`: borderline; depends on OS RAM/VRAM reserve.
    """
    _require_finite_nonneg("total_model_gib", total_model_gib)
    _require_finite_nonneg("kv_and_runtime_mib", kv_and_runtime_mib)
    profile = _get_os_profile(os_profile_name)
    vram_avail_for_weights_mib = max(0.0, profile.vram_safe_mib - kv_and_runtime_mib)
    vram_avail_for_weights_gib = vram_avail_for_weights_mib / MIB_PER_GIB

    vram_weights_gib = min(total_model_gib, vram_avail_for_weights_gib)
    vram_weights_mib = round(vram_weights_gib * MIB_PER_GIB, 2)
    vram_total_mib = round(vram_weights_mib + kv_and_runtime_mib, 2)
    vram_headroom_mib = round(profile.vram_safe_mib - vram_total_mib, 2)

    ram_weights_gib = round(max(0.0, total_model_gib - vram_weights_gib), 3)
    ram_headroom_gib = round(profile.ram_usable_gib - ram_weights_gib, 3)

    warnings: list[str] = []
    if total_model_gib > 44.0:
        zero_ssd_status = "PRAGMATIC_RELAXATION"
        placement = "hybrid_vram_ddr5_plus_nvme_streaming"
        warnings.append(
            f"Qwen4-Flash {total_model_gib:.2f} GiB > 44.0 GiB ceiling: strict 0-SSD is physically "
            "impossible on 16 GiB VRAM + 32 GB DDR5 RAM; pragmatic NVMe relaxation required."
        )
    elif total_model_gib <= 42.0:
        zero_ssd_status = "0-SSD"
        placement = "hybrid_vram_ddr5_ram"
        if ram_headroom_gib < 0:
            warnings.append(
                f"Tight host RAM on {profile.name} (ram_headroom={ram_headroom_gib:.2f} GiB); "
                "close background apps or use Ubuntu headless for comfortable 0-SSD margin."
            )
    else:
        # Borderline 42.0..44.0 GiB window
        if ram_headroom_gib >= 0:
            zero_ssd_status = "0-SSD"
            placement = "hybrid_vram_ddr5_ram_tight"
            warnings.append(
                f"Borderline {total_model_gib:.2f} GiB MoE fits only with minimal OS background usage."
            )
        else:
            zero_ssd_status = "PRAGMATIC_RELAXATION"
            placement = "hybrid_vram_ddr5_plus_nvme_streaming"
            warnings.append(
                f"Borderline {total_model_gib:.2f} GiB MoE exceeds usable RAM on {profile.name}; "
                "pragmatic 0-SSD relaxation required."
            )

    return ModelBudgetPlan(
        os_profile=profile.name,
        model_class="qwen4_flash",
        variant=f"qwen4-flash-moe ({total_model_gib:.2f} GiB)",
        vram_safe_mib=profile.vram_safe_mib,
        vram_weights_mib=vram_weights_mib,
        vram_kv_and_runtime_mib=round(kv_and_runtime_mib, 2),
        vram_total_used_mib=vram_total_mib,
        vram_headroom_mib=vram_headroom_mib,
        ram_weights_gib=ram_weights_gib,
        ram_usable_gib=profile.ram_usable_gib,
        ram_headroom_gib=ram_headroom_gib,
        placement=placement,
        zero_ssd_status=zero_ssd_status,
        spill_warning=False,
        warnings=tuple(warnings),
    )


def plan_dense_27b_budget(
    os_profile_name: str,
    weights_gib: float = 12.2,
    quant_label: str = "IQ3_M (~3.4 bpw)",
    kv_and_runtime_mib: float = 1536.0,
) -> ModelBudgetPlan:
    """Compute VRAM placement & spill warnings for 27B Dense models.

    Rules (MULTI_MODEL_BUDGET_MATRIX.md):
      - `weights_gib <= 12.2 GiB` (~3.2-3.5 bpw): 100% VRAM resident across all 3 OS
        profiles (with KV + runtime headroom), `0-SSD`, no spill warning.
      - Larger quants (e.g., `Q4_K_M` ~16.0 GiB) exceed safe VRAM cap -> spills
        layers to DDR5 RAM (`spill_warning=True`), severely hurting dense tok/s.
    """
    _require_finite_nonneg("weights_gib", weights_gib)
    _require_finite_nonneg("kv_and_runtime_mib", kv_and_runtime_mib)
    profile = _get_os_profile(os_profile_name)
    weights_mib = round(weights_gib * MIB_PER_GIB, 2)
    vram_avail_for_weights_mib = max(0.0, profile.vram_safe_mib - kv_and_runtime_mib)

    warnings: list[str] = []
    if weights_gib <= 12.2 and weights_mib <= vram_avail_for_weights_mib:
        vram_weights_mib = weights_mib
        ram_weights_gib = 0.0
        vram_total_mib = round(vram_weights_mib + kv_and_runtime_mib, 2)
        vram_headroom_mib = round(profile.vram_safe_mib - vram_total_mib, 2)
        placement = "100%_vram"
        spill_warning = False
    else:
        vram_weights_mib = round(min(weights_mib, vram_avail_for_weights_mib), 2)
        spilled_mib = max(0.0, weights_mib - vram_weights_mib)
        ram_weights_gib = round(spilled_mib / MIB_PER_GIB, 3)
        vram_total_mib = round(vram_weights_mib + kv_and_runtime_mib, 2)
        vram_headroom_mib = round(profile.vram_safe_mib - vram_total_mib, 2)
        placement = "vram_with_ram_spill"
        spill_warning = True
        warnings.append(
            f"SPILL WARNING: 27B Dense {quant_label} ({weights_gib:.2f} GiB) exceeds 100% VRAM "
            f"envelope on {profile.name} ({profile.vram_safe_mib} MiB safe cap); "
            f"{ram_weights_gib:.2f} GiB spills to DDR5 RAM. Prefer <= 12.2 GiB (~3.2-3.5 bpw) quant."
        )

    ram_headroom_gib = round(profile.ram_usable_gib - ram_weights_gib, 3)
    zero_ssd_status = "0-SSD" if ram_headroom_gib >= 0 else "PRAGMATIC_RELAXATION"

    return ModelBudgetPlan(
        os_profile=profile.name,
        model_class="dense_27b",
        variant=f"27b-dense {quant_label} ({weights_gib:.2f} GiB)",
        vram_safe_mib=profile.vram_safe_mib,
        vram_weights_mib=vram_weights_mib,
        vram_kv_and_runtime_mib=round(kv_and_runtime_mib, 2),
        vram_total_used_mib=vram_total_mib,
        vram_headroom_mib=vram_headroom_mib,
        ram_weights_gib=ram_weights_gib,
        ram_usable_gib=profile.ram_usable_gib,
        ram_headroom_gib=ram_headroom_gib,
        placement=placement,
        zero_ssd_status=zero_ssd_status,
        spill_warning=spill_warning,
        warnings=tuple(warnings),
    )


def build_full_budget_matrix() -> list[ModelBudgetPlan]:
    """Generate the full 3 OS profiles x 3 model classes (+ oversized variants) matrix."""
    plans: list[ModelBudgetPlan] = []
    for os_name in ("ubuntu_2404_display", "ubuntu_2404_headless", "windows_11_wddm"):
        plans.append(plan_mix_s_budget(os_name))
        plans.append(plan_qwen4_flash_budget(os_name, total_model_gib=40.0))
        plans.append(plan_qwen4_flash_budget(os_name, total_model_gib=46.0))
        plans.append(plan_dense_27b_budget(os_name, weights_gib=12.2, quant_label="IQ3_M"))
        plans.append(plan_dense_27b_budget(os_name, weights_gib=16.0, quant_label="Q4_K_M"))
    return plans


def _require_finite_nonneg(name: str, value: float | int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    f = float(value)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return f


def _get_os_profile(name: str) -> OSProfile:
    if name not in OS_PROFILES:
        valid = ", ".join(sorted(OS_PROFILES))
        raise ValueError(f"Unknown OS profile '{name}'. Expected one of: {valid}")
    return OS_PROFILES[name]



# ---------------------------------------------------------------------------
# 4b. Swift Q4Lite Round-6 Hardware Autotuner Profile & Gate Evaluator
# ---------------------------------------------------------------------------


def _sanitize_swift_env(env: Mapping[str, Any]) -> dict[str, str]:
    """Normalize env map: strip forbidden unset flags and omit disabled presence-only flags."""
    cleaned: dict[str, str] = {}
    for k in sorted(env.keys()):
        v = env[k]
        if k in SWIFT_FORBIDDEN_UNSET_FLAGS or v is None:
            continue
        sv = str(v).strip()
        if k in SWIFT_PRESENCE_ONLY_FLAGS:
            if sv.lower() in ("", "0", "false", "off"):
                continue
            cleaned[k] = "1"
            continue
        cleaned[k] = sv
    cleaned["STRATA_HC_Q8"] = "0"
    cleaned["STRATA_KV_FP8"] = "0"
    return cleaned


def plan_swift_q4lite_budget(
    os_profile_name: str = "ubuntu_2404_display",
    *,
    vram_weights_gib: float = 14.47,
    ple_ram_cache_gib: float = 4.0,
    context_k: int = 32,
    mall_mib: int = SWIFT_MALL_SAFE_CAP_MIB,
    runtime_scratch_mib: float = 384.0,
) -> ModelBudgetPlan:
    """Compute VRAM/RAM placement and 0-SSD status for Swift Qwen4 Heretic IQ3_XXS + PLE-Q8_0 direct."""
    _require_finite_nonneg("vram_weights_gib", vram_weights_gib)
    _require_finite_nonneg("ple_ram_cache_gib", ple_ram_cache_gib)
    _require_finite_nonneg("context_k", context_k)
    _require_finite_nonneg("runtime_scratch_mib", runtime_scratch_mib)
    if isinstance(mall_mib, bool) or not isinstance(mall_mib, int) or not (0 <= mall_mib <= SWIFT_MALL_SAFE_CAP_MIB):
        raise ValueError(f"mall_mib must be an int in [0, {SWIFT_MALL_SAFE_CAP_MIB}], got {mall_mib!r}")
    profile = _get_os_profile(os_profile_name)
    if profile.vram_cap_mib not in SWIFT_VALID_CAP_MIBS:
        raise ValueError(
            f"Swift Q4Lite requires Ubuntu display (15360 MiB) or headless (15872 MiB) profile, got {profile.name} ({profile.vram_cap_mib} MiB)"
        )

    kv_mib = round(context_k * KV_K8V4_MIB_PER_1K, 2)
    vram_overhead_mib = round(kv_mib + runtime_scratch_mib, 2)
    avail_for_weights_mib = max(0.0, profile.vram_cap_mib - vram_overhead_mib)
    requested_weights_mib = round(vram_weights_gib * MIB_PER_GIB, 2)
    resident_weights_mib = round(min(requested_weights_mib, avail_for_weights_mib), 2)
    spilled_weights_gib = round(max(0.0, requested_weights_mib - resident_weights_mib) / MIB_PER_GIB, 3)

    vram_total_mib = round(resident_weights_mib + vram_overhead_mib, 2)
    vram_headroom_mib = round(profile.vram_cap_mib - vram_total_mib, 2)
    ram_weights_gib = round(ple_ram_cache_gib + spilled_weights_gib, 3)
    ram_headroom_gib = round(profile.ram_usable_gib - ram_weights_gib, 3)

    warnings: list[str] = []
    spill_warning = spilled_weights_gib > 0.0
    if spill_warning:
        warnings.append(
            f"Swift Q4Lite routed expert tail ({spilled_weights_gib:.3f} GiB) placed in DDR5 RAM to honor {profile.vram_cap_mib} MiB cap."
        )
    zero_ssd_status = "0-SSD" if (ram_headroom_gib >= 0.0 and vram_total_mib <= profile.vram_cap_mib) else "PRAGMATIC_RELAXATION"
    placement = "swift_q4lite_vram_plus_direct_ple" if not spill_warning else "swift_q4lite_hybrid_vram_ddr5_direct_ple"

    return ModelBudgetPlan(
        os_profile=profile.name,
        model_class="swift_q4lite",
        variant=f"swift-qwen4-heretic-iq3_xxs ({vram_weights_gib} GiB + PLE-Q8_0 direct, {context_k}K, MALL<={mall_mib} MiB)",
        vram_safe_mib=profile.vram_cap_mib,
        vram_weights_mib=resident_weights_mib,
        vram_kv_and_runtime_mib=vram_overhead_mib,
        vram_total_used_mib=vram_total_mib,
        vram_headroom_mib=vram_headroom_mib,
        ram_weights_gib=ram_weights_gib,
        ram_usable_gib=profile.ram_usable_gib,
        ram_headroom_gib=ram_headroom_gib,
        placement=placement,
        zero_ssd_status=zero_ssd_status,
        spill_warning=spill_warning,
        warnings=tuple(warnings),
    )


def evaluate_swift_round6_gates(
    candidate_env: Mapping[str, Any],
    metrics: Mapping[str, Any],
    *,
    vram_cap_mib: int = SWIFT_DISPLAY_CAP_MIB,
) -> tuple[bool, list[str]]:
    """Enforce hard Swift Q4Lite Round-6 quality, memory, MALL, and env invariants."""
    errors: list[str] = []
    if isinstance(vram_cap_mib, bool) or vram_cap_mib not in SWIFT_VALID_CAP_MIBS:
        errors.append(f"invalid_vram_cap_mib={vram_cap_mib!r}")

    for forbidden in sorted(SWIFT_FORBIDDEN_UNSET_FLAGS):
        val = candidate_env.get(forbidden)
        if val is not None and str(val).strip() != "":
            errors.append(f"forbidden_env_set:{forbidden}={val!r}")

    if str(candidate_env.get("STRATA_HC_Q8", "0")).strip() != "0":
        errors.append(f"STRATA_HC_Q8={candidate_env.get('STRATA_HC_Q8')!r} must be '0'")
    if str(candidate_env.get("STRATA_KV_FP8", "0")).strip() != "0":
        errors.append(f"STRATA_KV_FP8={candidate_env.get('STRATA_KV_FP8')!r} must be '0'")

    if "STRATA_HIP_SAFE_CAP_MIB" in candidate_env:
        try:
            env_cap = int(str(candidate_env["STRATA_HIP_SAFE_CAP_MIB"]))
            if env_cap not in SWIFT_VALID_CAP_MIBS or (vram_cap_mib in SWIFT_VALID_CAP_MIBS and env_cap > vram_cap_mib):
                errors.append(f"STRATA_HIP_SAFE_CAP_MIB={env_cap} violates cap {vram_cap_mib}")
        except ValueError:
            errors.append(f"invalid_STRATA_HIP_SAFE_CAP_MIB={candidate_env['STRATA_HIP_SAFE_CAP_MIB']!r}")

    for po_flag in sorted(SWIFT_PRESENCE_ONLY_FLAGS):
        if po_flag in candidate_env:
            raw = candidate_env[po_flag]
            if raw is None or str(raw).strip().lower() in ("", "0", "false", "off"):
                errors.append(f"presence_only_zero_pollution:{po_flag}={raw!r}")

    if "STRATA_L2_PF_MIB" in candidate_env:
        try:
            pf_mib = int(str(candidate_env["STRATA_L2_PF_MIB"]))
            if pf_mib < 0 or pf_mib > SWIFT_MALL_SAFE_CAP_MIB:
                errors.append(f"STRATA_L2_PF_MIB={pf_mib} exceeds {SWIFT_MALL_SAFE_CAP_MIB} MiB")
        except ValueError:
            errors.append(f"invalid_STRATA_L2_PF_MIB={candidate_env['STRATA_L2_PF_MIB']!r}")

    for key, val in sorted(metrics.items()):
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)) and not math.isfinite(float(val)):
            errors.append(f"non_finite_metric:{key}={val!r}")

    kld = metrics.get("kld")
    if isinstance(kld, bool) or not isinstance(kld, (int, float)) or not math.isfinite(float(kld)) or not (0.0 <= float(kld) <= SWIFT_KLD_MAX):
        errors.append(f"kld={kld!r} violates [0.0, {SWIFT_KLD_MAX}]")

    n_pass = metrics.get("needle_passed")
    n_tot = metrics.get("needle_total")
    if (
        isinstance(n_pass, bool) or isinstance(n_tot, bool)
        or not isinstance(n_pass, int) or not isinstance(n_tot, int)
        or n_pass != SWIFT_NEEDLE_REQUIRED or n_tot != SWIFT_NEEDLE_REQUIRED
    ):
        errors.append(f"needle={n_pass}/{n_tot} != {SWIFT_NEEDLE_REQUIRED}/{SWIFT_NEEDLE_REQUIRED}")

    swap_kib = metrics.get("swap_used_kib", 0)
    if isinstance(swap_kib, bool) or not isinstance(swap_kib, (int, float)) or not math.isfinite(float(swap_kib)) or float(swap_kib) != 0.0:
        errors.append(f"swap_used_kib={swap_kib!r} != 0")

    mall_mib = metrics.get("mall_mib", 0.0)
    if isinstance(mall_mib, bool) or not isinstance(mall_mib, (int, float)) or not math.isfinite(float(mall_mib)) or not (0.0 <= float(mall_mib) <= SWIFT_MALL_SAFE_CAP_MIB):
        errors.append(f"mall_mib={mall_mib!r} exceeds {SWIFT_MALL_SAFE_CAP_MIB}")

    vram_mib = metrics.get("vram_mib", 0.0)
    if isinstance(vram_mib, bool) or not isinstance(vram_mib, (int, float)) or not math.isfinite(float(vram_mib)) or float(vram_mib) < 0.0 or (vram_cap_mib in SWIFT_VALID_CAP_MIBS and float(vram_mib) > float(vram_cap_mib)):
        errors.append(f"vram_mib={vram_mib!r} exceeds vram_cap_mib={vram_cap_mib}")

    return len(errors) == 0, errors


def generate_swift_q4lite_search_profile(
    os_profile_name: str = "ubuntu_2404_display",
    *,
    mall_mib: int = SWIFT_MALL_SAFE_CAP_MIB,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Generate deterministic Swift Q4Lite Round-6 shape + dynamic env search profile."""
    budget = plan_swift_q4lite_budget(os_profile_name, mall_mib=mall_mib)
    cap_mib = budget.vram_safe_mib

    shape_candidates: dict[str, list[dict[str, Any]]] = {}
    for op_name, n_dim, k_dim in SWIFT_Q4LITE_TARGET_SHAPES:
        ranked = generate_candidate_space(n=n_dim, k=k_dim, cu_count=GFX1101_CU_COUNT, filter_tail_effect=False)
        shape_candidates[op_name] = [c.to_dict() for c in ranked[:3]]

    base_env: dict[str, Any] = {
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

    switch_arms: list[tuple[str, dict[str, str]]] = [
        (
            "r6_safe_baseline",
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
            "r6_hip_graph_lmhead_spin",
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
            "r6_tree_spec_kv_demotion_rotq4",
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

    env_candidates = []
    for arm_id, overrides in switch_arms:
        merged = dict(base_env)
        merged.update(overrides)
        env_candidates.append({
            "arm_id": arm_id,
            "env": _sanitize_swift_env(merged),
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "profile": "swift_q4lite_round6",
        "dry_run": bool(dry_run),
        "arch": GFX1101_ARCH,
        "cu_count": GFX1101_CU_COUNT,
        "rocm_version": ROCM_VERSION,
        "os_profile": os_profile_name,
        "vram_cap_mib": cap_mib,
        "mall_safe_cap_mib": SWIFT_MALL_SAFE_CAP_MIB,
        "gates": {
            "kld_max": SWIFT_KLD_MAX,
            "needle_required": f"{SWIFT_NEEDLE_REQUIRED}/{SWIFT_NEEDLE_REQUIRED}",
            "swap_used_kib": 0,
            "mall_max_mib": SWIFT_MALL_SAFE_CAP_MIB,
            "vram_cap_mib": cap_mib,
        },
        "budget": budget.to_dict(),
        "shape_candidates": shape_candidates,
        "env_candidates": env_candidates,
    }

# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gfx1101_shape_lut_autotuner",
        description="kernel-anvil 60-CU Shape LUT Autotuner & Multi-Model OS VRAM Budget Planner",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cls = sub.add_parser("classify", help="Classify 60-CU wave efficiency & Tail Effect")
    p_cls.add_argument("--grid-x", type=int, required=True)
    p_cls.add_argument("--rows-per-block", type=int, default=4)
    p_cls.add_argument("--split-k", type=int, default=1)
    p_cls.add_argument("--cu-count", type=int, default=GFX1101_CU_COUNT)

    p_cand = sub.add_parser("candidates", help="Generate ranked candidate search space")
    p_cand.add_argument("--n", type=int, required=True)
    p_cand.add_argument("--k", type=int, required=True)
    p_cand.add_argument("--filter-tail", action="store_true")
    p_cand.add_argument("--top", type=int, default=10)

    p_val = sub.add_parser("validate", help="Load & validate a Shape JSON LUT")
    p_val.add_argument("--lut", type=str, default=None, help="Path to LUT JSON (defaults to STRATA_GFX1101_SHAPE_LUT)")
    p_val.add_argument("--arch", type=str, default=GFX1101_ARCH)
    p_val.add_argument("--cu-count", type=int, default=GFX1101_CU_COUNT)

    p_bud = sub.add_parser("budget", help="Run Multi-Model OS VRAM/RAM Budget Planner")
    p_bud.add_argument(
        "--os",
        type=str,
        default="all",
        choices=["all", *OS_PROFILES.keys()],
    )

    p_sw = sub.add_parser("swift-search", help="Generate deterministic Swift Q4Lite Round-6 search profile")
    p_sw.add_argument(
        "--os",
        type=str,
        default="ubuntu_2404_display",
        choices=["ubuntu_2404_display", "ubuntu_2404_headless"],
    )
    p_sw.add_argument("--mall-mib", type=int, default=SWIFT_MALL_SAFE_CAP_MIB)
    p_sw.add_argument("--dry-run", action="store_true", default=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "classify":
        report = classify_60cu_tail_effect(
            grid_x=args.grid_x,
            cu_count=args.cu_count,
            rows_per_block=args.rows_per_block,
            split_k=args.split_k,
        )
        print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
        return 0

    if args.command == "candidates":
        cands = generate_candidate_space(
            n=args.n, k=args.k, filter_tail_effect=args.filter_tail
        )
        top_n = max(0, args.top)
        print(json.dumps([c.to_dict() for c in cands[:top_n]], indent=2, allow_nan=False))
        return 0

    if args.command == "validate":
        res = load_runtime_lut(
            lut_path=args.lut, expected_arch=args.arch, expected_cu_count=args.cu_count
        )
        print(json.dumps(asdict(res), indent=2, allow_nan=False))
        return 0 if res.loaded else 1

    if args.command == "budget":
        plans = build_full_budget_matrix()
        if args.os != "all":
            plans = [p for p in plans if p.os_profile == args.os]
        print(json.dumps([p.to_dict() for p in plans], indent=2, allow_nan=False))
        return 0

    if args.command == "swift-search":
        profile = generate_swift_q4lite_search_profile(
            os_profile_name=args.os,
            mall_mib=args.mall_mib,
            dry_run=args.dry_run,
        )
        print(json.dumps(profile, indent=2, sort_keys=True, allow_nan=False))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
