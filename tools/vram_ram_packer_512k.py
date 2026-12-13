#!/usr/bin/env python3
"""Strict 0-SSD 512K Context & Extreme VRAM/RAM Packer for RX 7800 XT (gfx1101).

Target platform:
  - GPU: AMD Radeon RX 7800 XT (gfx1101, 16 GB GDDR6, 14.50 GiB = 14,848 MiB hard WDDM cap)
  - CPU: AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512)
  - RAM: 32 GB DDR5 (32.00 GiB = 32,768 MiB, strict 0-SSD, 6.5-8.5+ GiB free RAM for multitasking)
  - Model: Qwen4-35B-A3B (40 MoE layers x 256 routed experts = 10,240 experts, 10 QSA KV layers, 30 GDN layers)

Standard library only.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Hardware & Qwen4-35B-A3B Architectural Constants
# ---------------------------------------------------------------------------
MIB_PER_GIB: float = 1024.0

GPU_ARCH: str = "gfx1101"
GPU_NAME: str = "AMD Radeon RX 7800 XT 16GB"
CPU_NAME: str = "AMD Ryzen 7 9700X"

DEFAULT_VRAM_CAP_GIB: float = 14.50
DEFAULT_VRAM_CAP_MIB: float = 14848.0  # 14.50 GiB hard WDDM ceiling
DEFAULT_TOTAL_RAM_GIB: float = 32.00
DEFAULT_TOTAL_RAM_MIB: float = 32768.0
DEFAULT_OS_BASELINE_RAM_GIB: float = 2.45  # Win11 25H2 + Adrenalin + Strata host base

# Optional heterogeneous secondary GPU presets (e.g. RTX 3060 12 GiB CUDA sm_86 alongside RX 7800 XT 16 GiB)
SECONDARY_GPU_PRESETS: dict[str, dict[str, Any]] = {
    "none": {"name": "None", "arch": "", "physical_vram_mib": 0.0, "safe_vram_cap_mib": 0.0},
    "rtx3060_12g": {
        "name": "NVIDIA GeForce RTX 3060 12GB",
        "arch": "sm_86",
        "physical_vram_mib": 12288.0,
        "safe_vram_cap_mib": 11264.0,
    },
}

NUM_MOE_LAYERS: int = 40
NUM_EXPERTS_PER_LAYER: int = 256
TOTAL_ROUTED_EXPERTS: int = NUM_MOE_LAYERS * NUM_EXPERTS_PER_LAYER  # 10,240

QWEN4_QSA_KV_LAYERS: int = 10
QWEN4_QSA_KV_HEADS: int = 2
QWEN4_QSA_HEAD_DIM: int = 256
QWEN4_NATIVE_ORIG_CTX: int = 1048576  # 1M native context (#8373)

# Optimization deltas (exact RX 7800 XT blueprint & PR #8281 / #8604 / #8282 constants)
STRIP_UNUSED_EMBD_SAVE_MIB: float = 1030.6   # PR #8281 (--strip-unused-embd)
Q6_Q8_PACKED_OVERHEAD_MIB: float = 793.6     # PACKED=0 recovers +793.6 MiB vs PACKED=1
NOSI_HOT_KV_MIB: float = 256.0               # 256 MiB GPU hot KV ring
ACTIVE_GDN_FP32_VRAM_MIB: float = 61.4       # 30 active GDN layers MUST stay FP32
STATETIER_INT8_CKPT_MIB: float = 16.4        # Resting INT8 GDN checkpoint per turn
GDN_FP32_CKPT_MIB: float = 62.81             # Resting FP32 GDN checkpoint per turn
DEFAULT_CHECKPOINTS: int = 32

FR_SPEC_48K_VRAM_MIB: float = 56.6           # 49,152 IDs (< 64 MiB MALL)
FR_SPEC_FULL_VRAM_MIB: float = 122.4         # 106,299 IDs (thrashes 64 MiB MALL)

WDDM_ANTI_SAWTOOTH_RESERVE_MIB: float = 512.0
HIP_RUNTIME_SCRATCH_BASE_MIB: float = 950.0  # HIP arena + compute workspace + activations
LEAN_SPARSE_INDEXER_BASE_MIB: float = 16.0
LEAN_SPARSE_INDEXER_MIB_PER_256K: float = 40.0  # ~56 @256K, ~96 @512K, ~176 @1M
DENSE_INDEXER_SCRATCH_EXTRA_MIB_PER_256K: float = 320.0  # extra VRAM when LeanSparse=OFF

# ---------------------------------------------------------------------------
# Specifications: Model Quantizations, PLE Quantizations, KV Formats, Profiles
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelQuantSpec:
    name: str
    total_model_gib: float
    trunk_with_unused_embd_mib: float
    expert_mib: float
    quality_score: float       # 0..100 (Gold KLD / benchmark retention)
    base_decode_toks: float    # Reference 256K/512K decode throughput anchor
    gguf_filename: str


@dataclass(frozen=True)
class PleQuantSpec:
    name: str
    ram_gib: float
    delta_kld: float
    quality_score: float       # 0..100
    ple_filename: str


@dataclass(frozen=True)
class KvFormatSpec:
    name: str
    cli_value: str
    k_eff_bits: float          # Effective bits per K element (incl. scale/metadata)
    v_eff_bits: float          # Effective bits per V element (incl. scale/metadata)
    host_meta_mib_per_256k: float
    delta_kld: float
    quality_score: float       # 0..100
    speed_factor: float        # Relative decode speed multiplier at 512K


@dataclass(frozen=True)
class MultitaskProfile:
    name: str
    description: str
    min_free_ram_gib: float
    max_ram_gib: float
    min_free_ram_mib: int
    conversation_cache_slots: int


MODEL_QUANTS: dict[str, ModelQuantSpec] = {
    "IQ3_XXS": ModelQuantSpec(
        name="IQ3_XXS",
        total_model_gib=13.07,
        trunk_with_unused_embd_mib=2894.28,
        expert_mib=10489.40 / TOTAL_ROUTED_EXPERTS,  # 1.024355 MiB/expert -> 13,383.68 MiB total
        quality_score=96.0,
        base_decode_toks=148.0,
        gguf_filename="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf",
    ),
    "IQ2_S": ModelQuantSpec(
        name="IQ2_S",
        total_model_gib=11.06,
        trunk_with_unused_embd_mib=2723.84,
        expert_mib=8601.60 / TOTAL_ROUTED_EXPERTS,   # 0.840000 MiB/expert -> 11,325.44 MiB total
        quality_score=86.0,
        base_decode_toks=168.0,
        gguf_filename="Qwen4-35B-A3B-GSQ-RCO-IQ2_S.gguf",
    ),
    "IQ4_XS": ModelQuantSpec(
        name="IQ4_XS",
        total_model_gib=19.11,
        trunk_with_unused_embd_mib=3184.64,
        expert_mib=16384.00 / TOTAL_ROUTED_EXPERTS,  # 1.600000 MiB/expert -> 19,568.64 MiB total
        quality_score=99.5,
        base_decode_toks=124.0,
        gguf_filename="Qwen4-35B-A3B-UD-IQ4_XS.gguf",
    ),
}

PLE_QUANTS: dict[str, PleQuantSpec] = {
    "Q5_1": PleQuantSpec(
        name="Q5_1",
        ram_gib=14.31,
        delta_kld=0.0006,
        quality_score=97.0,
        ple_filename="Qwen4-35B-A3B-engram-Q5_1.gguf",
    ),
    "Q4": PleQuantSpec(
        name="Q4",
        ram_gib=11.45,
        delta_kld=0.0018,
        quality_score=91.0,
        ple_filename="Qwen4-35B-A3B-engram-Q4_0.gguf",
    ),
    "Q8_0": PleQuantSpec(
        name="Q8_0",
        ram_gib=20.27,
        delta_kld=0.0001,
        quality_score=100.0,
        ple_filename="Qwen4-35B-A3B-engram-Q8_0.gguf",
    ),
}

KV_FORMATS: dict[str, KvFormatSpec] = {
    "k8v4": KvFormatSpec(
        name="k8v4",
        cli_value="k8v4",
        k_eff_bits=8.5,
        v_eff_bits=4.5,
        host_meta_mib_per_256k=153.6,
        delta_kld=0.0002,
        quality_score=99.0,
        speed_factor=0.97,
    ),
    "Block-GTQ 3.5b": KvFormatSpec(
        name="Block-GTQ 3.5b",
        cli_value="block-gtq-3.5b",
        k_eff_bits=3.75,  # RoPE 64d @ 5b + NoPE 192d @ 3b + scale metadata
        v_eff_bits=3.75,
        host_meta_mib_per_256k=76.8,
        delta_kld=0.0004,
        quality_score=97.5,
        speed_factor=1.00,
    ),
    "Octave 3-bit": KvFormatSpec(
        name="Octave 3-bit",
        cli_value="octave-3b",
        k_eff_bits=3.25,
        v_eff_bits=3.25,
        host_meta_mib_per_256k=64.0,
        delta_kld=0.0014,
        quality_score=90.0,
        speed_factor=0.98,
    ),
}

KV_FORMAT_ALIASES: dict[str, str] = {
    "k8v4": "k8v4",
    "block-gtq 3.5b": "Block-GTQ 3.5b",
    "block-gtq-3.5b": "Block-GTQ 3.5b",
    "block_gtq_3.5b": "Block-GTQ 3.5b",
    "blockgtq": "Block-GTQ 3.5b",
    "octave 3-bit": "Octave 3-bit",
    "octave-3-bit": "Octave 3-bit",
    "octave-3b": "Octave 3-bit",
    "octave_3bit": "Octave 3-bit",
    "octave": "Octave 3-bit",
}

MULTITASK_PROFILES: dict[str, MultitaskProfile] = {
    "multitask_light": MultitaskProfile(
        name="multitask_light",
        description="Light multitasking: >= 6.50 GiB free RAM (25.50 GiB Strata+OS ceiling, strict 0-SSD)",
        min_free_ram_gib=6.50,
        max_ram_gib=25.50,
        min_free_ram_mib=6656,
        conversation_cache_slots=2,
    ),
    "multitask_heavy": MultitaskProfile(
        name="multitask_heavy",
        description="Heavy multitasking (Browser + IDE + Mod build): >= 8.50 GiB free RAM (23.50 GiB ceiling, strict 0-SSD)",
        min_free_ram_gib=8.50,
        max_ram_gib=23.50,
        min_free_ram_mib=8704,
        conversation_cache_slots=1,
    ),
}

# Mandatory v0.2.29 UNSET guardrails (must NEVER appear in active env)
UNSET_ENV_V0229: tuple[str, ...] = (
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
    "STRATA_RDNA23_NO_PLE_MMAP",
    "STRATA_RDNA23_SPEC",
    "STRATA_DRIVE_TEMP",             # #7682 Win11 0xEF BSOD / 0-SSD guard
    "STRATA_MTP_COND_GRAPH",         # #8737 blocked on Win11 gfx1101 HIP
    "STRATA_MTP_DUAL_STREAM",        # #8737 blocked on Win11 gfx1101 HIP
    "STRATA_MTP_FAST_PROB_SAMPLE",   # #8737 blocked on Win11 gfx1101 HIP
    "STRATA_KV_FP8",                 # #8089 HIP FP8 KV hazard
)


# ---------------------------------------------------------------------------
# Configuration & Accounting Result Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PackingConfig:
    ctx_k: int
    model_quant: str
    ple_quant: str
    kv_format: str
    nosi: bool = True
    lean_sparse: bool = True
    statetier: bool = True
    strip_unused_embd: bool = True
    q6_q8_packed: bool = False  # False => PACKED=0 (+793.6 MiB recovery)
    fr_spec_48k: bool = True
    checkpoints: int = DEFAULT_CHECKPOINTS


@dataclass(frozen=True)
class VramBreakdown:
    trunk_mib: float
    strip_unused_embd_saved_mib: float
    q6_q8_packed_overhead_mib: float
    q6_q8_packed_recovered_mib: float
    active_gdn_fp32_mib: float
    kv_vram_mib: float
    lean_sparse_indexer_mib: float
    fr_spec_head_mib: float
    hip_scratch_mib: float
    wddm_reserve_mib: float
    non_expert_total_mib: float
    pinned_experts_mib: float
    total_vram_mib: float
    total_vram_gib: float
    vram_cap_mib: float
    vram_headroom_mib: float


@dataclass(frozen=True)
class RamBreakdown:
    os_baseline_mib: float
    ple_ram_mib: float
    kv_ram_mib: float
    kv_host_meta_mib: float
    gdn_checkpoints_mib: float
    cold_experts_ram_mib: float
    total_ram_mib: float
    total_ram_gib: float
    total_system_ram_gib: float
    free_ram_gib: float
    required_free_ram_gib: float
    ram_margin_gib: float


@dataclass(frozen=True)
class MoePinPlan:
    num_layers: int
    experts_per_layer: int
    total_experts: int
    pinned_slots: int
    cold_slots: int
    residency_pct: float
    layer_slots: tuple[int, ...]
    min_layer_slots: int
    max_layer_slots: int
    is_nonuniform: bool


@dataclass(frozen=True)
class PackingEvaluation:
    config: PackingConfig
    profile: str
    feasible: bool
    zero_ssd_ok: bool
    vram_ok: bool
    ram_ok: bool
    violations: tuple[str, ...]
    vram: VramBreakdown
    ram: RamBreakdown
    moe_pin: MoePinPlan
    estimated_decode_toks: float
    quality_score: float
    composite_score: float
    cli_args: tuple[str, ...]
    env_vars: dict[str, str]
    unset_env_vars: tuple[str, ...]
    preprocessing_notes: tuple[str, ...]


# ---------------------------------------------------------------------------
# Exact KV, MoE Pinning, and VRAM/RAM Accounting Math
# ---------------------------------------------------------------------------
def normalize_kv_format(name: str) -> str:
    """Resolve KV format aliases to canonical key in KV_FORMATS."""
    if name in KV_FORMATS:
        return name
    key = name.strip().lower()
    if key in KV_FORMAT_ALIASES:
        return KV_FORMAT_ALIASES[key]
    raise ValueError(f"Unsupported kv_format: {name!r}. Choose from {list(KV_FORMATS)}")


def _require_finite(name: str, value: float, *, min_value: float | None = None, strictly_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return fval


def parse_ctx_k(raw: str | int) -> int:
    """Parse context length into K tokens (accepts 512, '512K', or 524288)."""
    if isinstance(raw, bool):
        raise ValueError(f"Context size must be > 0, got {raw!r}")
    if isinstance(raw, int):
        val = raw
    else:
        s = str(raw).strip().lower()
        if s.endswith("k"):
            f = _require_finite("ctx", float(s[:-1]), strictly_positive=True)
            val = int(round(f))
        elif s.endswith("m"):
            f = _require_finite("ctx", float(s[:-1]), strictly_positive=True)
            val = int(round(f * 1024.0))
        else:
            val = int(s)
    if val >= 65536 and val % 1024 == 0:
        val = val // 1024
    if val <= 0:
        raise ValueError(f"Context size must be > 0, got {raw!r}")
    return val


def compute_full_kv_mib(ctx_k: int, kv_format: str) -> float:
    """Compute exact Qwen4-35B-A3B QSA KV cache footprint in MiB."""
    spec = KV_FORMATS[normalize_kv_format(kv_format)]
    tokens = float(ctx_k) * 1024.0
    elements_per_tok = float(QWEN4_QSA_KV_LAYERS * QWEN4_QSA_KV_HEADS * QWEN4_QSA_HEAD_DIM)
    bytes_per_tok = elements_per_tok * (spec.k_eff_bits + spec.v_eff_bits) / 8.0
    return (tokens * bytes_per_tok) / (1024.0 * 1024.0)


def default_qwen4_layer_weights(num_layers: int = NUM_MOE_LAYERS) -> list[float]:
    """Layer priority weights matching tools/strata_tune.py:
    - Layers 0..2: 1.35 (early token/PLE critical path)
    - QSA layers (i % 4 == 3): 0.90 (donor layers)
    - GDN layers (others): 1.00
    """
    return [1.35 if i <= 2 else (0.90 if i % 4 == 3 else 1.00) for i in range(num_layers)]


def default_zipf_expert_scores(
    num_layers: int = NUM_MOE_LAYERS,
    experts_per_layer: int = NUM_EXPERTS_PER_LAYER,
) -> list[list[float]]:
    """Deterministic Zipfian expert activation frequency priors per layer.

    Matches Qwen4-35B-A3B routed expert Zipf skew (slightly sharper in early/middle
    GDN layers and flatter in QSA layers) so concave-knapsack produces optimal
    nonuniform 40-layer pin allocation when VRAM cannot hold all 10,240 experts.
    """
    scores: list[list[float]] = []
    for layer_idx in range(num_layers):
        # Slightly varied Zipf exponent across layer bands
        if layer_idx <= 2:
            alpha = 0.88
        elif layer_idx % 4 == 3:
            alpha = 0.72
        elif layer_idx >= 34:
            alpha = 0.82
        else:
            alpha = 0.78
        row = [1.0 / ((rank + 1.0) ** alpha) for rank in range(experts_per_layer)]
        total = sum(row)
        scores.append([v / total for v in row])
    return scores


def allocate_nonuniform_moe_slots(
    total_slots: int,
    *,
    num_layers: int = NUM_MOE_LAYERS,
    experts_per_layer: int = NUM_EXPERTS_PER_LAYER,
    layer_weights: Sequence[float] | None = None,
    expert_scores: Sequence[Sequence[float]] | None = None,
    min_per_layer: int = 8,
) -> MoePinPlan:
    """Exact concave-knapsack 40-layer nonuniform MoE pin slot allocator."""
    if num_layers <= 0 or experts_per_layer <= 0:
        raise ValueError(f"num_layers and experts_per_layer must be > 0, got ({num_layers}, {experts_per_layer})")
    total_experts = num_layers * experts_per_layer
    clamped = max(0, min(int(total_slots), total_experts))

    if clamped == total_experts:
        layer_slots = tuple([experts_per_layer] * num_layers)
        return MoePinPlan(
            num_layers=num_layers,
            experts_per_layer=experts_per_layer,
            total_experts=total_experts,
            pinned_slots=total_experts,
            cold_slots=0,
            residency_pct=100.0,
            layer_slots=layer_slots,
            min_layer_slots=experts_per_layer,
            max_layer_slots=experts_per_layer,
            is_nonuniform=False,
        )

    if clamped == 0:
        layer_slots = tuple([0] * num_layers)
        return MoePinPlan(
            num_layers=num_layers,
            experts_per_layer=experts_per_layer,
            total_experts=total_experts,
            pinned_slots=0,
            cold_slots=total_experts,
            residency_pct=0.0,
            layer_slots=layer_slots,
            min_layer_slots=0,
            max_layer_slots=0,
            is_nonuniform=False,
        )

    weights = list(layer_weights) if layer_weights is not None else default_qwen4_layer_weights(num_layers)
    raw_scores = expert_scores if expert_scores is not None else default_zipf_expert_scores(num_layers, experts_per_layer)
    sorted_scores = [sorted((float(v) for v in row), reverse=True) for row in raw_scores]

    base_min = min(min_per_layer, clamped // num_layers, experts_per_layer)
    slots = [base_min for _ in range(num_layers)]
    remaining = clamped - sum(slots)

    heap: list[tuple[float, int]] = []
    for i in range(num_layers):
        if slots[i] < experts_per_layer:
            marginal = weights[i] * sorted_scores[i][slots[i]]
            heapq.heappush(heap, (-marginal, i))

    while remaining > 0 and heap:
        _, i = heapq.heappop(heap)
        slots[i] += 1
        remaining -= 1
        if slots[i] < experts_per_layer:
            marginal = weights[i] * sorted_scores[i][slots[i]]
            heapq.heappush(heap, (-marginal, i))

    layer_tuple = tuple(slots)
    pinned = sum(layer_tuple)
    cold = total_experts - pinned
    residency_pct = round(100.0 * pinned / total_experts, 2)
    return MoePinPlan(
        num_layers=num_layers,
        experts_per_layer=experts_per_layer,
        total_experts=total_experts,
        pinned_slots=pinned,
        cold_slots=cold,
        residency_pct=residency_pct,
        layer_slots=layer_tuple,
        min_layer_slots=min(layer_tuple),
        max_layer_slots=max(layer_tuple),
        is_nonuniform=(min(layer_tuple) != max(layer_tuple)),
    )


def build_v0229_env_vars(cfg: PackingConfig) -> dict[str, str]:
    """Generate v0.2.29 RX 7800 XT (gfx1101) Win11 WDDM 0-SSD compliant env vars."""
    kv_spec = KV_FORMATS[normalize_kv_format(cfg.kv_format)]
    env: dict[str, str] = {
        "HIP_VISIBLE_DEVICES": "0",
        "GPU_STREAMOPS_CP_WAIT": "1",
        "HSA_ENABLE_SDMA_GPU_POLL": "1",
        "PAL_ALWAYS_RESIDENT": "1",
        "HIP_FORCE_DEV_KERNARG": "1",
        "HSA_ENABLE_MWAITX": "0",
        "STRATA_HC_Q8": "0",                       # #8345 RDNA3 reasoning quality guard
        "STRATA_HIP_GRAPH": "0",                   # Trunk eager on gfx1101
        "STRATA_Q4_GRAPH": "0",                    # Q4 HIP Graph OFF on Win11 WDDM
        "STRATA_HIP_VMM": "0",                     # #8720/#8666 WDDM VMM guard
        "STRATA_VERIFY_ASYNC_LAUNCH": "0",         # ROCm/rocm-systems#17667
        "PAL_DISABLE_SDMA": "1",                   # #12571 16 GB/s CP-DMA path
        "STRATA_NO_QWEN4_MEMORY_GUARD": "1",       # #8676/#8413 avoid false guard trip
        "STRATA_PLE_RAM_NOPIN": "1",               # Strict 0-SSD PLE RAM mode
        "STRATA_GATEWAY_HEADERS_TIMEOUT_MS": "900000",  # #8711 512K prefill timeout guard
        "STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB": str(int(WDDM_ANTI_SAWTOOTH_RESERVE_MIB)),
        "STRATA_COLD_DYNAMIC_TOPK": "0",
        "STRATA_Q4_D_S8F": "0",                    # PR #8282 draft-vocab parity
        "STRATA_Q6_PACKED": "1" if cfg.q6_q8_packed else "0",
        "STRATA_Q8_PACKED": "1" if cfg.q6_q8_packed else "0",
        "STRATA_Q8_INPLACE": "0" if cfg.q6_q8_packed else "1",  # PR #8604 zero-VRAM Q8_0
        "STRATA_KV_FORMAT": kv_spec.cli_value,
        "STRATA_NOSI_HOT_KV_MIB": str(int(NOSI_HOT_KV_MIB)) if cfg.nosi else "0",
        "STRATA_LEAN_SPARSE": "1" if cfg.lean_sparse else "0",
        "STRATA_STATETIER_INT8": "1" if cfg.statetier else "0",
    }
    if cfg.model_quant == "IQ3_XXS":
        env["STRATA_SPEC_COST"] = "0"              # f21a30cd IQ3_XXS guard
    return env


def build_recommended_cli_args(
    cfg: PackingConfig,
    profile: MultitaskProfile,
    moe_pin: MoePinPlan,
    ram_margin_gib: float,
) -> tuple[str, ...]:
    """Generate strata_guard.py-compliant CLI launch arguments."""
    model_spec = MODEL_QUANTS[cfg.model_quant]
    ple_spec = PLE_QUANTS[cfg.ple_quant]
    kv_spec = KV_FORMATS[normalize_kv_format(cfg.kv_format)]

    ctx_tokens = int(cfg.ctx_k) * 1024
    # Size conversation cache conservatively inside remaining RAM headroom
    safe_conv_cache_mib = max(1024, min(4096, int(max(1.0, ram_margin_gib * 0.5) * 1024)))
    safe_conv_cache_mib = (safe_conv_cache_mib // 512) * 512 or 1024

    args: list[str] = [
        "--model", f"K:\\Strata\\models\\{model_spec.gguf_filename}",
        "--ple-gguf", f"K:\\Strata\\models\\{ple_spec.ple_filename}",
        "--host", "127.0.0.1",
        "--port", "8080",
        "--ctx-size", str(ctx_tokens),
    ]
    if ctx_tokens > 262144:
        args.extend(["--yarn-orig-ctx", str(QWEN4_NATIVE_ORIG_CTX)])  # Issue #8373

    args.extend([
        "--kv", kv_spec.cli_value,
        "--kv-resident", "16384" if cfg.nosi else str(ctx_tokens),
        "--ple-io", "ram",
        "--prompt-cache", "4",
        "--conversation-spill-mib", "0",
        "--conversation-cache-min-free-mib", str(profile.min_free_ram_mib),
        "--conversation-cache-mib", str(safe_conv_cache_mib),
        "--conversation-cache-slots", str(profile.conversation_cache_slots),
        "--conversation-cache-min-tokens", "2048",
        "--conversation-cache-rewind-keep", "4096",
        "--conversation-cache-swap-block-mib", "32",
        "--embed-host", "off",
        "--mtp-vocab", "0",
        "--mtp-conf", "0.30",
        "--spec", "6" if cfg.fr_spec_48k else "4",
        "--spec-min-p", "0.40",
    ])
    if cfg.fr_spec_48k:
        args.extend(["--mtp-draft-vocab", "K:\\Strata\\vocab\\draft_vocab_ja_code_48k.bin"])
    if moe_pin.cold_slots > 0:
        args.extend(["--moe-pin-slots", str(moe_pin.pinned_slots)])
    return tuple(args)


def evaluate_packing_config(
    cfg: PackingConfig,
    *,
    profile_name: str = "multitask_heavy",
    vram_cap_mib: float = DEFAULT_VRAM_CAP_MIB,
    total_ram_gib: float = DEFAULT_TOTAL_RAM_GIB,
    min_free_ram_gib_override: float | None = None,
    os_baseline_ram_gib: float = DEFAULT_OS_BASELINE_RAM_GIB,
    secondary_gpu_vram_mib: float = 0.0,
) -> PackingEvaluation:
    """Evaluate exact VRAM/RAM accounting, 40-layer MoE pin allocation, and feasibility."""
    if cfg.model_quant not in MODEL_QUANTS:
        raise ValueError(f"Unsupported model_quant: {cfg.model_quant!r}")
    if cfg.ple_quant not in PLE_QUANTS:
        raise ValueError(f"Unsupported ple_quant: {cfg.ple_quant!r}")
    kv_key = normalize_kv_format(cfg.kv_format)
    if profile_name not in MULTITASK_PROFILES:
        raise ValueError(f"Unsupported profile: {profile_name!r}")
    if cfg.ctx_k <= 0:
        raise ValueError(f"cfg.ctx_k must be > 0, got {cfg.ctx_k!r}")
    if cfg.checkpoints < 0:
        raise ValueError(f"cfg.checkpoints must be >= 0, got {cfg.checkpoints!r}")
    vram_cap_mib = _require_finite("vram_cap_mib", vram_cap_mib, strictly_positive=True)
    total_ram_gib = _require_finite("total_ram_gib", total_ram_gib, strictly_positive=True)
    os_baseline_ram_gib = _require_finite("os_baseline_ram_gib", os_baseline_ram_gib, min_value=0.0)
    secondary_gpu_vram_mib = _require_finite("secondary_gpu_vram_mib", secondary_gpu_vram_mib, min_value=0.0)
    if min_free_ram_gib_override is not None:
        min_free_ram_gib_override = _require_finite("min_free_ram_gib_override", min_free_ram_gib_override, min_value=0.0)
    effective_vram_cap_mib = vram_cap_mib + secondary_gpu_vram_mib

    model_spec = MODEL_QUANTS[cfg.model_quant]
    ple_spec = PLE_QUANTS[cfg.ple_quant]
    kv_spec = KV_FORMATS[kv_key]
    base_profile = MULTITASK_PROFILES[profile_name]

    req_free_gib = (
        float(min_free_ram_gib_override)
        if min_free_ram_gib_override is not None
        else base_profile.min_free_ram_gib
    )
    eff_profile = MultitaskProfile(
        name=base_profile.name,
        description=base_profile.description,
        min_free_ram_gib=req_free_gib,
        max_ram_gib=total_ram_gib - req_free_gib,
        min_free_ram_mib=max(6656, int(round(req_free_gib * MIB_PER_GIB))),
        conversation_cache_slots=base_profile.conversation_cache_slots,
    )

    # --- 1. VRAM non-expert accounting ---
    strip_saved = STRIP_UNUSED_EMBD_SAVE_MIB if cfg.strip_unused_embd else 0.0
    trunk_mib = model_spec.trunk_with_unused_embd_mib - strip_saved

    packed_overhead = Q6_Q8_PACKED_OVERHEAD_MIB if cfg.q6_q8_packed else 0.0
    packed_recovered = 0.0 if cfg.q6_q8_packed else Q6_Q8_PACKED_OVERHEAD_MIB

    full_kv_mib = compute_full_kv_mib(cfg.ctx_k, kv_key)
    if cfg.nosi:
        kv_vram_mib = min(NOSI_HOT_KV_MIB, full_kv_mib)
        kv_ram_mib = full_kv_mib
    else:
        kv_vram_mib = full_kv_mib
        kv_ram_mib = 0.0

    ctx_scale_256k = float(cfg.ctx_k) / 256.0
    if cfg.lean_sparse:
        indexer_vram_mib = LEAN_SPARSE_INDEXER_BASE_MIB + LEAN_SPARSE_INDEXER_MIB_PER_256K * ctx_scale_256k
        dense_scratch_extra_mib = 0.0
    else:
        indexer_vram_mib = LEAN_SPARSE_INDEXER_BASE_MIB + (LEAN_SPARSE_INDEXER_MIB_PER_256K * 2.0) * ctx_scale_256k
        dense_scratch_extra_mib = DENSE_INDEXER_SCRATCH_EXTRA_MIB_PER_256K * ctx_scale_256k

    fr_spec_head_mib = FR_SPEC_48K_VRAM_MIB if cfg.fr_spec_48k else FR_SPEC_FULL_VRAM_MIB
    hip_scratch_mib = HIP_RUNTIME_SCRATCH_BASE_MIB + dense_scratch_extra_mib

    non_expert_vram_mib = (
        trunk_mib
        + packed_overhead
        + ACTIVE_GDN_FP32_VRAM_MIB
        + kv_vram_mib
        + indexer_vram_mib
        + fr_spec_head_mib
        + hip_scratch_mib
        + WDDM_ANTI_SAWTOOTH_RESERVE_MIB
    )

    # --- 2. 40-layer nonuniform MoE pin allocation within VRAM cap ---
    avail_expert_vram_mib = max(0.0, effective_vram_cap_mib - non_expert_vram_mib)
    max_fit_slots = min(TOTAL_ROUTED_EXPERTS, int(math.floor(avail_expert_vram_mib / model_spec.expert_mib)))
    moe_pin = allocate_nonuniform_moe_slots(max_fit_slots)

    pinned_experts_mib = moe_pin.pinned_slots * model_spec.expert_mib
    total_vram_mib = non_expert_vram_mib + pinned_experts_mib
    total_vram_gib = total_vram_mib / MIB_PER_GIB
    vram_headroom_mib = effective_vram_cap_mib - total_vram_mib

    vram_bd = VramBreakdown(
        trunk_mib=round(trunk_mib, 2),
        strip_unused_embd_saved_mib=round(strip_saved, 2),
        q6_q8_packed_overhead_mib=round(packed_overhead, 2),
        q6_q8_packed_recovered_mib=round(packed_recovered, 2),
        active_gdn_fp32_mib=round(ACTIVE_GDN_FP32_VRAM_MIB, 2),
        kv_vram_mib=round(kv_vram_mib, 2),
        lean_sparse_indexer_mib=round(indexer_vram_mib, 2),
        fr_spec_head_mib=round(fr_spec_head_mib, 2),
        hip_scratch_mib=round(hip_scratch_mib, 2),
        wddm_reserve_mib=round(WDDM_ANTI_SAWTOOTH_RESERVE_MIB, 2),
        non_expert_total_mib=round(non_expert_vram_mib, 2),
        pinned_experts_mib=round(pinned_experts_mib, 2),
        total_vram_mib=round(total_vram_mib, 2),
        total_vram_gib=round(total_vram_gib, 4),
        vram_cap_mib=round(effective_vram_cap_mib, 2),
        vram_headroom_mib=round(vram_headroom_mib, 2),
    )

    # --- 3. Strict 0-SSD Host RAM accounting ---
    os_baseline_mib = os_baseline_ram_gib * MIB_PER_GIB
    ple_ram_mib = ple_spec.ram_gib * MIB_PER_GIB
    kv_host_meta_mib = kv_spec.host_meta_mib_per_256k * ctx_scale_256k if cfg.nosi else 0.0
    ckpt_unit_mib = STATETIER_INT8_CKPT_MIB if cfg.statetier else GDN_FP32_CKPT_MIB
    gdn_ckpts_mib = float(cfg.checkpoints) * ckpt_unit_mib
    cold_experts_ram_mib = moe_pin.cold_slots * model_spec.expert_mib

    total_ram_mib = (
        os_baseline_mib
        + ple_ram_mib
        + kv_ram_mib
        + kv_host_meta_mib
        + gdn_ckpts_mib
        + cold_experts_ram_mib
    )
    system_ram_gib = float(total_ram_gib)
    used_ram_gib = total_ram_mib / MIB_PER_GIB
    free_ram_gib = system_ram_gib - used_ram_gib
    ram_margin_gib = free_ram_gib - req_free_gib

    ram_bd = RamBreakdown(
        os_baseline_mib=round(os_baseline_mib, 2),
        ple_ram_mib=round(ple_ram_mib, 2),
        kv_ram_mib=round(kv_ram_mib, 2),
        kv_host_meta_mib=round(kv_host_meta_mib, 2),
        gdn_checkpoints_mib=round(gdn_ckpts_mib, 2),
        cold_experts_ram_mib=round(cold_experts_ram_mib, 2),
        total_ram_mib=round(total_ram_mib, 2),
        total_ram_gib=round(used_ram_gib, 4),
        total_system_ram_gib=round(system_ram_gib, 2),
        free_ram_gib=round(free_ram_gib, 4),
        required_free_ram_gib=round(req_free_gib, 2),
        ram_margin_gib=round(ram_margin_gib, 4),
    )

    # --- 4. Feasibility & Invariant Checks ---
    violations: list[str] = []
    vram_ok = total_vram_mib <= effective_vram_cap_mib + 1e-6 and non_expert_vram_mib <= effective_vram_cap_mib + 1e-6
    if not vram_ok:
        violations.append(
            f"VRAM {total_vram_mib:.2f} MiB ({total_vram_gib:.2f} GiB) exceeds cap {effective_vram_cap_mib:.2f} MiB"
        )
    if moe_pin.pinned_slots == 0:
        vram_ok = False
        violations.append("Zero MoE experts fit in VRAM after non-expert allocations")

    ram_ok = free_ram_gib >= req_free_gib - 1e-6
    if not ram_ok:
        violations.append(
            f"Free RAM {free_ram_gib:.2f} GiB < required {req_free_gib:.2f} GiB "
            f"(RAM used {used_ram_gib:.2f} GiB > {system_ram_gib - req_free_gib:.2f} GiB cap)"
        )

    zero_ssd_ok = ram_ok and used_ram_gib <= system_ram_gib - req_free_gib + 1e-6
    feasible = vram_ok and ram_ok and zero_ssd_ok

    # --- 5. Throughput & Composite Quality/Speed Scoring ---
    residency_ratio = moe_pin.pinned_slots / float(TOTAL_ROUTED_EXPERTS)
    # Zipf residency penalty: <90% VRAM residency incurs PCIe/CPU cold-expert traffic
    if residency_ratio >= 0.999:
        residency_speed = 1.00
    elif residency_ratio >= 0.90:
        residency_speed = 0.88 + 0.12 * ((residency_ratio - 0.90) / 0.10)
    else:
        residency_speed = max(0.32, 0.32 + 0.56 * (residency_ratio / 0.90))

    fr_spec_mult = 1.18 if cfg.fr_spec_48k else 1.00
    lean_sparse_mult = 1.06 if cfg.lean_sparse else 0.92
    ctx_penalty = 1.0 / (1.0 + 0.08 * max(0.0, ctx_scale_256k - 1.0))

    est_toks = (
        model_spec.base_decode_toks
        * kv_spec.speed_factor
        * residency_speed
        * fr_spec_mult
        * lean_sparse_mult
        * ctx_penalty
    )

    quality_score = (
        0.55 * model_spec.quality_score
        + 0.25 * ple_spec.quality_score
        + 0.20 * kv_spec.quality_score
    )

    # Composite score rewards Gold quality + high decode speed + 100% VRAM residency + comfortable RAM margin
    composite = (
        0.48 * quality_score
        + 0.34 * min(100.0, (est_toks / 180.0) * 100.0)
        + 0.12 * moe_pin.residency_pct
        + 0.06 * min(100.0, max(0.0, ram_margin_gib * 20.0))
    )

    env_vars = build_v0229_env_vars(cfg)
    if secondary_gpu_vram_mib > 0.0:
        env_vars["CUDA_VISIBLE_DEVICES"] = "0"
    cli_args = build_recommended_cli_args(cfg, eff_profile, moe_pin, max(0.0, ram_margin_gib))

    notes: list[str] = []
    if cfg.strip_unused_embd:
        notes.append(
            "Run `python terminal/tools/mtp_qwen4_rt.py --strip-unused-embd` (PR #8281) to reclaim 1,030.6 MiB VRAM."
        )
    if not cfg.q6_q8_packed:
        notes.append(
            "STRATA_Q6_PACKED=0 + STRATA_Q8_PACKED=0 + STRATA_Q8_INPLACE=1 (PR #8604) reclaims +793.6 MiB VRAM."
        )
    if cfg.fr_spec_48k:
        notes.append(
            "FR-Spec 48K (49,152 IDs, 56.6 MiB) stays resident inside RX 7800 XT 64 MiB MALL."
        )
    if cfg.statetier:
        notes.append(
            f"STATETIER INT8 keeps {cfg.checkpoints} resting GDN checkpoints in {gdn_ckpts_mib:.1f} MiB RAM while active 30 GDN layers remain FP32 (61.4 MiB VRAM)."
        )
    if secondary_gpu_vram_mib > 0.0:
        notes.append(
            f"Heterogeneous multi-GPU pool enabled (+{secondary_gpu_vram_mib:.0f} MiB secondary CUDA GPU, e.g. RTX 3060 12 GiB sm_86; "
            f"combined cap {effective_vram_cap_mib:.0f} MiB): use host-staged PCIe transfers (no direct AMD<->NVIDIA P2P)."
        )

    return PackingEvaluation(
        config=PackingConfig(
            ctx_k=cfg.ctx_k,
            model_quant=cfg.model_quant,
            ple_quant=cfg.ple_quant,
            kv_format=kv_key,
            nosi=cfg.nosi,
            lean_sparse=cfg.lean_sparse,
            statetier=cfg.statetier,
            strip_unused_embd=cfg.strip_unused_embd,
            q6_q8_packed=cfg.q6_q8_packed,
            fr_spec_48k=cfg.fr_spec_48k,
            checkpoints=cfg.checkpoints,
        ),
        profile=profile_name,
        feasible=feasible,
        zero_ssd_ok=zero_ssd_ok,
        vram_ok=vram_ok,
        ram_ok=ram_ok,
        violations=tuple(violations),
        vram=vram_bd,
        ram=ram_bd,
        moe_pin=moe_pin,
        estimated_decode_toks=round(est_toks, 2),
        quality_score=round(quality_score, 2),
        composite_score=round(composite, 2),
        cli_args=cli_args,
        env_vars=env_vars,
        unset_env_vars=UNSET_ENV_V0229,
        preprocessing_notes=tuple(notes),
    )


def optimize_packing(
    *,
    ctx_k: int = 512,
    profile_name: str = "multitask_heavy",
    vram_cap_mib: float = DEFAULT_VRAM_CAP_MIB,
    total_ram_gib: float = DEFAULT_TOTAL_RAM_GIB,
    min_free_ram_gib_override: float | None = None,
    model_quants: Sequence[str] | None = None,
    ple_quants: Sequence[str] | None = None,
    kv_formats: Sequence[str] | None = None,
    checkpoints: int = DEFAULT_CHECKPOINTS,
    top_k: int = 5,
    secondary_gpu_vram_mib: float = 0.0,
) -> dict[str, Any]:
    """Search Model x PLE x KV space under optimal RX 7800 XT packing flags and return best plan."""
    m_list = list(model_quants) if model_quants else list(MODEL_QUANTS.keys())
    p_list = list(ple_quants) if ple_quants else list(PLE_QUANTS.keys())
    k_list = [normalize_kv_format(k) for k in kv_formats] if kv_formats else list(KV_FORMATS.keys())

    all_evals: list[PackingEvaluation] = []
    for mq in m_list:
        for pq in p_list:
            for kv in k_list:
                cfg = PackingConfig(
                    ctx_k=ctx_k,
                    model_quant=mq,
                    ple_quant=pq,
                    kv_format=kv,
                    nosi=True,
                    lean_sparse=True,
                    statetier=True,
                    strip_unused_embd=True,
                    q6_q8_packed=False,
                    fr_spec_48k=True,
                    checkpoints=checkpoints,
                )
                ev = evaluate_packing_config(
                    cfg,
                    profile_name=profile_name,
                    vram_cap_mib=vram_cap_mib,
                    total_ram_gib=total_ram_gib,
                    min_free_ram_gib_override=min_free_ram_gib_override,
                    secondary_gpu_vram_mib=secondary_gpu_vram_mib,
                )
                all_evals.append(ev)

    feasible_evals = [e for e in all_evals if e.feasible]
    feasible_evals.sort(
        key=lambda e: (-e.composite_score, -e.quality_score, -e.estimated_decode_toks, e.ram.total_ram_mib)
    )
    infeasible_evals = [e for e in all_evals if not e.feasible]

    best = feasible_evals[0] if feasible_evals else None
    profile_obj = MULTITASK_PROFILES[profile_name]
    req_free = min_free_ram_gib_override if min_free_ram_gib_override is not None else profile_obj.min_free_ram_gib

    return {
        "ok": best is not None,
        "target_hardware": {
            "gpu": GPU_NAME,
            "arch": GPU_ARCH,
            "vram_cap_mib": round(float(vram_cap_mib), 2),
            "vram_cap_gib": round(float(vram_cap_mib) / MIB_PER_GIB, 2),
            "cpu": CPU_NAME,
            "total_ram_gib": round(float(total_ram_gib), 2),
            "strict_zero_ssd": True,
            **(
                {
                    "secondary_gpu_vram_mib": round(float(secondary_gpu_vram_mib), 2),
                    "combined_vram_cap_mib": round(float(vram_cap_mib) + float(secondary_gpu_vram_mib), 2),
                    "combined_vram_cap_gib": round((float(vram_cap_mib) + float(secondary_gpu_vram_mib)) / MIB_PER_GIB, 2),
                }
                if secondary_gpu_vram_mib > 0.0
                else {}
            ),
        },
        "request": {
            "ctx_k": ctx_k,
            "ctx_tokens": ctx_k * 1024,
            "profile": profile_name,
            "min_free_ram_gib": round(float(req_free), 2),
            "max_ram_gib": round(float(total_ram_gib) - float(req_free), 2),
            "checkpoints": checkpoints,
        },
        "summary": {
            "evaluated_candidates": len(all_evals),
            "feasible_candidates": len(feasible_evals),
            "rejected_candidates": len(infeasible_evals),
        },
        "recommended": _evaluation_to_dict(best) if best is not None else None,
        "alternatives": [_evaluation_to_dict(e) for e in feasible_evals[1 : max(1, top_k)]],
        "rejected_reasons": [
            {
                "model_quant": e.config.model_quant,
                "ple_quant": e.config.ple_quant,
                "kv_format": e.config.kv_format,
                "vram_gib": e.vram.total_vram_gib,
                "ram_gib": e.ram.total_ram_gib,
                "free_ram_gib": e.ram.free_ram_gib,
                "violations": list(e.violations),
            }
            for e in infeasible_evals
        ],
    }


def _evaluation_to_dict(ev: PackingEvaluation) -> dict[str, Any]:
    data = asdict(ev)
    data["moe_pin"]["layer_slots"] = list(ev.moe_pin.layer_slots)
    data["cli_args"] = list(ev.cli_args)
    data["cli_command"] = "strata.exe " + " ".join(ev.cli_args)
    data["unset_env_vars"] = list(ev.unset_env_vars)
    data["violations"] = list(ev.violations)
    data["preprocessing_notes"] = list(ev.preprocessing_notes)
    return data


def _format_human_summary(result: Mapping[str, Any]) -> str:
    req = result["request"]
    hw = result["target_hardware"]
    lines = [
        f"=== RX 7800 XT ({hw['arch']}) 512K VRAM/RAM Packer ===",
        f"Context: {req['ctx_k']}K ({req['ctx_tokens']:,} tok) | Profile: {req['profile']} "
        f"(Free RAM >= {req['min_free_ram_gib']:.2f} GiB, Cap <= {req['max_ram_gib']:.2f} GiB, 0-SSD)",
        f"Candidates: {result['summary']['feasible_candidates']}/{result['summary']['evaluated_candidates']} feasible",
    ]
    rec = result["recommended"]
    if rec is None:
        lines.append("RESULT: NO FEASIBLE CONFIGURATION FOUND.")
        for rej in result["rejected_reasons"][:5]:
            lines.append(
                f"  - {rej['model_quant']} + PLE {rej['ple_quant']} + {rej['kv_format']}: "
                + "; ".join(rej["violations"])
            )
        return "\n".join(lines)

    cfg = rec["config"]
    vram = rec["vram"]
    ram = rec["ram"]
    moe = rec["moe_pin"]
    lines.extend([
        "",
        f"Recommended: {cfg['model_quant']} + PLE {cfg['ple_quant']} + KV {cfg['kv_format']} "
        f"(Score {rec['composite_score']:.2f}, Est. {rec['estimated_decode_toks']:.1f} tok/s)",
        f"  VRAM: {vram['total_vram_mib']:.2f} MiB ({vram['total_vram_gib']:.2f} GiB) / "
        f"{vram['vram_cap_mib']:.0f} MiB (headroom {vram['vram_headroom_mib']:.2f} MiB)",
        f"  RAM : {ram['total_ram_gib']:.2f} GiB / {ram['total_system_ram_gib']:.2f} GiB "
        f"(free {ram['free_ram_gib']:.2f} GiB >= {ram['required_free_ram_gib']:.2f} GiB, 0-SSD PASS)",
        f"  MoE : {moe['pinned_slots']}/{moe['total_experts']} slots ({moe['residency_pct']:.2f}% VRAM), "
        f"layer range [{moe['min_layer_slots']}..{moe['max_layer_slots']}]",
        f"  CLI : {rec['cli_command']}",
    ])
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Strict 0-SSD 512K VRAM/RAM Packer for RX 7800 XT (gfx1101) + Ryzen 7 9700X + 32 GB DDR5"
    )
    p.add_argument("--ctx", default="512", help="Context size in K tokens (e.g. 256, 512, 1024, or 524288)")
    p.add_argument(
        "--profile",
        choices=sorted(MULTITASK_PROFILES.keys()),
        default="multitask_heavy",
        help="Concurrent multitasking RAM profile",
    )
    p.add_argument("--min-free-ram-gib", type=float, default=None, help="Optional override for minimum free RAM (GiB)")
    p.add_argument("--vram-cap-mib", type=float, default=DEFAULT_VRAM_CAP_MIB, help="Hard VRAM cap in MiB (default 14848)")
    p.add_argument(
        "--secondary-gpu-vram-mib",
        type=float,
        default=0.0,
        help="Optional secondary GPU safe VRAM cap in MiB (e.g. 11264 for RTX 3060 12 GiB CUDA sm_86)",
    )
    p.add_argument(
        "--secondary-gpu-preset",
        choices=sorted(SECONDARY_GPU_PRESETS.keys()),
        default="none",
        help="Optional secondary GPU preset (default: none; rtx3060_12g adds 11264 MiB safe CUDA cap)",
    )
    p.add_argument("--total-ram-gib", type=float, default=DEFAULT_TOTAL_RAM_GIB, help="Total physical RAM in GiB (default 32.0)")
    p.add_argument("--model-quant", choices=sorted(MODEL_QUANTS.keys()), default=None, help="Filter to a single model quant")
    p.add_argument("--ple-quant", choices=sorted(PLE_QUANTS.keys()), default=None, help="Filter to a single PLE quant")
    p.add_argument("--kv-format", default=None, help="Filter to a single KV format (k8v4, Block-GTQ 3.5b, Octave 3-bit)")
    p.add_argument("--checkpoints", type=int, default=DEFAULT_CHECKPOINTS, help="Resting GDN checkpoints in RAM (default 32)")
    p.add_argument("--top-k", type=int, default=5, help="Max feasible candidates to include in output")
    p.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

    secondary_mib = args.secondary_gpu_vram_mib
    if secondary_mib == 0.0 and args.secondary_gpu_preset != "none":
        secondary_mib = float(SECONDARY_GPU_PRESETS[args.secondary_gpu_preset]["safe_vram_cap_mib"])

    ctx_k = parse_ctx_k(args.ctx)
    result = optimize_packing(
        ctx_k=ctx_k,
        profile_name=args.profile,
        vram_cap_mib=args.vram_cap_mib,
        total_ram_gib=args.total_ram_gib,
        min_free_ram_gib_override=args.min_free_ram_gib,
        model_quants=[args.model_quant] if args.model_quant else None,
        ple_quants=[args.ple_quant] if args.ple_quant else None,
        kv_formats=[args.kv_format] if args.kv_format else None,
        checkpoints=args.checkpoints,
        top_k=args.top_k,
        secondary_gpu_vram_mib=secondary_mib,
    )

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(_format_human_summary(result))

    return 0 if result["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
