#!/usr/bin/env python3
"""Model-Agnostic 14.50 GiB VRAM / 25.50 GiB RAM 0-SSD Auto-Packer for RX 7800 XT.

Plans and estimates rooflines on AMD Radeon RX 7800 XT (gfx1101, 16 GiB GDDR6,
624 GB/s, 74.6 TFLOPS FP16 WMMA) + Ryzen 7 9700X (32 GiB DDR5-5600, 55 GB/s)
under strict 0-SSD caps (VRAM <= 14.50 GiB, RAM <= 25.50 GiB).

Supported model families: Qwen4-35B-A3B, Gemma 4 (26B A4B, 12B Unified, 31B Dense),
and configurable Gemma 5 MoE template (25B-45B total, 3B-4B active, 128K-1M ctx).
Standard library only; zero external dependencies.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import heapq
import json
import math
import re
import sys
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Hardware & Win11 WDDM 0-SSD Invariants
# ---------------------------------------------------------------------------
MIB_PER_GIB: float = 1024.0
GIB_TO_GB: float = (1024.0 ** 3) / 1e9  # 1.073741824

VRAM_HARD_CAP_GIB: float = 14.50
VRAM_HARD_CAP_MIB: float = VRAM_HARD_CAP_GIB * MIB_PER_GIB  # 14,848.0 MiB
TOTAL_SYSTEM_RAM_GIB: float = 32.00
RAM_HARD_CAP_GIB: float = 25.50
RAM_HARD_CAP_MIB: float = RAM_HARD_CAP_GIB * MIB_PER_GIB  # 26,112.0 MiB
DEFAULT_OS_BASELINE_RAM_GIB: float = 2.45

VRAM_PEAK_BW_GBS: float = 624.0
VRAM_SUSTAINED_EFFICIENCY: float = 0.82
RAM_DDR5_BW_GBS: float = 55.0
WMMA_PEAK_TFLOPS: float = 74.6
WMMA_SUSTAINED_EFFICIENCY: float = 0.90

WDDM_ANTI_SAWTOOTH_RESERVE_MIB: float = 512.0
NOSI_HOT_KV_MIB: float = 256.0
STRIP_UNUSED_EMBD_SAVE_MIB: float = 1030.6
Q6_Q8_PACKED_OVERHEAD_MIB: float = 793.6
ACTIVE_GDN_FP32_VRAM_MIB: float = 61.4
STATETIER_INT8_CKPT_MIB: float = 16.4
GDN_FP32_CKPT_MIB: float = 62.81
FR_SPEC_48K_VRAM_MIB: float = 56.6
FR_SPEC_FULL_VRAM_MIB: float = 122.4
LEAN_SPARSE_INDEXER_BASE_MIB: float = 16.0
LEAN_SPARSE_INDEXER_MIB_PER_256K: float = 40.0
DEFAULT_CHECKPOINTS: int = 32

UNSET_ENV_GUARDRAILS: tuple[str, ...] = (
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
    "STRATA_RDNA23_NO_PLE_MMAP",
    "STRATA_RDNA23_SPEC",
    "STRATA_DRIVE_TEMP",
    "STRATA_MTP_COND_GRAPH",
    "STRATA_MTP_DUAL_STREAM",
    "STRATA_MTP_FAST_PROB_SAMPLE",
    "STRATA_KV_FP8",
)

_RE_BPW = re.compile(r"(\d+(?:\.\d+)?)\s*BPW")
_QUANT_BPW_TABLE: tuple[tuple[str, float], ...] = (
    ("BF16", 16.0), ("F16", 16.0), ("FP16", 16.0), ("F32", 32.0), ("FP32", 32.0),
    ("FP8", 8.5), ("Q8_0", 8.5), ("Q8_K", 8.5), ("INT8", 8.5),
    ("Q6_K", 6.56), ("Q5_K_M", 5.68), ("Q5_K_S", 5.54), ("Q5_K", 5.60), ("Q5_0", 5.50),
    ("MXFP4", 4.25), ("NVFP4", 4.25), ("Q4_K_M", 4.85), ("Q4_K_S", 4.58), ("Q4_K", 4.70),
    ("Q4_0", 4.50), ("IQ4_NL", 4.50), ("IQ4_XS", 4.25),
    ("Q3_K_L", 4.27), ("Q3_K_M", 3.91), ("Q3_K_S", 3.50), ("Q3_K", 3.80),
    ("IQ3_M", 3.66), ("IQ3_S", 3.44), ("IQ3_XS", 3.30), ("IQ3_XXS", 3.06),
    ("Q2_K", 3.00), ("IQ2_M", 2.70), ("IQ2_S", 2.50), ("IQ2_XS", 2.31), ("IQ2_XXS", 2.06),
    ("TQ2_0", 2.06), ("IQ1_M", 1.75), ("IQ1_S", 1.56), ("TQ1_0", 1.69),
)


@dataclass(frozen=True)
class HardwareBudget:
    gpu_name: str = "AMD Radeon RX 7800 XT 16GB"
    gpu_arch: str = "gfx1101"
    cpu_name: str = "AMD Ryzen 7 9700X"
    vram_cap_gib: float = VRAM_HARD_CAP_GIB
    ram_cap_gib: float = RAM_HARD_CAP_GIB
    total_system_ram_gib: float = TOTAL_SYSTEM_RAM_GIB
    os_baseline_ram_gib: float = DEFAULT_OS_BASELINE_RAM_GIB
    vram_peak_bw_gbs: float = VRAM_PEAK_BW_GBS
    vram_sustained_eff: float = VRAM_SUSTAINED_EFFICIENCY
    ram_bw_gbs: float = RAM_DDR5_BW_GBS
    wmma_peak_tflops: float = WMMA_PEAK_TFLOPS
    wmma_sustained_eff: float = WMMA_SUSTAINED_EFFICIENCY

    @property
    def vram_cap_mib(self) -> float:
        return self.vram_cap_gib * MIB_PER_GIB

    @property
    def ram_cap_mib(self) -> float:
        return self.ram_cap_gib * MIB_PER_GIB

    @property
    def vram_sustained_bw_gbs(self) -> float:
        return self.vram_peak_bw_gbs * self.vram_sustained_eff

    @property
    def wmma_sustained_tflops(self) -> float:
        return self.wmma_peak_tflops * self.wmma_sustained_eff

    @property
    def ridge_point_flops_per_byte(self) -> float:
        if self.vram_peak_bw_gbs <= 0.0:
            raise ValueError("vram_peak_bw_gbs must be > 0")
        return (self.wmma_peak_tflops * 1e3) / self.vram_peak_bw_gbs


DEFAULT_HW = HardwareBudget()


@dataclass(frozen=True)
class KvFormatSpec:
    name: str
    cli_value: str
    k_eff_bits: float
    v_eff_bits: float
    host_meta_mib_per_256k: float
    quality_score: float


KV_FORMATS: dict[str, KvFormatSpec] = {
    "fp16": KvFormatSpec("fp16", "f16", 16.0, 16.0, 256.0, 100.0),
    "q8_0": KvFormatSpec("q8_0", "q8_0", 8.5, 8.5, 192.0, 99.5),
    "k8v4": KvFormatSpec("k8v4", "k8v4", 8.5, 4.5, 153.6, 99.0),
    "q4_0": KvFormatSpec("q4_0", "q4_0", 4.5, 4.5, 96.0, 95.5),
    "block_gtq_3.5b": KvFormatSpec("block_gtq_3.5b", "block-gtq-3.5b", 3.75, 3.75, 76.8, 97.5),
    "octave_3b": KvFormatSpec("octave_3b", "octave-3b", 3.25, 3.25, 64.0, 90.0),
}

KV_ALIASES: dict[str, str] = {
    "fp16": "fp16", "f16": "fp16", "q8_0": "q8_0", "q8": "q8_0", "k8v4": "k8v4",
    "q4_0": "q4_0", "q4": "q4_0", "block-gtq-3.5b": "block_gtq_3.5b",
    "block-gtq 3.5b": "block_gtq_3.5b", "block_gtq_3.5b": "block_gtq_3.5b",
    "octave-3b": "octave_3b", "octave 3-bit": "octave_3b", "octave_3b": "octave_3b",
}


def normalize_kv_format(kv_format: str) -> str:
    key = kv_format.strip().lower()
    if key in KV_ALIASES:
        return KV_ALIASES[key]
    if kv_format in KV_FORMATS:
        return kv_format
    raise ValueError(f"Unsupported KV format {kv_format!r}. Available: {sorted(KV_FORMATS)}")


@dataclass(frozen=True)
class QuantVariant:
    name: str
    weights_gib: float
    eff_bpw: float
    trunk_gib: float
    quality_score: float = 95.0
    supports_strip_embd: bool = False
    strip_embd_save_mib: float = 0.0
    is_iq2_or_sub3: bool = False
    is_fp8: bool = False


@dataclass(frozen=True)
class PleVariant:
    name: str
    bits_per_param: float
    ram_gib: float
    delta_kld: float
    quality_score: float


@dataclass(frozen=True)
class ModelArchSpec:
    key: str
    name: str
    family: str
    is_moe: bool
    total_params_b: float
    active_params_b: float
    n_layers: int
    hidden_dim: int
    native_ctx: int
    global_kv_layers: int
    global_kv_heads: int
    global_head_dim: int
    global_k_eq_v: bool = False
    swa_kv_layers: int = 0
    swa_kv_heads: int = 0
    swa_head_dim: int = 256
    swa_window: int = 0
    n_kv_shared: int = 0
    n_moe_layers: int = 0
    experts_per_layer: int = 0
    active_experts_per_tok: int = 0
    has_gdn: bool = False
    gdn_active_vram_mib: float = 0.0
    has_sparse_indexer: bool = False
    has_fr_spec_48k: bool = False
    runtime_scratch_mib: float = 850.0
    mtp_head_mib: float = 0.0
    ple_params_b: float = 0.0
    ple_min_bits: float = 2.10
    ple_variants: Mapping[str, PleVariant] = field(default_factory=dict)
    quants: Mapping[str, QuantVariant] = field(default_factory=dict)

    @property
    def total_routed_experts(self) -> int:
        return self.n_moe_layers * self.experts_per_layer if self.is_moe else 0


def _make_ple_variants(ple_params_b: float, *, exact_qwen4: bool = False) -> dict[str, PleVariant]:
    if ple_params_b <= 0.0:
        return {}
    if exact_qwen4:
        return {
            "Q4": PleVariant("Q4", 4.5, 11.45, 0.0018, 91.0),
            "Q5_1": PleVariant("Q5_1", 5.625, 14.31, 0.0006, 97.0),
            "Q8_0": PleVariant("Q8_0", 8.5, 20.27, 0.0001, 100.0),
        }
    scale = (ple_params_b * 1e9) / (8.0 * (1024.0 ** 3))
    return {
        "Q4": PleVariant("Q4", 4.5, round(4.5 * scale, 3), 0.0018, 91.0),
        "Q5_1": PleVariant("Q5_1", 5.625, round(5.625 * scale, 3), 0.0006, 97.0),
        "Q8_0": PleVariant("Q8_0", 8.5, round(8.5 * scale, 3), 0.0001, 100.0),
    }


def build_gemma5_moe_spec(
    *,
    total_params_b: float = 35.0,
    active_params_b: float = 3.5,
    n_layers: int = 40,
    experts_per_layer: int = 128,
    active_experts_per_tok: int = 8,
    kv_mode: str = "hybrid_swa",
    ple_params_b: float = 0.0,
    native_ctx: int = 1048576,
    hidden_dim: int = 3072,
    global_kv_heads: int = 2,
    global_head_dim: int = 512,
    global_k_eq_v: bool = True,
    swa_window: int = 1024,
    swa_kv_heads: int = 8,
    swa_head_dim: int = 256,
) -> ModelArchSpec:
    """Build a configurable future Gemma 5 MoE template spec."""
    if not (math.isfinite(total_params_b) and 25.0 <= total_params_b <= 45.0):
        raise ValueError(f"Gemma 5 MoE total_params_b must be in [25.0, 45.0], got {total_params_b}")
    if not (math.isfinite(active_params_b) and 3.0 <= active_params_b <= 4.0):
        raise ValueError(f"Gemma 5 MoE active_params_b must be in [3.0, 4.0], got {active_params_b}")
    if kv_mode not in ("hybrid_swa", "gqa"):
        raise ValueError(f"Gemma 5 MoE kv_mode must be 'hybrid_swa' or 'gqa', got {kv_mode!r}")
    if not (131072 <= native_ctx <= 1048576):
        raise ValueError(f"Gemma 5 MoE native_ctx must be in [131072, 1048576], got {native_ctx}")
    if not math.isfinite(ple_params_b) or ple_params_b < 0.0:
        raise ValueError(f"ple_params_b must be finite and >= 0.0, got {ple_params_b}")
    if n_layers < 8 or experts_per_layer < 8 or active_experts_per_tok < 1:
        raise ValueError("Invalid layer/expert geometry for Gemma 5 MoE template")

    if kv_mode == "hybrid_swa":
        global_layers = max(1, n_layers // 6)
        swa_layers, eff_k_eq_v = n_layers - global_layers, global_k_eq_v
    else:
        global_layers, swa_layers, eff_k_eq_v = n_layers, 0, False

    trunk_params_b = max(1.8, round(total_params_b * 0.12, 3))
    expert_params_b = max(1.0, total_params_b - trunk_params_b)
    gib_scale = 1e9 / (8.0 * (1024.0 ** 3))

    def _quant(name: str, bpw: float, trunk_bpw: float, quality: float, sub3: bool = False, fp8: bool = False) -> QuantVariant:
        trunk_gib = round(trunk_params_b * trunk_bpw * gib_scale, 3)
        experts_gib = round(expert_params_b * bpw * gib_scale, 3)
        return QuantVariant(name, round(trunk_gib + experts_gib, 3), bpw, trunk_gib, quality, is_iq2_or_sub3=sub3, is_fp8=fp8)

    quants = {
        "Compact": _quant("Compact", 2.35, 4.5, 84.0, sub3=True),
        "IQ2_S": _quant("IQ2_S", 2.65, 4.5, 87.0, sub3=True),
        "IQ3_XXS": _quant("IQ3_XXS", 3.15, 5.0, 95.5),
        "IQ4_XS": _quant("IQ4_XS", 4.25, 6.0, 98.5),
        "Q4_0": _quant("Q4_0", 4.60, 6.0, 98.8),
        "Q8_0": _quant("Q8_0", 8.50, 8.5, 100.0),
        "FP8": _quant("FP8", 8.10, 8.1, 99.0, fp8=True),
    }

    return ModelArchSpec(
        key="gemma5-moe-template",
        name=f"Gemma 5 MoE {total_params_b:g}B-A{active_params_b:g}B ({kv_mode})",
        family="gemma5", is_moe=True, total_params_b=total_params_b, active_params_b=active_params_b,
        n_layers=n_layers, hidden_dim=hidden_dim, native_ctx=native_ctx,
        global_kv_layers=global_layers, global_kv_heads=global_kv_heads, global_head_dim=global_head_dim,
        global_k_eq_v=eff_k_eq_v, swa_kv_layers=swa_layers,
        swa_kv_heads=swa_kv_heads if swa_layers > 0 else 0, swa_head_dim=swa_head_dim,
        swa_window=swa_window if swa_layers > 0 else 0,
        n_moe_layers=n_layers, experts_per_layer=experts_per_layer, active_experts_per_tok=active_experts_per_tok,
        has_sparse_indexer=(kv_mode == "hybrid_swa"), runtime_scratch_mib=900.0, mtp_head_mib=440.0,
        ple_params_b=ple_params_b, ple_min_bits=5.0, ple_variants=_make_ple_variants(ple_params_b), quants=quants,
    )


MODEL_CATALOG: dict[str, ModelArchSpec] = {
    "qwen4-35b-a3b": ModelArchSpec(
        key="qwen4-35b-a3b", name="Qwen4-35B-A3B MoE", family="qwen4", is_moe=True,
        total_params_b=35.0, active_params_b=3.0, n_layers=40, hidden_dim=2048, native_ctx=1048576,
        global_kv_layers=10, global_kv_heads=2, global_head_dim=256,
        n_moe_layers=40, experts_per_layer=256, active_experts_per_tok=8,
        has_gdn=True, gdn_active_vram_mib=ACTIVE_GDN_FP32_VRAM_MIB, has_sparse_indexer=True,
        has_fr_spec_48k=True, runtime_scratch_mib=950.0, ple_params_b=20.5, ple_min_bits=2.10,
        ple_variants=_make_ple_variants(20.5, exact_qwen4=True),
        quants={
            "IQ3_XXS": QuantVariant("IQ3_XXS", 13.07, 3.20, round(2894.28 / MIB_PER_GIB, 4), 96.0, True, STRIP_UNUSED_EMBD_SAVE_MIB),
            "IQ2_S": QuantVariant("IQ2_S", 11.06, 2.70, round(2723.84 / MIB_PER_GIB, 4), 86.0, True, STRIP_UNUSED_EMBD_SAVE_MIB, True),
            "Compact": QuantVariant("Compact", 9.85, 2.40, round(2480.0 / MIB_PER_GIB, 4), 83.0, True, STRIP_UNUSED_EMBD_SAVE_MIB, True),
        },
    ),
    "gemma4-26b-a4b": ModelArchSpec(
        key="gemma4-26b-a4b", name="Gemma 4 26B A4B MoE", family="gemma4", is_moe=True,
        total_params_b=26.0, active_params_b=4.0, n_layers=30, hidden_dim=3072, native_ctx=262144,
        global_kv_layers=5, global_kv_heads=2, global_head_dim=512, global_k_eq_v=True,
        swa_kv_layers=25, swa_kv_heads=8, swa_head_dim=256, swa_window=1024,
        n_moe_layers=30, experts_per_layer=128, active_experts_per_tok=8,
        runtime_scratch_mib=870.4, mtp_head_mib=440.32, ple_min_bits=5.0,
        quants={
            "IQ4_XS": QuantVariant("IQ4_XS", 13.80, 4.25, 2.60, 98.0),
            "Q4_0": QuantVariant("Q4_0", 15.09, 4.65, 2.75, 98.5),
            "Q8_0": QuantVariant("Q8_0", 24.96, 8.20, 4.20, 100.0),
        },
    ),
    "gemma4-12b-unified": ModelArchSpec(
        key="gemma4-12b-unified", name="Gemma 4 12B Unified", family="gemma4", is_moe=False,
        total_params_b=12.0, active_params_b=12.0, n_layers=48, hidden_dim=3840, native_ctx=262144,
        global_kv_layers=8, global_kv_heads=1, global_head_dim=512, global_k_eq_v=True,
        swa_kv_layers=40, swa_kv_heads=8, swa_head_dim=256, swa_window=1024,
        runtime_scratch_mib=716.8, mtp_head_mib=409.6, ple_min_bits=5.0,
        quants={
            "Q4_0": QuantVariant("Q4_0", 7.12, 4.60, 7.12, 96.5),
            "Q6_K": QuantVariant("Q6_K", 9.80, 6.50, 9.80, 99.0),
            "Q8_0": QuantVariant("Q8_0", 12.60, 8.40, 12.60, 100.0),
        },
    ),
    "gemma4-31b-dense": ModelArchSpec(
        key="gemma4-31b-dense", name="Gemma 4 31B Dense", family="gemma4", is_moe=False,
        total_params_b=31.0, active_params_b=31.0, n_layers=60, hidden_dim=5376, native_ctx=262144,
        global_kv_layers=10, global_kv_heads=4, global_head_dim=512, global_k_eq_v=True,
        swa_kv_layers=50, swa_kv_heads=16, swa_head_dim=256, swa_window=1024,
        runtime_scratch_mib=819.2, mtp_head_mib=512.0, ple_min_bits=5.0,
        quants={
            "IQ3_S": QuantVariant("IQ3_S", 13.10, 3.45, 13.10, 94.0),
            "Q4_0": QuantVariant("Q4_0", 17.88, 4.65, 17.88, 98.5),
            "Q8_0": QuantVariant("Q8_0", 30.50, 8.40, 30.50, 100.0),
        },
    ),
    "gemma5-moe-template": build_gemma5_moe_spec(),
}


@dataclass(frozen=True)
class KvBreakdown:
    global_kv_mib: float
    swa_kv_mib: float
    total_kv_mib: float
    kv_vram_mib: float
    kv_ram_mib: float
    kv_host_meta_mib: float
    kv_placement: str


@dataclass(frozen=True)
class MoePinSummary:
    is_moe: bool
    num_layers: int
    experts_per_layer: int
    total_experts: int
    pinned_slots: int
    cold_slots: int
    residency_pct: float
    expected_vram_hit_rate: float
    min_layer_slots: int
    max_layer_slots: int
    layer_slots: tuple[int, ...]


@dataclass(frozen=True)
class RooflineEstimate:
    decode_vram_read_gb: float
    decode_ram_read_gb: float
    decode_toks_roofline_peak: float
    decode_toks_sustained: float
    decode_bottleneck: str
    prefill_batch_tokens: int
    prefill_arithmetic_intensity: float
    ridge_point_flops_per_byte: float
    prefill_toks_roofline_peak: float
    prefill_toks_sustained: float
    prefill_bottleneck: str


@dataclass(frozen=True)
class PackVerdict:
    model_key: str
    model_name: str
    family: str
    quant: str
    ple_quant: str | None
    kv_format: str
    ctx_tokens: int
    placement_mode: str
    verdict: str
    zero_ssd_ok: bool
    vram_ok: bool
    ram_ok: bool
    vram_used_mib: float
    vram_used_gib: float
    vram_cap_gib: float
    vram_headroom_gib: float
    ram_used_mib: float
    ram_used_gib: float
    ram_cap_gib: float
    free_ram_gib: float
    ssd_spill_gib: float
    vram_weights_gib: float
    ram_weights_gib: float
    ple_ram_gib: float
    kv: KvBreakdown
    moe_pin: MoePinSummary
    roofline: RooflineEstimate
    violations: tuple[str, ...]
    warnings: tuple[str, ...]
    recommended_env: dict[str, str]
    unset_env_vars: tuple[str, ...]


def parse_ctx_tokens(raw: int | str) -> int:
    """Parse context size such as 262144, '256K', '512k', or '1M' into tokens."""
    if isinstance(raw, bool):
        raise ValueError(f"Context tokens must be > 0, got {raw!r}")
    if isinstance(raw, int):
        val = raw * 1024 if raw <= 2048 else raw
    else:
        s = str(raw).strip().lower()
        if s.endswith(("k", "m")):
            num = float(s[:-1])
            if not math.isfinite(num):
                raise ValueError(f"Context tokens must be finite, got {raw!r}")
            val = int(round(num * (1024 if s.endswith("k") else 1048576)))
        else:
            parsed = int(s)
            val = parsed * 1024 if parsed <= 2048 else parsed
    if val <= 0:
        raise ValueError(f"Context tokens must be > 0, got {raw!r}")
    return val


def compute_kv_mib(spec: ModelArchSpec, ctx_tokens: int, kv_format: str) -> tuple[float, float, float]:
    """Return (global_kv_mib, swa_kv_mib, total_kv_mib) for any dense/hybrid/GQA model."""
    kv = KV_FORMATS[normalize_kv_format(kv_format)]
    k_bpe, v_bpe = kv.k_eff_bits / 8.0, kv.v_eff_bits / 8.0
    global_bpe = k_bpe if spec.global_k_eq_v else (k_bpe + v_bpe)
    global_bytes = float(spec.global_kv_layers) * float(ctx_tokens) * float(spec.global_kv_heads) * float(spec.global_head_dim) * global_bpe
    active_swa = max(0, spec.swa_kv_layers - spec.n_kv_shared)
    swa_ctx = min(ctx_tokens, spec.swa_window) if spec.swa_window > 0 else 0
    swa_bytes = float(active_swa) * float(swa_ctx) * float(spec.swa_kv_heads) * float(spec.swa_head_dim) * (k_bpe + v_bpe)
    g_mib, s_mib = global_bytes / 1048576.0, swa_bytes / 1048576.0
    return g_mib, s_mib, g_mib + s_mib


@lru_cache(maxsize=64)
def _zipf_row(n_experts: int, alpha: float) -> tuple[float, ...]:
    row = [1.0 / ((r + 1.0) ** alpha) for r in range(n_experts)]
    total = sum(row)
    return tuple(v / total for v in row)


def _default_layer_weights(spec: ModelArchSpec) -> list[float]:
    return [
        1.35 if i <= 2 else (0.90 if spec.family == "qwen4" and i % 4 == 3 else 1.00)
        for i in range(spec.n_moe_layers)
    ]


def _default_zipf_scores(spec: ModelArchSpec) -> list[tuple[float, ...]]:
    tail_start = max(0, spec.n_moe_layers - 6)
    return [
        _zipf_row(
            spec.experts_per_layer,
            0.88 if i <= 2 else (0.72 if spec.family == "qwen4" and i % 4 == 3 else (0.82 if i >= tail_start else 0.78)),
        )
        for i in range(spec.n_moe_layers)
    ]


def allocate_moe_slots(spec: ModelArchSpec, total_slots: int, *, min_per_layer: int = 4) -> MoePinSummary:
    """Concave-knapsack nonuniform MoE expert slot allocator across all MoE layers."""
    if not spec.is_moe or spec.total_routed_experts == 0:
        return MoePinSummary(False, 0, 0, 0, 0, 0, 100.0, 1.0, 0, 0, ())

    n_layers, e_per_layer, total_experts = spec.n_moe_layers, spec.experts_per_layer, spec.total_routed_experts
    clamped = max(0, min(int(total_slots), total_experts))

    if clamped == total_experts:
        slots = [e_per_layer] * n_layers
        hit_rate = 1.0
    elif clamped == 0:
        slots = [0] * n_layers
        hit_rate = 0.0
    else:
        zipf = _default_zipf_scores(spec)
        weights = _default_layer_weights(spec)
        base_min = max(0, min(min_per_layer, clamped // n_layers, e_per_layer))
        slots = [base_min] * n_layers
        remaining = clamped - base_min * n_layers
        heap: list[tuple[float, int]] = [
            (-(weights[i] * zipf[i][base_min]), i) for i in range(n_layers) if base_min < e_per_layer
        ]
        heapq.heapify(heap)
        while remaining > 0 and heap:
            _, i = heapq.heappop(heap)
            slots[i] += 1
            remaining -= 1
            if slots[i] < e_per_layer:
                heapq.heappush(heap, (-(weights[i] * zipf[i][slots[i]]), i))
        hit_rate = sum(sum(zipf[i][: slots[i]]) for i in range(n_layers)) / float(n_layers)

    pinned = sum(slots)
    return MoePinSummary(
        is_moe=True, num_layers=n_layers, experts_per_layer=e_per_layer, total_experts=total_experts,
        pinned_slots=pinned, cold_slots=total_experts - pinned,
        residency_pct=round(100.0 * pinned / float(total_experts), 2),
        expected_vram_hit_rate=round(hit_rate, 4),
        min_layer_slots=min(slots), max_layer_slots=max(slots), layer_slots=tuple(slots),
    )


def _classify_bottleneck(t_comp: float, t_vram: float, t_ram: float) -> str:
    if t_comp >= (t_vram + t_ram):
        return "WMMA_COMPUTE"
    return "RAM_BW" if t_ram > t_vram else "VRAM_BW"


def estimate_roofline(
    spec: ModelArchSpec,
    qspec: QuantVariant,
    kv_bd: KvBreakdown,
    moe_pin: MoePinSummary,
    *,
    vram_weights_gib: float,
    ram_weights_gib: float,
    ple_active: bool,
    ctx_tokens: int,
    hw: HardwareBudget = DEFAULT_HW,
    prefill_batch: int = 512,
    decode_eval_ctx: int | None = None,
) -> RooflineEstimate:
    """First-principles RX 7800 XT (624 GB/s, 74.6 TFLOPS) + 9700X (55 GB/s) roofline model."""
    for name, val in (
        ("vram_peak_bw_gbs", hw.vram_peak_bw_gbs), ("vram_sustained_bw_gbs", hw.vram_sustained_bw_gbs),
        ("ram_bw_gbs", hw.ram_bw_gbs), ("wmma_peak_tflops", hw.wmma_peak_tflops),
        ("wmma_sustained_tflops", hw.wmma_sustained_tflops),
    ):
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(f"HardwareBudget.{name} must be finite and > 0, got {val}")
    if not (math.isfinite(vram_weights_gib) and math.isfinite(ram_weights_gib)):
        raise ValueError("vram_weights_gib and ram_weights_gib must be finite")
    if prefill_batch < 1:
        raise ValueError(f"prefill_batch must be >= 1, got {prefill_batch}")

    if spec.is_moe:
        trunk_gb = min(vram_weights_gib, qspec.trunk_gib) * GIB_TO_GB
        active_routed_gb = max(0.0, qspec.weights_gib - qspec.trunk_gib) * (float(spec.active_experts_per_tok) / float(max(1, spec.experts_per_layer))) * GIB_TO_GB
        hit = moe_pin.expected_vram_hit_rate
        vram_active_wt_gb = trunk_gb + active_routed_gb * hit
        ram_active_wt_gb = active_routed_gb * (1.0 - hit) + max(0.0, qspec.trunk_gib - vram_weights_gib) * GIB_TO_GB
    else:
        vram_active_wt_gb, ram_active_wt_gb = vram_weights_gib * GIB_TO_GB, ram_weights_gib * GIB_TO_GB

    eff_ctx = decode_eval_ctx if decode_eval_ctx is not None else min(ctx_tokens, max(32768, ctx_tokens // 2))
    ctx_frac = max(0.0, min(1.0, float(eff_ctx) / float(max(1, ctx_tokens))))
    if kv_bd.kv_placement == "NOSI_HOT_VRAM_COLD_RAM":
        kv_vram_read_gb = (kv_bd.kv_vram_mib / MIB_PER_GIB) * GIB_TO_GB
        kv_ram_read_gb = min(0.064, (kv_bd.kv_ram_mib / MIB_PER_GIB) * 0.02) * GIB_TO_GB
    elif kv_bd.kv_placement == "PINNED_DDR5_RAM":
        kv_vram_read_gb, kv_ram_read_gb = 0.0, (kv_bd.kv_ram_mib / MIB_PER_GIB) * ctx_frac * GIB_TO_GB
    else:
        kv_vram_read_gb, kv_ram_read_gb = (kv_bd.kv_vram_mib / MIB_PER_GIB) * ctx_frac * GIB_TO_GB, 0.0

    ple_read_gb = (spec.n_layers * spec.hidden_dim * 2.0) / 1e9 if ple_active else 0.0
    decode_vram_gb = vram_active_wt_gb + kv_vram_read_gb
    decode_ram_gb = ram_active_wt_gb + kv_ram_read_gb + ple_read_gb
    decode_flops = 2.0 * spec.active_params_b * 1e9

    t_vram_p = decode_vram_gb / hw.vram_peak_bw_gbs
    t_ram_p = decode_ram_gb / hw.ram_bw_gbs
    t_comp_p = decode_flops / (hw.wmma_peak_tflops * 1e12)
    t_decode_peak = max(t_vram_p + t_ram_p, t_comp_p, 1e-9)
    t_decode_sust = max((decode_vram_gb / hw.vram_sustained_bw_gbs) + t_ram_p, decode_flops / (hw.wmma_sustained_tflops * 1e12), 1e-9)

    prefill_flops = (2.0 * spec.active_params_b * 1e9 * prefill_batch) + (2.0 * spec.n_layers * (prefill_batch ** 2) * spec.hidden_dim)
    if spec.is_moe:
        cov = min(1.0, (prefill_batch * spec.active_experts_per_tok) / float(max(1, spec.experts_per_layer)))
        pf_vram_gb = (min(vram_weights_gib, qspec.trunk_gib) + max(0.0, vram_weights_gib - qspec.trunk_gib) * cov) * GIB_TO_GB
        pf_ram_gb = ram_weights_gib * cov * GIB_TO_GB
    else:
        pf_vram_gb, pf_ram_gb = vram_weights_gib * GIB_TO_GB, ram_weights_gib * GIB_TO_GB

    ai_prefill = prefill_flops / max(1.0, (pf_vram_gb + pf_ram_gb) * 1e9)
    t_pf_vram_p = pf_vram_gb / hw.vram_peak_bw_gbs
    t_pf_ram = pf_ram_gb / hw.ram_bw_gbs
    t_pf_comp_p = prefill_flops / (hw.wmma_peak_tflops * 1e12)
    t_pf_peak = max(t_pf_vram_p + t_pf_ram, t_pf_comp_p, 1e-9)
    t_pf_sust = max((pf_vram_gb / hw.vram_sustained_bw_gbs) + t_pf_ram, prefill_flops / (hw.wmma_sustained_tflops * 1e12), 1e-9)

    return RooflineEstimate(
        decode_vram_read_gb=round(decode_vram_gb, 4),
        decode_ram_read_gb=round(decode_ram_gb, 4),
        decode_toks_roofline_peak=round(1.0 / t_decode_peak, 2),
        decode_toks_sustained=round(1.0 / t_decode_sust, 2),
        decode_bottleneck=_classify_bottleneck(t_comp_p, t_vram_p, t_ram_p),
        prefill_batch_tokens=prefill_batch,
        prefill_arithmetic_intensity=round(ai_prefill, 2),
        ridge_point_flops_per_byte=round(hw.ridge_point_flops_per_byte, 2),
        prefill_toks_roofline_peak=round(prefill_batch / t_pf_peak, 1),
        prefill_toks_sustained=round(prefill_batch / t_pf_sust, 1),
        prefill_bottleneck=_classify_bottleneck(t_pf_comp_p, t_pf_vram_p, t_pf_ram),
    )


def estimate_quant_bpw(quant: str) -> float:
    """Quantization-agnostic bits-per-weight estimator for arbitrary GGUF/MIX/custom quant names."""
    q = quant.strip().upper()
    if m := _RE_BPW.search(q):
        val = float(m.group(1))
        if math.isfinite(val):
            return max(1.0, min(32.0, val))
    for token, bpw in _QUANT_BPW_TABLE:
        if token in q:
            return bpw
    return 4.75


def _resolve_quant_variant(spec: ModelArchSpec, quant: str) -> QuantVariant:
    if quant in spec.quants:
        return spec.quants[quant]
    if not quant or not quant.strip():
        raise ValueError(f"Empty quant name for {spec.key}")
    bpw = estimate_quant_bpw(quant)
    ref = next(iter(spec.quants.values()), None)
    if ref is not None and ref.eff_bpw > 0.0:
        scale = bpw / ref.eff_bpw
        weights_gib, trunk_gib = round(ref.weights_gib * scale, 3), round(ref.trunk_gib * scale, 3)
    else:
        weights_gib = trunk_gib = round((getattr(spec, "total_params_b", 7.0) * bpw) / 8.0, 3)
    q_up = quant.upper()
    return QuantVariant(quant, weights_gib, bpw, trunk_gib, 92.0, is_iq2_or_sub3=("IQ2" in q_up or bpw < 3.0), is_fp8=("FP8" in q_up))


def pack_model(
    spec: ModelArchSpec,
    quant: str,
    ctx_tokens: int,
    *,
    kv_format: str = "k8v4",
    ple_quant: str | None = None,
    hw: HardwareBudget = DEFAULT_HW,
    nosi: bool | None = None,
    strip_unused_embd: bool = True,
    q6_q8_packed: bool = False,
    statetier_int8: bool = True,
    fr_spec_48k: bool = True,
    checkpoints: int = DEFAULT_CHECKPOINTS,
    strict_kld_gate: bool = False,
) -> PackVerdict:
    """Pack any dense or MoE model into RX 7800 XT VRAM (<=14.50 GiB) + RAM (<=25.50 GiB)."""
    if not isinstance(quant, str) or not quant.strip():
        raise ValueError(f"Unknown quant {quant!r} for {spec.key}. Available: {sorted(spec.quants)}")
    if isinstance(ctx_tokens, bool) or ctx_tokens <= 0:
        raise ValueError(f"ctx_tokens must be > 0, got {ctx_tokens}")
    if checkpoints < 0:
        raise ValueError(f"checkpoints must be >= 0, got {checkpoints}")
    if not (math.isfinite(hw.vram_cap_gib) and hw.vram_cap_gib > 0.0):
        raise ValueError(f"HardwareBudget.vram_cap_gib must be finite and > 0, got {hw.vram_cap_gib}")
    if not (math.isfinite(hw.ram_cap_gib) and hw.ram_cap_gib > 0.0):
        raise ValueError(f"HardwareBudget.ram_cap_gib must be finite and > 0, got {hw.ram_cap_gib}")

    kv_key = normalize_kv_format(kv_format)
    kv_spec = KV_FORMATS[kv_key]
    qspec = _resolve_quant_variant(spec, quant)
    violations: list[str] = []
    warnings: list[str] = []

    if qspec.is_fp8 or "FP8" in quant.upper():
        violations.append("REJECTED_ON_GFX1101: RDNA 3 lacks native FP8 WMMA; use Q8_0 instead.")
    if qspec.is_iq2_or_sub3:
        msg = f"KLD_POLICY_WARNING: {quant} is sub-3-bit/IQ2; verify against Fixed-Baseline KLD gate (<=0.005)."
        (violations if strict_kld_gate else warnings).append(msg)
    if ctx_tokens > spec.native_ctx:
        warnings.append(f"CTX_EXCEEDS_NATIVE: requested {ctx_tokens} > native {spec.native_ctx}; YaRN/RoPE scaling required.")

    ple_ram_mib, resolved_ple = 0.0, None
    if spec.ple_params_b > 0.0:
        if ple_quant is None:
            resolved_ple = "Q5_1" if "Q5_1" in spec.ple_variants else next(iter(spec.ple_variants), None)
        elif ple_quant.lower() != "none":
            if ple_quant not in spec.ple_variants:
                raise ValueError(f"Unknown PLE quant {ple_quant!r} for {spec.key}. Available: {sorted(spec.ple_variants)}")
            resolved_ple = ple_quant
        if resolved_ple is not None:
            pspec = spec.ple_variants[resolved_ple]
            ple_ram_mib = pspec.ram_gib * MIB_PER_GIB
            if pspec.bits_per_param < spec.ple_min_bits:
                warnings.append(f"PLE_FLOOR_WARNING: {resolved_ple} ({pspec.bits_per_param:.2f} bpp) < {spec.name} floor ({spec.ple_min_bits:.2f} bpp).")
    elif ple_quant is not None and ple_quant.lower() != "none":
        warnings.append(f"PLE_IGNORED: {spec.name} has no PLE/Engram table (ple_params_b=0).")

    g_kv_mib, s_kv_mib, total_kv_mib = compute_kv_mib(spec, ctx_tokens, kv_key)
    ctx_scale_256k = float(ctx_tokens) / 262144.0

    strip_save = qspec.strip_embd_save_mib if (strip_unused_embd and qspec.supports_strip_embd) else 0.0
    fixed_vram_mib = (
        (Q6_Q8_PACKED_OVERHEAD_MIB if (q6_q8_packed and spec.family == "qwen4") else 0.0)
        + (spec.gdn_active_vram_mib if spec.has_gdn else 0.0)
        + ((LEAN_SPARSE_INDEXER_BASE_MIB + LEAN_SPARSE_INDEXER_MIB_PER_256K * ctx_scale_256k) if spec.has_sparse_indexer else 0.0)
        + ((FR_SPEC_48K_VRAM_MIB if fr_spec_48k else FR_SPEC_FULL_VRAM_MIB) if spec.has_fr_spec_48k else 0.0)
        + spec.mtp_head_mib + spec.runtime_scratch_mib + WDDM_ANTI_SAWTOOTH_RESERVE_MIB
    )

    use_nosi = nosi if nosi is not None else (spec.has_sparse_indexer and total_kv_mib > 2048.0)
    if use_nosi:
        kv_vram_mib, kv_ram_mib = min(NOSI_HOT_KV_MIB, total_kv_mib), total_kv_mib
        kv_host_meta_mib, kv_placement = kv_spec.host_meta_mib_per_256k * ctx_scale_256k, "NOSI_HOT_VRAM_COLD_RAM"
    else:
        kv_vram_mib, kv_ram_mib, kv_host_meta_mib, kv_placement = total_kv_mib, 0.0, 0.0, "VRAM_RESIDENT"

    total_weights_mib = max(0.0, qspec.weights_gib * MIB_PER_GIB - strip_save)
    trunk_mib = max(0.0, qspec.trunk_gib * MIB_PER_GIB - strip_save)
    vram_cap_mib = hw.vram_cap_mib

    if not spec.is_moe:
        if total_weights_mib + kv_vram_mib + fixed_vram_mib <= vram_cap_mib:
            vram_weights_mib, ram_weights_mib, placement_mode = total_weights_mib, 0.0, "100%_VRAM_ALL_RESIDENT"
        elif total_weights_mib + fixed_vram_mib <= vram_cap_mib and not use_nosi:
            kv_ram_mib, kv_vram_mib = total_kv_mib, 0.0
            kv_host_meta_mib, kv_placement = kv_spec.host_meta_mib_per_256k * ctx_scale_256k, "PINNED_DDR5_RAM"
            vram_weights_mib, ram_weights_mib, placement_mode = total_weights_mib, 0.0, "WEIGHTS_IN_VRAM_PINNED_DDR5_KV"
        else:
            avail_wt = max(0.0, vram_cap_mib - fixed_vram_mib - kv_vram_mib)
            mib_per_layer = total_weights_mib / float(max(1, spec.n_layers))
            vram_layers = min(spec.n_layers, int(math.floor(avail_wt / max(1e-6, mib_per_layer))))
            vram_weights_mib = vram_layers * mib_per_layer
            ram_weights_mib = max(0.0, total_weights_mib - vram_weights_mib)
            placement_mode = "DENSE_LAYER_SPLIT_DDR5"
            warnings.append(f"DENSE_DDR5_SPILL: {spec.n_layers - vram_layers}/{spec.n_layers} layers in DDR5; decode is RAM-BW bound.")
        moe_pin = allocate_moe_slots(spec, 0)
        total_vram_mib = vram_weights_mib + kv_vram_mib + fixed_vram_mib
    else:
        expert_mib = max(0.0, total_weights_mib - trunk_mib) / float(max(1, spec.total_routed_experts))
        non_expert_vram = trunk_mib + kv_vram_mib + fixed_vram_mib
        if non_expert_vram > vram_cap_mib and not use_nosi and kv_vram_mib > 0.0:
            kv_ram_mib, kv_vram_mib = total_kv_mib, 0.0
            kv_host_meta_mib, kv_placement = kv_spec.host_meta_mib_per_256k * ctx_scale_256k, "PINNED_DDR5_RAM"
            non_expert_vram = trunk_mib + fixed_vram_mib
        max_fit = min(spec.total_routed_experts, int(math.floor(max(0.0, vram_cap_mib - non_expert_vram) / expert_mib))) if expert_mib > 0.0 else spec.total_routed_experts
        moe_pin = allocate_moe_slots(spec, max_fit)
        pinned_mib, ram_weights_mib = moe_pin.pinned_slots * expert_mib, moe_pin.cold_slots * expert_mib
        vram_weights_mib, total_vram_mib = trunk_mib + pinned_mib, non_expert_vram + pinned_mib
        placement_mode = (
            "100%_VRAM_ALL_RESIDENT" if moe_pin.cold_slots == 0 and kv_ram_mib == 0.0
            else "MOE_100%_EXPERTS_VRAM_HYBRID_KV" if moe_pin.cold_slots == 0
            else "MOE_HYBRID_VRAM_HOT_EXPERTS" if moe_pin.pinned_slots > 0
            else "VRAM_EXCEEDED_NON_EXPERT_CORE"
        )

    gdn_ckpts_mib = float(checkpoints) * (STATETIER_INT8_CKPT_MIB if statetier_int8 else GDN_FP32_CKPT_MIB) if spec.has_gdn else 0.0
    total_ram_mib = hw.os_baseline_ram_gib * MIB_PER_GIB + ple_ram_mib + kv_ram_mib + kv_host_meta_mib + gdn_ckpts_mib + ram_weights_mib

    vram_used_gib, ram_used_gib = total_vram_mib / MIB_PER_GIB, total_ram_mib / MIB_PER_GIB
    vram_headroom_gib, free_ram_gib = hw.vram_cap_gib - vram_used_gib, hw.total_system_ram_gib - ram_used_gib

    vram_ok = vram_used_gib <= hw.vram_cap_gib + 1e-6
    if spec.is_moe and moe_pin.pinned_slots == 0:
        vram_ok = False
        violations.append("ZERO_MOE_EXPERTS_IN_VRAM: Non-expert core + runtime exceeds 14.50 GiB VRAM cap.")
    if not vram_ok:
        violations.append(f"VRAM_CAP_EXCEEDED: {vram_used_gib:.2f} GiB > {hw.vram_cap_gib:.2f} GiB cap.")

    ram_ok = ram_used_gib <= hw.ram_cap_gib + 1e-6
    if not ram_ok:
        violations.append(f"RAM_CAP_EXCEEDED: {ram_used_gib:.2f} GiB > {hw.ram_cap_gib:.2f} GiB cap (free {free_ram_gib:.2f} GiB < {hw.total_system_ram_gib - hw.ram_cap_gib:.2f} GiB).")

    ssd_spill_gib = max(0.0, vram_used_gib - hw.vram_cap_gib) + max(0.0, ram_used_gib - hw.ram_cap_gib)
    zero_ssd_ok = vram_ok and ram_ok and (ssd_spill_gib <= 1e-6)
    verdict = "PASS" if (zero_ssd_ok and not violations) else "FAIL"

    kv_bd = KvBreakdown(
        round(g_kv_mib, 2), round(s_kv_mib, 2), round(total_kv_mib, 2),
        round(kv_vram_mib, 2), round(kv_ram_mib, 2), round(kv_host_meta_mib, 2), kv_placement,
    )
    roofline = estimate_roofline(
        spec, qspec, kv_bd, moe_pin,
        vram_weights_gib=vram_weights_mib / MIB_PER_GIB, ram_weights_gib=ram_weights_mib / MIB_PER_GIB,
        ple_active=(resolved_ple is not None), ctx_tokens=ctx_tokens, hw=hw,
    )

    env_vars: dict[str, str] = {
        "HIP_VISIBLE_DEVICES": "0",
        "STRATA_HIP_GRAPH": "0",
        "STRATA_HIP_VMM": "0",
        "STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB": str(int(WDDM_ANTI_SAWTOOTH_RESERVE_MIB)),
        "STRATA_PLE_RAM_NOPIN": "1" if resolved_ple is not None else "0",
        "STRATA_KV_FORMAT": kv_spec.cli_value,
        "STRATA_NOSI_HOT_KV_MIB": str(int(NOSI_HOT_KV_MIB)) if use_nosi else "0",
    }
    if spec.family == "qwen4":
        env_vars.update({
            "STRATA_Q6_PACKED": "1" if q6_q8_packed else "0",
            "STRATA_Q8_PACKED": "1" if q6_q8_packed else "0",
            "STRATA_Q8_INPLACE": "0" if q6_q8_packed else "1",
            "STRATA_STATETIER_INT8": "1" if statetier_int8 else "0",
        })

    return PackVerdict(
        model_key=spec.key, model_name=spec.name, family=spec.family, quant=quant, ple_quant=resolved_ple,
        kv_format=kv_key, ctx_tokens=ctx_tokens, placement_mode=placement_mode, verdict=verdict,
        zero_ssd_ok=zero_ssd_ok, vram_ok=vram_ok, ram_ok=ram_ok,
        vram_used_mib=round(total_vram_mib, 2), vram_used_gib=round(vram_used_gib, 4),
        vram_cap_gib=round(hw.vram_cap_gib, 2), vram_headroom_gib=round(vram_headroom_gib, 4),
        ram_used_mib=round(total_ram_mib, 2), ram_used_gib=round(ram_used_gib, 4),
        ram_cap_gib=round(hw.ram_cap_gib, 2), free_ram_gib=round(free_ram_gib, 4),
        ssd_spill_gib=round(ssd_spill_gib, 4),
        vram_weights_gib=round(vram_weights_mib / MIB_PER_GIB, 4),
        ram_weights_gib=round(ram_weights_mib / MIB_PER_GIB, 4),
        ple_ram_gib=round(ple_ram_mib / MIB_PER_GIB, 4),
        kv=kv_bd, moe_pin=moe_pin, roofline=roofline,
        violations=tuple(violations), warnings=tuple(warnings),
        recommended_env=env_vars, unset_env_vars=UNSET_ENV_GUARDRAILS,
    )


def plan_matrix(
    spec: ModelArchSpec,
    ctx_tokens: int,
    *,
    kv_format: str = "k8v4",
    hw: HardwareBudget = DEFAULT_HW,
    strict_kld_gate: bool = False,
) -> list[PackVerdict]:
    """Evaluate all quant x PLE combinations for a model and sort PASS configs first."""
    ple_choices: list[str | None] = list(spec.ple_variants.keys()) if spec.ple_variants else [None]
    results = [
        pack_model(spec, q_name, ctx_tokens, kv_format=kv_format, ple_quant=p_name, hw=hw, strict_kld_gate=strict_kld_gate)
        for q_name in spec.quants
        for p_name in ple_choices
    ]
    results.sort(key=lambda r: (0 if r.verdict == "PASS" else 1, -r.roofline.decode_toks_sustained, r.ram_used_gib))
    return results


def verdict_to_dict(v: PackVerdict) -> dict[str, Any]:
    data = asdict(v)
    data["moe_pin"]["layer_slots"] = list(v.moe_pin.layer_slots)
    data["violations"] = list(v.violations)
    data["warnings"] = list(v.warnings)
    data["unset_env_vars"] = list(v.unset_env_vars)
    return data


def _format_human(v: PackVerdict) -> str:
    ple_str = f" + PLE {v.ple_quant}" if v.ple_quant else ""
    lines = [
        f"=== Universal RX 7800 XT 0-SSD Auto-Packer ({v.verdict}) ===",
        f"Model : {v.model_name} | Quant: {v.quant}{ple_str} | Ctx: {v.ctx_tokens:,} | KV: {v.kv_format}",
        f"Mode  : {v.placement_mode} (KV: {v.kv.kv_placement})",
        f"VRAM  : {v.vram_used_gib:.2f} / {v.vram_cap_gib:.2f} GiB (headroom {v.vram_headroom_gib:.2f} GiB) [{'OK' if v.vram_ok else 'FAIL'}]",
        f"RAM   : {v.ram_used_gib:.2f} / {v.ram_cap_gib:.2f} GiB (free {v.free_ram_gib:.2f} GiB, SSD spill {v.ssd_spill_gib:.2f} GiB) [{'OK' if v.ram_ok else 'FAIL'}]",
        f"Decode: {v.roofline.decode_toks_sustained:.1f} tok/s sustained (roofline peak {v.roofline.decode_toks_roofline_peak:.1f} tok/s, limiter: {v.roofline.decode_bottleneck})",
        f"Prefill(B={v.roofline.prefill_batch_tokens}): {v.roofline.prefill_toks_sustained:.0f} tok/s sustained (peak {v.roofline.prefill_toks_roofline_peak:.0f} tok/s, AI={v.roofline.prefill_arithmetic_intensity:.1f} vs ridge {v.roofline.ridge_point_flops_per_byte:.1f}, limiter: {v.roofline.prefill_bottleneck})",
    ]
    if v.moe_pin.is_moe:
        lines.append(f"MoE   : {v.moe_pin.pinned_slots}/{v.moe_pin.total_experts} slots ({v.moe_pin.residency_pct:.2f}% VRAM, Zipf hit {v.moe_pin.expected_vram_hit_rate * 100:.1f}%)")
    if v.violations:
        lines.append("Violations: " + "; ".join(v.violations))
    if v.warnings:
        lines.append("Warnings  : " + "; ".join(v.warnings))
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Model-Agnostic 14.50 GiB VRAM / 25.50 GiB RAM 0-SSD Auto-Packer for RX 7800 XT")
    p.add_argument("--model", choices=sorted(MODEL_CATALOG.keys()), default="qwen4-35b-a3b")
    p.add_argument("--quant", default=None, help="Model quant (omit with --matrix to sweep all quants)")
    p.add_argument("--ple", default=None, help="PLE quant (Q4, Q5_1, Q8_0, or none)")
    p.add_argument("--ctx", default="256K", help="Context length (e.g. 128K, 256K, 512K, 1M, or token count)")
    p.add_argument("--kv", default="k8v4", help="KV cache format (fp16, q8_0, k8v4, q4_0, block_gtq_3.5b, octave_3b)")
    p.add_argument("--vram-cap-gib", type=float, default=VRAM_HARD_CAP_GIB)
    p.add_argument("--ram-cap-gib", type=float, default=RAM_HARD_CAP_GIB)
    p.add_argument("--strict-kld-gate", action="store_true", help="Fail sub-3-bit/IQ2 quants under KLD gate")
    p.add_argument("--matrix", action="store_true", help="Sweep all quant x PLE combinations for the selected model")
    p.add_argument("--gemma5-total-b", type=float, default=35.0, help="Gemma 5 MoE total params B (25-45)")
    p.add_argument("--gemma5-active-b", type=float, default=3.5, help="Gemma 5 MoE active params B (3-4)")
    p.add_argument("--gemma5-kv-mode", choices=["hybrid_swa", "gqa"], default="hybrid_swa")
    p.add_argument("--gemma5-ple-b", type=float, default=0.0, help="Gemma 5 optional PLE/Engram params B")
    p.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ctx_tokens = parse_ctx_tokens(args.ctx)
    if not (math.isfinite(args.vram_cap_gib) and args.vram_cap_gib > 0.0):
        raise ValueError(f"--vram-cap-gib must be finite and > 0, got {args.vram_cap_gib}")
    if not (math.isfinite(args.ram_cap_gib) and args.ram_cap_gib > 0.0):
        raise ValueError(f"--ram-cap-gib must be finite and > 0, got {args.ram_cap_gib}")
    hw = HardwareBudget(vram_cap_gib=args.vram_cap_gib, ram_cap_gib=args.ram_cap_gib)

    spec = (
        build_gemma5_moe_spec(
            total_params_b=args.gemma5_total_b, active_params_b=args.gemma5_active_b,
            kv_mode=args.gemma5_kv_mode, ple_params_b=args.gemma5_ple_b,
            native_ctx=max(131072, min(1048576, ctx_tokens)),
        )
        if args.model == "gemma5-moe-template"
        else MODEL_CATALOG[args.model]
    )

    if args.matrix or args.quant is None:
        results = plan_matrix(spec, ctx_tokens, kv_format=args.kv, hw=hw, strict_kld_gate=args.strict_kld_gate)
        if args.json:
            print(json.dumps([verdict_to_dict(r) for r in results], indent=2, ensure_ascii=False, allow_nan=False))
        else:
            for r in results:
                print(_format_human(r) + "\n")
        return 0 if any(r.verdict == "PASS" for r in results) else 2

    verdict = pack_model(spec, args.quant, ctx_tokens, kv_format=args.kv, ple_quant=args.ple, hw=hw, strict_kld_gate=args.strict_kld_gate)
    print(json.dumps(verdict_to_dict(verdict), indent=2, ensure_ascii=False, allow_nan=False) if args.json else _format_human(verdict))
    return 0 if verdict.verdict == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
