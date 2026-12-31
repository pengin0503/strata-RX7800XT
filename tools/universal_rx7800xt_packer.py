#!/usr/bin/env python3
"""Model-agnostic 0-SSD auto-packer for RX 7800 XT.

Plans and estimates rooflines on AMD Radeon RX 7800 XT (gfx1101, 16 GiB GDDR6,
624 GB/s, 74.6 TFLOPS FP16 WMMA) + Ryzen 7 9700X (32 GiB DDR5-5600, 55 GB/s)
with headless defaults of 15.50 GiB VRAM and 25.50 GiB RAM.
Use --vram-cap-gib 15 when the card drives the display. Stdlib only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import heapq
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

MIB_PER_GIB: float = 1024.0
GIB_TO_GB: float = (1024.0 ** 3) / 1e9

VRAM_HARD_CAP_GIB: float = 15.50
VRAM_HARD_CAP_MIB: float = VRAM_HARD_CAP_GIB * MIB_PER_GIB
TOTAL_SYSTEM_RAM_GIB: float = 32.00
RAM_HARD_CAP_GIB: float = 25.50
RAM_HARD_CAP_MIB: float = RAM_HARD_CAP_GIB * MIB_PER_GIB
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
    "GPU_MAX_HW_QUEUES", "HSA_OVERRIDE_GFX_VERSION", "STRATA_RDNA23_NO_PLE_MMAP",
    "STRATA_RDNA23_SPEC", "STRATA_DRIVE_TEMP", "STRATA_MTP_COND_GRAPH",
    "STRATA_MTP_DUAL_STREAM", "STRATA_MTP_FAST_PROB_SAMPLE", "STRATA_KV_FP8",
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
    def vram_cap_mib(self) -> float: return self.vram_cap_gib * MIB_PER_GIB
    @property
    def ram_cap_mib(self) -> float: return self.ram_cap_gib * MIB_PER_GIB
    @property
    def vram_sustained_bw_gbs(self) -> float: return self.vram_peak_bw_gbs * self.vram_sustained_eff
    @property
    def wmma_sustained_tflops(self) -> float: return self.wmma_peak_tflops * self.wmma_sustained_eff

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
    s.name: s for s in (
        KvFormatSpec("fp16", "f16", 16.0, 16.0, 256.0, 100.0),
        KvFormatSpec("q8_0", "q8_0", 8.5, 8.5, 192.0, 99.5),
        KvFormatSpec("k8v4", "k8v4", 8.5, 4.5, 153.6, 99.0),
        KvFormatSpec("q4_0", "q4_0", 4.5, 4.5, 96.0, 95.5),
        KvFormatSpec("block_gtq_3.5b", "block-gtq-3.5b", 3.75, 3.75, 76.8, 97.5),
        KvFormatSpec("octave_3b", "octave-3b", 3.25, 3.25, 64.0, 90.0),
    )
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


def read_model_spec(path: Path) -> ModelArchSpec:
    """Explicit physical model/quant geometry, without name-based catalog admission."""
    raw=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw,dict):raise ValueError("expected a model geometry object")
    data=dict(raw)
    for key in ("quants","ple_variants"):
        variants=data.get(key,{})
        if not isinstance(variants,dict):raise ValueError(f"{key} must map names to actual variants")
        cls=QuantVariant if key=="quants" else PleVariant
        result={}
        for name,values in variants.items():
            if not isinstance(values,dict):raise ValueError("invalid variant geometry")
            fields={"name":name,**values}
            if fields["name"]!=name:raise ValueError("variant name/key mismatch")
            if cls is QuantVariant:
                fields.setdefault("quality_score",0.0)
            v=cls(**fields)
            numbers=((v.weights_gib,v.eff_bpw,v.trunk_gib,v.strip_embd_save_mib) if cls is QuantVariant
                     else (v.bits_per_param,v.ram_gib))
            if any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in numbers):
                raise ValueError("invalid variant physical geometry")
            if cls is QuantVariant and (v.weights_gib<=0 or v.eff_bpw<=0 or v.trunk_gib>v.weights_gib
                                       or v.strip_embd_save_mib>v.weights_gib*MIB_PER_GIB):
                raise ValueError("inconsistent quant footprint")
            result[name]=v
        data[key]=result
    if not data["quants"]:raise ValueError("explicit geometry needs at least one actual quant footprint")
    spec=ModelArchSpec(**data)
    ints=(spec.n_layers,spec.hidden_dim,spec.native_ctx,spec.global_kv_layers,spec.global_kv_heads,
          spec.global_head_dim,spec.swa_kv_layers,spec.swa_kv_heads,spec.swa_head_dim,spec.swa_window,
          spec.n_kv_shared,spec.n_moe_layers,spec.experts_per_layer,spec.active_experts_per_tok)
    numbers=(spec.total_params_b,spec.active_params_b,spec.runtime_scratch_mib,spec.mtp_head_mib,
             spec.gdn_active_vram_mib,spec.ple_params_b,spec.ple_min_bits)
    if (any(type(x) is not int or x<0 for x in ints) or min(ints[:3])<=0
            or any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in numbers)
            or spec.total_params_b<=0 or spec.active_params_b<=0
            or spec.global_kv_layers and not (spec.global_kv_heads and spec.global_head_dim)
            or spec.swa_kv_layers and not (spec.swa_kv_heads and spec.swa_head_dim and spec.swa_window)
            or spec.n_kv_shared>spec.swa_kv_layers
            or spec.is_moe and not (spec.n_moe_layers and 0<spec.active_experts_per_tok<=spec.experts_per_layer)):
        raise ValueError("incomplete or invalid physical model geometry")
    return spec


def _make_ple_variants(ple_params_b: float, *, exact_qwen4: bool = False) -> dict[str, PleVariant]:
    if ple_params_b <= 0.0:
        return {}
    scale = (ple_params_b * 1e9) / (8.0 * (1024.0 ** 3))
    rows = (("Q4", 4.5, 11.45, 0.0018, 91.0), ("Q5_1", 5.625, 14.31, 0.0006, 97.0), ("Q8_0", 8.5, 20.27, 0.0001, 100.0))
    return {n: PleVariant(n, bpp, q4_ram if exact_qwen4 else round(bpp * scale, 3), dk, q) for n, bpp, q4_ram, dk, q in rows}


def build_gemma5_moe_spec(
    *, total_params_b: float = 35.0, active_params_b: float = 3.5, n_layers: int = 40,
    experts_per_layer: int = 128, active_experts_per_tok: int = 8, kv_mode: str = "hybrid_swa",
    ple_params_b: float = 0.0, native_ctx: int = 1048576, hidden_dim: int = 3072,
    global_kv_heads: int = 2, global_head_dim: int = 512, global_k_eq_v: bool = True,
    swa_window: int = 1024, swa_kv_heads: int = 8, swa_head_dim: int = 256,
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

    global_layers = max(1, n_layers // 6) if kv_mode == "hybrid_swa" else n_layers
    swa_layers, eff_k_eq_v = (n_layers - global_layers, global_k_eq_v) if kv_mode == "hybrid_swa" else (0, False)
    trunk_b = max(1.8, round(total_params_b * 0.12, 3))
    expert_b, gib_scale = max(1.0, total_params_b - trunk_b), 1e9 / (8.0 * (1024.0 ** 3))

    quants = {}
    for name, bpw, tbpw, qual, sub3, fp8 in (
        ("Compact", 2.35, 4.5, 84.0, True, False), ("IQ2_S", 2.65, 4.5, 87.0, True, False),
        ("IQ3_XXS", 3.15, 5.0, 95.5, False, False), ("IQ4_XS", 4.25, 6.0, 98.5, False, False),
        ("Q4_0", 4.60, 6.0, 98.8, False, False), ("Q8_0", 8.50, 8.5, 100.0, False, False),
        ("FP8", 8.10, 8.1, 99.0, False, True),
    ):
        t_gib, e_gib = round(trunk_b * tbpw * gib_scale, 3), round(expert_b * bpw * gib_scale, 3)
        quants[name] = QuantVariant(name, round(t_gib + e_gib, 3), bpw, t_gib, qual, is_iq2_or_sub3=sub3, is_fp8=fp8)

    return ModelArchSpec(
        key="gemma5-moe-template", name=f"Gemma 5 MoE {total_params_b:g}B-A{active_params_b:g}B ({kv_mode})",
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
        "qwen4-35b-a3b", "Qwen4-35B-A3B MoE", "qwen4", True, 35.0, 3.0, 40, 2048, 1048576, 10, 2, 256,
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
        "gemma4-26b-a4b", "Gemma 4 26B A4B MoE", "gemma4", True, 26.0, 4.0, 30, 3072, 262144, 5, 2, 512,
        global_k_eq_v=True, swa_kv_layers=25, swa_kv_heads=8, swa_window=1024,
        n_moe_layers=30, experts_per_layer=128, active_experts_per_tok=8,
        runtime_scratch_mib=870.4, mtp_head_mib=440.32, ple_min_bits=5.0,
        quants={"IQ4_XS": QuantVariant("IQ4_XS", 13.80, 4.25, 2.60, 98.0),
                "Q4_0": QuantVariant("Q4_0", 15.09, 4.65, 2.75, 98.5),
                "Q8_0": QuantVariant("Q8_0", 24.96, 8.20, 4.20, 100.0)},
    ),
    "gemma4-12b-unified": ModelArchSpec(
        "gemma4-12b-unified", "Gemma 4 12B Unified", "gemma4", False, 12.0, 12.0, 48, 3840, 262144, 8, 1, 512,
        global_k_eq_v=True, swa_kv_layers=40, swa_kv_heads=8, swa_window=1024,
        runtime_scratch_mib=716.8, mtp_head_mib=409.6, ple_min_bits=5.0,
        quants={"Q4_0": QuantVariant("Q4_0", 7.12, 4.60, 7.12, 96.5),
                "Q6_K": QuantVariant("Q6_K", 9.80, 6.50, 9.80, 99.0),
                "Q8_0": QuantVariant("Q8_0", 12.60, 8.40, 12.60, 100.0)},
    ),
    "gemma4-31b-dense": ModelArchSpec(
        "gemma4-31b-dense", "Gemma 4 31B Dense", "gemma4", False, 31.0, 31.0, 60, 5376, 262144, 10, 4, 512,
        global_k_eq_v=True, swa_kv_layers=50, swa_kv_heads=16, swa_window=1024,
        runtime_scratch_mib=819.2, mtp_head_mib=512.0, ple_min_bits=5.0,
        quants={"IQ3_S": QuantVariant("IQ3_S", 13.10, 3.45, 13.10, 94.0),
                "Q4_0": QuantVariant("Q4_0", 17.88, 4.65, 17.88, 98.5),
                "Q8_0": QuantVariant("Q8_0", 30.50, 8.40, 30.50, 100.0)},
    ),
    "gemma5-moe-template": build_gemma5_moe_spec(),
    "nemochonk_nano_95b_a7b": ModelArchSpec(
        "nemochonk_nano_95b_a7b",
        "NemoChonk-Nano-95B-A7B (40-block: 32 GDP + 8 DSA, 512E top-10+1S)",
        "nemochonk",
        True,
        95.0,
        7.0,
        40,
        3072,
        1048576,
        8,
        1,
        256,
        n_moe_layers=28,
        experts_per_layer=512,
        active_experts_per_tok=10,
        has_gdn=True,
        gdn_active_vram_mib=24.75,
        has_sparse_indexer=True,
        has_fr_spec_48k=False,
        runtime_scratch_mib=850.0,
        mtp_head_mib=384.0,
        ple_params_b=0.0,
        quants={
            "IQ3_XXS": QuantVariant("IQ3_XXS", 33.51, 3.06, 10.10, 96.0, is_iq2_or_sub3=False),
            "IQ2_S": QuantVariant("IQ2_S", 27.56, 2.50, 9.45, 88.0, is_iq2_or_sub3=True),
            "Q4_K": QuantVariant("Q4_K", 52.00, 4.70, 11.80, 99.0, is_iq2_or_sub3=False),
        },
    ),
    "muse-glimmer-1.5-30b": ModelArchSpec(
        "muse-glimmer-1.5-30b",
        "Muse Glimmer 1.5-30B Dense Hybrid (13 Global + 39 SWA-2048)",
        "glimmer",
        False,
        30.0,
        30.0,
        52,
        6656,
        262144,
        13,
        2,
        128,
        swa_kv_layers=39,
        swa_kv_heads=2,
        swa_head_dim=128,
        swa_window=2048,
        runtime_scratch_mib=260.0,
        mtp_head_mib=1825.0,
        quants={
            "IQ3_S": QuantVariant("IQ3_S", 11.49, 3.30, 11.49, 96.5),
            "Q4_K_M": QuantVariant("Q4_K_M", 15.77, 4.53, 15.77, 99.2),
        },
    ),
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
    """Historical bare small values are KiTokens; use 512t for exactly 512 tokens."""
    if isinstance(raw, bool):
        raise ValueError(f"Context tokens must be > 0, got {raw!r}")
    if isinstance(raw, int):
        val = raw * 1024 if raw <= 2048 else raw
    else:
        s = str(raw).strip().lower()
        if s.endswith("t"):
            val=int(s[:-1])
        elif s.endswith(("k", "m")):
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
    g_bytes = spec.global_kv_layers * ctx_tokens * spec.global_kv_heads * spec.global_head_dim * (k_bpe if spec.global_k_eq_v else k_bpe + v_bpe)
    s_bytes = max(0, spec.swa_kv_layers - spec.n_kv_shared) * (min(ctx_tokens, spec.swa_window) if spec.swa_window > 0 else 0) * spec.swa_kv_heads * spec.swa_head_dim * (k_bpe + v_bpe)
    g_mib, s_mib = g_bytes / 1048576.0, s_bytes / 1048576.0
    return g_mib, s_mib, g_mib + s_mib


@lru_cache(maxsize=64)
def _zipf_row(n_experts: int, alpha: float) -> tuple[float, ...]:
    row = [1.0 / ((r + 1.0) ** alpha) for r in range(n_experts)]
    total = sum(row)
    return tuple(v / total for v in row)


def _default_layer_weights(spec: ModelArchSpec) -> list[float]:
    return [1.35 if i <= 2 else (0.90 if spec.family == "qwen4" and i % 4 == 3 else 1.00) for i in range(spec.n_moe_layers)]


def _default_zipf_scores(spec: ModelArchSpec) -> list[tuple[float, ...]]:
    tail = max(0, spec.n_moe_layers - 6)
    return [
        _zipf_row(spec.experts_per_layer, 0.88 if i <= 2 else (0.72 if spec.family == "qwen4" and i % 4 == 3 else (0.82 if i >= tail else 0.78)))
        for i in range(spec.n_moe_layers)
    ]


def allocate_moe_slots(spec: ModelArchSpec, total_slots: int, *, min_per_layer: int = 4) -> MoePinSummary:
    """Concave-knapsack nonuniform MoE expert slot allocator across all MoE layers."""
    if not spec.is_moe or spec.total_routed_experts == 0:
        return MoePinSummary(False, 0, 0, 0, 0, 0, 100.0, 1.0, 0, 0, ())
    n_layers, e_per_layer, total_experts = spec.n_moe_layers, spec.experts_per_layer, spec.total_routed_experts
    clamped = max(0, min(int(total_slots), total_experts))
    if clamped == total_experts:
        slots, hit_rate = [e_per_layer] * n_layers, 1.0
    elif clamped == 0:
        slots, hit_rate = [0] * n_layers, 0.0
    else:
        zipf, weights = _default_zipf_scores(spec), _default_layer_weights(spec)
        base_min = max(0, min(min_per_layer, clamped // n_layers, e_per_layer))
        remaining=clamped-base_min*n_layers
        cold=total_experts-clamped
        if remaining<=cold:
            slots=[base_min]*n_layers
            heap=[(-(weights[i]*zipf[i][base_min]),i) for i in range(n_layers) if base_min<e_per_layer]
            heapq.heapify(heap)
            while remaining>0 and heap:
                _,i=heap[0]
                slots[i]+=1
                remaining-=1
                if slots[i]<e_per_layer:
                    heapq.heapreplace(heap,(-(weights[i]*zipf[i][slots[i]]),i))
                else:heapq.heappop(heap)
        else:
            # Same concave greedy ordering, approached from the cold tail:
            # lower score removed first; higher layer index removed on ties.
            # Near full residency costs only O(cold experts log layers).
            slots=[e_per_layer]*n_layers
            heap=[(weights[i]*zipf[i][e_per_layer-1],-i) for i in range(n_layers) if e_per_layer>base_min]
            heapq.heapify(heap)
            while cold>0 and heap:
                _,neg=heap[0];i=-neg
                slots[i]-=1;cold-=1
                if slots[i]>base_min:
                    heapq.heapreplace(heap,(weights[i]*zipf[i][slots[i]-1],-i))
                else:heapq.heappop(heap)
        hit_rate = sum(sum(zipf[i][: slots[i]]) for i in range(n_layers)) / float(n_layers)
    pinned = sum(slots)
    return MoePinSummary(
        True, n_layers, e_per_layer, total_experts, pinned, total_experts - pinned,
        round(100.0 * pinned / float(total_experts), 2), round(hit_rate, 4), min(slots), max(slots), tuple(slots),
    )


def _classify_bottleneck(t_comp: float, t_vram: float, t_ram: float) -> str:
    return "WMMA_COMPUTE" if t_comp >= (t_vram + t_ram) else ("RAM_BW" if t_ram > t_vram else "VRAM_BW")


def estimate_roofline(
    spec: ModelArchSpec, qspec: QuantVariant, kv_bd: KvBreakdown, moe_pin: MoePinSummary,
    *, vram_weights_gib: float, ram_weights_gib: float, ple_active: bool, ctx_tokens: int,
    hw: HardwareBudget = DEFAULT_HW, prefill_batch: int = 512, decode_eval_ctx: int | None = None,
) -> RooflineEstimate:
    """First-principles RX 7800 XT (624 GB/s, 74.6 TFLOPS) + 9700X (55 GB/s) roofline model."""
    for name in ("vram_peak_bw_gbs", "vram_sustained_bw_gbs", "ram_bw_gbs", "wmma_peak_tflops", "wmma_sustained_tflops"):
        val = getattr(hw, name)
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(f"HardwareBudget.{name} must be finite and > 0, got {val}")
    if not (math.isfinite(vram_weights_gib) and math.isfinite(ram_weights_gib)):
        raise ValueError("vram_weights_gib and ram_weights_gib must be finite")
    if prefill_batch < 1:
        raise ValueError(f"prefill_batch must be >= 1, got {prefill_batch}")

    def _phase(vram_gb: float, ram_gb: float, flops: float) -> tuple[float, float, str]:
        tv, tr, tc = vram_gb / hw.vram_peak_bw_gbs, ram_gb / hw.ram_bw_gbs, flops / (hw.wmma_peak_tflops * 1e12)
        t_peak = max(tv + tr, tc, 1e-9)
        t_sust = max((vram_gb / hw.vram_sustained_bw_gbs) + tr, flops / (hw.wmma_sustained_tflops * 1e12), 1e-9)
        return t_peak, t_sust, _classify_bottleneck(tc, tv, tr)

    if spec.is_moe:
        trunk_gb = min(vram_weights_gib, qspec.trunk_gib) * GIB_TO_GB
        active_routed = max(0.0, qspec.weights_gib - qspec.trunk_gib) * (spec.active_experts_per_tok / max(1, spec.experts_per_layer)) * GIB_TO_GB
        hit = moe_pin.expected_vram_hit_rate
        vram_wt_gb = trunk_gb + active_routed * hit
        ram_wt_gb = active_routed * (1.0 - hit) + max(0.0, qspec.trunk_gib - vram_weights_gib) * GIB_TO_GB
    else:
        vram_wt_gb, ram_wt_gb = vram_weights_gib * GIB_TO_GB, ram_weights_gib * GIB_TO_GB

    eff_ctx = decode_eval_ctx if decode_eval_ctx is not None else min(ctx_tokens, max(32768, ctx_tokens // 2))
    ctx_frac = max(0.0, min(1.0, eff_ctx / max(1, ctx_tokens)))
    if kv_bd.kv_placement == "NOSI_HOT_VRAM_COLD_RAM":
        kv_v_gb, kv_r_gb = (kv_bd.kv_vram_mib / MIB_PER_GIB) * GIB_TO_GB, min(0.064, (kv_bd.kv_ram_mib / MIB_PER_GIB) * 0.02) * GIB_TO_GB
    elif kv_bd.kv_placement == "PINNED_DDR5_RAM":
        kv_v_gb, kv_r_gb = 0.0, (kv_bd.kv_ram_mib / MIB_PER_GIB) * ctx_frac * GIB_TO_GB
    else:
        kv_v_gb, kv_r_gb = (kv_bd.kv_vram_mib / MIB_PER_GIB) * ctx_frac * GIB_TO_GB, 0.0

    decode_v_gb = vram_wt_gb + kv_v_gb
    decode_r_gb = ram_wt_gb + kv_r_gb + ((spec.n_layers * spec.hidden_dim * 2.0) / 1e9 if ple_active else 0.0)
    t_dec_p, t_dec_s, dec_bn = _phase(decode_v_gb, decode_r_gb, 2.0 * spec.active_params_b * 1e9)

    pf_flops = (2.0 * spec.active_params_b * 1e9 * prefill_batch) + (2.0 * spec.n_layers * (prefill_batch ** 2) * spec.hidden_dim)
    if spec.is_moe:
        cov = min(1.0, (prefill_batch * spec.active_experts_per_tok) / max(1, spec.experts_per_layer))
        pf_v_gb = (min(vram_weights_gib, qspec.trunk_gib) + max(0.0, vram_weights_gib - qspec.trunk_gib) * cov) * GIB_TO_GB
        pf_r_gb = ram_weights_gib * cov * GIB_TO_GB
    else:
        pf_v_gb, pf_r_gb = vram_weights_gib * GIB_TO_GB, ram_weights_gib * GIB_TO_GB
    t_pf_p, t_pf_s, pf_bn = _phase(pf_v_gb, pf_r_gb, pf_flops)

    return RooflineEstimate(
        round(decode_v_gb, 4), round(decode_r_gb, 4), round(1.0 / t_dec_p, 2), round(1.0 / t_dec_s, 2), dec_bn,
        prefill_batch, round(pf_flops / max(1.0, (pf_v_gb + pf_r_gb) * 1e9), 2), round(hw.ridge_point_flops_per_byte, 2),
        round(prefill_batch / t_pf_p, 1), round(prefill_batch / t_pf_s, 1), pf_bn,
    )


def estimate_quant_bpw(quant: str) -> float:
    """Quantization-agnostic bits-per-weight estimator for arbitrary GGUF/MIX/custom quant names."""
    q = quant.strip().upper()
    if m := _RE_BPW.search(q):
        val = float(m.group(1))
        if math.isfinite(val):
            return max(1.0, min(32.0, val))
    return next((bpw for tok, bpw in _QUANT_BPW_TABLE if tok in q), 4.75)


def _resolve_quant_variant(spec: ModelArchSpec, quant: str) -> QuantVariant:
    if quant in spec.quants:
        return spec.quants[quant]
    if not quant or not quant.strip():
        raise ValueError(f"Empty quant name for {spec.key}")
    bpw, ref = estimate_quant_bpw(quant), next(iter(spec.quants.values()), None)
    if ref is not None and ref.eff_bpw > 0.0:
        scale = bpw / ref.eff_bpw
        w_gib, t_gib = round(ref.weights_gib * scale, 3), round(ref.trunk_gib * scale, 3)
    else:
        w_gib = t_gib = round((getattr(spec, "total_params_b", 7.0) * bpw) / 8.0, 3)
    q_up = quant.upper()
    return QuantVariant(quant, w_gib, bpw, t_gib, 92.0, is_iq2_or_sub3=("IQ2" in q_up or bpw < 3.0), is_fp8=("FP8" in q_up))


def pack_model(
    spec: ModelArchSpec, quant: str, ctx_tokens: int, *, kv_format: str = "k8v4",
    ple_quant: str | None = None, hw: HardwareBudget = DEFAULT_HW, nosi: bool | None = None,
    strip_unused_embd: bool = True, q6_q8_packed: bool = False, statetier_int8: bool = True,
    fr_spec_48k: bool = True, checkpoints: int = DEFAULT_CHECKPOINTS, strict_kld_gate: bool = False,
) -> PackVerdict:
    """Place a dense or MoE model within the specified VRAM and RAM limits."""
    if not isinstance(quant, str) or not quant.strip():
        raise ValueError(f"Unknown quant {quant!r} for {spec.key}. Available: {sorted(spec.quants)}")
    if isinstance(ctx_tokens, bool) or ctx_tokens <= 0:
        raise ValueError(f"ctx_tokens must be > 0, got {ctx_tokens}")
    if checkpoints < 0:
        raise ValueError(f"checkpoints must be >= 0, got {checkpoints}")
    for cap_name in ("vram_cap_gib", "ram_cap_gib"):
        cap_v = getattr(hw, cap_name)
        if not (math.isfinite(cap_v) and cap_v > 0.0):
            raise ValueError(f"HardwareBudget.{cap_name} must be finite and > 0, got {cap_v}")

    kv_key = normalize_kv_format(kv_format)
    kv_spec, qspec = KV_FORMATS[kv_key], _resolve_quant_variant(spec, quant)
    violations: list[str] = []
    warnings: list[str] = []

    if qspec.is_fp8 or "FP8" in quant.upper():
        warnings.append("FP8_NATIVE_WMMA_UNAVAILABLE_ON_GFX1101: verify actual conversion/kernel support; capacity remains an estimate.")
    if qspec.is_iq2_or_sub3:
        (violations if strict_kld_gate else warnings).append(
            f"KLD_POLICY_WARNING: {quant} is sub-3-bit/IQ2; verify against Fixed-Baseline KLD gate (<=0.005)."
        )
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
    ctx_scale_256k = ctx_tokens / 262144.0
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

    def _demote_kv_to_ram() -> None:
        nonlocal kv_ram_mib, kv_vram_mib, kv_host_meta_mib, kv_placement
        kv_ram_mib, kv_vram_mib = total_kv_mib, 0.0
        kv_host_meta_mib, kv_placement = kv_spec.host_meta_mib_per_256k * ctx_scale_256k, "PINNED_DDR5_RAM"

    if not spec.is_moe:
        if total_weights_mib + kv_vram_mib + fixed_vram_mib <= vram_cap_mib:
            vram_weights_mib, ram_weights_mib, placement_mode = total_weights_mib, 0.0, "100%_VRAM_ALL_RESIDENT"
        elif total_weights_mib + fixed_vram_mib <= vram_cap_mib and not use_nosi:
            _demote_kv_to_ram()
            vram_weights_mib, ram_weights_mib, placement_mode = total_weights_mib, 0.0, "WEIGHTS_IN_VRAM_PINNED_DDR5_KV"
        else:
            avail_wt = max(0.0, vram_cap_mib - fixed_vram_mib - kv_vram_mib)
            mib_per_layer = total_weights_mib / max(1, spec.n_layers)
            vram_layers = min(spec.n_layers, int(math.floor(avail_wt / max(1e-6, mib_per_layer))))
            vram_weights_mib = vram_layers * mib_per_layer
            ram_weights_mib, placement_mode = max(0.0, total_weights_mib - vram_weights_mib), "DENSE_LAYER_SPLIT_DDR5"
            warnings.append(f"DENSE_DDR5_SPILL: {spec.n_layers - vram_layers}/{spec.n_layers} layers in DDR5; decode is RAM-BW bound.")
        moe_pin = allocate_moe_slots(spec, 0)
        total_vram_mib = vram_weights_mib + kv_vram_mib + fixed_vram_mib
    else:
        expert_mib = max(0.0, total_weights_mib - trunk_mib) / max(1, spec.total_routed_experts)
        non_expert_vram = trunk_mib + kv_vram_mib + fixed_vram_mib
        if non_expert_vram > vram_cap_mib and not use_nosi and kv_vram_mib > 0.0:
            _demote_kv_to_ram()
            non_expert_vram = trunk_mib + fixed_vram_mib
        max_fit = min(spec.total_routed_experts, int(math.floor(max(0.0, vram_cap_mib - non_expert_vram) / expert_mib))) if expert_mib > 0.0 else spec.total_routed_experts
        moe_pin = allocate_moe_slots(spec, max_fit)
        pinned_mib, ram_weights_mib = moe_pin.pinned_slots * expert_mib, moe_pin.cold_slots * expert_mib
        vram_weights_mib, total_vram_mib = trunk_mib + pinned_mib, non_expert_vram + pinned_mib
        placement_mode = (
            "100%_VRAM_ALL_RESIDENT" if moe_pin.cold_slots == 0 and kv_ram_mib == 0.0
            else "MOE_100%_EXPERTS_VRAM_HYBRID_KV" if moe_pin.cold_slots == 0
            else "MOE_HYBRID_VRAM_HOT_EXPERTS" if moe_pin.pinned_slots > 0
            else "MOE_HOST_EXPERTS_CAPACITY_ESTIMATE" if non_expert_vram<=vram_cap_mib
            else "VRAM_EXCEEDED_NON_EXPERT_CORE"
        )

    gdn_ckpts_mib = checkpoints * (STATETIER_INT8_CKPT_MIB if statetier_int8 else GDN_FP32_CKPT_MIB) if spec.has_gdn else 0.0
    total_ram_mib = hw.os_baseline_ram_gib * MIB_PER_GIB + ple_ram_mib + kv_ram_mib + kv_host_meta_mib + gdn_ckpts_mib + ram_weights_mib
    vram_used_gib, ram_used_gib = total_vram_mib / MIB_PER_GIB, total_ram_mib / MIB_PER_GIB
    vram_headroom_gib, free_ram_gib = hw.vram_cap_gib - vram_used_gib, hw.total_system_ram_gib - ram_used_gib

    vram_ok = vram_used_gib <= hw.vram_cap_gib + 1e-6
    if spec.is_moe and moe_pin.pinned_slots == 0 and vram_ok:
        warnings.append("NO_RESIDENT_EXPERTS: capacity may fit in RAM; actual host expert backend and speed need verification.")
    if not vram_ok:
        violations.append(f"VRAM_CAP_EXCEEDED: {vram_used_gib:.2f} GiB > {hw.vram_cap_gib:.2f} GiB cap.")
    ram_ok = ram_used_gib <= hw.ram_cap_gib + 1e-6
    if not ram_ok:
        violations.append(f"RAM_CAP_EXCEEDED: {ram_used_gib:.2f} GiB > {hw.ram_cap_gib:.2f} GiB cap (free {free_ram_gib:.2f} GiB < {hw.total_system_ram_gib - hw.ram_cap_gib:.2f} GiB).")

    ssd_spill_gib = max(0.0, vram_used_gib - hw.vram_cap_gib) + max(0.0, ram_used_gib - hw.ram_cap_gib)
    zero_ssd_ok = vram_ok and ram_ok and (ssd_spill_gib <= 1e-6)
    kv_bd = KvBreakdown(round(g_kv_mib, 2), round(s_kv_mib, 2), round(total_kv_mib, 2), round(kv_vram_mib, 2), round(kv_ram_mib, 2), round(kv_host_meta_mib, 2), kv_placement)
    roofline = estimate_roofline(
        spec, qspec, kv_bd, moe_pin, vram_weights_gib=vram_weights_mib / MIB_PER_GIB,
        ram_weights_gib=ram_weights_mib / MIB_PER_GIB, ple_active=(resolved_ple is not None), ctx_tokens=ctx_tokens, hw=hw,
    )
    env_vars: dict[str, str] = {
        "HIP_VISIBLE_DEVICES": "0", "STRATA_HIP_GRAPH": "0", "STRATA_HIP_VMM": "0",
        "STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB": str(int(WDDM_ANTI_SAWTOOTH_RESERVE_MIB)),
        "STRATA_PLE_RAM_NOPIN": "1" if resolved_ple is not None else "0",
        "STRATA_KV_FORMAT": kv_spec.cli_value,
        "STRATA_NOSI_HOT_KV_MIB": str(int(NOSI_HOT_KV_MIB)) if use_nosi else "0",
    }
    if spec.family == "qwen4":
        env_vars.update({
            "STRATA_Q6_PACKED": "1" if q6_q8_packed else "0", "STRATA_Q8_PACKED": "1" if q6_q8_packed else "0",
            "STRATA_Q8_INPLACE": "0" if q6_q8_packed else "1", "STRATA_STATETIER_INT8": "1" if statetier_int8 else "0",
        })
    elif spec is MODEL_CATALOG.get("nemochonk_nano_95b_a7b"):
        # Only the explicit historical geometry preset has these DSA/shared
        # expert constants. A future family member needs its own actual data.
        env_vars.update({
            "STRATA_NEMOCHONK_TRUNK_BLOCKS": "40",
            "STRATA_NEMOCHONK_GDP_LAYERS": "32",
            "STRATA_NEMOCHONK_DSA_LAYERS": "8",
            "STRATA_NEMOCHONK_DSA_TOPK": "2048",
            "STRATA_NEMOCHONK_MOE_EXPERTS": "512",
            "STRATA_NEMOCHONK_MOE_TOPK": "10",
            "STRATA_NEMOCHONK_SHARED_EXPERTS": "1",
        })

    return PackVerdict(
        spec.key, spec.name, spec.family, quant, resolved_ple, kv_key, ctx_tokens, placement_mode,
        "PASS" if (zero_ssd_ok and not violations) else "FAIL", zero_ssd_ok, vram_ok, ram_ok,
        round(total_vram_mib, 2), round(vram_used_gib, 4), round(hw.vram_cap_gib, 2), round(vram_headroom_gib, 4),
        round(total_ram_mib, 2), round(ram_used_gib, 4), round(hw.ram_cap_gib, 2), round(free_ram_gib, 4),
        round(ssd_spill_gib, 4), round(vram_weights_mib / MIB_PER_GIB, 4), round(ram_weights_mib / MIB_PER_GIB, 4),
        round(ple_ram_mib / MIB_PER_GIB, 4), kv_bd, moe_pin, roofline,
        tuple(violations), tuple(warnings), env_vars, UNSET_ENV_GUARDRAILS,
    )


def plan_matrix(
    spec: ModelArchSpec, ctx_tokens: int, *, kv_format: str = "k8v4",
    hw: HardwareBudget = DEFAULT_HW, strict_kld_gate: bool = False,
) -> list[PackVerdict]:
    """Evaluate all quant x PLE combinations for a model and sort PASS configs first."""
    ple_choices: list[str | None] = list(spec.ple_variants) if spec.ple_variants else [None]
    results = [
        pack_model(spec, q, ctx_tokens, kv_format=kv_format, ple_quant=p, hw=hw, strict_kld_gate=strict_kld_gate)
        for q in spec.quants for p in ple_choices
    ]
    results.sort(key=lambda r: (0 if r.verdict == "PASS" else 1, -r.roofline.decode_toks_sustained, r.ram_used_gib))
    return results


def verdict_to_dict(v: PackVerdict) -> dict[str, Any]:
    data = asdict(v)
    data["moe_pin"]["layer_slots"] = list(v.moe_pin.layer_slots)
    data["violations"], data["warnings"], data["unset_env_vars"] = list(v.violations), list(v.warnings), list(v.unset_env_vars)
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


RTX3060_SECONDARY_VRAM_CAP_MIB: float = 12157.0
RTX3060_NV_SCRATCH_MIB: float = 160.0
RTX3060_PEAK_BW_GBS: float = 360.0
PCIE_GEN3_X4_EFF_BW_GBS: float = 3.2


@dataclass(frozen=True)
class DualGpuPackPlan:
    model_key: str
    model_name: str
    quant: str
    ple_quant: str | None
    kv_format: str
    ctx_tokens: int
    strategy: str
    verdict: str
    zero_ssd_ok: bool
    amd_vram_used_mib: float
    amd_vram_cap_mib: float
    amd_headroom_mib: float
    nv_vram_used_mib: float
    nv_vram_cap_mib: float
    nv_headroom_mib: float
    combined_vram_used_mib: float
    combined_vram_cap_mib: float
    ram_used_mib: float
    ram_cap_mib: float
    ssd_spill_mib: float
    amd_weights_mib: float
    nv_weights_mib: float
    ram_weights_mib: float
    ple_placement: str
    ple_nv_vram_mib: float
    ple_ram_mib: float
    kv_vram_mib: float
    kv_ram_mib: float
    violations: tuple[str, ...]
    notes: tuple[str, ...]


def pack_model_dual_gpu(
    spec: ModelArchSpec,
    quant: str,
    ctx_tokens: int,
    *,
    kv_format: str = "fp16",
    ple_quant: str | None = None,
    hw: HardwareBudget = DEFAULT_HW,
    nv_vram_cap_mib: float = RTX3060_SECONDARY_VRAM_CAP_MIB,
    amd_safety_margin_mib: float = 192.0,
    strip_unused_embd: bool = True,
    dflash2_override_mib: float | None = None,
    residency_priority: str = "ple",
) -> DualGpuPackPlan:
    """Plan 0-SSD 28 GB heterogeneous 2-GPU placement (RX 7800 XT + RTX 3060 12 GB).

    Prioritizes:
      1. PLE-enabled models (e.g. Qwen4-35B-A3B): place Q4/Q5_1 PLE directly in RTX 3060 VRAM
         (360 GB/s GDDR6, freeing 11.45+ GiB of host DDR5 RAM for 1M KV / zero swap).
      2. Dense & MoE models (e.g. Muse-Glimmer-1.5-30B Q4_K_M, Gemma 4 31B Q4_0, Gemma 4 26B Q8_0):
         split FFN columns / cold MoE experts onto RTX 3060 VRAM so 100% of weights and
         uncompressed KV fit across the combined 28,029 MiB VRAM pool with 0 B swap.
    """
    if isinstance(ctx_tokens, bool) or ctx_tokens <= 0:
        raise ValueError(f"ctx_tokens must be > 0, got {ctx_tokens}")
    if type(nv_vram_cap_mib) not in (int,float) or not math.isfinite(nv_vram_cap_mib) or nv_vram_cap_mib<0:
        raise ValueError("secondary VRAM budget must be finite and nonnegative")
    for name,value in (("amd_safety_margin_mib",amd_safety_margin_mib),("dflash2_override_mib",dflash2_override_mib)):
        if value is not None and (type(value) not in (int,float) or not math.isfinite(value) or value<0):
            raise ValueError(f"{name} must be finite and nonnegative")
    if residency_priority not in ("ple","weights"):
        raise ValueError("residency_priority must be ple or weights")
    for name,value in (("primary VRAM",hw.vram_cap_gib),("host RAM",hw.ram_cap_gib)):
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise ValueError(f"{name} budget must be positive and finite")

    kv_key = normalize_kv_format(kv_format)
    kv_spec = KV_FORMATS[kv_key]
    qspec = _resolve_quant_variant(spec, quant)
    violations: list[str] = []
    notes: list[str] = []

    if qspec.is_fp8 or "FP8" in quant.upper():
        notes.append("FP8_NATIVE_WMMA_UNAVAILABLE_ON_GFX1101: verify actual conversion/kernel support; capacity remains an estimate.")

    resolved_ple: str | None = None
    ple_total_mib = 0.0
    if spec.ple_params_b > 0.0:
        if ple_quant is None:
            resolved_ple = "Q4" if "Q4" in spec.ple_variants else next(iter(spec.ple_variants), None)
        elif ple_quant.lower() != "none":
            if ple_quant not in spec.ple_variants:
                raise ValueError(f"Unknown PLE quant {ple_quant!r} for {spec.key}. Available: {sorted(spec.ple_variants)}")
            resolved_ple = ple_quant
        if resolved_ple is not None:
            ple_total_mib = spec.ple_variants[resolved_ple].ram_gib * MIB_PER_GIB

    _, _, total_kv_mib = compute_kv_mib(spec, ctx_tokens, kv_key)
    strip_save = qspec.strip_embd_save_mib if (strip_unused_embd and qspec.supports_strip_embd) else 0.0
    total_weights_mib = max(0.0, qspec.weights_gib * MIB_PER_GIB - strip_save)
    drafter_mib = dflash2_override_mib if dflash2_override_mib is not None else spec.mtp_head_mib
    head_screen_mib = 502.0 if spec.family == "glimmer" and drafter_mib > 0.0 else 0.0
    amd_fixed_mib = (
        spec.runtime_scratch_mib
        + drafter_mib
        + head_screen_mib
        + (spec.gdn_active_vram_mib if spec.has_gdn else 0.0)
        + (FR_SPEC_48K_VRAM_MIB if spec.has_fr_spec_48k else 0.0)
    )

    amd_cap_mib = hw.vram_cap_mib
    nv_avail_mib = max(0.0, nv_vram_cap_mib - RTX3060_NV_SCRATCH_MIB)
    ple_nv_mib = 0.0
    ple_ram_mib = 0.0
    ple_placement = "NONE"

    if ple_total_mib > 0.0 and residency_priority=="ple":
        if ple_total_mib <= nv_avail_mib:
            ple_nv_mib = ple_total_mib
            ple_placement = "RTX3060_VRAM_100%_RESIDENT"
            notes.append(
                f"100% of {resolved_ple} PLE ({ple_total_mib / MIB_PER_GIB:.2f} GiB) resident in RTX 3060 GDDR6 "
                f"(360 GB/s vs 55 GB/s DDR5, 0 GiB host RAM for PLE)."
            )
        else:
            ple_nv_mib = nv_avail_mib
            ple_ram_mib = ple_total_mib - ple_nv_mib
            ple_placement = "RTX3060_VRAM_HOT_SPLIT_RAM"
            notes.append(
                f"Hot {ple_nv_mib / MIB_PER_GIB:.2f} GiB of {resolved_ple} PLE in RTX 3060 VRAM; "
                f"{ple_ram_mib / MIB_PER_GIB:.2f} GiB cold tail in DDR5 RAM."
            )

    nv_free_for_weights = max(0.0, nv_avail_mib - ple_nv_mib)
    amd_usable_mib = max(0.0, amd_cap_mib - amd_safety_margin_mib)

    kv_vram_mib = total_kv_mib
    kv_ram_mib = 0.0
    kv_host_meta_mib = 0.0
    if (amd_fixed_mib + kv_vram_mib > amd_usable_mib or
            amd_fixed_mib + kv_vram_mib + total_weights_mib > amd_usable_mib + nv_free_for_weights):
        # Demote KV to pinned DDR5 RAM if even combined 28 GB VRAM cannot hold weights + KV
        kv_ram_mib = total_kv_mib
        kv_vram_mib = 0.0
        kv_host_meta_mib = kv_spec.host_meta_mib_per_256k * (ctx_tokens / 262144.0)
        notes.append("KV planned in physical DDR5 RAM because primary-only KV/fixed buffers or total resident budget exceed available GPU memory; no automatic runtime spill.")

    amd_wt_cap = max(0.0, amd_usable_mib - amd_fixed_mib - kv_vram_mib)
    if total_weights_mib <= amd_wt_cap:
        amd_weights_mib = total_weights_mib
        nv_weights_mib = 0.0
        ram_weights_mib = 0.0
    else:
        need_offload = total_weights_mib - amd_wt_cap
        nv_weights_mib = min(need_offload, nv_free_for_weights)
        amd_weights_mib = min(total_weights_mib - nv_weights_mib, amd_wt_cap)
        ram_weights_mib = max(0.0, total_weights_mib - amd_weights_mib - nv_weights_mib)

    if ple_total_mib>0 and residency_priority=="weights":
        ple_nv_mib=min(ple_total_mib,max(0.0,nv_avail_mib-nv_weights_mib))
        ple_ram_mib=ple_total_mib-ple_nv_mib
        ple_placement=("RTX3060_VRAM_100%_RESIDENT" if ple_ram_mib==0 else
                       "RTX3060_VRAM_HOT_SPLIT_RAM" if ple_nv_mib>0 else "DDR5_RAM")
        notes.append("Explicit weight-first policy: fill secondary resident weight budget before PLE; retain remainder in physical RAM only.")
    elif ple_total_mib>0 and ple_nv_mib==0:
        ple_placement="DDR5_RAM"

    if ple_nv_mib > 0.0 and nv_weights_mib == 0.0:
        strategy = "PLE_RESIDENT_RTX3060"
    elif spec.is_moe and nv_weights_mib > 0.0:
        strategy = "MOE_EXPERT_SPLIT_2GPU"
    elif nv_weights_mib > 0.0:
        strategy = "FFN_COLUMN_SPLIT_2GPU"
    elif ram_weights_mib>0:
        strategy = "AMD_PLUS_RAM_CAPACITY_ESTIMATE"
    else:
        strategy = "SINGLE_AMD_SUFFICIENT"

    amd_used_mib = amd_fixed_mib + kv_vram_mib + amd_weights_mib
    nv_used_mib = (RTX3060_NV_SCRATCH_MIB + ple_nv_mib + nv_weights_mib) if (ple_nv_mib > 0.0 or nv_weights_mib > 0.0) else 0.0
    ram_used_mib = hw.os_baseline_ram_gib * MIB_PER_GIB + ple_ram_mib + kv_ram_mib + kv_host_meta_mib + ram_weights_mib

    amd_ok = amd_used_mib <= amd_usable_mib + 1e-6
    nv_ok = nv_used_mib <= nv_vram_cap_mib + 1e-6
    ram_ok = ram_used_mib <= hw.ram_cap_mib + 1e-6
    if not amd_ok:
        violations.append(f"AMD_VRAM_EXCEEDED: {amd_used_mib:.1f} MiB > {amd_usable_mib:.1f} MiB usable after explicit reserve")
    if not nv_ok:
        violations.append(f"NV_VRAM_EXCEEDED: {nv_used_mib:.1f} MiB > {nv_vram_cap_mib:.1f} MiB")
    if not ram_ok:
        violations.append(f"RAM_CAP_EXCEEDED: {ram_used_mib:.1f} MiB > {hw.ram_cap_mib:.1f} MiB")

    ssd_spill_mib = max(0.0, amd_used_mib - amd_cap_mib) + max(0.0, nv_used_mib - nv_vram_cap_mib) + max(0.0, ram_used_mib - hw.ram_cap_mib)
    zero_ssd_ok = amd_ok and nv_ok and ram_ok and ssd_spill_mib <= 1e-6

    return DualGpuPackPlan(
        model_key=spec.key,
        model_name=spec.name,
        quant=quant,
        ple_quant=resolved_ple,
        kv_format=kv_key,
        ctx_tokens=ctx_tokens,
        strategy=strategy,
        verdict="PASS" if (zero_ssd_ok and not violations) else "FAIL",
        zero_ssd_ok=zero_ssd_ok,
        amd_vram_used_mib=round(amd_used_mib, 2),
        amd_vram_cap_mib=round(amd_cap_mib, 2),
        amd_headroom_mib=round(amd_cap_mib - amd_used_mib, 2),
        nv_vram_used_mib=round(nv_used_mib, 2),
        nv_vram_cap_mib=round(nv_vram_cap_mib, 2),
        nv_headroom_mib=round(nv_vram_cap_mib - nv_used_mib, 2),
        combined_vram_used_mib=round(amd_used_mib + nv_used_mib, 2),
        combined_vram_cap_mib=round(amd_cap_mib + nv_vram_cap_mib, 2),
        ram_used_mib=round(ram_used_mib, 2),
        ram_cap_mib=round(hw.ram_cap_mib, 2),
        ssd_spill_mib=round(ssd_spill_mib, 2),
        amd_weights_mib=round(amd_weights_mib, 2),
        nv_weights_mib=round(nv_weights_mib, 2),
        ram_weights_mib=round(ram_weights_mib, 2),
        ple_placement=ple_placement,
        ple_nv_vram_mib=round(ple_nv_mib, 2),
        ple_ram_mib=round(ple_ram_mib, 2),
        kv_vram_mib=round(kv_vram_mib, 2),
        kv_ram_mib=round(kv_ram_mib, 2),
        violations=tuple(violations),
        notes=tuple(notes),
    )


def _format_dual_gpu_human(p: DualGpuPackPlan) -> str:
    ple_str = f" + PLE {p.ple_quant} ({p.ple_placement})" if p.ple_quant else ""
    lines = [
        f"=== 28 GB Dual-GPU 0-SSD Packer (RX 7800 XT + RTX 3060) [{p.verdict}] ===",
        f"Model    : {p.model_name} | Quant: {p.quant}{ple_str} | Ctx: {p.ctx_tokens:,} | KV: {p.kv_format}",
        f"Strategy : {p.strategy}",
        f"AMD VRAM : {p.amd_vram_used_mib:.1f} / {p.amd_vram_cap_mib:.1f} MiB (free {p.amd_headroom_mib:.1f} MiB)",
        f"NV  VRAM : {p.nv_vram_used_mib:.1f} / {p.nv_vram_cap_mib:.1f} MiB (free {p.nv_headroom_mib:.1f} MiB)",
        f"Combined : {p.combined_vram_used_mib:.1f} / {p.combined_vram_cap_mib:.1f} MiB | RAM: {p.ram_used_mib / MIB_PER_GIB:.2f} / {p.ram_cap_mib / MIB_PER_GIB:.2f} GiB | SSD spill: {p.ssd_spill_mib:.1f} MiB",
    ]
    if p.notes:
        lines.append("Notes    : " + " | ".join(p.notes))
    if p.violations:
        lines.append("Violations: " + "; ".join(p.violations))
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RX 7800 XT 0-SSD auto-packer. Use --vram-cap-gib 15 for display mode.")
    p.add_argument("--model",default="qwen4-35b-a3b",help="Catalog estimate or explicit model geometry")
    p.add_argument("--spec-json",type=Path,help="Explicit ModelArchSpec JSON with actual quant footprint(s)")
    p.add_argument("--quant", default=None, help="Model quant (omit with --matrix to sweep all quants)")
    p.add_argument("--ple", default=None, help="PLE quant (Q4, Q5_1, Q8_0, or none)")
    p.add_argument("--ctx", default="256K", help="Context length (e.g. 128K, 1M, or 512t for exactly 512 tokens)")
    p.add_argument("--kv", default="k8v4", help="KV cache format (fp16, q8_0, k8v4, q4_0, block_gtq_3.5b, octave_3b)")
    p.add_argument("--gpu2", choices=["off", "rtx3060"], default="off", help="Enable 28 GB 2-GPU planner (RX 7800 XT + RTX 3060 12 GB)")
    p.add_argument("--nv-vram-cap-mib", type=float, default=RTX3060_SECONDARY_VRAM_CAP_MIB)
    p.add_argument("--residency-priority",choices=("ple","weights"),default="ple",help="Explicit dual-GPU capacity plan: secondary PLE first (legacy) or weights first")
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
    try:
        ctx_tokens = parse_ctx_tokens(args.ctx)
        for flag, val in (("--vram-cap-gib", args.vram_cap_gib), ("--ram-cap-gib", args.ram_cap_gib)):
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"{flag} must be finite and > 0, got {val}")
        hw = HardwareBudget(vram_cap_gib=args.vram_cap_gib, ram_cap_gib=args.ram_cap_gib)
        if args.spec_json:
            spec=read_model_spec(args.spec_json)
        elif args.model not in MODEL_CATALOG:
            raise ValueError(f"no catalog estimate for {args.model!r}; provide --spec-json with actual geometry")
        else:
            spec = (
                build_gemma5_moe_spec(
                total_params_b=args.gemma5_total_b, active_params_b=args.gemma5_active_b,
                kv_mode=args.gemma5_kv_mode, ple_params_b=args.gemma5_ple_b,
                native_ctx=max(131072, min(1048576, ctx_tokens)),
            )
                if args.model == "gemma5-moe-template" else MODEL_CATALOG[args.model]
            )
        if args.gpu2 == "rtx3060":
            q = args.quant or next(iter(spec.quants))
            plan = pack_model_dual_gpu(
                spec, q, ctx_tokens, kv_format=args.kv, ple_quant=args.ple,
                hw=hw, nv_vram_cap_mib=args.nv_vram_cap_mib,residency_priority=args.residency_priority,
            )
            if args.json:
                d = asdict(plan)
                d["violations"] = list(plan.violations)
                d["notes"] = list(plan.notes)
                print(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False))
            else:
                print(_format_dual_gpu_human(plan))
            return 0 if plan.verdict == "PASS" else 2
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
    except (ValueError,TypeError,OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
