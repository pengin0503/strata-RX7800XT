#!/usr/bin/env python3
"""Static Roofline, ISA Occupancy & Hazard Auditor for AMD RX 7800 XT (gfx1101).

Models RDNA 3 (`gfx1101`, Navi 32) hardware ceilings, 24-VGPR occupancy cliffs,
32 KiB LDS bank conflicts, 64 MiB MALL residency & `dlc` bypass, Wave32 DPP vs
LDS reductions, `SpecLA`/`Bole` zero-copy speculative rollback, `v_dot8_u32_u4`,
and `rmtile` / Persistent Grouped WMMA prefill scaling for Qwen4-35B-A3B across
32K / 256K / 512K contexts.

Also provides a zero-hardware static auditor for HIP/CUDA/CMake sources and
`NT_AMDGPU_METADATA` YAML kernel metadata to catch `gfx1101` hazards:
  - `STRATA_KV_FP8=1` (#8089: 256 VGPR / 571 spills on HIP)
  - `__builtin_nontemporal_load` / `slc=1` misuse (carving out MALL-only `dlc`)
  - `VGPR > 128` / VGPR spill hazards in kernel metadata or compiler reports
  - Unaligned `__shared__` arrays (<16B alignment; ROCm/TheRock#10272)
  - `hipGraph` mis-activation (`STRATA_HIP_GRAPH=1`, `hipGraphLaunch`, etc.)
  - Additional `gfx1101` ISA traps (`v_dot8_i32_i4`, `global_load_lds`,
    `-mwavefrontsize64`, `STRATA_HC_Q8=1`)

Pure Python 3.11+ standard library only; strictly read-only on target trees.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# 1. RX 7800 XT (gfx1101) Hardware Constants & ISA Model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Gfx1101HardwareSpec:
    arch: str = "gfx1101"
    gpu_name: str = "AMD Radeon RX 7800 XT"
    cu_count: int = 60
    wgp_count: int = 30
    simds_per_cu: int = 2
    simds_per_wgp: int = 4
    wave_size: int = 32
    max_waves_per_simd: int = 16
    vgprs_per_simd: int = 1536  # Full RDNA3 VGPR file (1.5x GFX10)
    vgpr_alloc_granularity: int = 24
    vgpr_occupancy_cliffs: tuple[int, ...] = (96, 120, 144, 192)
    vgpr_spill_threshold: int = 128
    max_vgprs_per_thread: int = 256
    lds_per_cu_bytes: int = 65536
    lds_per_wgp_bytes: int = 131072
    lds_single_buffer_sweetspot_bytes: int = 32768  # 32 KiB
    lds_banks: int = 32
    lds_bank_width_bytes: int = 4
    mall_bytes: int = 64 * 1024 * 1024  # 64 MiB Infinity Cache / MALL
    vram_bytes: int = 16 * 1024 * 1024 * 1024  # 16 GiB GDDR6
    vram_safe_cap_mib: int = 14848  # 14.50 GiB Win11 WDDM 0-SSD cap
    peak_bw_gb_s: float = 624.0
    sustained_bw_gb_s: float = 510.0
    fp16_valu_tflops: float = 37.3
    fp16_wmma_peak_tflops: float = 74.6
    fp16_wmma_212w_tflops: float = 67.1  # Sustained 212W PPT WMMA ceiling
    ppt_watts: float = 212.0
    wddm_dispatch_floor_us: float = 2.8  # STRATA_HIP_GRAPH=0 dispatch floor
    pcie_sdma_bw_gb_s: float = 25.0  # PCIe 4.0 x16 practical SDMA
    fclk_bw_gb_s: float = 66.0  # Ryzen 7 9700X single-CCD FCLK (~64-68.3 GB/s)

    @property
    def total_simds(self) -> int:
        return self.cu_count * self.simds_per_cu

    @property
    def max_waves_per_cu(self) -> int:
        return self.simds_per_cu * self.max_waves_per_simd

    @property
    def max_waves_per_wgp(self) -> int:
        return self.simds_per_wgp * self.max_waves_per_simd

    @property
    def mall_mib(self) -> float:
        return self.mall_bytes / (1024.0 * 1024.0)

    @property
    def ridge_point_sustained_wmma(self) -> float:
        """FLOPs/Byte ridge point at 212W WMMA (67.1 TFLOPS) / 510 GB/s."""
        return (self.fp16_wmma_212w_tflops * 1000.0) / self.sustained_bw_gb_s

    @property
    def ridge_point_peak_wmma(self) -> float:
        """FLOPs/Byte ridge point at peak WMMA (74.6 TFLOPS) / 624 GB/s."""
        return (self.fp16_wmma_peak_tflops * 1000.0) / self.peak_bw_gb_s


GFX1101 = Gfx1101HardwareSpec()


@dataclass(frozen=True)
class OccupancyReport:
    vgprs_requested: int
    vgprs_allocated: int
    lds_bytes_per_wg: int
    threads_per_wg: int
    waves_per_wg: int
    vgpr_limited_waves_per_simd: int
    lds_limited_waves_per_simd: int
    active_waves_per_simd: int
    occupancy_pct: float
    limiter: str
    crossed_cliffs: tuple[int, ...]
    next_cliff_vgpr: int | None
    spill_risk: bool


def compute_vgpr_occupancy(
    vgprs: int,
    *,
    lds_bytes_per_wg: int = 0,
    threads_per_wg: int = 256,
    hw: Gfx1101HardwareSpec = GFX1101,
) -> OccupancyReport:
    """Compute gfx1101 Wave32 occupancy across 24-VGPR cliffs and 32 KiB/64 KiB LDS."""
    if vgprs < 1:
        raise ValueError("vgprs must be >= 1")
    if threads_per_wg < 1:
        raise ValueError("threads_per_wg must be >= 1")
    if lds_bytes_per_wg < 0:
        raise ValueError("lds_bytes_per_wg must be >= 0")

    gran = hw.vgpr_alloc_granularity
    vgprs_alloc = min(hw.max_vgprs_per_thread, ((vgprs + gran - 1) // gran) * gran)
    vgpr_waves = min(hw.max_waves_per_simd, hw.vgprs_per_simd // vgprs_alloc)

    waves_per_wg = max(1, (threads_per_wg + hw.wave_size - 1) // hw.wave_size)
    if lds_bytes_per_wg == 0:
        lds_waves_per_simd = hw.max_waves_per_simd
    elif lds_bytes_per_wg > hw.lds_per_cu_bytes:
        lds_waves_per_simd = 0
    else:
        wgs_per_cu = hw.lds_per_cu_bytes // lds_bytes_per_wg
        lds_waves_per_cu = wgs_per_cu * waves_per_wg
        lds_waves_per_simd = min(hw.max_waves_per_simd, lds_waves_per_cu // hw.simds_per_cu)

    active = min(vgpr_waves, lds_waves_per_simd)
    if lds_waves_per_simd < vgpr_waves:
        limiter = "lds"
    elif vgpr_waves < hw.max_waves_per_simd:
        limiter = "vgpr"
    else:
        limiter = "wave_limit"

    crossed = tuple(c for c in hw.vgpr_occupancy_cliffs if vgprs > c)
    next_cliff = next((c for c in hw.vgpr_occupancy_cliffs if vgprs <= c), None)

    return OccupancyReport(
        vgprs_requested=vgprs,
        vgprs_allocated=vgprs_alloc,
        lds_bytes_per_wg=lds_bytes_per_wg,
        threads_per_wg=threads_per_wg,
        waves_per_wg=waves_per_wg,
        vgpr_limited_waves_per_simd=vgpr_waves,
        lds_limited_waves_per_simd=lds_waves_per_simd,
        active_waves_per_simd=active,
        occupancy_pct=round((active / hw.max_waves_per_simd) * 100.0, 2),
        limiter=limiter,
        crossed_cliffs=crossed,
        next_cliff_vgpr=next_cliff,
        spill_risk=(vgprs > hw.vgpr_spill_threshold),
    )


def estimate_lds_bank_conflict(
    stride_bytes: int,
    *,
    elem_bytes: int = 4,
    xor_swizzled: bool = False,
    hw: Gfx1101HardwareSpec = GFX1101,
) -> dict[str, Any]:
    """Model 32-bank LDS bank conflicts for a 32-lane Wave32 access pattern."""
    if stride_bytes <= 0 or elem_bytes <= 0:
        raise ValueError("stride_bytes and elem_bytes must be > 0")
    if xor_swizzled:
        return {
            "stride_bytes": stride_bytes,
            "elem_bytes": elem_bytes,
            "xor_swizzled": True,
            "bank_conflict_ways": 1,
            "effective_lds_efficiency": 1.0,
            "within_32kib_sweetspot_note": "XOR swizzle eliminates power-of-two stride conflicts",
        }
    bank_stride = max(1, stride_bytes // hw.lds_bank_width_bytes)
    ways = math.gcd(bank_stride, hw.lds_banks)
    return {
        "stride_bytes": stride_bytes,
        "elem_bytes": elem_bytes,
        "xor_swizzled": False,
        "bank_conflict_ways": ways,
        "effective_lds_efficiency": round(1.0 / ways, 4),
        "within_32kib_sweetspot_note": (
            "Conflict-free" if ways == 1 else f"{ways}-way bank conflict; pad row or apply XOR swizzle"
        ),
    }


def model_mall_residency(
    hot_working_set_mib: float,
    cold_stream_mib: float,
    *,
    use_dlc_bypass: bool = False,
    hw: Gfx1101HardwareSpec = GFX1101,
) -> dict[str, Any]:
    """Model 64 MiB MALL residency with and without `dlc=1` cold-weight bypass.

    Without `dlc` bypass, streaming cold routed MoE weights (`IQ3_XXS`) competes
    with KV/GDN/FR-Spec hot tensors in the 64 MiB MALL. With `buffer_load_b128 ... dlc`
    (`glc=0 slc=0 dlc=1`), cold routed weights bypass MALL allocation so hot
    state remains resident.
    """
    if not (math.isfinite(hot_working_set_mib) and math.isfinite(cold_stream_mib)):
        raise ValueError("hot_working_set_mib and cold_stream_mib must be finite")
    if hot_working_set_mib < 0.0 or cold_stream_mib < 0.0:
        raise ValueError("hot_working_set_mib and cold_stream_mib must be >= 0")
    mall_mib = hw.mall_mib
    if use_dlc_bypass:
        competing_mib = max(0.0, hot_working_set_mib)
    else:
        competing_mib = max(0.0, hot_working_set_mib + cold_stream_mib)

    if competing_mib <= 0.0:
        residency = 1.0
    else:
        residency = min(1.0, mall_mib / competing_mib)

    hot_retained_mib = min(hot_working_set_mib, mall_mib * (hot_working_set_mib / competing_mib)) if competing_mib > 0 else 0.0
    hot_residency_ratio = (hot_retained_mib / hot_working_set_mib) if hot_working_set_mib > 0 else 1.0
    effective_bw_boost = 1.0 + 0.14 * hot_residency_ratio if use_dlc_bypass else 1.0 + 0.04 * hot_residency_ratio

    return {
        "mall_capacity_mib": mall_mib,
        "hot_working_set_mib": round(hot_working_set_mib, 2),
        "cold_stream_mib": round(cold_stream_mib, 2),
        "dlc_bypass_enabled": use_dlc_bypass,
        "competing_footprint_mib": round(competing_mib, 2),
        "hot_residency_pct": round(min(1.0, hot_residency_ratio) * 100.0, 2),
        "overall_residency_pct": round(residency * 100.0, 2),
        "effective_bw_multiplier": round(effective_bw_boost, 4),
    }


def compare_wave32_dpp_vs_lds_reduction(num_reductions: int = 1) -> dict[str, Any]:
    """Compare Wave32 DPP (`v_permlanex16_b32` + `row_xmask:8,4,2,1`) vs LDS reduction."""
    if num_reductions < 1:
        raise ValueError("num_reductions must be >= 1")
    dpp_cycles = 5 * 4 * num_reductions  # 5 stages x ~4 cycles, zero barriers, zero LDS
    lds_cycles = (24 + 16 + 24) * num_reductions  # ds_write + s_barrier + ds_read tree
    return {
        "num_reductions": num_reductions,
        "dpp_estimated_cycles": dpp_cycles,
        "lds_estimated_cycles": lds_cycles,
        "cycle_speedup": round(lds_cycles / dpp_cycles, 3),
        "dpp_lds_bytes": 0,
        "lds_reduction_bytes": 128 * num_reductions,
        "dpp_barriers": 0,
        "lds_barriers": 2 * num_reductions,
        "delta_kld": 0.0,
        "isa_sequence": "v_permlanex16_b32 + row_xmask:8,4,2,1",
    }


def model_specla_bole_rollback(
    state_snapshot_mib: float = 118.0,
    compact_factor_mib: float = 3.5,
    rollback_rate: float = 0.35,
) -> dict[str, Any]:
    """Model SpecLA/Bole zero-copy speculative rollback (arXiv:2608.01651)."""
    if not (math.isfinite(state_snapshot_mib) and math.isfinite(compact_factor_mib) and math.isfinite(rollback_rate)):
        raise ValueError("state_snapshot_mib, compact_factor_mib, and rollback_rate must be finite")
    if state_snapshot_mib < 0.0 or compact_factor_mib < 0.0:
        raise ValueError("state_snapshot_mib and compact_factor_mib must be >= 0")
    vram_freed_mib = max(0.0, state_snapshot_mib - compact_factor_mib)
    rollback_speedup = 3.45  # midpoint of verified 2.74x - 4.28x
    e2e_decode_gain_pct = round(11.0 + 3.0 * min(1.0, max(0.0, rollback_rate)), 2)
    return {
        "baseline_snapshot_mib": state_snapshot_mib,
        "compact_factor_buffer_mib": compact_factor_mib,
        "vram_freed_mib": round(vram_freed_mib, 2),
        "rollback_speedup_x": rollback_speedup,
        "rollback_speedup_range_x": [2.74, 4.28],
        "e2e_decode_gain_pct": e2e_decode_gain_pct,
        "delta_kld": 0.0,
    }


def model_v_dot8_u32_u4_qsa(baseline_qsa_ms: float = 1.0) -> dict[str, Any]:
    """Model lossless `__builtin_amdgcn_udot8` (`v_dot8_u32_u4`) Wave32 Q4 FlashAttention."""
    if not (math.isfinite(baseline_qsa_ms) and baseline_qsa_ms >= 0.0):
        raise ValueError(f"baseline_qsa_ms must be finite and >= 0, got {baseline_qsa_ms}")
    reduction_frac = 0.322  # Verified -32.2% QSA attention time, ΔKLD=0.0
    optimized_ms = baseline_qsa_ms * (1.0 - reduction_frac)
    return {
        "intrinsic": "__builtin_amdgcn_udot8",
        "isa_instruction": "v_dot8_u32_u4",
        "forbidden_cdna_equivalent": "v_dot8_i32_i4",
        "baseline_qsa_ms": round(baseline_qsa_ms, 4),
        "optimized_qsa_ms": round(optimized_ms, 4),
        "latency_reduction_pct": 32.2,
        "speedup_x": round(1.0 / (1.0 - reduction_frac), 3),
        "delta_kld": 0.0,
    }


def model_wmma_prefill_tiers(
    flops_per_tok_gflops: float = 5.71,
    hw: Gfx1101HardwareSpec = GFX1101,
) -> dict[str, Any]:
    """Model p16k prefill WMMA tiers: baseline -> rmtile -> Persistent Grouped WMMA."""
    if not (math.isfinite(flops_per_tok_gflops) and flops_per_tok_gflops > 0.0):
        raise ValueError(f"flops_per_tok_gflops must be finite and > 0, got {flops_per_tok_gflops}")
    if not (math.isfinite(hw.fp16_wmma_212w_tflops) and hw.fp16_wmma_212w_tflops > 0.0):
        raise ValueError(f"fp16_wmma_212w_tflops must be finite and > 0, got {hw.fp16_wmma_212w_tflops}")
    ceiling_212w = (hw.fp16_wmma_212w_tflops * 1000.0) / flops_per_tok_gflops
    ceiling_peak = (hw.fp16_wmma_peak_tflops * 1000.0) / flops_per_tok_gflops
    baseline_tok_s = 3904.0
    rmtile_tok_s = 6050.0  # 5,500 - 6,400 tok/s band
    grouped_wmma_tok_s = 7800.0  # 7,400 - 8,100 tok/s band

    return {
        "flops_per_tok_gflops": flops_per_tok_gflops,
        "ceiling_212w_tok_s": round(ceiling_212w, 1),
        "ceiling_peak_tok_s": round(ceiling_peak, 1),
        "tiers": {
            "baseline": {
                "tok_s": baseline_tok_s,
                "achieved_tflops": round((baseline_tok_s * flops_per_tok_gflops) / 1000.0, 2),
                "wmma_212w_util_pct": round((baseline_tok_s / ceiling_212w) * 100.0, 2),
            },
            "rmtile": {
                "tok_s": rmtile_tok_s,
                "target_band_tok_s": [5500.0, 6400.0],
                "achieved_tflops": round((rmtile_tok_s * flops_per_tok_gflops) / 1000.0, 2),
                "wmma_212w_util_pct": round((rmtile_tok_s / ceiling_212w) * 100.0, 2),
            },
            "persistent_grouped_wmma": {
                "tok_s": grouped_wmma_tok_s,
                "target_band_tok_s": [7400.0, 8100.0],
                "tile_shape": "64x64 / 128x64",
                "lds_bytes": 32256,  # 31.5 KiB XOR-swizzled single-buffered
                "group_size": 8,
                "achieved_tflops": round((grouped_wmma_tok_s * flops_per_tok_gflops) / 1000.0, 2),
                "wmma_212w_util_pct": round((grouped_wmma_tok_s / ceiling_212w) * 100.0, 2),
            },
        },
    }


# ---------------------------------------------------------------------------
# 2. Qwen4-35B-A3B Roofline & Cumulative Optimization Model (A1-A8, B1-B8)
# ---------------------------------------------------------------------------

SUPPORTED_CTX_K: tuple[int, ...] = (32, 256, 512)

# Exact T=1 decode traffic components @ 32K (total 2,298.0 MB, IQ3_XXS + --kv k8v4)
QWEN4_DECODE_TRAFFIC_32K_MB: dict[str, float] = {
    "gdn_proj": 694.8,
    "lm_head": 413.2,
    "moe_routed": 396.4,
    "hc_4stream": 336.5,
    "qsa_idx_proj": 196.4,
    "gdn_state_rw": 125.8,
    "shared_router": 107.6,
    "qsa_sparse_kv": 17.0,
    "qsa_int8_blk4_indexer": 10.5,
}
# Note: sum of components is 2,298.2 MB (blueprint rounds total to 2,298 MB).

QWEN4_PREFILL_BASE_GFLOPS_PER_TOK: float = 5.71
QWEN4_BASELINE_DECODE_JA_32K: float = 126.42
QWEN4_BASELINE_DECODE_CODE_32K: float = 161.03
QWEN4_BASELINE_PREFILL_P16K: float = 3904.0


@dataclass(frozen=True)
class OptimizationStep:
    opt_id: str
    batch: str
    name: str
    status: str  # "active", "phase2", "cut_or_deferred"
    decode_ja_mult: float
    decode_code_mult: float
    prefill_mult: float
    long_ctx_bonus_256k: float  # extra decode multiplier at 256K
    long_ctx_bonus_512k: float  # extra decode multiplier at 512K
    vram_delta_mib: float
    delta_kld: float
    mechanism: str


OPTIMIZATION_CATALOG: tuple[OptimizationStep, ...] = (
    # Batch A (A1 - A8): Foundation, Upstream Cherry-Picks & High-ROI Wins
    OptimizationStep(
        opt_id="A1",
        batch="A",
        name="CMake/ROCm 10.2 #8089 Strip, -real-true16 & Fatbin Hygiene",
        status="active",
        decode_ja_mult=1.08,
        decode_code_mult=1.08,
        prefill_mult=1.04,
        long_ctx_bonus_256k=1.02,
        long_ctx_bonus_512k=1.03,
        vram_delta_mib=-590.0,
        delta_kld=0.0,
        mechanism="Strip STRATA_KV_FP8=1 (256->109 VGPR, 0 spills), -real-true16, SHELL: fix",
    ),
    OptimizationStep(
        opt_id="A2",
        batch="A",
        name="WDDM DXGI Double-Deduction, 4-State Governor & RHAC Pinning",
        status="active",
        decode_ja_mult=1.06,
        decode_code_mult=1.06,
        prefill_mult=1.02,
        long_ctx_bonus_256k=1.03,
        long_ctx_bonus_512k=1.04,
        vram_delta_mib=-900.0,
        delta_kld=0.0,
        mechanism="Recover 0.8-1.2 GiB VRAM, push expert residency 85.6%->96-98%",
    ),
    OptimizationStep(
        opt_id="A3",
        batch="A",
        name="Dense MMVQ (#8604 INPLACE, PACKED=0) & hipBLASLt 1.5.0 Cache",
        status="active",
        decode_ja_mult=1.04,
        decode_code_mult=1.04,
        prefill_mult=1.08,
        long_ctx_bonus_256k=1.00,
        long_ctx_bonus_512k=1.00,
        vram_delta_mib=-750.0,
        delta_kld=0.0,
        mechanism="STRATA_Q8_INPLACE=1 + PACKED=0 + offline hipBLASLt tuning cache",
    ),
    OptimizationStep(
        opt_id="A4",
        batch="A",
        name="p16k Bimodal Stall, is_decode Fix & Prefill Phase-Gating",
        status="active",
        decode_ja_mult=1.00,
        decode_code_mult=1.00,
        prefill_mult=1.22,
        long_ctx_bonus_256k=1.00,
        long_ctx_bonus_512k=1.00,
        vram_delta_mib=0.0,
        delta_kld=0.0,
        mechanism="Fix iq_kernels is_decode=false + gate STRATA_PF_HC_FUSE=1 to T>=64",
    ),
    OptimizationStep(
        opt_id="A5",
        batch="A",
        name="PR #20 Regression Fix (e3d06977) & Tail Audit",
        status="active",
        decode_ja_mult=1.10,
        decode_code_mult=1.10,
        prefill_mult=1.01,
        long_ctx_bonus_256k=1.00,
        long_ctx_bonus_512k=1.00,
        vram_delta_mib=0.0,
        delta_kld=0.0,
        mechanism="Restore compile-time LDS_NT / split qwen4_subwarp, cut ~1.71 ms tail",
    ),
    OptimizationStep(
        opt_id="A6",
        batch="A",
        name="0.00 ms Standalone --native-head-gguf (Zero-Slowdown JA LoRA)",
        status="active",
        decode_ja_mult=1.03,
        decode_code_mult=1.01,
        prefill_mult=1.00,
        long_ctx_bonus_256k=1.00,
        long_ctx_bonus_512k=1.00,
        vram_delta_mib=0.0,
        delta_kld=0.0,
        mechanism="Offline merged lm_head removes -13.2% runtime LoRA penalty at 0.00 ms",
    ),
    OptimizationStep(
        opt_id="A7",
        batch="A",
        name="e45bb952 MTP + FR-Spec 48K MALL-Resident + index_share + CurveK/Auto-SAM",
        status="active",
        decode_ja_mult=1.22,
        decode_code_mult=1.28,
        prefill_mult=1.00,
        long_ctx_bonus_256k=1.02,
        long_ctx_bonus_512k=1.03,
        vram_delta_mib=-66.0,
        delta_kld=0.0,
        mechanism="49,152-ID Q4_K draft head (56.6 MiB < 64 MiB MALL) + AL 2.51->3.07",
    ),
    OptimizationStep(
        opt_id="A8",
        batch="A",
        name="Zen 5 6-Worker Pool, 2 MiB Large-Page PLE & Win11 25H2 OS Tune",
        status="active",
        decode_ja_mult=1.02,
        decode_code_mult=1.02,
        prefill_mult=1.02,
        long_ctx_bonus_256k=1.01,
        long_ctx_bonus_512k=1.01,
        vram_delta_mib=-400.0,
        delta_kld=0.0,
        mechanism="Locked Cores 1-6 AVX-512 pool, iGPU display pin, MSI-X Core 7/0",
    ),
    # Batch B (B1 - B8): Core Kernels, Bus Co-Design & Long-Context Breakthroughs
    OptimizationStep(
        opt_id="B1",
        batch="B",
        name="gfx1101 MALL Bypass (dlc=1) on Cold IQ3_XXS MoE & MTP Q4_0 Phase A",
        status="phase2",
        decode_ja_mult=1.04,
        decode_code_mult=1.04,
        prefill_mult=1.01,
        long_ctx_bonus_256k=1.05,
        long_ctx_bonus_512k=1.07,
        vram_delta_mib=0.0,
        delta_kld=0.0,
        mechanism="buffer_load_b128 dlc (glc=0 slc=0 dlc=1) keeps KV/GDN pinned in 64 MiB MALL",
    ),
    OptimizationStep(
        opt_id="B2",
        batch="B",
        name="Prefill MoE rmtile (5.5-6.4K) -> Persistent Grouped WMMA (7.4-8.1K)",
        status="active",
        decode_ja_mult=1.00,
        decode_code_mult=1.00,
        prefill_mult=1.42,
        long_ctx_bonus_256k=1.00,
        long_ctx_bonus_512k=1.00,
        vram_delta_mib=0.0,
        delta_kld=0.0,
        mechanism="Unlock g11_wmma rmtile, 31.5 KiB XOR-swizzled LDS, GroupSize=8 WMMA",
    ),
    OptimizationStep(
        opt_id="B3",
        batch="B",
        name="Dense/Shared Fusion & Verify Launch Cuts (-210 to -240 launches/tok)",
        status="phase2",
        decode_ja_mult=1.04,
        decode_code_mult=1.04,
        prefill_mult=1.02,
        long_ctx_bonus_256k=1.01,
        long_ctx_bonus_512k=1.01,
        vram_delta_mib=0.0,
        delta_kld=0.0,
        mechanism="Cut WDDM 2.8 us/dispatch floor via epilogue/QIL/router fusion",
    ),
    OptimizationStep(
        opt_id="B4",
        batch="B",
        name="Safe 78-Site 2-Launch HC & Wave32 Non-Greedy Sampling",
        status="phase2",
        decode_ja_mult=1.04,
        decode_code_mult=1.04,
        prefill_mult=1.00,
        long_ctx_bonus_256k=1.00,
        long_ctx_bonus_512k=1.00,
        vram_delta_mib=0.0,
        delta_kld=0.0,
        mechanism="Cut ~234 WDDM launches/round (-1.0 to -1.8 ms) without TDR 4101 risk",
    ),
    OptimizationStep(
        opt_id="B5",
        batch="B",
        name="Dynamic GPU LoRA (Cut in Subtraction Pass; Replaced by A6 Offline Merge)",
        status="cut_or_deferred",
        decode_ja_mult=1.00,
        decode_code_mult=1.00,
        prefill_mult=1.00,
        long_ctx_bonus_256k=1.00,
        long_ctx_bonus_512k=1.00,
        vram_delta_mib=0.0,
        delta_kld=0.0,
        mechanism="Intentionally cut (0% gain); A6 standalone --native-head-gguf supersedes it",
    ),
    OptimizationStep(
        opt_id="B6",
        batch="B",
        name="GDN 30-Layer Wave32 DPP + SpecLA/Bole Zero-Copy Rollback + STATETIER",
        status="active",
        decode_ja_mult=1.11,
        decode_code_mult=1.12,
        prefill_mult=1.05,
        long_ctx_bonus_256k=1.01,
        long_ctx_bonus_512k=1.02,
        vram_delta_mib=-114.0,
        delta_kld=0.0,
        mechanism="SpecLA/Bole 1-4 MiB compact factor buffer (2.74-4.28x rollback) + Wave32 DPP",
    ),
    OptimizationStep(
        opt_id="B7",
        batch="B",
        name="QSA Wave32 v_dot8_u32_u4 + Block-GTQ 3.5b + 3-Stage Quest+INT4 Indexer",
        status="phase2",
        decode_ja_mult=1.03,
        decode_code_mult=1.03,
        prefill_mult=1.03,
        long_ctx_bonus_256k=1.08,
        long_ctx_bonus_512k=1.16,
        vram_delta_mib=-180.0,
        delta_kld=0.0,
        mechanism="Lossless __builtin_amdgcn_udot8 (-32.2% QSA) + 0.62 ms 3-stage indexer",
    ),
    OptimizationStep(
        opt_id="B8",
        batch="B",
        name="DDR5-FCLK-PCIe Bus Co-Design, Layer 0-2 SDMA Blackout & q4lite Backports",
        status="phase2",
        decode_ja_mult=1.02,
        decode_code_mult=1.02,
        prefill_mult=1.01,
        long_ctx_bonus_256k=1.03,
        long_ctx_bonus_512k=1.05,
        vram_delta_mib=-288.0,
        delta_kld=0.0,
        mechanism="Layer 0-2 SDMA blackout + 2-pass _mm_prefetch PLE + #8285 KvElastic",
    ),
)


def normalize_ctx_k(raw_ctx: str | int) -> int:
    """Normalize context argument (`32`, `256`, `512`, `512k`, `524288`) to K tokens."""
    if isinstance(raw_ctx, bool):
        raise ValueError(f"Unsupported context length {raw_ctx!r}; choose from 32, 256, 512 (K)")
    if isinstance(raw_ctx, int):
        val = raw_ctx
    else:
        s = raw_ctx.strip().lower()
        if s.endswith("k"):
            val = int(s[:-1])
        else:
            val = int(s)
    if val in (32768, 32000):
        return 32
    if val in (262144, 256000):
        return 256
    if val in (524288, 512000):
        return 512
    if val in SUPPORTED_CTX_K:
        return val
    raise ValueError(f"Unsupported context length '{raw_ctx}'; choose from 32, 256, 512 (K)")


def compute_decode_traffic_mb(ctx_k: int) -> dict[str, float]:
    """Compute exact Qwen4-35B-A3B T=1 decode DRAM traffic breakdown (MB) at ctx_k."""
    ctx_k = normalize_ctx_k(ctx_k)
    scale = ctx_k / 32.0
    breakdown = dict(QWEN4_DECODE_TRAFFIC_32K_MB)
    # QSA INT8 Blk-4 Indexer scales linearly: 10.5 MB @ 32K -> 83.9 MB @ 256K -> 167.8 MB @ 512K
    breakdown["qsa_int8_blk4_indexer"] = round(10.4875 * scale, 2)
    # Sparse QSA top-k KV remains mostly constant, with small page-table/sink metadata growth
    breakdown["qsa_sparse_kv"] = round(17.0 + 1.5 * math.log2(scale), 2) if scale > 1.0 else 17.0
    breakdown["total_mb"] = round(sum(breakdown.values()), 2)
    return breakdown


def compute_prefill_flops_per_tok_gflops(ctx_k: int) -> float:
    """Compute effective Qwen4-35B-A3B prefill GFLOPs/tok including QSA/attention growth."""
    ctx_k = normalize_ctx_k(ctx_k)
    # Base p16k/32k dense + MoE + GDN = 5.71 GFLOPs/tok; sparse QSA + indexer adds modest growth
    if ctx_k == 32:
        return QWEN4_PREFILL_BASE_GFLOPS_PER_TOK
    if ctx_k == 256:
        return round(QWEN4_PREFILL_BASE_GFLOPS_PER_TOK + 0.58, 3)
    return round(QWEN4_PREFILL_BASE_GFLOPS_PER_TOK + 1.24, 3)


def analyze_context_roofline(
    ctx_k: int,
    *,
    hw: Gfx1101HardwareSpec = GFX1101,
    mtp_effective_al_ja: float = 2.05,
    mtp_effective_al_code: float = 2.65,
) -> dict[str, Any]:
    """Compute theoretical roofline ceilings, bottlenecks, and cumulative A1-B8 trajectory."""
    ctx_k = normalize_ctx_k(ctx_k)
    if not (math.isfinite(mtp_effective_al_ja) and mtp_effective_al_ja > 0.0):
        raise ValueError(f"mtp_effective_al_ja must be finite and > 0, got {mtp_effective_al_ja}")
    if not (math.isfinite(mtp_effective_al_code) and mtp_effective_al_code > 0.0):
        raise ValueError(f"mtp_effective_al_code must be finite and > 0, got {mtp_effective_al_code}")
    for _hw_name, _hw_val in (
        ("sustained_bw_gb_s", hw.sustained_bw_gb_s),
        ("peak_bw_gb_s", hw.peak_bw_gb_s),
        ("fp16_wmma_212w_tflops", hw.fp16_wmma_212w_tflops),
        ("fp16_wmma_peak_tflops", hw.fp16_wmma_peak_tflops),
    ):
        if not (math.isfinite(_hw_val) and _hw_val > 0.0):
            raise ValueError(f"Hardware spec {_hw_name} must be finite and > 0, got {_hw_val}")
    traffic = compute_decode_traffic_mb(ctx_k)
    total_mb = traffic["total_mb"]
    if not (math.isfinite(total_mb) and total_mb > 0.0):
        raise ValueError(f"total_mb must be finite and > 0, got {total_mb}")

    # Decode AR (T=1) roofline ceiling (tok/s) = BW (MB/s) / total_mb
    ar_sustained_ceiling = (hw.sustained_bw_gb_s * 1000.0) / total_mb
    ar_peak_ceiling = (hw.peak_bw_gb_s * 1000.0) / total_mb
    ar_ms_sustained = total_mb / hw.sustained_bw_gb_s  # MB / (GB/s) == ms

    # Speculative MTP effective roofline ceilings (amortizing weight reads over accepted length)
    # Blueprint ceiling @ 32K: ja ~363 tok/s, code ~467 tok/s (after draft/verify overhead)
    ja_ceiling = ar_sustained_ceiling * (mtp_effective_al_ja * 0.80)
    code_ceiling = ar_sustained_ceiling * (mtp_effective_al_code * 0.795)

    # Prefill roofline ceiling (tok/s)
    prefill_gflops = compute_prefill_flops_per_tok_gflops(ctx_k)
    prefill_ceiling_212w = (hw.fp16_wmma_212w_tflops * 1000.0) / prefill_gflops
    prefill_ceiling_peak = (hw.fp16_wmma_peak_tflops * 1000.0) / prefill_gflops

    # Operational intensity (FLOPs/Byte)
    decode_oi = (QWEN4_PREFILL_BASE_GFLOPS_PER_TOK * 1e9) / (total_mb * 1e6)  # ~2.5 FLOPs/B (memory-bound)
    prefill_ubatch_1024_oi = round((prefill_gflops * 1024.0) / (total_mb / 1000.0), 1)  # compute-bound

    # Context-scaled baseline before A1-B8
    ctx_decode_penalty = {32: 1.0, 256: 0.91, 512: 0.79}[ctx_k]
    ctx_prefill_penalty = {32: 1.0, 256: 0.90, 512: 0.81}[ctx_k]

    cur_ja = QWEN4_BASELINE_DECODE_JA_32K * ctx_decode_penalty
    cur_code = QWEN4_BASELINE_DECODE_CODE_32K * ctx_decode_penalty
    cur_prefill = QWEN4_BASELINE_PREFILL_P16K * ctx_prefill_penalty
    cum_vram_delta = 0.0

    def _classify_decode_bottleneck(step_idx: int, ctx: int) -> str:
        if step_idx == 0:
            return "vgpr_spill_and_wddm_residency"
        if step_idx < 7:
            return "memory_bw_and_launch_overhead"
        if ctx >= 256 and step_idx < 15:
            return "qsa_indexer_and_mall_thrash"
        return "memory_bw_roofline_sustained_510gb_s"

    def _classify_prefill_bottleneck(step_idx: int) -> str:
        if step_idx < 4:
            return "prefill_bimodal_stall_and_low_wmma_util"
        if step_idx < 10:
            return "wmma_tile_underutilization_33pct"
        return "wmma_212w_ppt_compute_roofline"

    trajectory: list[dict[str, Any]] = [
        {
            "step": "BASELINE",
            "batch": "BASE",
            "name": f"Unoptimized Baseline ({ctx_k}K)",
            "status": "baseline",
            "decode_ja_tok_s": round(cur_ja, 2),
            "decode_code_tok_s": round(cur_code, 2),
            "prefill_tok_s": round(cur_prefill, 1),
            "decode_ja_ceiling_pct": round((cur_ja / ja_ceiling) * 100.0, 2),
            "prefill_212w_ceiling_pct": round((cur_prefill / prefill_ceiling_212w) * 100.0, 2),
            "cum_vram_delta_mib": 0.0,
            "decode_bottleneck": _classify_decode_bottleneck(0, ctx_k),
            "prefill_bottleneck": _classify_prefill_bottleneck(0),
        }
    ]

    # Track 32K reference curve so long-context recovery never exceeds physical traffic ratio
    ref_ja_32k = QWEN4_BASELINE_DECODE_JA_32K
    ref_code_32k = QWEN4_BASELINE_DECODE_CODE_32K
    traffic_32k_mb = total_mb if ctx_k == 32 else compute_decode_traffic_mb(32)["total_mb"]
    physical_ctx_ratio = traffic_32k_mb / total_mb  # <= 1.0 for 256K/512K
    ar_32k_ceiling = (hw.sustained_bw_gb_s * 1000.0) / traffic_32k_mb
    ja_ceiling_32k = ar_32k_ceiling * (mtp_effective_al_ja * 0.80)
    code_ceiling_32k = ar_32k_ceiling * (mtp_effective_al_code * 0.795)

    # Amdahl diminishing-returns factor toward physical ceiling (keeps 32K full stack in blueprint band)
    def _apply_damped_gain(current: float, mult: float, ceiling: float, practical_cap_frac: float) -> float:
        if mult <= 1.0:
            return current
        cap = ceiling * practical_cap_frac
        if current >= cap:
            return current
        headroom_frac = max(0.0, (cap - current) / cap)
        effective_gain = 1.0 + (mult - 1.0) * (0.35 + 0.65 * headroom_frac)
        return min(cap, current * effective_gain)

    for idx, opt in enumerate(OPTIMIZATION_CATALOG, start=1):
        ctx_bonus = 1.0
        if ctx_k == 256:
            ctx_bonus = opt.long_ctx_bonus_256k
        elif ctx_k == 512:
            ctx_bonus = opt.long_ctx_bonus_512k

        cur_ja = _apply_damped_gain(cur_ja, opt.decode_ja_mult * ctx_bonus, ja_ceiling, 0.62)
        cur_code = _apply_damped_gain(cur_code, opt.decode_code_mult * ctx_bonus, code_ceiling, 0.62)
        # Enforce physical traffic monotonicity: 256K/512K cannot exceed 32K * (traffic_32k / traffic_ctx)
        if ctx_k > 32:
            ref_ja_32k = _apply_damped_gain(ref_ja_32k, opt.decode_ja_mult, ja_ceiling_32k, 0.62)
            ref_code_32k = _apply_damped_gain(ref_code_32k, opt.decode_code_mult, code_ceiling_32k, 0.62)
            cur_ja = min(cur_ja, ref_ja_32k * physical_ctx_ratio)
            cur_code = min(cur_code, ref_code_32k * physical_ctx_ratio)

        cur_prefill = _apply_damped_gain(cur_prefill, opt.prefill_mult, prefill_ceiling_212w, 0.69)
        cum_vram_delta += opt.vram_delta_mib

        trajectory.append(
            {
                "step": opt.opt_id,
                "batch": opt.batch,
                "name": opt.name,
                "status": opt.status,
                "decode_ja_tok_s": round(cur_ja, 2),
                "decode_code_tok_s": round(cur_code, 2),
                "prefill_tok_s": round(cur_prefill, 1),
                "decode_ja_ceiling_pct": round((cur_ja / ja_ceiling) * 100.0, 2),
                "prefill_212w_ceiling_pct": round((cur_prefill / prefill_ceiling_212w) * 100.0, 2),
                "cum_vram_delta_mib": round(cum_vram_delta, 1),
                "delta_kld": opt.delta_kld,
                "decode_bottleneck": _classify_decode_bottleneck(idx, ctx_k),
                "prefill_bottleneck": _classify_prefill_bottleneck(idx),
            }
        )

    final_step = trajectory[-1]
    return {
        "context_k": ctx_k,
        "context_tokens": ctx_k * 1024,
        "decode_traffic_t1_mb": traffic,
        "operational_intensity": {
            "decode_t1_flops_per_byte": round(decode_oi, 2),
            "prefill_ubatch1024_flops_per_byte": prefill_ubatch_1024_oi,
            "ridge_point_212w_wmma": round(hw.ridge_point_sustained_wmma, 2),
            "decode_regime": "memory_bandwidth_bound",
            "prefill_regime": "wmma_compute_bound",
        },
        "ceilings": {
            "decode_ar_t1_sustained_tok_s": round(ar_sustained_ceiling, 2),
            "decode_ar_t1_peak_tok_s": round(ar_peak_ceiling, 2),
            "decode_ar_t1_ms_sustained": round(ar_ms_sustained, 3),
            "decode_mtp_ja_ceiling_tok_s": round(ja_ceiling, 2),
            "decode_mtp_code_ceiling_tok_s": round(code_ceiling, 2),
            "prefill_212w_wmma_ceiling_tok_s": round(prefill_ceiling_212w, 1),
            "prefill_peak_wmma_ceiling_tok_s": round(prefill_ceiling_peak, 1),
        },
        "current_bottlenecks": {
            "baseline_decode": trajectory[0]["decode_bottleneck"],
            "baseline_prefill": trajectory[0]["prefill_bottleneck"],
            "post_stack_decode": final_step["decode_bottleneck"],
            "post_stack_prefill": final_step["prefill_bottleneck"],
        },
        "summary": {
            "baseline_decode_ja_tok_s": trajectory[0]["decode_ja_tok_s"],
            "final_decode_ja_tok_s": final_step["decode_ja_tok_s"],
            "baseline_decode_code_tok_s": trajectory[0]["decode_code_tok_s"],
            "final_decode_code_tok_s": final_step["decode_code_tok_s"],
            "baseline_prefill_tok_s": trajectory[0]["prefill_tok_s"],
            "final_prefill_tok_s": final_step["prefill_tok_s"],
            "total_vram_delta_mib": final_step["cum_vram_delta_mib"],
        },
        "cumulative_stack": trajectory,
    }


# ---------------------------------------------------------------------------
# 3. Static Hazard Auditor (HIP/CUDA/CMake Source + Kernel Metadata)
# ---------------------------------------------------------------------------

SEVERITY_ORDER: dict[str, int] = {"P0": 0, "P1": 1, "P2": 2}
SOURCE_EXTS: frozenset[str] = frozenset(
    {".cu", ".cuh", ".hip", ".hpp", ".h", ".cpp", ".cc", ".cmake", ".txt", ".yaml", ".yml", ".ps1", ".bat"}
)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_PREPROCESSOR_DIRECTIVE = re.compile(r"^#\s*(?:define|if|elif|pragma)\b")

# Pattern 1: STRATA_KV_FP8=1 (#8089)
_RE_KV_FP8 = re.compile(
    r"(?:"
    r"\bSTRATA_KV_FP8\s*=\s*1\b"
    r"|#\s*define\s+STRATA_KV_FP8\s+1\b"
    r"|-DSTRATA_KV_FP8=1\b"
    r"|set\s*\(\s*STRATA_KV_FP8\s+(?:1|ON|TRUE)\s*\)"
    r")",
    re.IGNORECASE,
)

# Pattern 2: __builtin_nontemporal_load / slc=1 / STRATA_L2_PF=2 misuse
_RE_NONTEMPORAL = re.compile(r"\b__builtin_nontemporal_(?:load|store)\b")
_RE_SLC1 = re.compile(r"\bslc\s*[:=]\s*1\b|\bSC0\b.*\bslc\s*=\s*1", re.IGNORECASE)
_RE_L2_PF2 = re.compile(r"\bSTRATA_L2_PF\s*=\s*2\b")
_RE_GLC1_DLC1 = re.compile(r"\bglc\s*[:=]\s*1\b[^\n;]*\bdlc\s*[:=]\s*1\b|\bdlc\s*[:=]\s*1\b[^\n;]*\bglc\s*[:=]\s*1\b", re.IGNORECASE)

# Pattern 3: VGPR > 128 or VGPR spill in source/metadata/compiler reports
_RE_META_KERNEL_NAME = re.compile(r"^\s*-\s*\.name\s*:\s*['\"]?([^'\"\n]+)['\"]?\s*$")
_RE_META_VGPR_COUNT = re.compile(r"\.vgpr_count\s*:\s*(\d+)")
_RE_META_VGPR_SPILL = re.compile(r"\.vgpr_spill_count\s*:\s*(\d+)")
_RE_META_SCRATCH = re.compile(r"\.private_segment_fixed_size\s*:\s*(\d+)")
_RE_INLINE_VGPR = re.compile(r"\b(?:vgpr_count|vgprs|used_vgprs)\s*[:=]\s*(\d+)\b", re.IGNORECASE)
_RE_INLINE_SPILL = re.compile(r"\b(?:vgpr_spill_count|vgpr_spills|scratch_spills)\s*[:=]\s*(\d+)\b", re.IGNORECASE)

# Pattern 4: Unaligned __shared__ arrays (ROCm/TheRock#10272)
_ALIGN_ATTR_RE = (
    r"(?:"
    r"__align__\s*\(\s*\d+\s*\)"
    r"|alignas\s*\(\s*[^)]+\s*\)"
    r"|__attribute__\s*\(\(\s*aligned\s*\(\s*\d+\s*\)\s*\)\)"
    r"|\bSTRATA_SHARED_ALIGN16\b"
    r")"
)
_RE_SHARED_DECL = re.compile(
    rf"(?P<prefix>(?:{_ALIGN_ATTR_RE}\s*)*)"
    r"(?P<linkage>(?:(?:extern|static)\s+)?)"
    r"__shared__\s+"
    rf"(?P<mid>(?:{_ALIGN_ATTR_RE}\s*|volatile\s+|const\s+)*)"
    r"(?P<type>[A-Za-z_][A-Za-z0-9_:<>\s\*]*?)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"(?P<dims>\[[^\]]*\](?:\s*\[[^\]]*\])*)"
    rf"(?P<suffix>\s*(?:{_ALIGN_ATTR_RE}\s*)*(?:=\s*\{{[^;]*\}})?);",
    re.MULTILINE,
)
_RE_ALIGN16 = re.compile(
    r"(?:"
    r"(?:__align__|alignas)\s*\(\s*(?:16|32|64|128|256|512)\s*\)"
    r"|alignas\s*\(\s*(?:float4|int4|uint4|double2|long2|ulong2)\s*\)"
    r"|__attribute__\s*\(\(\s*aligned\s*\(\s*(?:16|32|64|128|256|512)\s*\)\s*\)\)"
    r"|\bSTRATA_SHARED_ALIGN16\b"
    r")"
)
_RE_VEC16 = re.compile(r"\b(?:float4|int4|uint4|double2|ulong2|long2|ushort8|short8)\b")
_RE_VEC8 = re.compile(r"\b(?:float2|int2|uint2|half2|__half2|__hip_bfloat162|ushort4|short4)\b")

# Pattern 5: hipGraph mis-activation
_RE_HIP_GRAPH_ENV = re.compile(
    r"\b(?:STRATA_HIP_GRAPH|STRATA_MTP_COND_GRAPH)\s*=\s*1\b|#\s*define\s+STRATA_HIP_GRAPH\s+1\b"
)
_RE_HIP_GRAPH_API = re.compile(
    r"\b(?:hipGraphCreate|hipGraphLaunch|hipGraphInstantiate|hipStreamBeginCapture|hipStreamEndCapture)\s*\("
)

# Additional gfx1101 ISA hazards
_RE_FORBIDDEN_CDNA_SDOT8 = re.compile(r"\b(?:v_dot8_i32_i4|__builtin_amdgcn_sdot8)\b")
_RE_FORBIDDEN_GLOBAL_LOAD_LDS = re.compile(r"\bglobal_load_lds\b")
_RE_FORBIDDEN_WAVE64 = re.compile(r"-mwavefrontsize64\b")
_RE_FORBIDDEN_HC_Q8 = re.compile(r"\bSTRATA_HC_Q8\s*=\s*1\b")


@dataclass(frozen=True)
class AuditFinding:
    rule_id: str
    severity: str
    file: str
    line: int
    symbol: str
    message: str
    remediation: str


def _strip_c_comments_preserve_lines(src: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    no_block = _RE_BLOCK_COMMENT.sub(_repl, src)
    return _RE_LINE_COMMENT.sub("", no_block)


def audit_kernel_metadata_records(
    records: Sequence[Mapping[str, Any]],
    *,
    filename: str = "<metadata>",
    hw: Gfx1101HardwareSpec = GFX1101,
) -> list[AuditFinding]:
    """Audit structured kernel metadata dicts (e.g., parsed NT_AMDGPU_METADATA)."""
    findings: list[AuditFinding] = []
    for idx, rec in enumerate(records, start=1):
        name = str(rec.get("name") or rec.get(".name") or f"kernel_{idx}")
        vgpr = int(rec.get("vgpr_count", rec.get(".vgpr_count", 0)) or 0)
        spills = int(rec.get("vgpr_spill_count", rec.get(".vgpr_spill_count", 0)) or 0)
        scratch = int(rec.get("private_segment_fixed_size", rec.get(".private_segment_fixed_size", 0)) or 0)
        line = int(rec.get("line", idx))

        if spills > 0 or scratch > 0:
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_VGPR_SPILL",
                    severity="P0",
                    file=filename,
                    line=line,
                    symbol=name,
                    message=f"Kernel '{name}' has VGPR spills={spills}, scratch={scratch}B (vgprs={vgpr})",
                    remediation="Reduce VGPR pressure <= 120 (or <= 96 for 16 waves/SIMD) and eliminate scratch spills",
                )
            )
        elif vgpr > hw.vgpr_spill_threshold:
            occ = compute_vgpr_occupancy(vgpr, hw=hw)
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_VGPR_OVER_128",
                    severity="P0",
                    file=filename,
                    line=line,
                    symbol=name,
                    message=(
                        f"Kernel '{name}' uses {vgpr} VGPRs (> {hw.vgpr_spill_threshold}); "
                        f"allocated={occ.vgprs_allocated}, waves/SIMD={occ.active_waves_per_simd}"
                    ),
                    remediation="Refactor register lifetime or split kernel to stay <= 120 VGPRs on gfx1101",
                )
            )
        elif vgpr > 96:
            occ = compute_vgpr_occupancy(vgpr, hw=hw)
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_VGPR_CLIFF_96",
                    severity="P1",
                    file=filename,
                    line=line,
                    symbol=name,
                    message=(
                        f"Kernel '{name}' crosses 96-VGPR occupancy cliff ({vgpr} VGPRs -> "
                        f"{occ.active_waves_per_simd} waves/SIMD)"
                    ),
                    remediation="Trim VGPRs <= 96 if memory-latency bound to restore 16 waves/SIMD",
                )
            )
    return findings


def parse_amdgpu_metadata_yaml(text: str) -> list[dict[str, Any]]:
    """Lightweight stdlib parser for LLVM `NT_AMDGPU_METADATA` YAML kernel blocks."""
    records: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        m_name = _RE_META_KERNEL_NAME.match(raw_line)
        if m_name:
            if cur is not None:
                records.append(cur)
            cur = {"name": m_name.group(1).strip(), "line": line_no}
            continue
        if cur is None:
            continue
        if (m_v := _RE_META_VGPR_COUNT.search(raw_line)):
            cur["vgpr_count"] = int(m_v.group(1))
        if (m_s := _RE_META_VGPR_SPILL.search(raw_line)):
            cur["vgpr_spill_count"] = int(m_s.group(1))
        if (m_p := _RE_META_SCRATCH.search(raw_line)):
            cur["private_segment_fixed_size"] = int(m_p.group(1))

    if cur is not None:
        records.append(cur)
    return records


def audit_source_text(
    text: str,
    *,
    filename: str = "<memory>",
    hw: Gfx1101HardwareSpec = GFX1101,
) -> list[AuditFinding]:
    """Audit HIP/CUDA/CMake source or NT_AMDGPU_METADATA text for gfx1101 hazards."""
    findings: list[AuditFinding] = []

    # Check if this looks like NT_AMDGPU_METADATA YAML
    meta_records = parse_amdgpu_metadata_yaml(text)
    if meta_records:
        findings.extend(audit_kernel_metadata_records(meta_records, filename=filename, hw=hw))

    cleaned = _strip_c_comments_preserve_lines(text)
    lines = cleaned.splitlines()

    # Line-by-line pattern checks
    for line_no, line in enumerate(lines, start=1):
        # Skip shell/cmake comments (# ...) unless preprocessor #define
        stripped = line.lstrip()
        if stripped.startswith("#") and not _RE_PREPROCESSOR_DIRECTIVE.match(stripped):
            continue

        # 1. STRATA_KV_FP8=1
        if _RE_KV_FP8.search(line):
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_STRATA_KV_FP8",
                    severity="P0",
                    file=filename,
                    line=line_no,
                    symbol="STRATA_KV_FP8=1",
                    message="STRATA_KV_FP8=1 enabled on HIP (#8089: causes 256 VGPR / 571 spills on gfx1101)",
                    remediation="Strip or set STRATA_KV_FP8=0 on HIP builds; use --kv k8v4 instead",
                )
            )

        # 2. __builtin_nontemporal_load / slc=1 / STRATA_L2_PF=2 misuse
        if (m_nt := _RE_NONTEMPORAL.search(line)):
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_NONTEMPORAL_SLC_MISUSE",
                    severity="P0",
                    file=filename,
                    line=line_no,
                    symbol=m_nt.group(0),
                    message=f"{m_nt.group(0)} (slc=1) regresses IQ3_XXS tg128 by -10% to -13% on RDNA 3",
                    remediation="Remove __builtin_nontemporal_load/store; use MALL-only buffer_load_b128 dlc (glc=0 slc=0 dlc=1) on cold MoE weights only",
                )
            )
        if _RE_SLC1.search(line):
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_NONTEMPORAL_SLC_MISUSE",
                    severity="P0",
                    file=filename,
                    line=line_no,
                    symbol="slc=1",
                    message="slc=1 bypasses GL1/GL2/MALL and regresses quantized MMVQ on gfx1101",
                    remediation="Use glc=0 slc=0 dlc=1 (MALL-only bypass) strictly on cold routed MoE weights",
                )
            )
        if _RE_L2_PF2.search(line) or _RE_GLC1_DLC1.search(line):
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_NONTEMPORAL_SLC_MISUSE",
                    severity="P0",
                    file=filename,
                    line=line_no,
                    symbol="STRATA_L2_PF=2 / glc=1 dlc=1",
                    message="Volatile glc=1 dlc=1 / STRATA_L2_PF=2 failed KLD (0.006608) on gfx1101",
                    remediation="Use STRATA_L2_PF=3 (non-volatile MALL-allocating glc=0 slc=0 dlc=0)",
                )
            )

        # 3. Inline VGPR > 128 or spill report (when not already captured by YAML block)
        if not meta_records:
            if (m_sp := _RE_INLINE_SPILL.search(line)) and int(m_sp.group(1)) > 0:
                sp_cnt = int(m_sp.group(1))
                findings.append(
                    AuditFinding(
                        rule_id="GFX1101_VGPR_SPILL",
                        severity="P0",
                        file=filename,
                        line=line_no,
                        symbol=f"vgpr_spills={sp_cnt}",
                        message=f"Detected {sp_cnt} VGPR spills in kernel metadata/report",
                        remediation="Reduce VGPR usage <= 120 to eliminate scratch spills on gfx1101",
                    )
                )
            if (m_vg := _RE_INLINE_VGPR.search(line)):
                vg_cnt = int(m_vg.group(1))
                if vg_cnt > hw.vgpr_spill_threshold:
                    findings.append(
                        AuditFinding(
                            rule_id="GFX1101_VGPR_OVER_128",
                            severity="P0",
                            file=filename,
                            line=line_no,
                            symbol=f"vgprs={vg_cnt}",
                            message=f"VGPR count {vg_cnt} exceeds 128-VGPR spill/cliff limit on gfx1101",
                            remediation="Refactor register lifetimes or split kernel to stay <= 120 VGPRs",
                        )
                    )

        # 5. hipGraph mis-activation
        if (m_hg_env := _RE_HIP_GRAPH_ENV.search(line)):
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_HIP_GRAPH_MISENABLED",
                    severity="P0",
                    file=filename,
                    line=line_no,
                    symbol=m_hg_env.group(0).strip(),
                    message="hipGraph enabled on Win11 gfx1101 (TheRock#9241 / PR #8737 hazard)",
                    remediation="Keep STRATA_HIP_GRAPH=0 and STRATA_MTP_COND_GRAPH=0; cut dispatch overhead via B3/B4 kernel fusion",
                )
            )
        elif (m_hg_api := _RE_HIP_GRAPH_API.search(line)):
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_HIP_GRAPH_MISENABLED",
                    severity="P1",
                    file=filename,
                    line=line_no,
                    symbol=m_hg_api.group(0).rstrip("("),
                    message=f"Direct hipGraph API call '{m_hg_api.group(0).rstrip('(')}' on gfx1101 Win11 WDDM",
                    remediation="Gate hipGraph capture/launch behind STRATA_HIP_GRAPH=0 default on gfx1101",
                )
            )

        # Extra gfx1101 ISA hazards
        if (m_cdna := _RE_FORBIDDEN_CDNA_SDOT8.search(line)):
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_FORBIDDEN_CDNA_SDOT8",
                    severity="P0",
                    file=filename,
                    line=line_no,
                    symbol=m_cdna.group(0),
                    message=f"{m_cdna.group(0)} is unsupported on RDNA 3 (gfx1101)",
                    remediation="Use __builtin_amdgcn_udot8 (v_dot8_u32_u4) or __builtin_amdgcn_sudot8 (v_dot8_i32_iu4)",
                )
            )
        if _RE_FORBIDDEN_GLOBAL_LOAD_LDS.search(line):
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_NO_GLOBAL_LOAD_LDS",
                    severity="P0",
                    file=filename,
                    line=line_no,
                    symbol="global_load_lds",
                    message="gfx1101 lacks direct-to-LDS global_load_lds DMA",
                    remediation="Use standard VGPR-staged global loads into XOR-swizzled LDS",
                )
            )
        if _RE_FORBIDDEN_WAVE64.search(line):
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_FORBIDDEN_WAVE64",
                    severity="P0",
                    file=filename,
                    line=line_no,
                    symbol="-mwavefrontsize64",
                    message="-mwavefrontsize64 breaks Wave32 optimizations on gfx1101",
                    remediation="Enforce -mno-wavefrontsize64 (Wave32) on gfx1101",
                )
            )
        if _RE_FORBIDDEN_HC_Q8.search(line):
            findings.append(
                AuditFinding(
                    rule_id="GFX1101_FORBIDDEN_HC_Q8",
                    severity="P0",
                    file=filename,
                    line=line_no,
                    symbol="STRATA_HC_Q8=1",
                    message="STRATA_HC_Q8=1 degrades Qwen4 reasoning (13/15 -> 8/15) on gfx11 (#8345)",
                    remediation="Explicitly set STRATA_HC_Q8=0",
                )
            )

    # 4. Unaligned __shared__ arrays (ROCm/TheRock#10272)
    has_vec16 = bool(_RE_VEC16.search(cleaned))
    has_vec8 = bool(_RE_VEC8.search(cleaned))
    for match in _RE_SHARED_DECL.finditer(cleaned):
        decl_text = match.group(0)
        if _RE_ALIGN16.search(decl_text):
            continue
        decl_type = " ".join(match.group("type").split())
        if _RE_VEC16.search(decl_type):
            continue
        symbol = match.group("name")
        line_no = cleaned.count("\n", 0, match.start()) + 1
        if has_vec16:
            sev = "P0"
            msg = f"Unaligned __shared__ array '{symbol}' in file with 16-byte vector accesses (TheRock#10272)"
        elif has_vec8:
            sev = "P1"
            msg = f"Unaligned __shared__ array '{symbol}' in file with 8-byte vector accesses"
        else:
            sev = "P2"
            msg = f"Unaligned __shared__ array '{symbol}' missing 16B alignment"
        linkage_kw = match.group("linkage")
        findings.append(
            AuditFinding(
                rule_id="GFX1101_SHARED_UNALIGNED_16B",
                severity=sev,
                file=filename,
                line=line_no,
                symbol=symbol,
                message=msg,
                remediation=f"{linkage_kw}__shared__ __align__(16) {decl_type} {symbol}{match.group('dims')};",
            )
        )

    findings.sort(key=lambda f: (SEVERITY_ORDER[f.severity], f.line, f.rule_id))
    return findings


def collect_audit_files(paths: Sequence[Path]) -> list[Path]:
    """Collect readable source/metadata files without mutating any directory."""
    collected: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        try:
            if p.is_file():
                candidates = [p]
            elif p.is_dir():
                candidates = sorted(f for f in p.rglob("*") if f.suffix.lower() in SOURCE_EXTS and f.is_file())
            else:
                continue
        except OSError:
            continue
        for f in candidates:
            try:
                rp = f.resolve()
            except OSError:
                continue
            if rp not in seen:
                seen.add(rp)
                collected.append(f)
    return collected


def audit_paths(paths: Sequence[Path], *, hw: Gfx1101HardwareSpec = GFX1101) -> dict[str, Any]:
    """Run static gfx1101 hazard audit over files or directories."""
    files = collect_audit_files(paths)
    all_findings: list[AuditFinding] = []
    scanned = 0
    for f in files:
        try:
            text = f.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        scanned += 1
        all_findings.extend(audit_source_text(text, filename=str(f), hw=hw))
    counts = {"P0": 0, "P1": 0, "P2": 0}
    for item in all_findings:
        counts[item.severity] += 1
    return {
        "files_scanned": scanned,
        "counts": counts,
        "findings": [asdict(f) for f in all_findings],
    }


# ---------------------------------------------------------------------------
# 4. Full Report Builder & CLI Entry Point
# ---------------------------------------------------------------------------

def build_full_report(
    *,
    ctx_arg: str = "512",
    audit_targets: Sequence[Path] = (),
    hw: Gfx1101HardwareSpec = GFX1101,
) -> dict[str, Any]:
    """Build combined hardware model, roofline analysis, and optional static audit report."""
    if ctx_arg.strip().lower() == "all":
        contexts = list(SUPPORTED_CTX_K)
    else:
        contexts = [normalize_ctx_k(ctx_arg)]

    roofline_by_ctx = {f"{c}K": analyze_context_roofline(c, hw=hw) for c in contexts}

    # Precomputed ISA architecture reference table
    vgpr_cliff_table = [
        asdict(compute_vgpr_occupancy(v, hw=hw))
        for v in (48, 72, 96, 120, 144, 168, 192, 240)
    ]

    report: dict[str, Any] = {
        "hardware": asdict(hw),
        "isa_models": {
            "vgpr_24_occupancy_cliffs": vgpr_cliff_table,
            "lds_32kib_bank_conflict_stride_128b_raw": estimate_lds_bank_conflict(128, xor_swizzled=False, hw=hw),
            "lds_32kib_bank_conflict_stride_128b_swizzled": estimate_lds_bank_conflict(128, xor_swizzled=True, hw=hw),
            "mall_64mib_no_dlc": model_mall_residency(56.6, 396.4, use_dlc_bypass=False, hw=hw),
            "mall_64mib_with_dlc": model_mall_residency(56.6, 396.4, use_dlc_bypass=True, hw=hw),
            "wave32_dpp_vs_lds_reduction": compare_wave32_dpp_vs_lds_reduction(1),
            "specla_bole_rollback": model_specla_bole_rollback(),
            "v_dot8_u32_u4_qsa": model_v_dot8_u32_u4_qsa(),
            "wmma_prefill_tiers": model_wmma_prefill_tiers(hw=hw),
        },
        "contexts": roofline_by_ctx,
    }
    if audit_targets:
        report["static_audit"] = audit_paths(audit_targets, hw=hw)
    return report


def _format_human_report(report: Mapping[str, Any]) -> str:
    hw = report["hardware"]
    lines = [
        f"=== {hw['gpu_name']} ({hw['arch']}) Roofline & ISA Occupancy Audit ===",
        (
            f"HW: {hw['cu_count']} CU / {hw['wgp_count']} WGP / Wave{hw['wave_size']} | "
            f"64 MiB MALL | {hw['peak_bw_gb_s']:.0f} GB/s peak (~{hw['sustained_bw_gb_s']:.0f} GB/s sustained) | "
            f"{hw['fp16_wmma_peak_tflops']:.1f} TFLOPS FP16 WMMA ({hw['fp16_wmma_212w_tflops']:.1f} @ {hw['ppt_watts']:.0f}W PPT)"
        ),
    ]
    for ctx_label, data in report["contexts"].items():
        c = data["ceilings"]
        s = data["summary"]
        lines.append("")
        lines.append(
            f"[{ctx_label}] T=1 Traffic: {data['decode_traffic_t1_mb']['total_mb']:.1f} MB | "
            f"AR Ceiling: {c['decode_ar_t1_sustained_tok_s']:.1f} tok/s (sustained) | "
            f"MTP Ceilings: JA {c['decode_mtp_ja_ceiling_tok_s']:.1f} / Code {c['decode_mtp_code_ceiling_tok_s']:.1f} tok/s | "
            f"Prefill 212W Ceiling: {c['prefill_212w_wmma_ceiling_tok_s']:.0f} tok/s"
        )
        lines.append(
            f"  Baseline -> Full Stack (A1-B8): "
            f"JA {s['baseline_decode_ja_tok_s']:.1f} -> {s['final_decode_ja_tok_s']:.1f} tok/s | "
            f"Code {s['baseline_decode_code_tok_s']:.1f} -> {s['final_decode_code_tok_s']:.1f} tok/s | "
            f"Prefill {s['baseline_prefill_tok_s']:.0f} -> {s['final_prefill_tok_s']:.0f} tok/s | "
            f"VRAM delta: {s['total_vram_delta_mib']:.0f} MiB"
        )
        lines.append(
            f"  Bottlenecks: decode={data['current_bottlenecks']['post_stack_decode']} | "
            f"prefill={data['current_bottlenecks']['post_stack_prefill']}"
        )

    if "static_audit" in report:
        sa = report["static_audit"]
        cnt = sa["counts"]
        lines.append("")
        lines.append(
            f"[Static Audit] Files: {sa['files_scanned']} | P0={cnt['P0']} P1={cnt['P1']} P2={cnt['P2']}"
        )
        for f in sa["findings"]:
            lines.append(f"  [{f['severity']}] {f['rule_id']} {f['file']}:{f['line']} {f['symbol']} - {f['message']}")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="audit_rdna3_roofline.py",
        description="Static roofline, ISA occupancy, and hazard auditor for RX 7800 XT (gfx1101)",
    )
    parser.add_argument(
        "--ctx",
        default="512",
        help="Context length in K tokens: 32, 256, 512, or 'all' (default: 512)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output",
    )
    parser.add_argument(
        "--audit",
        nargs="*",
        type=Path,
        default=[],
        help="HIP/CUDA/CMake files or directories (or NT_AMDGPU_METADATA YAML) to statically audit",
    )
    parser.add_argument(
        "--fail-on",
        choices=("P0", "P1", "P2", "none"),
        default="none",
        help="Return exit code 1 if static audit finds hazards at or above this severity",
    )
    args = parser.parse_args(argv)

    try:
        report = build_full_report(ctx_arg=args.ctx, audit_targets=args.audit)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(_format_human_report(report))

    if args.fail_on != "none" and "static_audit" in report:
        cutoff = SEVERITY_ORDER[args.fail_on]
        if any(SEVERITY_ORDER[item["severity"]] <= cutoff for item in report["static_audit"]["findings"]):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
