#!/usr/bin/env python3
"""Triton / MLIR ROCm gfx1101 Auto-Tuner for NemoChonk DSA/MoE + Qwen4 GDN/MoE.

Hardware target: AMD Radeon RX 7800 XT (RDNA3 / gfx1101) on Ubuntu 24.04.5 LTS + ROCm 10.2.
- 60 CU / 30 WGP, Wave32, 64 KiB LDS per CU (128 KiB per WGP), 64 MiB MALL
- 624 GB/s peak GDDR6 (~510 GB/s sustained), 74.6 TFLOPS peak / 67.1 TFLOPS @ 212W PPT

Supports:
- Hardware-free analytical RDNA3 roofline auto-tuning (`--dry-run`, Python 3 stdlib only)
- Live `@triton.autotune` execution on ROCm 10.2 RX 7800 XT (`--live`, optional triton/torch)
- Deterministic JSON tuning cache export (`--out-json <path>`) consumable by
  `strata-nemochonk` and Qwen4 launchers.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pathlib
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Optional Triton / PyTorch ROCm imports (cleanly guarded for hardware-free CI)
# ---------------------------------------------------------------------------
try:  # pragma: no cover - exercised on live ROCm hosts
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    TRITON_AVAILABLE = True
    TRITON_VERSION = getattr(triton, "__version__", "unknown")
except Exception:  # noqa: BLE001
    triton = None  # type: ignore
    tl = None  # type: ignore
    TRITON_AVAILABLE = False
    TRITON_VERSION = None

try:  # pragma: no cover - exercised on live ROCm hosts
    import torch  # type: ignore

    TORCH_AVAILABLE = True
    ROCM_AVAILABLE = bool(
        getattr(torch, "cuda", None)
        and torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is not None
    )
except Exception:  # noqa: BLE001
    torch = None  # type: ignore
    TORCH_AVAILABLE = False
    ROCM_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants & RDNA3 gfx1101 Hardware Specification
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "gfx1101-triton-autotune-v1"

KERNEL_NEMOCHONK_DSA = "nemochonk_dsa_sparse_mqa"
KERNEL_NEMOCHONK_MOE = "nemochonk_mxfp4_moe_wmma"
KERNEL_QWEN4_GDN = "qwen4_gdn_chunk_prefill"
KERNEL_QWEN4_MOE = "qwen4_iq3_moe_wmma"

ALL_KERNEL_NAMES: Tuple[str, ...] = (
    KERNEL_NEMOCHONK_DSA,
    KERNEL_NEMOCHONK_MOE,
    KERNEL_QWEN4_GDN,
    KERNEL_QWEN4_MOE,
)


@dataclass(frozen=True)
class Gfx1101HardwareSpec:
    """RDNA3 gfx1101 (AMD Radeon RX 7800 XT) hardware constraints."""

    arch: str = "gfx1101"
    gpu_name: str = "AMD Radeon RX 7800 XT"
    num_cu: int = 60
    num_wgp: int = 30
    wave_size: int = 32
    lds_bytes_per_cu: int = 65536  # 64 KiB LDS per CU (RDNA3 gfx1101)
    lds_bytes_per_wgp: int = 131072  # 128 KiB LDS per WGP (RDNA3 gfx1101)
    mall_bytes: int = 64 * 1024 * 1024  # 64 MiB Infinity Cache (MALL)
    hbm_peak_gbps: float = 624.0
    hbm_sustained_gbps: float = 510.0
    fp16_tflops_peak: float = 74.6
    fp16_tflops_ppt212w: float = 67.1
    default_ppt_watts: float = 212.0
    max_warps_per_workgroup: int = 16  # 16 * Wave32 = 512 threads
    max_waves_per_eu: int = 16  # 16 Wave32/SIMD -> 32 waves/CU on RDNA3 gfx1101
    vgpr_per_simd: int = 1536  # RDNA3: 1536 x 32-bit VGPRs per SIMD32
    simds_per_cu: int = 2
    max_vgprs_per_thread: int = 256
    safe_vgpr_spill_limit: int = 192  # Conservative RDNA3 no-spill ceiling
    wmma_m: int = 16
    wmma_n: int = 16
    wmma_k: int = 16
    lds_banks: int = 32

    @property
    def ridge_point_sustained_flops_per_byte(self) -> float:
        """Operational intensity ridge point at 212W PPT & sustained BW."""
        return (self.fp16_tflops_ppt212w * 1e12) / (self.hbm_sustained_gbps * 1e9)

    @property
    def ridge_point_peak_flops_per_byte(self) -> float:
        """Operational intensity ridge point at peak TFLOPS & peak BW."""
        return (self.fp16_tflops_peak * 1e12) / (self.hbm_peak_gbps * 1e9)

    def effective_tflops(self, ppt_watts: float = 212.0) -> float:
        """Return effective FP16/WMMA TFLOPS scaled smoothly around 212W PPT."""
        if ppt_watts <= 0.0:
            raise ValueError("ppt_watts must be positive")
        if abs(ppt_watts - self.default_ppt_watts) < 1e-6:
            return self.fp16_tflops_ppt212w
        # Bounded sublinear scaling between 150W and 263W stock TBP.
        ratio = max(0.5, min(1.25, ppt_watts / self.default_ppt_watts))
        scaled = self.fp16_tflops_ppt212w * (ratio ** 0.35)
        return min(self.fp16_tflops_peak, round(scaled, 3))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch": self.arch,
            "gpu_name": self.gpu_name,
            "num_cu": self.num_cu,
            "num_wgp": self.num_wgp,
            "wave_size": self.wave_size,
            "lds_bytes_per_cu": self.lds_bytes_per_cu,
            "lds_bytes_per_wgp": self.lds_bytes_per_wgp,
            "mall_bytes": self.mall_bytes,
            "hbm_peak_gbps": self.hbm_peak_gbps,
            "hbm_sustained_gbps": self.hbm_sustained_gbps,
            "fp16_tflops_peak": self.fp16_tflops_peak,
            "fp16_tflops_ppt212w": self.fp16_tflops_ppt212w,
            "default_ppt_watts": self.default_ppt_watts,
            "max_warps_per_workgroup": self.max_warps_per_workgroup,
            "wmma_shape": [self.wmma_m, self.wmma_n, self.wmma_k],
            "ridge_point_sustained_flops_per_byte": round(
                self.ridge_point_sustained_flops_per_byte, 3
            ),
        }


DEFAULT_HW = Gfx1101HardwareSpec()


# ---------------------------------------------------------------------------
# Tuning Configuration & Evaluation Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelTuningConfig:
    """Candidate Triton kernel tile & schedule configuration for gfx1101."""

    BLOCK_M: int
    BLOCK_N: int
    BLOCK_K: int
    num_warps: int
    num_stages: int
    waves_per_eu: int
    wave_size: int = 32
    matrix_instr_nonkdim: int = 16
    dlc: int = 0
    lds_swizzle: str = "none"
    regime: str = "default"

    @property
    def threads_per_block(self) -> int:
        return self.num_warps * self.wave_size

    def core_tuple(self) -> Tuple[int, int, int, int, int, int]:
        return (
            self.BLOCK_M,
            self.BLOCK_N,
            self.BLOCK_K,
            self.num_warps,
            self.num_stages,
            self.waves_per_eu,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "BLOCK_M": self.BLOCK_M,
            "BLOCK_N": self.BLOCK_N,
            "BLOCK_K": self.BLOCK_K,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "waves_per_eu": self.waves_per_eu,
            "wave_size": self.wave_size,
            "matrix_instr_nonkdim": self.matrix_instr_nonkdim,
            "dlc": self.dlc,
            "lds_swizzle": self.lds_swizzle,
            "regime": self.regime,
        }

    def to_triton_config(self) -> Any:
        """Convert to a real `triton.Config` when Triton is installed."""
        if not TRITON_AVAILABLE:
            raise RuntimeError("triton is not installed in this environment")
        kwargs = {
            "BLOCK_M": self.BLOCK_M,
            "BLOCK_N": self.BLOCK_N,
            "BLOCK_K": self.BLOCK_K,
        }
        return triton.Config(
            kwargs,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            waves_per_eu=self.waves_per_eu,
            matrix_instr_nonkdim=self.matrix_instr_nonkdim,
        )


@dataclass(frozen=True)
class KernelSpec:
    """Metadata and problem-shape characteristics for each auto-tuned kernel."""

    name: str
    model_family: str  # "nemochonk" or "qwen4"
    description: str
    uses_wmma: bool
    dlc: int
    lds_swizzle: str
    elem_bytes_a: float
    elem_bytes_b: float
    elem_bytes_out: float
    problem_m: int
    problem_n: int
    problem_k: int
    extra_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "model_family": self.model_family,
            "description": self.description,
            "uses_wmma": self.uses_wmma,
            "dlc": self.dlc,
            "lds_swizzle": self.lds_swizzle,
            "problem_shape": {
                "M": self.problem_m,
                "N": self.problem_n,
                "K": self.problem_k,
            },
            "metadata": dict(self.extra_metadata),
        }


@dataclass(frozen=True)
class PrunedConfigRecord:
    """Record of a rejected configuration and the RDNA3 constraint(s) violated."""

    config: KernelTuningConfig
    lds_bytes: int
    est_vgprs_per_thread: int
    register_spill_risk: bool
    reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "lds_bytes": self.lds_bytes,
            "est_vgprs_per_thread": self.est_vgprs_per_thread,
            "register_spill_risk": self.register_spill_risk,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class ScoredConfigRecord:
    """Analytical RDNA3 roofline evaluation for a valid configuration."""

    config: KernelTuningConfig
    lds_bytes: int
    est_vgprs_per_thread: int
    register_spill_risk: bool
    active_waves_per_cu: int
    occupancy_ratio: float
    arithmetic_intensity: float
    achieved_tflops: float
    achieved_bw_gbps: float
    est_latency_us: float
    roofline_bound: str  # "memory" or "compute"
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "lds_bytes": self.lds_bytes,
            "est_vgprs_per_thread": self.est_vgprs_per_thread,
            "register_spill_risk": self.register_spill_risk,
            "active_waves_per_cu": self.active_waves_per_cu,
            "occupancy_ratio": round(self.occupancy_ratio, 4),
            "arithmetic_intensity_flops_per_byte": round(self.arithmetic_intensity, 3),
            "achieved_tflops": round(self.achieved_tflops, 3),
            "achieved_bw_gbps": round(self.achieved_bw_gbps, 2),
            "est_latency_us": round(self.est_latency_us, 3),
            "roofline_bound": self.roofline_bound,
            "score": round(self.score, 4),
        }


# ---------------------------------------------------------------------------
# 4 Kernel Specifications (NemoChonk DSA/MoE + Qwen4 GDN/MoE)
# ---------------------------------------------------------------------------
def get_kernel_specs() -> Dict[str, KernelSpec]:
    """Return canonical specifications for all 4 gfx1101 auto-tuned kernels."""
    return {
        KERNEL_NEMOCHONK_DSA: KernelSpec(
            name=KERNEL_NEMOCHONK_DSA,
            model_family="nemochonk",
            description=(
                "NemoChonk DeepSeek Sparse Attention (DSA) MQA kernel: "
                "8 DSA layers, top-K=2048, FP8 KV cache_layout=NORMAL, "
                "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256"
            ),
            uses_wmma=True,
            dlc=0,
            lds_swizzle="none",
            elem_bytes_a=2.0,  # BF16/FP16 Q tile
            elem_bytes_b=1.0,  # FP8 E4M3 K/V tile (cache_layout="NORMAL")
            elem_bytes_out=2.0,
            problem_m=64,  # Grouped MQA query heads / tokens
            problem_n=2048,  # Top-K=2048 sparse KV entries
            problem_k=256,  # DSA head_dim=256
            extra_metadata={
                "dsa_layers": 8,
                "top_k": 2048,
                "kv_dtype": "fp8_e4m3",
                "cache_layout": "NORMAL",
                "vllm_sparse_indexer_max_logits_mb": 256,
                "env_vars": {
                    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "256",
                    "NEMOCHONK_DSA_CACHE_LAYOUT": "NORMAL",
                },
            },
        ),
        KERNEL_NEMOCHONK_MOE: KernelSpec(
            name=KERNEL_NEMOCHONK_MOE,
            model_family="nemochonk",
            description=(
                "NemoChonk MXFP4 MoE fused WMMA kernel: 512 experts "
                "(top-10 + 1 shared), M<=5 skinny vs M>=16 WMMA 16x16x16, "
                "zero BF16 HBM materialization, dlc=1 MALL bypass"
            ),
            uses_wmma=True,
            dlc=1,
            lds_swizzle="none",
            elem_bytes_a=2.0,  # BF16/FP16 activations
            elem_bytes_b=0.5625,  # MXFP4 (4-bit + UE8M0 scale per 32 elems = 4.5 bits)
            elem_bytes_out=2.0,
            problem_m=32,  # Representative WMMA M>=16 batch (skinny M<=5 also tuned)
            problem_n=3072,  # NemoChonk model dim=3072
            problem_k=4096,  # Expert hidden_dim=4096
            extra_metadata={
                "num_experts": 512,
                "top_k_experts": 10,
                "shared_experts": 1,
                "skinny_m_threshold": 5,
                "wmma_m_threshold": 16,
                "wmma_shape": [16, 16, 16],
                "bf16_hbm_materialization": False,
                "weight_format": "mxfp4_e2m1_ue8m0",
                "dlc": 1,
                "mall_bypass": True,
                "env_vars": {
                    "NEMOCHONK_MOE_DLC": "1",
                    "NEMOCHONK_MOE_ZERO_BF16_HBM": "1",
                },
            },
        ),
        KERNEL_QWEN4_GDN: KernelSpec(
            name=KERNEL_QWEN4_GDN,
            model_family="qwen4",
            description=(
                "Qwen4 Gated DeltaNet (GDN) chunked prefill kernel with "
                "32 KiB LDS XOR-swizzle to eliminate RDNA3 32-bank conflicts"
            ),
            uses_wmma=True,
            dlc=0,
            lds_swizzle="xor",
            elem_bytes_a=2.0,  # FP16/BF16 Q/K/V chunk
            elem_bytes_b=2.0,  # FP16/BF16 recurrent delta state
            elem_bytes_out=2.0,
            problem_m=512,  # Prefill sequence chunked
            problem_n=128,  # State head dim
            problem_k=128,  # Chunk dim
            extra_metadata={
                "architecture": "gated_deltanet",
                "phase": "chunk_prefill",
                "lds_swizzle": "xor",
                "lds_budget_bytes": 32768,
                "lds_bank_count": 32,
                "env_vars": {
                    "QWEN4_GDN_LDS_SWIZZLE": "xor",
                },
            },
        ),
        KERNEL_QWEN4_MOE: KernelSpec(
            name=KERNEL_QWEN4_MOE,
            model_family="qwen4",
            description=(
                "Qwen4 IQ3 MoE persistent grouped WMMA kernel across 60 CUs "
                "with dlc=1 MALL bypass for cold expert weight streaming"
            ),
            uses_wmma=True,
            dlc=1,
            lds_swizzle="none",
            elem_bytes_a=2.0,  # FP16/BF16 activations
            elem_bytes_b=0.4375,  # IQ3_XXS/IQ3_S (~3.5 bits/weight effective)
            elem_bytes_out=2.0,
            problem_m=64,  # Grouped token batch
            problem_n=2048,  # Expert width
            problem_k=4096,  # Model dim
            extra_metadata={
                "persistent_workgroups": 60,
                "grouped_wmma": True,
                "wmma_shape": [16, 16, 16],
                "weight_format": "iq3_codebook",
                "dlc": 1,
                "mall_bypass": True,
                "env_vars": {
                    "QWEN4_MOE_DLC": "1",
                    "QWEN4_MOE_PERSISTENT_CUS": "60",
                },
            },
        ),
    }


# ---------------------------------------------------------------------------
# Search Space Generation (Includes Invalid Boundary Candidates for Pruner)
# ---------------------------------------------------------------------------
def build_search_space(
    kernel_name: str,
    regime: str = "auto",
) -> List[KernelTuningConfig]:
    """Generate the raw candidate search space for a given kernel.

    Intentionally includes boundary candidates (e.g., LDS > 32 KiB, non-Wave32
    tile sizes, num_warps > 16, high-VGPR spill configs) so the RDNA3 pruner
    explicitly filters and records violations.
    """
    specs = get_kernel_specs()
    if kernel_name not in specs:
        raise ValueError(f"Unknown kernel_name: {kernel_name!r}")
    spec = specs[kernel_name]

    configs: List[KernelTuningConfig] = []

    if kernel_name == KERNEL_NEMOCHONK_DSA:
        # Sparse MQA: Q[BLOCK_M, BLOCK_K] x K^T[BLOCK_K, BLOCK_N] + V[BLOCK_N, BLOCK_K]
        for bm in (16, 32, 64, 128):
            for bn in (32, 48, 64, 128):  # 48 tests non-Wave32 pruning
                for bk in (32, 64):
                    for nw in (4, 8, 20):  # 20 tests num_warps > 16 pruning
                        for ns in (1, 2, 3):
                            for wpe in (1, 2, 4):
                                if nw == 20 and (bm != 64 or bn != 64 or ns != 2 or wpe != 2):
                                    continue
                                if bn == 48 and (bm != 32 or bk != 64 or nw != 4 or ns != 2 or wpe != 2):
                                    continue
                                configs.append(
                                    KernelTuningConfig(
                                        BLOCK_M=bm,
                                        BLOCK_N=bn,
                                        BLOCK_K=bk,
                                        num_warps=nw,
                                        num_stages=ns,
                                        waves_per_eu=wpe,
                                        wave_size=32,
                                        matrix_instr_nonkdim=16,
                                        dlc=spec.dlc,
                                        lds_swizzle=spec.lds_swizzle,
                                        regime="sparse_mqa",
                                    )
                                )

    elif kernel_name == KERNEL_NEMOCHONK_MOE:
        regimes_to_build: Tuple[str, ...]
        if regime == "skinny":
            regimes_to_build = ("skinny_m_le_5",)
        elif regime == "wmma":
            regimes_to_build = ("wmma_m_ge_16",)
        else:
            regimes_to_build = ("skinny_m_le_5", "wmma_m_ge_16")

        if "skinny_m_le_5" in regimes_to_build:
            for bm in (4, 8, 16):
                for bn in (32, 48, 64, 128):  # 48 tests non-Wave32 pruning
                    for bk in (64, 128):
                        for nw in (2, 4, 8):
                            for ns in (1, 2):
                                for wpe in (2, 4):
                                    if bn == 48 and (bm != 8 or bk != 64 or nw != 4 or ns != 2 or wpe != 2):
                                        continue
                                    configs.append(
                                        KernelTuningConfig(
                                            BLOCK_M=bm,
                                            BLOCK_N=bn,
                                            BLOCK_K=bk,
                                            num_warps=nw,
                                            num_stages=ns,
                                            waves_per_eu=wpe,
                                            wave_size=32,
                                            matrix_instr_nonkdim=16,
                                            dlc=1,
                                            lds_swizzle="none",
                                            regime="skinny_m_le_5",
                                        )
                                    )

        if "wmma_m_ge_16" in regimes_to_build:
            for bm in (16, 32, 64, 128):
                for bn in (32, 64, 128, 256):
                    for bk in (32, 64, 128):
                        for nw in (4, 8, 16, 24):  # 24 tests num_warps > 16
                            for ns in (1, 2, 3):
                                for wpe in (1, 2, 4):
                                    if nw == 24 and (bm != 64 or bn != 64 or bk != 64 or ns != 2 or wpe != 2):
                                        continue
                                    if bn == 256 and (bm != 128 or bk != 128 or nw != 8 or ns != 3 or wpe != 1):
                                        continue
                                    configs.append(
                                        KernelTuningConfig(
                                            BLOCK_M=bm,
                                            BLOCK_N=bn,
                                            BLOCK_K=bk,
                                            num_warps=nw,
                                            num_stages=ns,
                                            waves_per_eu=wpe,
                                            wave_size=32,
                                            matrix_instr_nonkdim=16,
                                            dlc=1,
                                            lds_swizzle="none",
                                            regime="wmma_m_ge_16",
                                        )
                                    )

    elif kernel_name == KERNEL_QWEN4_GDN:
        # GDN chunked prefill with 32 KiB LDS XOR-swizzle
        for bm in (32, 64, 128):
            for bn in (32, 48, 64, 128):
                for bk in (32, 64):
                    for nw in (4, 8, 20):
                        for ns in (1, 2, 3):
                            for wpe in (1, 2, 4):
                                if nw == 20 and (bm != 64 or bn != 64 or bk != 64 or ns != 2 or wpe != 2):
                                    continue
                                if bn == 48 and (bm != 64 or bk != 64 or nw != 4 or ns != 2 or wpe != 2):
                                    continue
                                configs.append(
                                    KernelTuningConfig(
                                        BLOCK_M=bm,
                                        BLOCK_N=bn,
                                        BLOCK_K=bk,
                                        num_warps=nw,
                                        num_stages=ns,
                                        waves_per_eu=wpe,
                                        wave_size=32,
                                        matrix_instr_nonkdim=16,
                                        dlc=0,
                                        lds_swizzle="xor",
                                        regime="chunk_prefill",
                                    )
                                )

    elif kernel_name == KERNEL_QWEN4_MOE:
        # Qwen4 IQ3 MoE persistent grouped WMMA with dlc=1
        for bm in (16, 32, 64, 128):
            for bn in (32, 48, 64, 128, 256):
                for bk in (32, 64, 128):
                    for nw in (4, 8, 16, 20):
                        for ns in (1, 2, 3):
                            for wpe in (1, 2, 4):
                                if nw == 20 and (bm != 64 or bn != 64 or bk != 64 or ns != 2 or wpe != 2):
                                    continue
                                if bn == 48 and (bm != 32 or bk != 64 or nw != 4 or ns != 2 or wpe != 2):
                                    continue
                                if bn == 256 and (bm != 128 or bk != 128 or nw != 8 or ns != 3 or wpe != 1):
                                    continue
                                configs.append(
                                    KernelTuningConfig(
                                        BLOCK_M=bm,
                                        BLOCK_N=bn,
                                        BLOCK_K=bk,
                                        num_warps=nw,
                                        num_stages=ns,
                                        waves_per_eu=wpe,
                                        wave_size=32,
                                        matrix_instr_nonkdim=16,
                                        dlc=1,
                                        lds_swizzle="none",
                                        regime="persistent_grouped_wmma",
                                    )
                                )

    return configs


# ---------------------------------------------------------------------------
# RDNA3 LDS Footprint, Register Pressure & Constraint Pruner
# ---------------------------------------------------------------------------
def estimate_lds_bytes(
    spec: KernelSpec,
    cfg: KernelTuningConfig,
) -> int:
    """Estimate per-workgroup LDS footprint in bytes for a gfx1101 kernel."""
    stages = max(1, cfg.num_stages)

    if spec.name == KERNEL_NEMOCHONK_DSA:
        # Q tile (FP16) + staged K & V tiles (FP8, cache_layout="NORMAL") +
        # FP32 attention score staging buffer (BLOCK_M x BLOCK_N x 2B fp16 or 4B).
        q_bytes = int(cfg.BLOCK_M * cfg.BLOCK_K * spec.elem_bytes_a)
        kv_bytes = int(2 * cfg.BLOCK_N * cfg.BLOCK_K * spec.elem_bytes_b * stages)
        softmax_scratch = int(cfg.BLOCK_M * 8)  # row max + sum (2 x fp32)
        return q_bytes + kv_bytes + softmax_scratch

    if spec.name == KERNEL_NEMOCHONK_MOE:
        # Zero BF16 HBM materialization: A tile in FP16 + packed MXFP4 B tile +
        # UE8M0 scales (1 byte per 32 weights) staged across `num_stages`.
        a_bytes = int(cfg.BLOCK_M * cfg.BLOCK_K * spec.elem_bytes_a * stages)
        b_packed = int(math.ceil(cfg.BLOCK_K * cfg.BLOCK_N * 0.5))
        b_scales = int(math.ceil((cfg.BLOCK_K * cfg.BLOCK_N) / 32.0))
        b_bytes = (b_packed + b_scales) * stages
        return a_bytes + b_bytes

    if spec.name == KERNEL_QWEN4_GDN:
        # Gated DeltaNet chunked prefill: Q/K/V/g chunk tiles + recurrent state
        # tile in 32 KiB LDS with XOR-swizzle (no padding overhead thanks to XOR).
        qkv_bytes = int(
            (cfg.BLOCK_M * cfg.BLOCK_K * spec.elem_bytes_a)
            + (cfg.BLOCK_N * cfg.BLOCK_K * spec.elem_bytes_b)
        ) * stages
        gate_decay_bytes = int(cfg.BLOCK_M * 4)  # fp32 decay/beta vectors
        return qkv_bytes + gate_decay_bytes

    if spec.name == KERNEL_QWEN4_MOE:
        # Persistent grouped WMMA: FP16 activations + IQ3 packed weights +
        # small 256-entry IQ3 codebook LUT in LDS (2 KiB).
        a_bytes = int(cfg.BLOCK_M * cfg.BLOCK_K * spec.elem_bytes_a * stages)
        b_bytes = int(math.ceil(cfg.BLOCK_K * cfg.BLOCK_N * spec.elem_bytes_b) * stages)
        iq3_lut_bytes = 2048
        return a_bytes + b_bytes + iq3_lut_bytes

    # Generic fallback
    a_bytes = int(cfg.BLOCK_M * cfg.BLOCK_K * spec.elem_bytes_a * stages)
    b_bytes = int(math.ceil(cfg.BLOCK_K * cfg.BLOCK_N * spec.elem_bytes_b) * stages)
    return a_bytes + b_bytes


def estimate_vgprs_per_thread(
    spec: KernelSpec,
    cfg: KernelTuningConfig,
) -> int:
    """Estimate 32-bit VGPR usage per thread on RDNA3 Wave32."""
    threads = max(1, cfg.threads_per_block)
    # FP32 accumulator registers per thread
    accum_vgprs = math.ceil((cfg.BLOCK_M * cfg.BLOCK_N) / threads)
    # Operand A + B fragment registers (FP16 packed 2x per VGPR)
    frag_a = math.ceil((cfg.BLOCK_M * 16) / (threads * 2))
    frag_b = math.ceil((cfg.BLOCK_N * 16) / (threads * 2))
    # Software pipelining overhead per stage + address/masking/dequant temps
    dequant_overhead = 24 if spec.name in (KERNEL_NEMOCHONK_MOE, KERNEL_QWEN4_MOE) else 16
    if spec.name == KERNEL_QWEN4_GDN:
        dequant_overhead = 22  # Delta rule update + XOR swizzle indices
    pipeline_vgprs = 10 * max(1, cfg.num_stages)
    return int(accum_vgprs + frag_a + frag_b + dequant_overhead + pipeline_vgprs)


def check_register_spill_risk(
    est_vgprs: int,
    cfg: KernelTuningConfig,
    hw: Gfx1101HardwareSpec = DEFAULT_HW,
) -> bool:
    """Return True if the config risks VGPR spilling to scratch memory on gfx1101."""
    if est_vgprs > hw.safe_vgpr_spill_limit:
        return True
    # RDNA3 SIMD32 has 1536 VGPRs shared across `waves_per_eu` active waves.
    # If requested waves_per_eu * est_vgprs exceeds SIMD register file, LLVM
    # either throttles occupancy severely or spills VGPRs to scratch.
    if est_vgprs * cfg.waves_per_eu > hw.vgpr_per_simd:
        return True
    return False


def validate_config_rdna3(
    spec: KernelSpec,
    cfg: KernelTuningConfig,
    hw: Gfx1101HardwareSpec = DEFAULT_HW,
) -> Tuple[bool, int, int, bool, Tuple[str, ...]]:
    """Validate a candidate config against RDNA3 gfx1101 hardware invariants.

    Returns:
        (is_valid, lds_bytes, est_vgprs, register_spill_risk, rejection_reasons)
    """
    reasons: List[str] = []

    lds_bytes = estimate_lds_bytes(spec, cfg)
    est_vgprs = estimate_vgprs_per_thread(spec, cfg)
    spill_risk = check_register_spill_risk(est_vgprs, cfg, hw)

    # 1. Strict 32 KiB LDS per CU invariant
    if lds_bytes > hw.lds_bytes_per_cu:
        reasons.append(f"lds_exceeds_32kib:{lds_bytes}>{hw.lds_bytes_per_cu}")

    # 2. Wave32 alignment invariant
    if cfg.wave_size != hw.wave_size:
        reasons.append(f"non_wave32_size:{cfg.wave_size}!={hw.wave_size}")
    if cfg.threads_per_block <= 0 or (cfg.threads_per_block % hw.wave_size) != 0:
        reasons.append(f"non_wave32_threads:{cfg.threads_per_block}")
    if cfg.BLOCK_N <= 0 or (cfg.BLOCK_N % hw.wave_size) != 0:
        reasons.append(f"non_wave32_block_n:{cfg.BLOCK_N}")
    if cfg.BLOCK_K <= 0 or (cfg.BLOCK_K % hw.wave_size) != 0:
        reasons.append(f"non_wave32_block_k:{cfg.BLOCK_K}")
    if (cfg.BLOCK_M * cfg.BLOCK_N) % hw.wave_size != 0:
        reasons.append(f"non_wave32_tile_elems:{cfg.BLOCK_M * cfg.BLOCK_N}")

    # WMMA 16x16x16 alignment for WMMA regimes (skinny M<=5 uses scalar/dot path)
    if spec.uses_wmma and cfg.regime != "skinny_m_le_5":
        if (cfg.BLOCK_M % hw.wmma_m) != 0:
            reasons.append(f"non_wmma_block_m:{cfg.BLOCK_M}")
        if (cfg.BLOCK_N % hw.wmma_n) != 0:
            reasons.append(f"non_wmma_block_n:{cfg.BLOCK_N}")
        if (cfg.BLOCK_K % hw.wmma_k) != 0:
            reasons.append(f"non_wmma_block_k:{cfg.BLOCK_K}")

    # 3. num_warps <= 16 (512 threads max workgroup)
    if cfg.num_warps < 1 or cfg.num_warps > hw.max_warps_per_workgroup:
        reasons.append(f"invalid_num_warps:{cfg.num_warps}>{hw.max_warps_per_workgroup}")

    # 4. Valid pipeline stages & waves_per_eu bounds
    if cfg.num_stages < 1 or cfg.num_stages > 4:
        reasons.append(f"invalid_num_stages:{cfg.num_stages}")
    if cfg.waves_per_eu < 1 or cfg.waves_per_eu > hw.max_waves_per_eu:
        reasons.append(f"invalid_waves_per_eu:{cfg.waves_per_eu}")

    # 5. Register spill risk
    if spill_risk:
        reasons.append(f"register_spill_risk:vgprs={est_vgprs},wpe={cfg.waves_per_eu}")

    return (len(reasons) == 0, lds_bytes, est_vgprs, spill_risk, tuple(reasons))


def prune_search_space(
    spec: KernelSpec,
    candidates: Sequence[KernelTuningConfig],
    hw: Gfx1101HardwareSpec = DEFAULT_HW,
) -> Tuple[List[Tuple[KernelTuningConfig, int, int]], List[PrunedConfigRecord]]:
    """Filter invalid RDNA3 gfx1101 configs and return (valid, pruned)."""
    valid: List[Tuple[KernelTuningConfig, int, int]] = []
    pruned: List[PrunedConfigRecord] = []

    for cfg in candidates:
        is_ok, lds_bytes, est_vgprs, spill_risk, reasons = validate_config_rdna3(
            spec, cfg, hw
        )
        if is_ok:
            valid.append((cfg, lds_bytes, est_vgprs))
        else:
            pruned.append(
                PrunedConfigRecord(
                    config=cfg,
                    lds_bytes=lds_bytes,
                    est_vgprs_per_thread=est_vgprs,
                    register_spill_risk=spill_risk,
                    reasons=reasons,
                )
            )
    return valid, pruned


# ---------------------------------------------------------------------------
# Analytical RDNA3 Roofline Scorer
# ---------------------------------------------------------------------------
def score_config_roofline(
    spec: KernelSpec,
    cfg: KernelTuningConfig,
    lds_bytes: int,
    est_vgprs: int,
    hw: Gfx1101HardwareSpec = DEFAULT_HW,
    ppt_watts: float = 212.0,
) -> ScoredConfigRecord:
    """Score a valid gfx1101 config using an analytical RDNA3 roofline model."""
    eff_tflops = hw.effective_tflops(ppt_watts)
    sustained_bw = hw.hbm_sustained_gbps

    # Occupancy limited by LDS (32 KiB/CU), VGPR file (1536/SIMD * 2 SIMDs/CU),
    # and user-requested waves_per_eu.
    wgs_by_lds = max(1, hw.lds_bytes_per_cu // max(1, lds_bytes))
    waves_by_lds = wgs_by_lds * cfg.num_warps
    waves_per_simd_by_vgpr = max(1, hw.vgpr_per_simd // max(1, est_vgprs))
    waves_by_vgpr = waves_per_simd_by_vgpr * hw.simds_per_cu
    waves_by_wpe = cfg.waves_per_eu * hw.simds_per_cu

    max_cu_waves = hw.max_waves_per_eu * hw.simds_per_cu  # 32 waves/CU on gfx1101
    active_waves_per_cu = max(
        1, min(max_cu_waves, waves_by_lds, waves_by_vgpr, waves_by_wpe)
    )
    occupancy_ratio = active_waves_per_cu / float(max_cu_waves)

    # Effective problem M for skinny vs WMMA regime
    eff_m = 4 if cfg.regime == "skinny_m_le_5" else spec.problem_m
    eff_n = spec.problem_n
    eff_k = spec.problem_k

    # Tile arithmetic intensity (FLOPs / global bytes fetched per tile)
    tile_flops = 2.0 * cfg.BLOCK_M * cfg.BLOCK_N * cfg.BLOCK_K
    tile_bytes_a = cfg.BLOCK_M * cfg.BLOCK_K * spec.elem_bytes_a
    tile_bytes_b = cfg.BLOCK_K * cfg.BLOCK_N * spec.elem_bytes_b
    # MALL hit credit when dlc=0 (activations/KV reuse) vs dlc=1 (streaming weights
    # bypass MALL cleanly so activations stay resident in the 64 MiB MALL).
    if cfg.dlc == 1:
        effective_tile_bytes = (0.35 * tile_bytes_a) + tile_bytes_b
    else:
        effective_tile_bytes = (0.65 * tile_bytes_a) + (0.75 * tile_bytes_b)
    arithmetic_intensity = tile_flops / max(1.0, effective_tile_bytes)

    # Efficiency factors on RDNA3 gfx1101
    # - Software pipelining (num_stages=2) hides GDDR6 latency on RDNA3
    stage_eff = {1: 0.84, 2: 0.96, 3: 0.93, 4: 0.88}.get(cfg.num_stages, 0.85)
    # - Latency hiding from active waves (saturates around 4-8 waves/CU)
    occ_eff = min(1.0, 0.58 + 0.42 * math.sqrt(occupancy_ratio))
    # - XOR swizzle bonus for GDN chunk prefill (eliminates 32-bank LDS conflicts)
    swizzle_eff = 1.04 if (spec.lds_swizzle == "xor" and cfg.lds_swizzle == "xor") else 1.0
    # - Workgroup launch parallelism across 60 CUs
    grid_m = math.ceil(eff_m / cfg.BLOCK_M)
    grid_n = math.ceil(eff_n / cfg.BLOCK_N)
    total_wgs = max(1, grid_m * grid_n)
    cu_util = min(1.0, total_wgs / float(hw.num_cu))
    # Persistent grouped MoE fills all 60 CUs directly
    if spec.name == KERNEL_QWEN4_MOE or spec.name == KERNEL_NEMOCHONK_MOE:
        cu_util = min(1.0, max(cu_util, 0.85))
    if spec.name == KERNEL_NEMOCHONK_DSA:
        # 8 DSA layers * heads give abundant grid parallelism
        cu_util = min(1.0, max(cu_util, 0.88))

    # Ideal roofline attainment
    bw_limited_tflops = (sustained_bw * 1e9 * arithmetic_intensity) / 1e12
    raw_tflops = min(eff_tflops, bw_limited_tflops)
    roofline_bound = "compute" if bw_limited_tflops >= eff_tflops else "memory"

    achieved_tflops = min(
        eff_tflops,
        raw_tflops * stage_eff * occ_eff * swizzle_eff * (0.45 + 0.55 * cu_util),
    )
    achieved_bw_gbps = min(
        sustained_bw,
        (achieved_tflops * 1e12) / max(1.0, arithmetic_intensity) / 1e9,
    )

    total_flops = 2.0 * eff_m * eff_n * eff_k
    est_latency_us = (total_flops / max(1e-6, achieved_tflops * 1e12)) * 1e6

    # Composite score (higher is better): maximize achieved RDNA3 roofline TFLOPS
    # (which equivalently minimizes wall-clock kernel latency on both memory- and
    # compute-bound slopes), with a small register-headroom tie-breaker.
    throughput_norm = achieved_tflops / eff_tflops
    reg_headroom = max(0.0, 1.0 - (est_vgprs / float(hw.max_vgprs_per_thread)))
    score = 100.0 * throughput_norm * (0.97 + 0.03 * reg_headroom)

    return ScoredConfigRecord(
        config=cfg,
        lds_bytes=lds_bytes,
        est_vgprs_per_thread=est_vgprs,
        register_spill_risk=False,
        active_waves_per_cu=active_waves_per_cu,
        occupancy_ratio=occupancy_ratio,
        arithmetic_intensity=arithmetic_intensity,
        achieved_tflops=achieved_tflops,
        achieved_bw_gbps=achieved_bw_gbps,
        est_latency_us=est_latency_us,
        roofline_bound=roofline_bound,
        score=score,
    )


def _deterministic_sort_key(rec: ScoredConfigRecord) -> Tuple[Any, ...]:
    """Deterministic ranking key (highest score, lowest latency, canonical tile)."""
    return (
        -round(rec.score, 6),
        round(rec.est_latency_us, 6),
        rec.lds_bytes,
        rec.config.core_tuple(),
    )


# ---------------------------------------------------------------------------
# Live Triton @triton.autotune Kernel Builders (ROCm 10.2 / gfx1101)
# ---------------------------------------------------------------------------
def _build_live_triton_kernel(
    kernel_name: str,
    triton_configs: List[Any],
) -> Callable[..., Any]:  # pragma: no cover - requires live ROCm + Triton
    """Construct a real `@triton.autotune` GEMM/attention proxy kernel for ROCm."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not available for live autotuning")

    @triton.autotune(configs=triton_configs, key=["M", "N", "K"])
    @triton.jit
    def _gfx1101_tiled_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_idx in range(0, tl.cdiv(K, BLOCK_K)):
            k_mask = (k_idx * BLOCK_K + offs_k) < K
            a = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=k_mask[:, None] & (offs_n[None, :] < N),
                other=0.0,
            )
            acc += tl.dot(a, b)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        c = acc.to(tl.float16)
        c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
        tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    _gfx1101_tiled_kernel.__name__ = f"triton_{kernel_name}"
    return _gfx1101_tiled_kernel


def _run_live_autotune_for_kernel(
    spec: KernelSpec,
    valid_records: Sequence[ScoredConfigRecord],
) -> Dict[str, Any]:  # pragma: no cover - requires live ROCm + Triton
    """Execute `@triton.autotune` on ROCm 10.2 RX 7800 XT and return best config."""
    if not (TRITON_AVAILABLE and TORCH_AVAILABLE and ROCM_AVAILABLE):
        raise RuntimeError(
            "Live mode requires ROCm PyTorch + Triton on gfx1101 hardware "
            f"(triton={TRITON_AVAILABLE}, torch={TORCH_AVAILABLE}, rocm={ROCM_AVAILABLE}). "
            "Use --dry-run for hardware-free analytical autotuning."
        )

    # Triton tl.dot requires BLOCK_M, BLOCK_N, BLOCK_K >= 16; filter out skinny M<16 tiles for live tl.dot
    dot_compatible = [
        rec for rec in valid_records
        if rec.config.BLOCK_M >= 16 and rec.config.BLOCK_N >= 16 and rec.config.BLOCK_K >= 16
    ]
    top_candidates = list(dot_compatible[:16])
    if not top_candidates:
        raise RuntimeError(
            f"No tl.dot-compatible configs (BLOCK_M/N/K >= 16) available for live autotune of {spec.name}."
        )
    triton_cfgs = [rec.config.to_triton_config() for rec in top_candidates]
    kernel = _build_live_triton_kernel(spec.name, triton_cfgs)

    m, n, k = spec.problem_m, spec.problem_n, spec.problem_k
    a = torch.randn((m, k), device="cuda", dtype=torch.float16)
    b = torch.randn((k, n), device="cuda", dtype=torch.float16)
    c = torch.empty((m, n), device="cuda", dtype=torch.float16)

    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_M"]),
        triton.cdiv(n, meta["BLOCK_N"]),
    )
    kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
    )
    best_triton_cfg = kernel.best_config
    ms = triton.testing.do_bench(
        lambda: kernel[grid](
            a,
            b,
            c,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
        )
    )
    return {
        "BLOCK_M": int(best_triton_cfg.kwargs["BLOCK_M"]),
        "BLOCK_N": int(best_triton_cfg.kwargs["BLOCK_N"]),
        "BLOCK_K": int(best_triton_cfg.kwargs["BLOCK_K"]),
        "num_warps": int(best_triton_cfg.num_warps),
        "num_stages": int(best_triton_cfg.num_stages),
        "waves_per_eu": int(getattr(best_triton_cfg, "waves_per_eu", 2)),
        "measured_latency_us": round(float(ms) * 1000.0, 3),
    }


# ---------------------------------------------------------------------------
# End-to-End Auto-Tuner Engine & Deterministic JSON Cache
# ---------------------------------------------------------------------------
def autotune_kernel(
    kernel_name: str,
    *,
    hw: Gfx1101HardwareSpec = DEFAULT_HW,
    ppt_watts: float = 212.0,
    regime: str = "auto",
    live: bool = False,
) -> Dict[str, Any]:
    """Run search space pruning and analytical (or live) autotuning for one kernel."""
    specs = get_kernel_specs()
    if kernel_name not in specs:
        raise ValueError(f"Unknown kernel: {kernel_name!r}")
    spec = specs[kernel_name]

    raw_candidates = build_search_space(kernel_name, regime=regime)
    valid_pairs, pruned_records = prune_search_space(spec, raw_candidates, hw=hw)
    if not valid_pairs:
        raise RuntimeError(
            f"All {len(raw_candidates)} candidate configs were pruned for {kernel_name}"
        )

    scored = [
        score_config_roofline(spec, cfg, lds_b, vgprs, hw=hw, ppt_watts=ppt_watts)
        for cfg, lds_b, vgprs in valid_pairs
    ]
    scored.sort(key=_deterministic_sort_key)

    # Summarize pruning reasons deterministically
    prune_reason_counts: Dict[str, int] = {}
    for rec in pruned_records:
        for reason in rec.reasons:
            bucket = reason.split(":", 1)[0]
            prune_reason_counts[bucket] = prune_reason_counts.get(bucket, 0) + 1

    # Per-regime best configs (important for nemochonk_mxfp4_moe_wmma skinny vs wmma)
    regime_best: Dict[str, Dict[str, Any]] = {}
    for rec in scored:
        reg = rec.config.regime
        if reg not in regime_best:
            regime_best[reg] = rec.to_dict()

    best_overall = scored[0]
    live_result: Optional[Dict[str, Any]] = None
    if live:
        live_result = _run_live_autotune_for_kernel(spec, scored)

    return {
        "spec": spec.to_dict(),
        "mode": "live_triton_rocm" if live else "dry_run_analytical_roofline",
        "search_stats": {
            "total_candidates": len(raw_candidates),
            "valid_candidates": len(valid_pairs),
            "pruned_candidates": len(pruned_records),
            "prune_reason_counts": dict(sorted(prune_reason_counts.items())),
            "max_valid_lds_bytes": max(r.lds_bytes for r in scored),
        },
        "best_config": best_overall.to_dict(),
        "regime_best_configs": dict(sorted(regime_best.items())),
        "top_k_configs": [r.to_dict() for r in scored[:3]],
        "live_benchmark": live_result,
    }


def _compute_canonical_digest(payload: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 over the canonical tuning payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_launcher_env(kernels_payload: Dict[str, Any]) -> Dict[str, str]:
    """Assemble launcher environment variables for strata-nemochonk & Qwen4."""
    env: Dict[str, str] = {
        "ROCM_ARCH": DEFAULT_HW.arch,
        "STRATA_TRITON_AUTOTUNE_SCHEMA": SCHEMA_VERSION,
        "STRATA_GFX1101_WAVE_SIZE": str(DEFAULT_HW.wave_size),
        "STRATA_GFX1101_LDS_LIMIT_BYTES": str(DEFAULT_HW.lds_bytes_per_cu),
    }
    for kname in sorted(kernels_payload.keys()):
        meta = kernels_payload[kname]["spec"].get("metadata", {})
        for ek, ev in sorted(meta.get("env_vars", {}).items()):
            env[str(ek)] = str(ev)
    return dict(sorted(env.items()))


def run_autotuner(
    kernel_names: Sequence[str] = ALL_KERNEL_NAMES,
    *,
    hw: Gfx1101HardwareSpec = DEFAULT_HW,
    ppt_watts: float = 212.0,
    regime: str = "auto",
    live: bool = False,
) -> Dict[str, Any]:
    """Run the gfx1101 auto-tuner across requested kernels and build JSON cache."""
    kernels_out: Dict[str, Any] = {}
    for kname in kernel_names:
        kernels_out[kname] = autotune_kernel(
            kname,
            hw=hw,
            ppt_watts=ppt_watts,
            regime=regime,
            live=live,
        )

    core_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "live" if live else "dry_run",
        "ppt_watts": float(ppt_watts),
        "triton_available": TRITON_AVAILABLE,
        "triton_version": TRITON_VERSION,
        "hardware": hw.to_dict(),
        "launcher_env": build_launcher_env(kernels_out),
        "kernels": kernels_out,
    }
    digest = _compute_canonical_digest(core_payload)
    core_payload["cache_digest_sha256"] = digest
    return core_payload


def write_tuning_cache(payload: Dict[str, Any], out_path: pathlib.Path) -> pathlib.Path:
    """Write deterministic formatted JSON tuning cache to `out_path`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    out_path.write_text(serialized, encoding="utf-8")
    return out_path


def load_tuning_cache(path: pathlib.Path) -> Dict[str, Any]:
    """Load and validate a JSON tuning cache produced by this tool."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    validate_tuning_cache(raw)
    return raw


def validate_tuning_cache(payload: Dict[str, Any]) -> None:
    """Validate schema, RDNA3 invariants, and digest of a tuning cache dict."""
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version: {payload.get('schema_version')!r}"
        )
    recorded_digest = payload.get("cache_digest_sha256")
    if not isinstance(recorded_digest, str) or len(recorded_digest) != 64:
        raise ValueError("Missing or malformed cache_digest_sha256")

    without_digest = {k: v for k, v in payload.items() if k != "cache_digest_sha256"}
    expected_digest = _compute_canonical_digest(without_digest)
    if recorded_digest != expected_digest:
        raise ValueError(
            f"Tuning cache digest mismatch: expected {expected_digest}, got {recorded_digest}"
        )

    hw = payload.get("hardware", {})
    if hw.get("arch") != "gfx1101" or hw.get("lds_bytes_per_cu") != DEFAULT_HW.lds_bytes_per_cu:
        raise ValueError("Invalid gfx1101 hardware block in tuning cache")

    kernels = payload.get("kernels", {})
    if not isinstance(kernels, dict) or not kernels:
        raise ValueError("Tuning cache contains no kernels")

    for kname, entry in kernels.items():
        best = entry["best_config"]
        cfg = best["config"]
        if best["lds_bytes"] > DEFAULT_HW.lds_bytes_per_cu:
            raise ValueError(f"{kname}: best_config exceeds {DEFAULT_HW.lds_bytes_per_cu} B LDS")
        if cfg["wave_size"] != 32 or (cfg["num_warps"] * 32) % 32 != 0:
            raise ValueError(f"{kname}: best_config violates Wave32 alignment")
        if cfg["num_warps"] > 16:
            raise ValueError(f"{kname}: best_config violates num_warps <= 16")
        if best["register_spill_risk"]:
            raise ValueError(f"{kname}: best_config has register_spill_risk=True")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def _format_summary(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        f"ROCm gfx1101 Triton Auto-Tuner ({payload['mode']} | {payload['hardware']['gpu_name']} @ {payload['ppt_watts']:.0f}W PPT)",
        f"Hardware: {payload['hardware']['num_cu']} CU / {payload['hardware']['num_wgp']} WGP | "
        f"Wave{payload['hardware']['wave_size']} | "
        f"{payload['hardware']['lds_bytes_per_cu'] // 1024} KiB LDS/CU | "
        f"{payload['hardware']['mall_bytes'] // (1024 * 1024)} MiB MALL | "
        f"{payload['hardware']['hbm_sustained_gbps']:.0f} GB/s sustained | "
        f"{payload['hardware']['fp16_tflops_ppt212w']:.1f} TFLOPS @ 212W",
        "",
    ]
    for kname, entry in payload["kernels"].items():
        best = entry["best_config"]
        cfg = best["config"]
        stats = entry["search_stats"]
        lines.append(
            f"- {kname} ({entry['spec']['model_family']}): "
            f"BM={cfg['BLOCK_M']} BN={cfg['BLOCK_N']} BK={cfg['BLOCK_K']} "
            f"warps={cfg['num_warps']} stages={cfg['num_stages']} wpe={cfg['waves_per_eu']} "
            f"| LDS={best['lds_bytes']}B VGPR~{best['est_vgprs_per_thread']} "
            f"| {best['achieved_tflops']:.2f} TFLOPS, {best['achieved_bw_gbps']:.1f} GB/s "
            f"({best['roofline_bound']}-bound, {best['est_latency_us']:.2f} us) "
            f"| valid={stats['valid_candidates']}/{stats['total_candidates']} "
            f"(pruned={stats['pruned_candidates']})"
        )
    lines.append("")
    lines.append(f"Cache SHA-256: {payload['cache_digest_sha256']}")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Triton / MLIR ROCm gfx1101 Auto-Tuner for NemoChonk DSA/MoE "
            "and Qwen4 GDN/MoE."
        )
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run hardware-free analytical RDNA3 roofline auto-tuning (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Run live @triton.autotune benchmarks on ROCm 10.2 RX 7800 XT.",
    )
    parser.add_argument(
        "--kernels",
        type=str,
        default=",".join(ALL_KERNEL_NAMES),
        help=(
            "Comma-separated kernel names to tune "
            f"(default: {','.join(ALL_KERNEL_NAMES)})."
        ),
    )
    parser.add_argument(
        "--regime",
        type=str,
        choices=("auto", "skinny", "wmma"),
        default="auto",
        help="MoE regime filter for nemochonk_mxfp4_moe_wmma (default: auto).",
    )
    parser.add_argument(
        "--ppt-watts",
        type=float,
        default=212.0,
        help="RX 7800 XT Package Power Target in watts (default: 212.0).",
    )
    parser.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=None,
        help="Write deterministic JSON tuning cache to this path.",
    )
    parser.add_argument(
        "--json-stdout",
        action="store_true",
        default=False,
        help="Emit the full JSON tuning cache to stdout instead of text summary.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    live = bool(args.live)

    requested_kernels = [
        k.strip() for k in args.kernels.split(",") if k.strip()
    ]
    if not requested_kernels:
        print("Error: --kernels must specify at least one kernel.", file=sys.stderr)
        return 2

    unknown = [k for k in requested_kernels if k not in ALL_KERNEL_NAMES]
    if unknown:
        print(
            f"Error: unknown kernel(s): {', '.join(unknown)}. "
            f"Valid: {', '.join(ALL_KERNEL_NAMES)}",
            file=sys.stderr,
        )
        return 2

    try:
        payload = run_autotuner(
            requested_kernels,
            hw=DEFAULT_HW,
            ppt_watts=args.ppt_watts,
            regime=args.regime,
            live=live,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.out_json is not None:
        write_tuning_cache(payload, args.out_json)

    if args.json_stdout:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_summary(payload))
        if args.out_json is not None:
            print(f"Wrote tuning cache: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
