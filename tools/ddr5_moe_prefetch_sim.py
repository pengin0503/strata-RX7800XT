#!/usr/bin/env python3
"""DDR5-to-VRAM Lookahead MoE Expert Prefetch & Hot-Expert Pinning Simulator.

Inspired by:
  - Pre-gated MoE (Hwang et al., ISCA 2024): 1-layer-ahead router lookahead
    breaking the intra-layer gate -> expert fetch sequential dependency.
  - MoE-Infinity (Xue et al., 2025): activation-sparsity-aware hot-expert
    caching under single-user batch=1 decode.
  - PowerInfer-2 (Xue et al., SOSP 2024): hot/cold Zipfian skew pinning with
    I/O-compute pipelining.

Target platform invariants (RX 7800 XT + Ryzen 7 9700X + 32 GB DDR5):
  - GPU: AMD Radeon RX 7800 XT (gfx1101, 16 GiB GDDR6, 14.50 GiB = 14,848 MiB
    hard WDDM VRAM cap, 624 GB/s peak / 510 GB/s sustained VRAM BW,
    PCIe 4.0 x16 ~25.0 GB/s effective H2D SDMA BW, sdmaInflight <= 2 WDDM-safe).
  - CPU/RAM: AMD Ryzen 7 9700X + 32.00 GiB DDR5 (25.50 GiB light / 23.50 GiB
    heavy RAM ceiling -> >= 6.50 / 8.50 GiB free RAM, strict 0-SSD).
  - Model: Qwen4-35B-A3B (40 MoE layers: 30 GDN + 10 QSA, 256 routed experts
    per layer = 10,240 total, top-8 active routed experts/layer).

Pure Python 3.11+ standard library only.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# 1. Exact Hardware & Qwen4-35B-A3B Architectural Constants
# ---------------------------------------------------------------------------
MIB_PER_GIB: float = 1024.0
BYTES_PER_MIB: float = 1024.0 * 1024.0

GPU_ARCH: str = "gfx1101"
GPU_NAME: str = "AMD Radeon RX 7800 XT 16GB"
CPU_NAME: str = "AMD Ryzen 7 9700X"

DEFAULT_VRAM_CAP_GIB: float = 14.50
DEFAULT_VRAM_CAP_MIB: float = 14848.0  # 14.50 GiB hard WDDM cap
VRAM_PEAK_BW_GB_S: float = 624.0
VRAM_SUSTAINED_BW_GB_S: float = 510.0
PCIE_H2D_BW_GB_S: float = 25.0  # PCIe 4.0 x16 effective H2D SDMA
SDMA_LAUNCH_OVERHEAD_US: float = 12.0  # WDDM async SDMA submission overhead
WDDM_DISPATCH_FLOOR_US: float = 2.8
MAX_WDDM_SDMA_INFLIGHT: int = 2  # Hard WDDM-safe concurrent SDMA cap

DEFAULT_TOTAL_RAM_GIB: float = 32.00
DEFAULT_OS_BASELINE_RAM_GIB: float = 2.45
MIN_FREE_RAM_LIGHT_GIB: float = 6.50  # 25.50 GiB RAM cap
MIN_FREE_RAM_HEAVY_GIB: float = 8.50  # 23.50 GiB RAM cap
MAX_RAM_LIGHT_GIB: float = DEFAULT_TOTAL_RAM_GIB - MIN_FREE_RAM_LIGHT_GIB  # 25.50
MAX_RAM_HEAVY_GIB: float = DEFAULT_TOTAL_RAM_GIB - MIN_FREE_RAM_HEAVY_GIB  # 23.50

NUM_MOE_LAYERS: int = 40
NUM_EXPERTS_PER_LAYER: int = 256
TOTAL_ROUTED_EXPERTS: int = NUM_MOE_LAYERS * NUM_EXPERTS_PER_LAYER  # 10,240
TOP_K_ACTIVE_EXPERTS: int = 8

QWEN4_QSA_KV_LAYERS: int = 10
QWEN4_QSA_KV_HEADS: int = 2
QWEN4_QSA_HEAD_DIM: int = 256
SUPPORTED_CTX_K: tuple[int, ...] = (32, 256, 512)

# Exact VRAM/RAM component constants matching vram_ram_packer_512k.py
STRIP_UNUSED_EMBD_SAVE_MIB: float = 1030.6
Q6_Q8_PACKED_OVERHEAD_MIB: float = 793.6
NOSI_HOT_KV_MIB: float = 256.0
ACTIVE_GDN_FP32_VRAM_MIB: float = 61.4
STATETIER_INT8_CKPT_MIB: float = 16.4
GDN_FP32_CKPT_MIB: float = 62.81
DEFAULT_CHECKPOINTS: int = 32
FR_SPEC_48K_VRAM_MIB: float = 56.6
FR_SPEC_FULL_VRAM_MIB: float = 122.4
WDDM_ANTI_SAWTOOTH_RESERVE_MIB: float = 512.0
HIP_RUNTIME_SCRATCH_BASE_MIB: float = 950.0
LEAN_SPARSE_INDEXER_BASE_MIB: float = 16.0
LEAN_SPARSE_INDEXER_MIB_PER_256K: float = 40.0
DENSE_INDEXER_SCRATCH_EXTRA_MIB_PER_256K: float = 320.0

# Exact T=1 decode DRAM traffic breakdown @ 32K (MB) from audit_rdna3_roofline.py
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


# ---------------------------------------------------------------------------
# 2. Hardware, Model, and Simulation Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HardwareSpec:
    gpu_name: str = GPU_NAME
    gpu_arch: str = GPU_ARCH
    cpu_name: str = CPU_NAME
    vram_cap_gib: float = DEFAULT_VRAM_CAP_GIB
    vram_cap_mib: float = DEFAULT_VRAM_CAP_MIB
    vram_peak_bw_gb_s: float = VRAM_PEAK_BW_GB_S
    vram_sustained_bw_gb_s: float = VRAM_SUSTAINED_BW_GB_S
    pcie_h2d_bw_gb_s: float = PCIE_H2D_BW_GB_S
    sdma_launch_overhead_us: float = SDMA_LAUNCH_OVERHEAD_US
    wddm_dispatch_floor_us: float = WDDM_DISPATCH_FLOOR_US
    max_sdma_inflight: int = MAX_WDDM_SDMA_INFLIGHT
    total_ram_gib: float = DEFAULT_TOTAL_RAM_GIB
    os_baseline_ram_gib: float = DEFAULT_OS_BASELINE_RAM_GIB
    min_free_ram_light_gib: float = MIN_FREE_RAM_LIGHT_GIB
    min_free_ram_heavy_gib: float = MIN_FREE_RAM_HEAVY_GIB


@dataclass(frozen=True)
class ModelQuantSpec:
    name: str
    total_model_gib: float
    trunk_with_unused_embd_mib: float
    expert_mib: float
    traffic_scale: float  # Relative VRAM decode weight-read traffic vs IQ3_XXS


@dataclass(frozen=True)
class PleQuantSpec:
    name: str
    ram_gib: float


@dataclass(frozen=True)
class KvFormatSpec:
    name: str
    cli_value: str
    k_eff_bits: float
    v_eff_bits: float
    host_meta_mib_per_256k: float


MODEL_QUANTS: dict[str, ModelQuantSpec] = {
    "IQ3_XXS": ModelQuantSpec(
        name="IQ3_XXS",
        total_model_gib=13.07,
        trunk_with_unused_embd_mib=2894.28,
        expert_mib=10489.40 / TOTAL_ROUTED_EXPERTS,  # 1.024355 MiB
        traffic_scale=1.00,
    ),
    "IQ2_S": ModelQuantSpec(
        name="IQ2_S",
        total_model_gib=11.06,
        trunk_with_unused_embd_mib=2723.84,
        expert_mib=8601.60 / TOTAL_ROUTED_EXPERTS,  # 0.840000 MiB
        traffic_scale=0.87,
    ),
    "IQ4_XS": ModelQuantSpec(
        name="IQ4_XS",
        total_model_gib=19.11,
        trunk_with_unused_embd_mib=3184.64,
        expert_mib=16384.00 / TOTAL_ROUTED_EXPERTS,  # 1.600000 MiB
        traffic_scale=1.24,
    ),
}

PLE_QUANTS: dict[str, PleQuantSpec] = {
    "Q4": PleQuantSpec(name="Q4", ram_gib=11.45),
    "Q5_1": PleQuantSpec(name="Q5_1", ram_gib=14.31),
    "Q8_0": PleQuantSpec(name="Q8_0", ram_gib=20.27),
}

KV_FORMATS: dict[str, KvFormatSpec] = {
    "k8v4": KvFormatSpec(
        name="k8v4",
        cli_value="k8v4",
        k_eff_bits=8.5,
        v_eff_bits=4.5,
        host_meta_mib_per_256k=153.6,
    ),
    "Block-GTQ 3.5b": KvFormatSpec(
        name="Block-GTQ 3.5b",
        cli_value="block-gtq-3.5b",
        k_eff_bits=3.75,
        v_eff_bits=3.75,
        host_meta_mib_per_256k=76.8,
    ),
    "Octave 3-bit": KvFormatSpec(
        name="Octave 3-bit",
        cli_value="octave-3b",
        k_eff_bits=3.25,
        v_eff_bits=3.25,
        host_meta_mib_per_256k=64.0,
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
    "octave": "Octave 3-bit",
}


@dataclass(frozen=True)
class SimulationConfig:
    ctx_k: int = 256
    model_quant: str = "IQ4_XS"
    ple_quant: str = "Q4"
    kv_format: str = "Block-GTQ 3.5b"
    zipf_alpha: float = 0.78
    router_lookahead_accuracy: float = 0.94
    sdma_inflight: int = 2
    num_tokens: int = 64
    seed: int = 42
    nosi: bool = True
    lean_sparse: bool = True
    statetier: bool = True
    strip_unused_embd: bool = True
    q6_q8_packed: bool = False
    fr_spec_48k: bool = True
    checkpoints: int = DEFAULT_CHECKPOINTS
    layer_0_2_sdma_blackout: bool = False


@dataclass(frozen=True)
class PinPlan:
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
    sdma_staging_vram_mib: float
    analytical_hot_hit_rate: float


@dataclass(frozen=True)
class MemoryCompliance:
    non_expert_vram_mib: float
    sdma_staging_vram_mib: float
    pinned_experts_vram_mib: float
    total_vram_mib: float
    total_vram_gib: float
    vram_cap_mib: float
    vram_headroom_mib: float
    vram_ok: bool
    cold_experts_ram_mib: float
    total_ram_mib: float
    total_ram_gib: float
    free_ram_gib: float
    ram_light_ok: bool  # free_ram_gib >= 6.50 (used <= 25.50 GiB)
    ram_heavy_ok: bool  # free_ram_gib >= 8.50 (used <= 23.50 GiB)
    ssd_spill_mib: float
    zero_ssd_ok: bool
    violations: tuple[str, ...]


@dataclass(frozen=True)
class PrefetchMetrics:
    simulated_tokens: int
    top_k_active: int
    avg_active_experts_per_tok: float
    avg_hot_hits_per_tok: float
    avg_cold_misses_per_tok: float
    empirical_hot_hit_rate: float
    analytical_hot_hit_rate: float
    avg_pcie_transfer_mib_per_tok: float
    gpu_compute_ms_per_tok: float
    sync_pcie_stall_ms_per_tok: float
    lookahead_pcie_stall_ms_per_tok: float
    stall_reduction_ms_per_tok: float
    stall_reduction_pct: float
    overlapped_pcie_ms_per_tok: float
    compute_vs_pcie_overlap_ratio: float
    vram_only_decode_tok_s: float
    sync_decode_tok_s: float
    lookahead_decode_tok_s: float
    speedup_vs_sync_x: float
    sdma_inflight_limit: int
    max_observed_sdma_inflight: int
    sdma_inflight_ok: bool


@dataclass(frozen=True)
class SimulationReport:
    config: SimulationConfig
    hardware: HardwareSpec
    pin_plan: PinPlan
    memory: MemoryCompliance
    metrics: PrefetchMetrics
    feasible_light: bool
    feasible_heavy: bool


# ---------------------------------------------------------------------------
# 3. Exact Parsing, KV Math, Zipf Routing & Nonuniform Pinning
# ---------------------------------------------------------------------------
def normalize_kv_format(name: str) -> str:
    if name in KV_FORMATS:
        return name
    key = name.strip().lower()
    if key in KV_FORMAT_ALIASES:
        return KV_FORMAT_ALIASES[key]
    raise ValueError(f"Unsupported kv_format: {name!r}. Choose from {list(KV_FORMATS)}")


def normalize_ctx_k(raw_ctx: str | int) -> int:
    if isinstance(raw_ctx, int):
        val = raw_ctx
    else:
        s = str(raw_ctx).strip().lower()
        val = int(s[:-1]) if s.endswith("k") else int(s)
    if val in (32768, 32000):
        return 32
    if val in (262144, 256000):
        return 256
    if val in (524288, 512000):
        return 512
    if val in SUPPORTED_CTX_K:
        return val
    raise ValueError(f"Unsupported context length {raw_ctx!r}; choose from 32, 256, 512")


def compute_full_kv_mib(ctx_k: int, kv_format: str) -> float:
    spec = KV_FORMATS[normalize_kv_format(kv_format)]
    tokens = float(ctx_k) * 1024.0
    elements_per_tok = float(QWEN4_QSA_KV_LAYERS * QWEN4_QSA_KV_HEADS * QWEN4_QSA_HEAD_DIM)
    bytes_per_tok = elements_per_tok * (spec.k_eff_bits + spec.v_eff_bits) / 8.0
    return (tokens * bytes_per_tok) / BYTES_PER_MIB


def default_qwen4_layer_weights(num_layers: int = NUM_MOE_LAYERS) -> list[float]:
    """Layer priority weights:
    - Layers 0..2: 1.35 (early token/PLE critical path, avoids SDMA contention)
    - QSA layers (i % 4 == 3): 0.90 (donor layers)
    - GDN layers (others): 1.00
    """
    return [1.35 if i <= 2 else (0.90 if i % 4 == 3 else 1.00) for i in range(num_layers)]


def build_zipf_layer_distributions(
    base_alpha: float = 0.78,
    *,
    num_layers: int = NUM_MOE_LAYERS,
    experts_per_layer: int = NUM_EXPERTS_PER_LAYER,
) -> list[list[float]]:
    """Build per-layer Zipfian expert activation probability distributions.

    Early layers (0..2) and late layers (34..39) exhibit sharper skew; QSA
    layers (i % 4 == 3) are slightly flatter, matching Qwen4-35B-A3B routing
    priors in vram_ram_packer_512k.py.
    """
    if not math.isfinite(base_alpha) or base_alpha < 0.0:
        raise ValueError(f"zipf_alpha must be finite and >= 0.0, got {base_alpha}")
    if num_layers <= 0 or experts_per_layer <= 0:
        raise ValueError(f"num_layers ({num_layers}) and experts_per_layer ({experts_per_layer}) must be > 0")
    distributions: list[list[float]] = []
    for layer_idx in range(num_layers):
        if layer_idx <= 2:
            alpha = base_alpha + 0.10
        elif layer_idx % 4 == 3:
            alpha = max(0.05, base_alpha - 0.06)
        elif layer_idx >= 34:
            alpha = base_alpha + 0.04
        else:
            alpha = base_alpha
        weights = [1.0 / ((rank + 1.0) ** alpha) for rank in range(experts_per_layer)]
        total = sum(weights)
        distributions.append([w / total for w in weights])
    return distributions


def allocate_nonuniform_hot_experts(
    total_slots: int,
    layer_probs: Sequence[Sequence[float]],
    *,
    sdma_staging_vram_mib: float = 0.0,
    layer_weights: Sequence[float] | None = None,
    min_per_layer: int = TOP_K_ACTIVE_EXPERTS,
) -> PinPlan:
    """Exact concave-knapsack 40-layer nonuniform hot-expert VRAM pinning."""
    num_layers = len(layer_probs)
    experts_per_layer = len(layer_probs[0]) if num_layers else 0
    total_experts = num_layers * experts_per_layer
    clamped = max(0, min(int(total_slots), total_experts))

    if total_experts == 0:
        return PinPlan(
            num_layers=num_layers,
            experts_per_layer=experts_per_layer,
            total_experts=0,
            pinned_slots=0,
            cold_slots=0,
            residency_pct=0.0,
            layer_slots=tuple([0] * num_layers),
            min_layer_slots=0,
            max_layer_slots=0,
            is_nonuniform=False,
            sdma_staging_vram_mib=round(sdma_staging_vram_mib, 2),
            analytical_hot_hit_rate=0.0,
        )

    if clamped == total_experts:
        layer_slots = tuple([experts_per_layer] * num_layers)
        return PinPlan(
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
            sdma_staging_vram_mib=round(sdma_staging_vram_mib, 2),
            analytical_hot_hit_rate=1.0,
        )

    if clamped == 0:
        layer_slots = tuple([0] * num_layers)
        return PinPlan(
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
            sdma_staging_vram_mib=round(sdma_staging_vram_mib, 2),
            analytical_hot_hit_rate=0.0,
        )

    weights = list(layer_weights) if layer_weights is not None else default_qwen4_layer_weights(num_layers)
    sorted_probs = [sorted((float(p) for p in row), reverse=True) for row in layer_probs]

    base_min = min(min_per_layer, clamped // num_layers, experts_per_layer)
    slots = [base_min for _ in range(num_layers)]
    remaining = clamped - sum(slots)

    heap: list[tuple[float, int]] = []
    for i in range(num_layers):
        if slots[i] < experts_per_layer:
            marginal = weights[i] * sorted_probs[i][slots[i]]
            heapq.heappush(heap, (-marginal, i))

    while remaining > 0 and heap:
        _, i = heapq.heappop(heap)
        slots[i] += 1
        remaining -= 1
        if slots[i] < experts_per_layer:
            marginal = weights[i] * sorted_probs[i][slots[i]]
            heapq.heappush(heap, (-marginal, i))

    layer_tuple = tuple(slots)
    pinned = sum(layer_tuple)
    cold = total_experts - pinned
    residency_pct = round(100.0 * pinned / total_experts, 2)
    analytical_hit = sum(sum(sorted_probs[i][: slots[i]]) for i in range(num_layers)) / float(num_layers)

    return PinPlan(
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
        sdma_staging_vram_mib=round(sdma_staging_vram_mib, 2),
        analytical_hot_hit_rate=round(analytical_hit, 4),
    )


# ---------------------------------------------------------------------------
# 4. Per-Layer RX 7800 XT Roofline Compute & PCIe SDMA Transfer Model
# ---------------------------------------------------------------------------
def compute_decode_traffic_mb(ctx_k: int) -> dict[str, float]:
    """Exact Qwen4-35B-A3B T=1 decode DRAM traffic breakdown (MB) at ctx_k."""
    ctx_k = normalize_ctx_k(ctx_k)
    scale = ctx_k / 32.0
    breakdown = dict(QWEN4_DECODE_TRAFFIC_32K_MB)
    breakdown["qsa_int8_blk4_indexer"] = round(10.4875 * scale, 2)
    breakdown["qsa_sparse_kv"] = round(17.0 + 1.5 * math.log2(scale), 2) if scale > 1.0 else 17.0
    breakdown["total_mb"] = round(sum(breakdown.values()), 2)
    return breakdown


def compute_layer_compute_times_ms(
    ctx_k: int,
    model_quant: str,
    hw: HardwareSpec,
) -> tuple[list[float], float]:
    """Compute per-layer GPU decode compute times (ms) and lm_head/tail overhead (ms).

    Distributes exact Qwen4-35B-A3B T=1 VRAM traffic across the 30 GDN layers
    and 10 QSA layers (i % 4 == 3) at RX 7800 XT sustained VRAM BW (510 GB/s),
    plus WDDM dispatch floor overhead.
    """
    if not math.isfinite(hw.vram_sustained_bw_gb_s) or hw.vram_sustained_bw_gb_s <= 0.0:
        raise ValueError(f"vram_sustained_bw_gb_s must be finite and > 0, got {hw.vram_sustained_bw_gb_s}")
    model_spec = MODEL_QUANTS[model_quant]
    traffic = compute_decode_traffic_mb(ctx_k)
    scale = model_spec.traffic_scale

    # Weight-read components scale with quant; KV/indexer/state are quant-invariant
    gdn_per_layer_mb = ((traffic["gdn_proj"] * scale) + traffic["gdn_state_rw"]) / 30.0
    qsa_per_layer_mb = (
        (traffic["qsa_idx_proj"] * scale)
        + traffic["qsa_sparse_kv"]
        + traffic["qsa_int8_blk4_indexer"]
    ) / 10.0
    common_per_layer_mb = (
        (traffic["moe_routed"] * scale)
        + (traffic["shared_router"] * scale)
        + traffic["hc_4stream"]
    ) / float(NUM_MOE_LAYERS)

    # ~10 WDDM kernel launches per layer (after fusion) @ 2.8 us dispatch floor
    dispatch_per_layer_ms = (10.0 * hw.wddm_dispatch_floor_us) / 1000.0

    layer_times_ms: list[float] = []
    for layer_idx in range(NUM_MOE_LAYERS):
        if layer_idx % 4 == 3:
            layer_mb = common_per_layer_mb + qsa_per_layer_mb
        else:
            layer_mb = common_per_layer_mb + gdn_per_layer_mb
        # MB / (GB/s) == ms
        bw_ms = layer_mb / hw.vram_sustained_bw_gb_s
        layer_times_ms.append(bw_ms + dispatch_per_layer_ms)

    lm_head_ms = ((traffic["lm_head"] * scale) / hw.vram_sustained_bw_gb_s) + (
        (12.0 * hw.wddm_dispatch_floor_us) / 1000.0
    )
    return layer_times_ms, lm_head_ms


def pcie_transfer_time_ms(
    num_experts: int,
    expert_mib: float,
    hw: HardwareSpec,
) -> float:
    """Compute PCIe 4.0 x16 H2D SDMA transfer time (ms) for `num_experts` cold experts."""
    if num_experts <= 0:
        return 0.0
    if not math.isfinite(hw.pcie_h2d_bw_gb_s) or hw.pcie_h2d_bw_gb_s <= 0.0:
        raise ValueError(f"pcie_h2d_bw_gb_s must be finite and > 0, got {hw.pcie_h2d_bw_gb_s}")
    if not math.isfinite(expert_mib) or expert_mib < 0.0:
        raise ValueError(f"expert_mib must be finite and >= 0, got {expert_mib}")
    transfer_bytes = float(num_experts) * expert_mib * BYTES_PER_MIB
    # bytes / (GB/s * 1e9) * 1000 = transfer_bytes / (bw_gb_s * 1e6)
    dma_ms = transfer_bytes / (hw.pcie_h2d_bw_gb_s * 1e6)
    overhead_ms = hw.sdma_launch_overhead_us / 1000.0
    return dma_ms + overhead_ms


def _sample_top_k_without_replacement(
    probs: Sequence[float],
    k: int,
    rng: random.Random,
) -> list[int]:
    """Efraimidis-Spirakis weighted sampling without replacement for top-k routing."""
    if k <= 0 or not probs:
        return []
    keys: list[tuple[float, int]] = []
    for idx, p in enumerate(probs):
        if not math.isfinite(p) or p <= 0.0:
            keys.append((float("-inf"), idx))
            continue
        u = rng.random()
        if u <= 1e-12:
            u = 1e-12
        # Maximize u^(1/p) <=> maximize log(u)/p
        keys.append((math.log(u) / p, idx))
    top = heapq.nlargest(min(k, len(keys)), keys)
    return [idx for _, idx in top]


# ---------------------------------------------------------------------------
# 5. Main DDR5-to-VRAM Lookahead Prefetch Simulator
# ---------------------------------------------------------------------------
def simulate_prefetch(
    cfg: SimulationConfig,
    *,
    hw: HardwareSpec = HardwareSpec(),
) -> SimulationReport:
    """Run full VRAM/RAM accounting + Zipfian 40-layer lookahead SDMA simulation."""
    if cfg.model_quant not in MODEL_QUANTS:
        raise ValueError(f"Unsupported model_quant: {cfg.model_quant!r}")
    if cfg.ple_quant not in PLE_QUANTS:
        raise ValueError(f"Unsupported ple_quant: {cfg.ple_quant!r}")
    kv_key = normalize_kv_format(cfg.kv_format)
    ctx_k = normalize_ctx_k(cfg.ctx_k)

    if cfg.sdma_inflight < 1 or cfg.sdma_inflight > hw.max_sdma_inflight:
        raise ValueError(
            f"sdma_inflight={cfg.sdma_inflight} violates WDDM-safe bounds [1, {hw.max_sdma_inflight}]"
        )
    if not math.isfinite(cfg.zipf_alpha) or cfg.zipf_alpha < 0.0:
        raise ValueError(f"zipf_alpha must be finite and >= 0.0, got {cfg.zipf_alpha}")
    if not math.isfinite(cfg.router_lookahead_accuracy) or not (0.0 <= cfg.router_lookahead_accuracy <= 1.0):
        raise ValueError(
            f"router_lookahead_accuracy must be finite and in [0.0, 1.0], got {cfg.router_lookahead_accuracy}"
        )
    if cfg.num_tokens < 1:
        raise ValueError(f"num_tokens must be >= 1, got {cfg.num_tokens}")
    if cfg.checkpoints < 0:
        raise ValueError(f"checkpoints must be >= 0, got {cfg.checkpoints}")

    model_spec = MODEL_QUANTS[cfg.model_quant]
    ple_spec = PLE_QUANTS[cfg.ple_quant]
    kv_spec = KV_FORMATS[kv_key]

    # --- 1. VRAM non-expert + SDMA staging accounting (strictly <= 14,848 MiB) ---
    strip_saved = STRIP_UNUSED_EMBD_SAVE_MIB if cfg.strip_unused_embd else 0.0
    trunk_mib = model_spec.trunk_with_unused_embd_mib - strip_saved
    packed_overhead = Q6_Q8_PACKED_OVERHEAD_MIB if cfg.q6_q8_packed else 0.0

    full_kv_mib = compute_full_kv_mib(ctx_k, kv_key)
    if cfg.nosi:
        kv_vram_mib = min(NOSI_HOT_KV_MIB, full_kv_mib)
        kv_ram_mib = full_kv_mib
    else:
        kv_vram_mib = full_kv_mib
        kv_ram_mib = 0.0

    ctx_scale_256k = float(ctx_k) / 256.0
    if cfg.lean_sparse:
        indexer_vram_mib = LEAN_SPARSE_INDEXER_BASE_MIB + LEAN_SPARSE_INDEXER_MIB_PER_256K * ctx_scale_256k
        dense_scratch_extra_mib = 0.0
    else:
        indexer_vram_mib = LEAN_SPARSE_INDEXER_BASE_MIB + (LEAN_SPARSE_INDEXER_MIB_PER_256K * 2.0) * ctx_scale_256k
        dense_scratch_extra_mib = DENSE_INDEXER_SCRATCH_EXTRA_MIB_PER_256K * ctx_scale_256k

    fr_spec_head_mib = FR_SPEC_48K_VRAM_MIB if cfg.fr_spec_48k else FR_SPEC_FULL_VRAM_MIB
    hip_scratch_mib = HIP_RUNTIME_SCRATCH_BASE_MIB + dense_scratch_extra_mib

    # Double-buffer SDMA staging ring in VRAM for up to sdma_inflight * top-8 cold experts
    sdma_staging_vram_mib = float(cfg.sdma_inflight * TOP_K_ACTIVE_EXPERTS) * model_spec.expert_mib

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

    # Reserve staging ring only if experts cannot all fit in VRAM
    raw_avail_for_experts_mib = max(0.0, hw.vram_cap_mib - non_expert_vram_mib)
    all_experts_mib = TOTAL_ROUTED_EXPERTS * model_spec.expert_mib
    if raw_avail_for_experts_mib >= all_experts_mib:
        effective_staging_mib = 0.0
        avail_for_experts_mib = raw_avail_for_experts_mib
    else:
        effective_staging_mib = sdma_staging_vram_mib
        avail_for_experts_mib = max(0.0, raw_avail_for_experts_mib - effective_staging_mib)

    max_fit_slots = min(TOTAL_ROUTED_EXPERTS, int(math.floor(avail_for_experts_mib / model_spec.expert_mib)))

    # --- 2. Zipfian routing priors + 40-layer nonuniform hot-expert pinning ---
    layer_probs = build_zipf_layer_distributions(cfg.zipf_alpha)
    pin_plan = allocate_nonuniform_hot_experts(
        max_fit_slots,
        layer_probs,
        sdma_staging_vram_mib=effective_staging_mib,
    )

    pinned_experts_vram_mib = pin_plan.pinned_slots * model_spec.expert_mib
    total_vram_mib = non_expert_vram_mib + effective_staging_mib + pinned_experts_vram_mib
    total_vram_gib = total_vram_mib / MIB_PER_GIB
    vram_headroom_mib = hw.vram_cap_mib - total_vram_mib

    # --- 3. Strict 0-SSD DDR5 RAM Accounting ---
    os_baseline_mib = hw.os_baseline_ram_gib * MIB_PER_GIB
    ple_ram_mib = ple_spec.ram_gib * MIB_PER_GIB
    kv_host_meta_mib = kv_spec.host_meta_mib_per_256k * ctx_scale_256k if cfg.nosi else 0.0
    ckpt_unit_mib = STATETIER_INT8_CKPT_MIB if cfg.statetier else GDN_FP32_CKPT_MIB
    gdn_ckpts_mib = float(cfg.checkpoints) * ckpt_unit_mib
    cold_experts_ram_mib = pin_plan.cold_slots * model_spec.expert_mib

    total_ram_mib = (
        os_baseline_mib
        + ple_ram_mib
        + kv_ram_mib
        + kv_host_meta_mib
        + gdn_ckpts_mib
        + cold_experts_ram_mib
    )
    total_ram_gib = total_ram_mib / MIB_PER_GIB
    free_ram_gib = hw.total_ram_gib - total_ram_gib

    vram_ok = total_vram_mib <= hw.vram_cap_mib + 1e-6 and pin_plan.pinned_slots > 0
    ram_light_ok = free_ram_gib >= hw.min_free_ram_light_gib - 1e-6
    ram_heavy_ok = free_ram_gib >= hw.min_free_ram_heavy_gib - 1e-6
    ssd_spill_mib = 0.0
    zero_ssd_ok = (ssd_spill_mib == 0.0) and ram_light_ok

    violations: list[str] = []
    if not vram_ok:
        violations.append(
            f"VRAM {total_vram_mib:.2f} MiB exceeds hard WDDM cap {hw.vram_cap_mib:.2f} MiB"
        )
    if not ram_light_ok:
        violations.append(
            f"Free RAM {free_ram_gib:.2f} GiB < {hw.min_free_ram_light_gib:.2f} GiB (0-SSD light cap {MAX_RAM_LIGHT_GIB:.2f} GiB)"
        )

    memory = MemoryCompliance(
        non_expert_vram_mib=round(non_expert_vram_mib, 2),
        sdma_staging_vram_mib=round(effective_staging_mib, 2),
        pinned_experts_vram_mib=round(pinned_experts_vram_mib, 2),
        total_vram_mib=round(total_vram_mib, 2),
        total_vram_gib=round(total_vram_gib, 4),
        vram_cap_mib=round(hw.vram_cap_mib, 2),
        vram_headroom_mib=round(vram_headroom_mib, 2),
        vram_ok=vram_ok,
        cold_experts_ram_mib=round(cold_experts_ram_mib, 2),
        total_ram_mib=round(total_ram_mib, 2),
        total_ram_gib=round(total_ram_gib, 4),
        free_ram_gib=round(free_ram_gib, 4),
        ram_light_ok=ram_light_ok,
        ram_heavy_ok=ram_heavy_ok,
        ssd_spill_mib=ssd_spill_mib,
        zero_ssd_ok=zero_ssd_ok,
        violations=tuple(violations),
    )

    # --- 4. Token-by-Token Zipfian Routing & 1-Layer-Ahead Async SDMA Simulation ---
    layer_compute_ms, lm_head_ms = compute_layer_compute_times_ms(ctx_k, cfg.model_quant, hw)
    gpu_compute_ms_per_tok = sum(layer_compute_ms) + lm_head_ms

    rng = random.Random(cfg.seed)
    total_hot_hits = 0
    total_cold_misses = 0
    total_sync_stall_ms = 0.0
    total_lookahead_stall_ms = 0.0
    total_overlapped_ms = 0.0
    max_observed_inflight = 0

    for _ in range(cfg.num_tokens):
        # Sample routed experts across all 40 layers for this decode token
        token_misses: list[int] = []
        for layer_idx in range(NUM_MOE_LAYERS):
            active_experts = _sample_top_k_without_replacement(
                layer_probs[layer_idx], TOP_K_ACTIVE_EXPERTS, rng
            )
            pinned_cutoff = pin_plan.layer_slots[layer_idx]
            hits = sum(1 for e in active_experts if e < pinned_cutoff)
            misses = TOP_K_ACTIVE_EXPERTS - hits
            total_hot_hits += hits
            total_cold_misses += misses
            token_misses.append(misses)

        # Simulate synchronous fetch vs 1-layer-ahead router lookahead async SDMA
        # Track SDMA queue completion times along the token's timeline so we
        # strictly enforce sdma_inflight <= cfg.sdma_inflight <= 2.
        t_gpu = 0.0
        inflight_finish_times: list[float] = []

        for layer_idx in range(NUM_MOE_LAYERS):
            misses = token_misses[layer_idx]
            layer_sync_ms = pcie_transfer_time_ms(misses, model_spec.expert_mib, hw)
            total_sync_stall_ms += layer_sync_ms

            # Retire completed SDMA transfers before current layer starts
            inflight_finish_times = [ft for ft in inflight_finish_times if ft > t_gpu]

            if misses == 0:
                t_gpu += layer_compute_ms[layer_idx]
                continue

            # Can we 1-layer-ahead prefetch layer_idx during layer_idx - 1?
            can_lookahead = (
                layer_idx > 0
                and not (cfg.layer_0_2_sdma_blackout and layer_idx <= 2)
                and len(inflight_finish_times) < cfg.sdma_inflight
            )

            if not can_lookahead:
                # Synchronous H2D fetch (layer 0 or blackout or queue full)
                total_lookahead_stall_ms += layer_sync_ms
                t_gpu += layer_sync_ms + layer_compute_ms[layer_idx]
                continue

            # Pre-gated / 1-layer-ahead router predicts each cold expert with
            # probability router_lookahead_accuracy.
            predicted_cold = sum(
                1 for _ in range(misses) if rng.random() < cfg.router_lookahead_accuracy
            )
            mispredicted_cold = misses - predicted_cold

            if predicted_cold > 0:
                prefetch_ms = pcie_transfer_time_ms(predicted_cold, model_spec.expert_mib, hw)
                prev_compute_window_ms = layer_compute_ms[layer_idx - 1]
                # Queue the async SDMA transfer onto the bounded inflight queue
                sdma_start = max(t_gpu - prev_compute_window_ms, max(inflight_finish_times, default=0.0))
                sdma_finish = sdma_start + prefetch_ms
                inflight_finish_times.append(sdma_finish)
                if len(inflight_finish_times) > max_observed_inflight:
                    max_observed_inflight = len(inflight_finish_times)

                # Exposed stall from prefetched experts is only the tail past t_gpu
                exposed_prefetch_stall = max(0.0, sdma_finish - t_gpu)
                overlapped_ms = max(0.0, prefetch_ms - exposed_prefetch_stall)
                total_overlapped_ms += overlapped_ms
            else:
                exposed_prefetch_stall = 0.0

            mispredict_sync_ms = pcie_transfer_time_ms(mispredicted_cold, model_spec.expert_mib, hw)
            layer_lookahead_stall = exposed_prefetch_stall + mispredict_sync_ms
            total_lookahead_stall_ms += layer_lookahead_stall
            t_gpu += layer_lookahead_stall + layer_compute_ms[layer_idx]

    n_tok = float(cfg.num_tokens)
    avg_active_per_tok = float(NUM_MOE_LAYERS * TOP_K_ACTIVE_EXPERTS)
    avg_hot_hits = total_hot_hits / n_tok
    avg_cold_misses = total_cold_misses / n_tok
    empirical_hit_rate = avg_hot_hits / avg_active_per_tok if avg_active_per_tok > 0.0 else 0.0

    avg_pcie_mib = avg_cold_misses * model_spec.expert_mib
    sync_stall_ms = total_sync_stall_ms / n_tok
    lookahead_stall_ms = total_lookahead_stall_ms / n_tok
    stall_reduction_ms = max(0.0, sync_stall_ms - lookahead_stall_ms)
    stall_reduction_pct = (100.0 * stall_reduction_ms / sync_stall_ms) if sync_stall_ms > 0.0 else 0.0
    overlapped_ms_per_tok = total_overlapped_ms / n_tok
    overlap_ratio = (
        min(1.0, overlapped_ms_per_tok / sync_stall_ms) if sync_stall_ms > 0.0 else 1.0
    )

    vram_only_tok_s = 1000.0 / gpu_compute_ms_per_tok if gpu_compute_ms_per_tok > 0.0 else 0.0
    sync_denom = gpu_compute_ms_per_tok + sync_stall_ms
    sync_tok_s = 1000.0 / sync_denom if sync_denom > 0.0 else 0.0
    lookahead_denom = gpu_compute_ms_per_tok + lookahead_stall_ms
    lookahead_tok_s = 1000.0 / lookahead_denom if lookahead_denom > 0.0 else 0.0
    speedup_vs_sync_x = lookahead_tok_s / sync_tok_s if sync_tok_s > 0.0 else 1.0

    sdma_inflight_ok = max_observed_inflight <= cfg.sdma_inflight <= hw.max_sdma_inflight

    metrics = PrefetchMetrics(
        simulated_tokens=cfg.num_tokens,
        top_k_active=TOP_K_ACTIVE_EXPERTS,
        avg_active_experts_per_tok=round(avg_active_per_tok, 2),
        avg_hot_hits_per_tok=round(avg_hot_hits, 2),
        avg_cold_misses_per_tok=round(avg_cold_misses, 2),
        empirical_hot_hit_rate=round(empirical_hit_rate, 4),
        analytical_hot_hit_rate=pin_plan.analytical_hot_hit_rate,
        avg_pcie_transfer_mib_per_tok=round(avg_pcie_mib, 2),
        gpu_compute_ms_per_tok=round(gpu_compute_ms_per_tok, 4),
        sync_pcie_stall_ms_per_tok=round(sync_stall_ms, 4),
        lookahead_pcie_stall_ms_per_tok=round(lookahead_stall_ms, 4),
        stall_reduction_ms_per_tok=round(stall_reduction_ms, 4),
        stall_reduction_pct=round(stall_reduction_pct, 2),
        overlapped_pcie_ms_per_tok=round(overlapped_ms_per_tok, 4),
        compute_vs_pcie_overlap_ratio=round(overlap_ratio, 4),
        vram_only_decode_tok_s=round(vram_only_tok_s, 2),
        sync_decode_tok_s=round(sync_tok_s, 2),
        lookahead_decode_tok_s=round(lookahead_tok_s, 2),
        speedup_vs_sync_x=round(speedup_vs_sync_x, 4),
        sdma_inflight_limit=cfg.sdma_inflight,
        max_observed_sdma_inflight=max_observed_inflight,
        sdma_inflight_ok=sdma_inflight_ok,
    )

    normalized_cfg = SimulationConfig(
        ctx_k=ctx_k,
        model_quant=cfg.model_quant,
        ple_quant=cfg.ple_quant,
        kv_format=kv_key,
        zipf_alpha=cfg.zipf_alpha,
        router_lookahead_accuracy=cfg.router_lookahead_accuracy,
        sdma_inflight=cfg.sdma_inflight,
        num_tokens=cfg.num_tokens,
        seed=cfg.seed,
        nosi=cfg.nosi,
        lean_sparse=cfg.lean_sparse,
        statetier=cfg.statetier,
        strip_unused_embd=cfg.strip_unused_embd,
        q6_q8_packed=cfg.q6_q8_packed,
        fr_spec_48k=cfg.fr_spec_48k,
        checkpoints=cfg.checkpoints,
        layer_0_2_sdma_blackout=cfg.layer_0_2_sdma_blackout,
    )

    feasible_light = memory.vram_ok and memory.ram_light_ok and memory.zero_ssd_ok and sdma_inflight_ok
    feasible_heavy = memory.vram_ok and memory.ram_heavy_ok and memory.zero_ssd_ok and sdma_inflight_ok

    return SimulationReport(
        config=normalized_cfg,
        hardware=hw,
        pin_plan=pin_plan,
        memory=memory,
        metrics=metrics,
        feasible_light=feasible_light,
        feasible_heavy=feasible_heavy,
    )


def simulate_context_sweep(
    base_cfg: SimulationConfig,
    *,
    contexts_k: Sequence[int] = SUPPORTED_CTX_K,
    hw: HardwareSpec = HardwareSpec(),
) -> dict[str, Any]:
    """Run the DDR5-to-VRAM lookahead prefetch simulator across 32K/256K/512K."""
    results: dict[str, Any] = {}
    for ctx_k in contexts_k:
        cfg = SimulationConfig(
            ctx_k=ctx_k,
            model_quant=base_cfg.model_quant,
            ple_quant=base_cfg.ple_quant,
            kv_format=base_cfg.kv_format,
            zipf_alpha=base_cfg.zipf_alpha,
            router_lookahead_accuracy=base_cfg.router_lookahead_accuracy,
            sdma_inflight=base_cfg.sdma_inflight,
            num_tokens=base_cfg.num_tokens,
            seed=base_cfg.seed,
            nosi=base_cfg.nosi,
            lean_sparse=base_cfg.lean_sparse,
            statetier=base_cfg.statetier,
            strip_unused_embd=base_cfg.strip_unused_embd,
            q6_q8_packed=base_cfg.q6_q8_packed,
            fr_spec_48k=base_cfg.fr_spec_48k,
            checkpoints=base_cfg.checkpoints,
            layer_0_2_sdma_blackout=base_cfg.layer_0_2_sdma_blackout,
        )
        rep = simulate_prefetch(cfg, hw=hw)
        results[f"{ctx_k}K"] = asdict(rep)
    return {
        "simulator": "ddr5_moe_prefetch_sim",
        "model": "Qwen4-35B-A3B",
        "hardware": asdict(hw),
        "contexts": results,
    }


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------
def _format_human_summary(sweep: dict[str, Any]) -> str:
    lines: list[str] = [
        "=== DDR5-to-VRAM Lookahead MoE Expert Prefetch Simulator (RX 7800 XT / Qwen4-35B-A3B) ===",
        f"Hardware: {sweep['hardware']['gpu_name']} (VRAM <= {sweep['hardware']['vram_cap_gib']:.2f} GiB, "
        f"{sweep['hardware']['vram_peak_bw_gb_s']:.0f} GB/s peak / {sweep['hardware']['vram_sustained_bw_gb_s']:.0f} GB/s sustained, "
        f"PCIe 4.0 x16 {sweep['hardware']['pcie_h2d_bw_gb_s']:.1f} GB/s H2D, sdmaInflight <= {sweep['hardware']['max_sdma_inflight']})",
        "",
        f"{'Ctx':>5} | {'Pin%':>6} | {'Hit%':>6} | {'Sync Stall':>10} | {'Lookahead':>10} | "
        f"{'Overlap':>7} | {'Sync tok/s':>10} | {'Look tok/s':>10} | {'VRAM MiB':>9} | {'Free RAM':>8} | {'0-SSD':>5}",
        "-" * 116,
    ]
    for ctx_label, rep in sweep["contexts"].items():
        pin = rep["pin_plan"]
        mem = rep["memory"]
        met = rep["metrics"]
        lines.append(
            f"{ctx_label:>5} | {pin['residency_pct']:5.1f}% | {met['empirical_hot_hit_rate']*100:5.1f}% | "
            f"{met['sync_pcie_stall_ms_per_tok']:7.3f} ms | {met['lookahead_pcie_stall_ms_per_tok']:7.3f} ms | "
            f"{met['compute_vs_pcie_overlap_ratio']*100:6.1f}% | {met['sync_decode_tok_s']:10.2f} | "
            f"{met['lookahead_decode_tok_s']:10.2f} | {mem['total_vram_mib']:9.1f} | "
            f"{mem['free_ram_gib']:5.2f}GiB | {'OK' if mem['zero_ssd_ok'] else 'FAIL':>5}"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DDR5-to-VRAM Lookahead MoE Expert Prefetch & Hot-Expert Pinning Simulator"
    )
    p.add_argument(
        "--ctx",
        default="all",
        help="Context length: 32, 256, 512, or 'all' (default: all)",
    )
    p.add_argument(
        "--model-quant",
        default="IQ4_XS",
        choices=sorted(MODEL_QUANTS.keys()),
        help="Model quantization (default: IQ4_XS)",
    )
    p.add_argument(
        "--ple-quant",
        default="Q4",
        choices=sorted(PLE_QUANTS.keys()),
        help="PLE quantization in DDR5 RAM (default: Q4)",
    )
    p.add_argument(
        "--kv-format",
        default="Block-GTQ 3.5b",
        help="KV cache format (k8v4, Block-GTQ 3.5b, Octave 3-bit)",
    )
    p.add_argument(
        "--zipf-alpha",
        type=float,
        default=0.78,
        help="Base Zipf skew exponent across 40 layers (default: 0.78)",
    )
    p.add_argument(
        "--lookahead-acc",
        type=float,
        default=0.94,
        help="1-layer-ahead router prediction accuracy in [0, 1] (default: 0.94)",
    )
    p.add_argument(
        "--sdma-inflight",
        type=int,
        default=2,
        help="Max concurrent async SDMA transfers (WDDM-safe cap <= 2, default: 2)",
    )
    p.add_argument(
        "--tokens",
        type=int,
        default=64,
        help="Number of decode tokens to simulate (default: 64)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed (default: 42)",
    )
    p.add_argument(
        "--layer-0-2-blackout",
        action="store_true",
        help="Enable Layer 0-2 SDMA blackout (B8 bus co-design guard)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    base_cfg = SimulationConfig(
        ctx_k=256,
        model_quant=args.model_quant,
        ple_quant=args.ple_quant,
        kv_format=args.kv_format,
        zipf_alpha=args.zipf_alpha,
        router_lookahead_accuracy=args.lookahead_acc,
        sdma_inflight=args.sdma_inflight,
        num_tokens=args.tokens,
        seed=args.seed,
        layer_0_2_sdma_blackout=args.layer_0_2_blackout,
    )

    if str(args.ctx).strip().lower() == "all":
        payload = simulate_context_sweep(base_cfg, contexts_k=SUPPORTED_CTX_K)
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(_format_human_summary(payload))
        return 0

    ctx_k = normalize_ctx_k(args.ctx)
    single_cfg = SimulationConfig(
        ctx_k=ctx_k,
        model_quant=base_cfg.model_quant,
        ple_quant=base_cfg.ple_quant,
        kv_format=base_cfg.kv_format,
        zipf_alpha=base_cfg.zipf_alpha,
        router_lookahead_accuracy=base_cfg.router_lookahead_accuracy,
        sdma_inflight=base_cfg.sdma_inflight,
        num_tokens=base_cfg.num_tokens,
        seed=base_cfg.seed,
        layer_0_2_sdma_blackout=base_cfg.layer_0_2_sdma_blackout,
    )
    report = simulate_prefetch(single_cfg)
    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        sweep_wrap = {
            "hardware": asdict(report.hardware),
            "contexts": {f"{ctx_k}K": asdict(report)},
        }
        print(_format_human_summary(sweep_wrap))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
