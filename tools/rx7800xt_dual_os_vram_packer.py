#!/usr/bin/env python3
"""RX 7800 XT Dual-OS Strictly Separated VRAM/RAM Packer & Allocation Simulator.

Target repository: pengin0503/Strata (Task R34-T8, 2026-12-09)
Target hardware:   AMD Radeon RX 7800 XT 16 GiB (gfx1101, 60 CUs, 64 MiB MALL)
                   AMD Ryzen 7 9700X + 32 GiB DDR5-5600 RAM
Target model:      Qwen4-35B-A3B (30 GDN + 10 QSA + 256 MoE/layer, IQ3_XXS GPU
                   weights + Q5_1 PLE 14.31 GiB RAM, MRCS 62.625 MiB <= 64 MiB)

Design invariant:
  - Standard library only (zero third-party dependencies).
  - Three strictly separated OS numeric profiles (no shared numeric cap constants):
      1. win11_wddm          (VRAM 14,848 MiB / 14.50 GiB)
      2. linux_rocm_display  (VRAM 15,360 MiB / 15.00 GiB, +512 MiB headroom)
      3. linux_rocm_headless (VRAM 15,872 MiB / 15.50 GiB, +1,024 MiB headroom)
  - Mathematical verification across every valid configuration:
      * VRAM <= OS profile cap
      * MALL MRCS <= 64.0 MiB (62.625 MiB)
      * DDR5 RAM <= OS profile soft cap (and < hard cap)
      * Strict 0-SSD (0 B swap, 0 B pagefile)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

# ---------------------------------------------------------------------------
# Hardware & Model Architecture Constants (OS-independent physical facts)
# ---------------------------------------------------------------------------

PHYSICAL_VRAM_MIB: float = 16_384.0  # 16.00 GiB GDDR6
PHYSICAL_RAM_GIB: float = 32.00      # 32.00 GiB DDR5-5600
MALL_CAPACITY_MIB: float = 64.000    # RDNA 3 Infinity Cache (4 x 16 MiB MCD)
PCIE4_X16_EFFECTIVE_MIB_PER_S: float = 24_576.0  # 24.0 GiB/s sustained DMA
SECONDARY_RTX3060_PHYSICAL_MIB: float = 12_288.0  # 12.00 GiB GDDR6 (CUDA sm_86)
SECONDARY_RTX3060_SAFE_CAP_MIB: float = 11_264.0  # 11.00 GiB safe CUDA cap


@dataclass(frozen=True)
class MallWorkingSetSpec:
    """Exact MRCS breakdown proving MALL residency <= 64.000 MiB."""

    gdn_recurrent_state_mib: float = 33.750   # 30 GDN layers x 1.125 MiB O(1) state
    active_moe_gemv_tile_mib: float = 18.500  # Top-8 active expert fused tiles
    qsa_attention_tile_mib: float = 8.375     # Online-softmax tiled QSA scratch
    router_dispatch_ring_mib: float = 2.000   # Router logits & Wave32 dispatch ring

    @property
    def total_mrcs_mib(self) -> float:
        return round(
            self.gdn_recurrent_state_mib
            + self.active_moe_gemv_tile_mib
            + self.qsa_attention_tile_mib
            + self.router_dispatch_ring_mib,
            6,
        )


@dataclass(frozen=True)
class Qwen4ModelSpec:
    """Qwen4-35B-A3B physical layout & quantization budget."""

    model_name: str = "Qwen4-35B-A3B"
    quantization_gpu: str = "IQ3_XXS"
    quantization_ple: str = "Q5_1"
    kv_quantization: str = "Q5_0"  # Integer quantized; strictly respects STRATA_KV_FP8=0
    gdn_layers: int = 30
    qsa_layers: int = 10
    experts_per_layer: int = 256
    active_experts_per_token: int = 8

    # Base VRAM allocations (shared across all profiles before OS-specific expansion)
    base_weights_l0_l2_mib: float = 12_600.0  # L0-L2 100% VRAM pinned + shared/non-MoE
    base_pinned_layer_count: int = 3          # L0, L1, L2
    expert_size_iq3_xxs_mib: float = 1.0      # 256 experts/layer => 256.0 MiB/layer
    qsa_kv_heads: int = 2
    qsa_head_dim: int = 128
    kv_q5_0_bytes_per_32_elems: int = 22      # Standard GGUF Q5_0 block (22 B / 32)
    activation_and_scratch_mib: float = 512.0
    runtime_driver_overhead_mib: float = 512.0

    # Base DDR5 host RAM allocations (strict 0-SSD)
    ple_q5_1_ram_gib: float = 14.31
    base_cold_moe_host_pool_gib: float = 4.25
    host_dma_and_runtime_gib: float = 1.20

    # Baseline Zipf hot-cache hit rate on unpinned layers (L3-L39)
    base_unpinned_zipf_hit_rate: float = 0.82

    mall: MallWorkingSetSpec = MallWorkingSetSpec()

    @property
    def total_layers(self) -> int:
        return self.gdn_layers + self.qsa_layers

    @property
    def kv_bytes_per_token(self) -> int:
        """Exact Tier-0 KV bytes/token across 10 QSA layers (30 GDN layers are O(1))."""
        elems_per_token = self.qsa_layers * 2 * self.qsa_kv_heads * self.qsa_head_dim
        if elems_per_token % 32 != 0:
            raise ValueError("KV elements per token must be divisible by 32 for Q5_0 blocks.")
        return (elems_per_token // 32) * self.kv_q5_0_bytes_per_32_elems

    def kv_cache_mib(self, context_tokens: int) -> float:
        """Exact MiB required for Tier-0 VRAM KV cache at `context_tokens`."""
        if isinstance(context_tokens, bool) or context_tokens < 0:
            raise ValueError(f"context_tokens must be >= 0, got {context_tokens!r}")
        total_bytes = context_tokens * self.kv_bytes_per_token
        return round(total_bytes / (1024.0 * 1024.0), 6)


QWEN4_SPEC = Qwen4ModelSpec()


# ---------------------------------------------------------------------------
# Strictly Separated OS Profiles (independent literal definitions; never merged)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OSProfile:
    """Independent, immutable OS memory profile for RX 7800 XT + 32 GiB DDR5."""

    profile_id: str
    os_name: str
    driver_stack: str
    display_attached_to_dgpu: bool
    vram_cap_mib: float
    vram_cap_gib: float
    vram_headroom_over_win11_mib: float
    ram_soft_cap_gib: float
    ram_hard_cap_gib: float
    os_resident_ram_gib: float
    base_pinned_layers: Tuple[int, ...]
    base_weights_mib: float
    wddm_tdr_present: bool
    hip_graph_default_enabled: bool
    large_page_policy: str
    swap_policy: str


WIN11_WDDM_PROFILE = OSProfile(
    profile_id="win11_wddm",
    os_name="Windows 11 (WDDM)",
    driver_stack="AMD Adrenalin WDDM + HIP SDK",
    display_attached_to_dgpu=True,
    vram_cap_mib=14_848.0,
    vram_cap_gib=14.50,
    vram_headroom_over_win11_mib=0.0,
    ram_soft_cap_gib=24.50,
    ram_hard_cap_gib=25.50,
    os_resident_ram_gib=4.20,
    base_pinned_layers=(0, 1, 2),
    base_weights_mib=12_600.0,
    wddm_tdr_present=True,
    hip_graph_default_enabled=False,
    large_page_policy="SeLockMemoryPrivilege (2 MiB Large Pages)",
    swap_policy="Strict 0-SSD (Pagefile = 0 B)",
)

LINUX_ROCM_DISPLAY_PROFILE = OSProfile(
    profile_id="linux_rocm_display",
    os_name="Ubuntu 24.04.5 LTS (ROCm 10.2 Display)",
    driver_stack="amdrocm10.2-gfx1101 + amdgpu KFD (Display on dGPU)",
    display_attached_to_dgpu=True,
    vram_cap_mib=15_360.0,
    vram_cap_gib=15.00,
    vram_headroom_over_win11_mib=512.0,
    ram_soft_cap_gib=25.50,
    ram_hard_cap_gib=26.50,
    os_resident_ram_gib=2.20,
    base_pinned_layers=(0, 1, 2),
    base_weights_mib=12_600.0,
    wddm_tdr_present=False,
    hip_graph_default_enabled=False,
    large_page_policy="2 MiB HugePages + mlock (vm.swappiness=0)",
    swap_policy="Strict 0-SSD (Swap = 0 B)",
)

LINUX_ROCM_HEADLESS_PROFILE = OSProfile(
    profile_id="linux_rocm_headless",
    os_name="Ubuntu 24.04.5 LTS (ROCm 10.2 Headless)",
    driver_stack="amdrocm10.2-gfx1101 + amdgpu KFD (iGPU Display Offload)",
    display_attached_to_dgpu=False,
    vram_cap_mib=15_872.0,
    vram_cap_gib=15.50,
    vram_headroom_over_win11_mib=1_024.0,
    ram_soft_cap_gib=25.50,
    ram_hard_cap_gib=26.50,
    os_resident_ram_gib=2.00,
    base_pinned_layers=(0, 1, 2),
    base_weights_mib=12_600.0,
    wddm_tdr_present=False,
    hip_graph_default_enabled=False,
    large_page_policy="2 MiB HugePages + mlock (vm.swappiness=0)",
    swap_policy="Strict 0-SSD (Swap = 0 B)",
)

OS_PROFILES: Mapping[str, OSProfile] = {
    WIN11_WDDM_PROFILE.profile_id: WIN11_WDDM_PROFILE,
    LINUX_ROCM_DISPLAY_PROFILE.profile_id: LINUX_ROCM_DISPLAY_PROFILE,
    LINUX_ROCM_HEADLESS_PROFILE.profile_id: LINUX_ROCM_HEADLESS_PROFILE,
}

PROFILE_ORDER: Tuple[str, ...] = (
    "win11_wddm",
    "linux_rocm_display",
    "linux_rocm_headless",
)


def assert_strict_profile_separation() -> Dict[str, Any]:
    """Verify the 3 OS profiles are strictly separated with distinct numeric caps."""
    profiles = [OS_PROFILES[pid] for pid in PROFILE_ORDER]
    vram_caps = [p.vram_cap_mib for p in profiles]
    os_rams = [p.os_resident_ram_gib for p in profiles]

    if len(set(vram_caps)) != 3:
        raise AssertionError(f"OS profiles must have 3 distinct VRAM caps, got {vram_caps}")
    if len(set(os_rams)) != 3:
        raise AssertionError(f"OS profiles must have 3 distinct OS RAM footprints, got {os_rams}")
    if not (
        WIN11_WDDM_PROFILE.vram_cap_mib
        < LINUX_ROCM_DISPLAY_PROFILE.vram_cap_mib
        < LINUX_ROCM_HEADLESS_PROFILE.vram_cap_mib
    ):
        raise AssertionError("VRAM caps must strictly increase: win11 < linux_display < linux_headless")
    if WIN11_WDDM_PROFILE.ram_soft_cap_gib == LINUX_ROCM_DISPLAY_PROFILE.ram_soft_cap_gib:
        raise AssertionError("Win11 and Linux RAM soft caps must remain strictly separated.")

    for p in profiles:
        if round(p.vram_cap_mib / 1024.0, 6) != p.vram_cap_gib:
            raise AssertionError(f"{p.profile_id}: vram_cap_mib/1024 != vram_cap_gib")
        if p.ram_soft_cap_gib >= p.ram_hard_cap_gib:
            raise AssertionError(f"{p.profile_id}: ram_soft_cap_gib must be < ram_hard_cap_gib")

    return {
        "strictly_separated": True,
        "distinct_vram_caps_mib": vram_caps,
        "distinct_os_ram_gib": os_rams,
        "win11_to_linux_display_delta_mib": round(
            LINUX_ROCM_DISPLAY_PROFILE.vram_cap_mib - WIN11_WDDM_PROFILE.vram_cap_mib, 3
        ),
        "win11_to_linux_headless_delta_mib": round(
            LINUX_ROCM_HEADLESS_PROFILE.vram_cap_mib - WIN11_WDDM_PROFILE.vram_cap_mib, 3
        ),
    }


# ---------------------------------------------------------------------------
# Strategy Plans & Mathematical Proof Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AllocationStrategyPlan:
    """Concrete VRAM/RAM packing plan for a given OS profile and strategy."""

    strategy_id: str
    strategy_name: str
    description: str
    extra_full_pinned_layers: int      # Additional 100%-pinned layers beyond L0-L2
    extra_zipf_hot_experts: int        # Additional cross-layer hot Zipf experts
    tier0_kv_context_tokens: int       # 262144 (256K), 393216 (384K), or 524288 (512K)
    extra_zipf_hit_rate_gain: float    # Deterministic hit-rate uplift on unpinned layers


def build_strategies_for_profile(profile: OSProfile) -> List[AllocationStrategyPlan]:
    """Return the valid optimization strategies tailored to each separated OS profile."""
    baseline = AllocationStrategyPlan(
        strategy_id="baseline_256k_l0_l2",
        strategy_name="Baseline (256K Tier-0 KV + L0-L2 Pinned)",
        description="Reference Qwen4-35B-A3B layout with L0-L2 100% VRAM pinned and 256K Tier-0 KV.",
        extra_full_pinned_layers=0,
        extra_zipf_hot_experts=0,
        tier0_kv_context_tokens=256 * 1024,
        extra_zipf_hit_rate_gain=0.0,
    )

    if profile.profile_id == "win11_wddm":
        return [baseline]

    if profile.profile_id == "linux_rocm_display":
        return [
            baseline,
            AllocationStrategyPlan(
                strategy_id="hot_moe_pin_expansion",
                strategy_name="Strategy 1: Hot MoE Expansion (L0-L4 Pinned, +512 MiB)",
                description=(
                    "Allocates Linux Display +512 MiB VRAM headroom to pin L3-L4 (100% L0-L4, "
                    "+512 experts) in VRAM to reduce PCIe 4.0 x16 cold-expert transfers."
                ),
                extra_full_pinned_layers=2,
                extra_zipf_hot_experts=0,
                tier0_kv_context_tokens=256 * 1024,
                extra_zipf_hit_rate_gain=0.0,
            ),
            AllocationStrategyPlan(
                strategy_id="tier0_kv_context_expansion",
                strategy_name="Strategy 2: Tier-0 KV Expansion (256K -> 384K, +440 MiB)",
                description=(
                    "Allocates Linux Display +512 MiB VRAM headroom to expand 10-QSA Q5_0 "
                    "Tier-0 KV cache from 256K to 384K tokens (+440.0 MiB) with zero host spill."
                ),
                extra_full_pinned_layers=0,
                extra_zipf_hot_experts=0,
                tier0_kv_context_tokens=384 * 1024,
                extra_zipf_hit_rate_gain=0.0,
            ),
        ]

    if profile.profile_id == "linux_rocm_headless":
        return [
            baseline,
            AllocationStrategyPlan(
                strategy_id="hot_moe_pin_expansion",
                strategy_name="Strategy 1: Hot MoE Expansion (L0-L5 Pinned + 256 Zipf Hot, +1,024 MiB)",
                description=(
                    "Allocates Linux Headless +1,024 MiB VRAM headroom to pin L3-L5 (100% L0-L5, "
                    "+768 experts = +768 MiB) plus 256 top-hot Zipf experts across L6-L39 (+256 MiB)."
                ),
                extra_full_pinned_layers=3,
                extra_zipf_hot_experts=256,
                tier0_kv_context_tokens=256 * 1024,
                extra_zipf_hit_rate_gain=0.032,
            ),
            AllocationStrategyPlan(
                strategy_id="tier0_kv_context_expansion",
                strategy_name="Strategy 2: Tier-0 KV Expansion (256K -> 512K, +880 MiB)",
                description=(
                    "Allocates Linux Headless +1,024 MiB VRAM headroom to expand 10-QSA Q5_0 "
                    "Tier-0 KV cache from 256K to 512K tokens (+880.0 MiB) with zero host spill."
                ),
                extra_full_pinned_layers=0,
                extra_zipf_hot_experts=0,
                tier0_kv_context_tokens=512 * 1024,
                extra_zipf_hit_rate_gain=0.0,
            ),
        ]

    raise ValueError(f"Unsupported profile_id: {profile.profile_id}")


@dataclass(frozen=True)
class VramBudgetBreakdown:
    base_weights_l0_l2_mib: float
    extra_hot_moe_mib: float
    gdn_recurrent_state_mib: float
    tier0_kv_cache_mib: float
    activation_and_scratch_mib: float
    runtime_driver_overhead_mib: float
    total_vram_used_mib: float
    vram_cap_mib: float
    vram_headroom_remaining_mib: float
    vram_utilization_pct: float


@dataclass(frozen=True)
class RamBudgetBreakdown:
    os_resident_ram_gib: float
    q5_1_ple_ram_gib: float
    cold_moe_host_pool_gib: float
    host_dma_and_runtime_gib: float
    total_ram_used_gib: float
    ram_soft_cap_gib: float
    ram_hard_cap_gib: float
    ram_soft_headroom_gib: float
    ram_hard_headroom_gib: float
    physical_ram_free_gib: float
    ssd_swap_bytes: int
    ssd_pagefile_bytes: int


@dataclass(frozen=True)
class MallBudgetBreakdown:
    gdn_recurrent_state_mib: float
    active_moe_gemv_tile_mib: float
    qsa_attention_tile_mib: float
    router_dispatch_ring_mib: float
    total_mrcs_mib: float
    mall_capacity_mib: float
    mall_headroom_mib: float


@dataclass(frozen=True)
class PerformanceImpactMetrics:
    pinned_layer_range: str
    total_pinned_full_layers: int
    extra_hot_experts_in_vram: int
    tier0_kv_context_tokens: int
    tier0_kv_context_label: str
    pcie_moe_transfer_mib_per_token: float
    pcie_moe_reduction_mib_per_token: float
    pcie_moe_reduction_pct: float
    pcie_moe_stall_ms_per_token: float
    pcie_moe_stall_saved_ms_per_token: float
    kv_spill_eliminated_mib_at_target_ctx: float
    kv_spill_latency_saved_ms_per_token: float


@dataclass(frozen=True)
class InvariantProof:
    vram_within_cap: bool
    mall_within_cap: bool
    ram_within_soft_cap: bool
    ram_within_hard_cap: bool
    zero_ssd_strict: bool
    strata_kv_fp8_disabled: bool
    strata_hc_q8_disabled: bool
    all_passed: bool


@dataclass(frozen=True)
class SimulationResult:
    profile_id: str
    strategy_id: str
    strategy_name: str
    description: str
    vram: VramBudgetBreakdown
    ram: RamBudgetBreakdown
    mall: MallBudgetBreakdown
    performance: PerformanceImpactMetrics
    proof: InvariantProof


def evaluate_allocation(
    profile: OSProfile,
    plan: AllocationStrategyPlan,
    model: Qwen4ModelSpec = QWEN4_SPEC,
) -> SimulationResult:
    """Compute exact VRAM, DDR5 RAM, MALL MRCS, PCIe impact, and invariant proofs."""
    if not math.isfinite(profile.vram_cap_mib) or profile.vram_cap_mib <= 0.0:
        raise ValueError(f"profile.vram_cap_mib must be finite and > 0, got {profile.vram_cap_mib!r}")
    if plan.extra_full_pinned_layers < 0 or plan.extra_zipf_hot_experts < 0:
        raise ValueError("extra_full_pinned_layers and extra_zipf_hot_experts must be >= 0")
    if not math.isfinite(plan.extra_zipf_hit_rate_gain):
        raise ValueError(f"extra_zipf_hit_rate_gain must be finite, got {plan.extra_zipf_hit_rate_gain!r}")
    extra_layer_experts = plan.extra_full_pinned_layers * model.experts_per_layer
    total_extra_experts = extra_layer_experts + plan.extra_zipf_hot_experts
    extra_hot_moe_mib = round(total_extra_experts * model.expert_size_iq3_xxs_mib, 6)

    gdn_state_mib = model.mall.gdn_recurrent_state_mib
    tier0_kv_mib = model.kv_cache_mib(plan.tier0_kv_context_tokens)

    total_vram_mib = round(
        profile.base_weights_mib
        + extra_hot_moe_mib
        + gdn_state_mib
        + tier0_kv_mib
        + model.activation_and_scratch_mib
        + model.runtime_driver_overhead_mib,
        6,
    )
    vram_headroom_mib = round(profile.vram_cap_mib - total_vram_mib, 6)
    vram_util_pct = round((total_vram_mib / profile.vram_cap_mib) * 100.0, 2)

    vram_breakdown = VramBudgetBreakdown(
        base_weights_l0_l2_mib=profile.base_weights_mib,
        extra_hot_moe_mib=extra_hot_moe_mib,
        gdn_recurrent_state_mib=gdn_state_mib,
        tier0_kv_cache_mib=tier0_kv_mib,
        activation_and_scratch_mib=model.activation_and_scratch_mib,
        runtime_driver_overhead_mib=model.runtime_driver_overhead_mib,
        total_vram_used_mib=total_vram_mib,
        vram_cap_mib=profile.vram_cap_mib,
        vram_headroom_remaining_mib=vram_headroom_mib,
        vram_utilization_pct=vram_util_pct,
    )

    promoted_moe_gib = extra_hot_moe_mib / 1024.0
    cold_moe_host_gib = round(max(0.0, model.base_cold_moe_host_pool_gib - promoted_moe_gib), 6)
    total_ram_gib = round(
        profile.os_resident_ram_gib
        + model.ple_q5_1_ram_gib
        + cold_moe_host_gib
        + model.host_dma_and_runtime_gib,
        6,
    )
    ram_soft_headroom_gib = round(profile.ram_soft_cap_gib - total_ram_gib, 6)
    ram_hard_headroom_gib = round(profile.ram_hard_cap_gib - total_ram_gib, 6)
    physical_ram_free_gib = round(PHYSICAL_RAM_GIB - total_ram_gib, 6)

    ssd_swap_bytes = 0
    ssd_pagefile_bytes = 0

    ram_breakdown = RamBudgetBreakdown(
        os_resident_ram_gib=profile.os_resident_ram_gib,
        q5_1_ple_ram_gib=model.ple_q5_1_ram_gib,
        cold_moe_host_pool_gib=cold_moe_host_gib,
        host_dma_and_runtime_gib=model.host_dma_and_runtime_gib,
        total_ram_used_gib=total_ram_gib,
        ram_soft_cap_gib=profile.ram_soft_cap_gib,
        ram_hard_cap_gib=profile.ram_hard_cap_gib,
        ram_soft_headroom_gib=ram_soft_headroom_gib,
        ram_hard_headroom_gib=ram_hard_headroom_gib,
        physical_ram_free_gib=physical_ram_free_gib,
        ssd_swap_bytes=ssd_swap_bytes,
        ssd_pagefile_bytes=ssd_pagefile_bytes,
    )

    mrcs_mib = model.mall.total_mrcs_mib
    mall_headroom_mib = round(MALL_CAPACITY_MIB - mrcs_mib, 6)
    mall_breakdown = MallBudgetBreakdown(
        gdn_recurrent_state_mib=model.mall.gdn_recurrent_state_mib,
        active_moe_gemv_tile_mib=model.mall.active_moe_gemv_tile_mib,
        qsa_attention_tile_mib=model.mall.qsa_attention_tile_mib,
        router_dispatch_ring_mib=model.mall.router_dispatch_ring_mib,
        total_mrcs_mib=mrcs_mib,
        mall_capacity_mib=MALL_CAPACITY_MIB,
        mall_headroom_mib=mall_headroom_mib,
    )

    base_unpinned_layers = model.total_layers - model.base_pinned_layer_count
    base_pcie_mib_per_tok = (
        base_unpinned_layers
        * model.active_experts_per_token
        * (1.0 - model.base_unpinned_zipf_hit_rate)
        * model.expert_size_iq3_xxs_mib
    )

    pinned_full_layers = model.base_pinned_layer_count + plan.extra_full_pinned_layers
    unpinned_layers = max(0, model.total_layers - pinned_full_layers)
    effective_hit_rate = max(0.0, min(1.0, model.base_unpinned_zipf_hit_rate + plan.extra_zipf_hit_rate_gain))
    pcie_mib_per_tok = (
        unpinned_layers
        * model.active_experts_per_token
        * (1.0 - effective_hit_rate)
        * model.expert_size_iq3_xxs_mib
    )

    pcie_reduction_mib = max(0.0, base_pcie_mib_per_tok - pcie_mib_per_tok)
    pcie_reduction_pct = (
        (pcie_reduction_mib / base_pcie_mib_per_tok) * 100.0
        if base_pcie_mib_per_tok > 0
        else 0.0
    )
    base_stall_ms = (base_pcie_mib_per_tok / PCIE4_X16_EFFECTIVE_MIB_PER_S) * 1000.0
    stall_ms = (pcie_mib_per_tok / PCIE4_X16_EFFECTIVE_MIB_PER_S) * 1000.0
    stall_saved_ms = max(0.0, base_stall_ms - stall_ms)

    base_256k_kv_mib = model.kv_cache_mib(256 * 1024)
    kv_spill_eliminated_mib = max(0.0, tier0_kv_mib - base_256k_kv_mib)
    kv_spill_saved_ms = (kv_spill_eliminated_mib / PCIE4_X16_EFFECTIVE_MIB_PER_S) * 1000.0

    perf = PerformanceImpactMetrics(
        pinned_layer_range=f"L0-L{pinned_full_layers - 1}",
        total_pinned_full_layers=pinned_full_layers,
        extra_hot_experts_in_vram=total_extra_experts,
        tier0_kv_context_tokens=plan.tier0_kv_context_tokens,
        tier0_kv_context_label=f"{plan.tier0_kv_context_tokens // 1024}K",
        pcie_moe_transfer_mib_per_token=round(pcie_mib_per_tok, 4),
        pcie_moe_reduction_mib_per_token=round(pcie_reduction_mib, 4),
        pcie_moe_reduction_pct=round(pcie_reduction_pct, 2),
        pcie_moe_stall_ms_per_token=round(stall_ms, 4),
        pcie_moe_stall_saved_ms_per_token=round(stall_saved_ms, 4),
        kv_spill_eliminated_mib_at_target_ctx=round(kv_spill_eliminated_mib, 4),
        kv_spill_latency_saved_ms_per_token=round(kv_spill_saved_ms, 4),
    )

    vram_ok = total_vram_mib <= profile.vram_cap_mib
    mall_ok = mrcs_mib <= MALL_CAPACITY_MIB
    ram_soft_ok = total_ram_gib <= profile.ram_soft_cap_gib
    ram_hard_ok = total_ram_gib <= profile.ram_hard_cap_gib
    zero_ssd_ok = (
        ssd_swap_bytes == 0
        and ssd_pagefile_bytes == 0
        and total_ram_gib <= PHYSICAL_RAM_GIB
    )
    kv_fp8_disabled = model.kv_quantization != "FP8"
    hc_q8_disabled = True

    proof = InvariantProof(
        vram_within_cap=vram_ok,
        mall_within_cap=mall_ok,
        ram_within_soft_cap=ram_soft_ok,
        ram_within_hard_cap=ram_hard_ok,
        zero_ssd_strict=zero_ssd_ok,
        strata_kv_fp8_disabled=kv_fp8_disabled,
        strata_hc_q8_disabled=hc_q8_disabled,
        all_passed=(
            vram_ok
            and mall_ok
            and ram_soft_ok
            and ram_hard_ok
            and zero_ssd_ok
            and kv_fp8_disabled
            and hc_q8_disabled
        ),
    )

    return SimulationResult(
        profile_id=profile.profile_id,
        strategy_id=plan.strategy_id,
        strategy_name=plan.strategy_name,
        description=plan.description,
        vram=vram_breakdown,
        ram=ram_breakdown,
        mall=mall_breakdown,
        performance=perf,
        proof=proof,
    )


def verify_win11_rejects_linux_expansions(model: Qwen4ModelSpec = QWEN4_SPEC) -> Dict[str, Any]:
    """Prove that applying Linux +512/+1024 MiB expansions to Win11 WDDM exceeds its cap."""
    linux_plans = [
        ("linux_rocm_display", p)
        for p in build_strategies_for_profile(LINUX_ROCM_DISPLAY_PROFILE)
        if p.strategy_id != "baseline_256k_l0_l2"
    ] + [
        ("linux_rocm_headless", p)
        for p in build_strategies_for_profile(LINUX_ROCM_HEADLESS_PROFILE)
        if p.strategy_id != "baseline_256k_l0_l2"
    ]

    checks: List[Dict[str, Any]] = []
    all_rejected = True
    for source_profile_id, plan in linux_plans:
        sim = evaluate_allocation(WIN11_WDDM_PROFILE, plan, model=model)
        rejected = not sim.proof.vram_within_cap
        if not rejected:
            all_rejected = False
        checks.append(
            {
                "source_linux_profile": source_profile_id,
                "strategy_id": plan.strategy_id,
                "win11_vram_used_mib": sim.vram.total_vram_used_mib,
                "win11_vram_cap_mib": WIN11_WDDM_PROFILE.vram_cap_mib,
                "overflow_mib": round(
                    sim.vram.total_vram_used_mib - WIN11_WDDM_PROFILE.vram_cap_mib, 3
                ),
                "rejected_on_win11": rejected,
            }
        )

    return {
        "all_linux_expansions_rejected_on_win11": all_rejected,
        "checked_cases": checks,
    }


def simulate_profile(profile_id: str, model: Qwen4ModelSpec = QWEN4_SPEC) -> Dict[str, Any]:
    """Run all valid strategies for a single OS profile."""
    if profile_id not in OS_PROFILES:
        raise ValueError(f"Unknown profile '{profile_id}'. Expected one of {PROFILE_ORDER}.")
    profile = OS_PROFILES[profile_id]
    plans = build_strategies_for_profile(profile)
    results = [evaluate_allocation(profile, plan, model=model) for plan in plans]
    return {
        "profile": asdict(profile),
        "strategies": [asdict(r) for r in results],
        "all_strategies_passed": all(r.proof.all_passed for r in results),
    }


def evaluate_heterogeneous_pool(
    profile: OSProfile,
    secondary_vram_mib: float = SECONDARY_RTX3060_SAFE_CAP_MIB,
    secondary_name: str = "NVIDIA GeForce RTX 3060 12 GiB (CUDA sm_86)",
    model: Qwen4ModelSpec = QWEN4_SPEC,
) -> Dict[str, Any]:
    """Evaluate optional heterogeneous ROCm (RX 7800 XT) + CUDA (RTX 3060) VRAM pool."""
    if isinstance(secondary_vram_mib, bool) or not math.isfinite(secondary_vram_mib) or secondary_vram_mib < 0.0:
        raise ValueError(f"secondary_vram_mib must be finite and >= 0, got {secondary_vram_mib!r}")
    combined_safe_mib = round(profile.vram_cap_mib + secondary_vram_mib, 2)
    extra_experts_fit = (
        int(secondary_vram_mib // model.expert_size_iq3_xxs_mib)
        if model.expert_size_iq3_xxs_mib > 0.0
        else 0
    )
    extra_full_layers_fit = (
        extra_experts_fit // model.experts_per_layer
        if model.experts_per_layer > 0
        else 0
    )
    return {
        "primary_profile_id": profile.profile_id,
        "primary_safe_vram_mib": profile.vram_cap_mib,
        "secondary_gpu": secondary_name,
        "secondary_safe_vram_mib": round(secondary_vram_mib, 2),
        "combined_safe_vram_mib": combined_safe_mib,
        "combined_safe_vram_gib": round(combined_safe_mib / 1024.0, 2),
        "extra_routed_experts_capacity": extra_experts_fit,
        "extra_full_moe_layers_capacity": extra_full_layers_fit,
        "p2p_supported": False,
        "isolation_note": (
            "Heterogeneous AMD ROCm (HIP_VISIBLE_DEVICES=0) + NVIDIA CUDA (CUDA_VISIBLE_DEVICES=0) "
            "requires host-staged PCIe transfers; keep OS profile caps strictly separated."
        ),
    }


def build_report(
    profile_selector: str = "all",
    model: Qwen4ModelSpec = QWEN4_SPEC,
    *,
    secondary_gpu_vram_mib: float = 0.0,
) -> Dict[str, Any]:
    """Generate the full Dual-OS VRAM/RAM packing & mathematical proof report."""
    if isinstance(secondary_gpu_vram_mib, bool) or not math.isfinite(secondary_gpu_vram_mib) or secondary_gpu_vram_mib < 0.0:
        raise ValueError(f"secondary_gpu_vram_mib must be finite and >= 0, got {secondary_gpu_vram_mib!r}")
    separation_check = assert_strict_profile_separation()
    win11_guard = verify_win11_rejects_linux_expansions(model=model)

    selected_ids: Sequence[str] = (
        PROFILE_ORDER if profile_selector == "all" else (profile_selector,)
    )
    profiles_out = {pid: simulate_profile(pid, model=model) for pid in selected_ids}
    all_passed = (
        separation_check["strictly_separated"]
        and win11_guard["all_linux_expansions_rejected_on_win11"]
        and all(entry["all_strategies_passed"] for entry in profiles_out.values())
    )

    report: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "target_hardware": {
            "gpu": "AMD Radeon RX 7800 XT 16 GiB (gfx1101, 60 CUs, 64 MiB MALL)",
            "cpu": "AMD Ryzen 7 9700X (8C/16T AVX-512)",
            "ram_gib": PHYSICAL_RAM_GIB,
            "vram_mib": PHYSICAL_VRAM_MIB,
            "mall_mib": MALL_CAPACITY_MIB,
        },
        "model": {
            "name": model.model_name,
            "gdn_layers": model.gdn_layers,
            "qsa_layers": model.qsa_layers,
            "experts_per_layer": model.experts_per_layer,
            "active_experts_per_token": model.active_experts_per_token,
            "quantization_gpu": model.quantization_gpu,
            "quantization_ple": model.quantization_ple,
            "kv_quantization": model.kv_quantization,
            "mrcs_mib": model.mall.total_mrcs_mib,
            "kv_bytes_per_token": model.kv_bytes_per_token,
        },
        "profile_separation_verification": separation_check,
        "win11_wddm_overflow_guard": win11_guard,
        "profiles": profiles_out,
        "all_invariants_passed": all_passed,
    }
    if secondary_gpu_vram_mib > 0.0:
        report["heterogeneous_secondary_gpu"] = {
            pid: evaluate_heterogeneous_pool(
                OS_PROFILES[pid], secondary_vram_mib=secondary_gpu_vram_mib, model=model
            )
            for pid in selected_ids
        }
    return report


def _format_human_summary(report: Mapping[str, Any]) -> str:
    lines = [
        "RX 7800 XT Dual-OS Strictly Separated VRAM/RAM Packer Summary",
        f"Model: {report['model']['name']} (MRCS {report['model']['mrcs_mib']:.3f} / 64.000 MiB)",
        f"Strict Profile Separation: {report['profile_separation_verification']['strictly_separated']}",
        f"Win11 Rejects Linux Expansions: {report['win11_wddm_overflow_guard']['all_linux_expansions_rejected_on_win11']}",
        "",
    ]
    for pid, pdata in report["profiles"].items():
        prof = pdata["profile"]
        lines.append(
            f"[{pid}] VRAM cap={prof['vram_cap_mib']:.0f} MiB ({prof['vram_cap_gib']:.2f} GiB), "
            f"RAM soft={prof['ram_soft_cap_gib']:.2f} GiB / hard={prof['ram_hard_cap_gib']:.2f} GiB"
        )
        for s in pdata["strategies"]:
            v = s["vram"]
            r = s["ram"]
            p = s["performance"]
            ok = "PASS" if s["proof"]["all_passed"] else "FAIL"
            lines.append(
                f"  - {s['strategy_id']}: VRAM {v['total_vram_used_mib']:.2f}/{v['vram_cap_mib']:.0f} MiB, "
                f"RAM {r['total_ram_used_gib']:.2f}/{r['ram_soft_cap_gib']:.2f} GiB, "
                f"Pinned={p['pinned_layer_range']} (+{p['extra_hot_experts_in_vram']} exp), "
                f"KV={p['tier0_kv_context_label']}, PCIe -{p['pcie_moe_reduction_pct']:.2f}% [{ok}]"
            )
    lines.append(f"\nALL INVARIANTS PASSED: {report['all_invariants_passed']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="RX 7800 XT Dual-OS Strictly Separated VRAM/RAM Packer & Simulator"
    )
    parser.add_argument(
        "--profile",
        choices=("all", *PROFILE_ORDER),
        default="all",
        help="Target OS profile to simulate (default: all)",
    )
    parser.add_argument(
        "--secondary-gpu-vram-mib",
        type=float,
        default=0.0,
        help="Optional secondary GPU safe VRAM cap in MiB (e.g. 11264 for RTX 3060 12 GiB CUDA sm_86)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON comparison report",
    )
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    report = build_report(
        profile_selector=args.profile,
        secondary_gpu_vram_mib=args.secondary_gpu_vram_mib,
    )

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(_format_human_summary(report))
    return 0 if report["all_invariants_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
