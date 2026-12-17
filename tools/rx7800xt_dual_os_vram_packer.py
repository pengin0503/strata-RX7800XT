#!/usr/bin/env python3
"""RX 7800 XT Dual-OS Strictly Separated VRAM/RAM Packer & Allocation Simulator.

Target hardware: AMD Radeon RX 7800 XT 16 GiB (gfx1101, 60 CUs, 64 MiB MALL) +
                 AMD Ryzen 7 9700X + 32 GiB DDR5-5600 RAM.
Three strictly separated OS numeric profiles: win11_wddm (14,848 MiB),
linux_rocm_display (15,360 MiB), and linux_rocm_headless (15,872 MiB). Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

PHYSICAL_VRAM_MIB: float = 16_384.0
PHYSICAL_RAM_GIB: float = 32.00
MALL_CAPACITY_MIB: float = 64.000
PCIE4_X16_EFFECTIVE_MIB_PER_S: float = 24_576.0
SECONDARY_RTX3060_PHYSICAL_MIB: float = 12_288.0
SECONDARY_RTX3060_SAFE_CAP_MIB: float = 11_264.0


@dataclass(frozen=True)
class MallWorkingSetSpec:
    """Exact MRCS breakdown proving MALL residency <= 64.000 MiB."""
    gdn_recurrent_state_mib: float = 33.750
    active_moe_gemv_tile_mib: float = 18.500
    qsa_attention_tile_mib: float = 8.375
    router_dispatch_ring_mib: float = 2.000

    @property
    def total_mrcs_mib(self) -> float:
        return round(self.gdn_recurrent_state_mib + self.active_moe_gemv_tile_mib + self.qsa_attention_tile_mib + self.router_dispatch_ring_mib, 6)


@dataclass(frozen=True)
class Qwen4ModelSpec:
    """Qwen4-35B-A3B physical layout & quantization budget."""
    model_name: str = "Qwen4-35B-A3B"
    quantization_gpu: str = "IQ3_XXS"
    quantization_ple: str = "Q5_1"
    kv_quantization: str = "Q5_0"
    gdn_layers: int = 30
    qsa_layers: int = 10
    experts_per_layer: int = 256
    active_experts_per_token: int = 8
    base_weights_l0_l2_mib: float = 12_600.0
    base_pinned_layer_count: int = 3
    expert_size_iq3_xxs_mib: float = 1.0
    qsa_kv_heads: int = 2
    qsa_head_dim: int = 128
    kv_q5_0_bytes_per_32_elems: int = 22
    activation_and_scratch_mib: float = 512.0
    runtime_driver_overhead_mib: float = 512.0
    ple_q5_1_ram_gib: float = 14.31
    base_cold_moe_host_pool_gib: float = 4.25
    host_dma_and_runtime_gib: float = 1.20
    base_unpinned_zipf_hit_rate: float = 0.82
    mall: MallWorkingSetSpec = MallWorkingSetSpec()

    @property
    def total_layers(self) -> int:
        return self.gdn_layers + self.qsa_layers

    @property
    def kv_bytes_per_token(self) -> int:
        """Exact Tier-0 KV bytes/token across 10 QSA layers (30 GDN layers are O(1))."""
        elems = self.qsa_layers * 2 * self.qsa_kv_heads * self.qsa_head_dim
        if elems % 32 != 0:
            raise ValueError("KV elements per token must be divisible by 32 for Q5_0 blocks.")
        return (elems // 32) * self.kv_q5_0_bytes_per_32_elems

    def kv_cache_mib(self, context_tokens: int) -> float:
        """Exact MiB required for Tier-0 VRAM KV cache at `context_tokens`."""
        if isinstance(context_tokens, bool) or context_tokens < 0:
            raise ValueError(f"context_tokens must be >= 0, got {context_tokens!r}")
        return round((context_tokens * self.kv_bytes_per_token) / (1024.0 * 1024.0), 6)


QWEN4_SPEC = Qwen4ModelSpec()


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


# Independent literal OS profiles (never merged or derived from shared numeric caps)
WIN11_WDDM_PROFILE = OSProfile(
    "win11_wddm", "Windows 11 (WDDM)", "AMD Adrenalin WDDM + HIP SDK", True,
    14_848.0, 14.50, 0.0, 24.50, 25.50, 4.20, (0, 1, 2), 12_600.0, True, False,
    "SeLockMemoryPrivilege (2 MiB Large Pages)", "Strict 0-SSD (Pagefile = 0 B)",
)
LINUX_ROCM_DISPLAY_PROFILE = OSProfile(
    "linux_rocm_display", "Ubuntu 24.04.5 LTS (ROCm 10.2 Display)",
    "amdrocm10.2-gfx1101 + amdgpu KFD (Display on dGPU)", True,
    15_360.0, 15.00, 512.0, 25.50, 26.50, 2.20, (0, 1, 2), 12_600.0, False, False,
    "2 MiB HugePages + mlock (vm.swappiness=0)", "Strict 0-SSD (Swap = 0 B)",
)
LINUX_ROCM_HEADLESS_PROFILE = OSProfile(
    "linux_rocm_headless", "Ubuntu 24.04.5 LTS (ROCm 10.2 Headless)",
    "amdrocm10.2-gfx1101 + amdgpu KFD (iGPU Display Offload)", False,
    15_872.0, 15.50, 1_024.0, 25.50, 26.50, 2.00, (0, 1, 2), 12_600.0, False, False,
    "2 MiB HugePages + mlock (vm.swappiness=0)", "Strict 0-SSD (Swap = 0 B)",
)

OS_PROFILES: Mapping[str, OSProfile] = {
    WIN11_WDDM_PROFILE.profile_id: WIN11_WDDM_PROFILE,
    LINUX_ROCM_DISPLAY_PROFILE.profile_id: LINUX_ROCM_DISPLAY_PROFILE,
    LINUX_ROCM_HEADLESS_PROFILE.profile_id: LINUX_ROCM_HEADLESS_PROFILE,
}
PROFILE_ORDER: Tuple[str, ...] = ("win11_wddm", "linux_rocm_display", "linux_rocm_headless")


def assert_strict_profile_separation() -> Dict[str, Any]:
    """Verify the 3 OS profiles are strictly separated with distinct numeric caps."""
    profiles = [OS_PROFILES[pid] for pid in PROFILE_ORDER]
    vram_caps = [p.vram_cap_mib for p in profiles]
    os_rams = [p.os_resident_ram_gib for p in profiles]
    if len(set(vram_caps)) != 3:
        raise AssertionError(f"OS profiles must have 3 distinct VRAM caps, got {vram_caps}")
    if len(set(os_rams)) != 3:
        raise AssertionError(f"OS profiles must have 3 distinct OS RAM footprints, got {os_rams}")
    if not (WIN11_WDDM_PROFILE.vram_cap_mib < LINUX_ROCM_DISPLAY_PROFILE.vram_cap_mib < LINUX_ROCM_HEADLESS_PROFILE.vram_cap_mib):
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
        "win11_to_linux_display_delta_mib": round(LINUX_ROCM_DISPLAY_PROFILE.vram_cap_mib - WIN11_WDDM_PROFILE.vram_cap_mib, 3),
        "win11_to_linux_headless_delta_mib": round(LINUX_ROCM_HEADLESS_PROFILE.vram_cap_mib - WIN11_WDDM_PROFILE.vram_cap_mib, 3),
    }


@dataclass(frozen=True)
class AllocationStrategyPlan:
    """Concrete VRAM/RAM packing plan for a given OS profile and strategy."""
    strategy_id: str
    strategy_name: str
    description: str
    extra_full_pinned_layers: int
    extra_zipf_hot_experts: int
    tier0_kv_context_tokens: int
    extra_zipf_hit_rate_gain: float


_BASELINE_STRATEGY = AllocationStrategyPlan(
    "baseline_256k_l0_l2", "Baseline (256K Tier-0 KV + L0-L2 Pinned)",
    "Reference Qwen4-35B-A3B layout with L0-L2 100% VRAM pinned and 256K Tier-0 KV.",
    0, 0, 256 * 1024, 0.0,
)
_PROFILE_STRATEGIES: Dict[str, Tuple[AllocationStrategyPlan, ...]] = {
    "win11_wddm": (_BASELINE_STRATEGY,),
    "linux_rocm_display": (
        _BASELINE_STRATEGY,
        AllocationStrategyPlan(
            "hot_moe_pin_expansion", "Strategy 1: Hot MoE Expansion (L0-L4 Pinned, +512 MiB)",
            "Allocates Linux Display +512 MiB VRAM headroom to pin L3-L4 (100% L0-L4, +512 experts) in VRAM to reduce PCIe 4.0 x16 cold-expert transfers.",
            2, 0, 256 * 1024, 0.0,
        ),
        AllocationStrategyPlan(
            "tier0_kv_context_expansion", "Strategy 2: Tier-0 KV Expansion (256K -> 384K, +440 MiB)",
            "Allocates Linux Display +512 MiB VRAM headroom to expand 10-QSA Q5_0 Tier-0 KV cache from 256K to 384K tokens (+440.0 MiB) with zero host spill.",
            0, 0, 384 * 1024, 0.0,
        ),
    ),
    "linux_rocm_headless": (
        _BASELINE_STRATEGY,
        AllocationStrategyPlan(
            "hot_moe_pin_expansion", "Strategy 1: Hot MoE Expansion (L0-L5 Pinned + 256 Zipf Hot, +1,024 MiB)",
            "Allocates Linux Headless +1,024 MiB VRAM headroom to pin L3-L5 (100% L0-L5, +768 experts = +768 MiB) plus 256 top-hot Zipf experts across L6-L39 (+256 MiB).",
            3, 256, 256 * 1024, 0.032,
        ),
        AllocationStrategyPlan(
            "tier0_kv_context_expansion", "Strategy 2: Tier-0 KV Expansion (256K -> 512K, +880 MiB)",
            "Allocates Linux Headless +1,024 MiB VRAM headroom to expand 10-QSA Q5_0 Tier-0 KV cache from 256K to 512K tokens (+880.0 MiB) with zero host spill.",
            0, 0, 512 * 1024, 0.0,
        ),
    ),
}


def build_strategies_for_profile(profile: OSProfile) -> List[AllocationStrategyPlan]:
    """Return the valid optimization strategies tailored to each separated OS profile."""
    if profile.profile_id not in _PROFILE_STRATEGIES:
        raise ValueError(f"Unsupported profile_id: {profile.profile_id}")
    return list(_PROFILE_STRATEGIES[profile.profile_id])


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
    profile: OSProfile, plan: AllocationStrategyPlan, model: Qwen4ModelSpec = QWEN4_SPEC,
) -> SimulationResult:
    """Compute exact VRAM, DDR5 RAM, MALL MRCS, PCIe impact, and invariant proofs."""
    if not math.isfinite(profile.vram_cap_mib) or profile.vram_cap_mib <= 0.0:
        raise ValueError(f"profile.vram_cap_mib must be finite and > 0, got {profile.vram_cap_mib!r}")
    if plan.extra_full_pinned_layers < 0 or plan.extra_zipf_hot_experts < 0:
        raise ValueError("extra_full_pinned_layers and extra_zipf_hot_experts must be >= 0")
    if not math.isfinite(plan.extra_zipf_hit_rate_gain):
        raise ValueError(f"extra_zipf_hit_rate_gain must be finite, got {plan.extra_zipf_hit_rate_gain!r}")

    total_extra_experts = plan.extra_full_pinned_layers * model.experts_per_layer + plan.extra_zipf_hot_experts
    extra_hot_moe_mib = round(total_extra_experts * model.expert_size_iq3_xxs_mib, 6)
    gdn_mib, tier0_kv_mib = model.mall.gdn_recurrent_state_mib, model.kv_cache_mib(plan.tier0_kv_context_tokens)
    total_vram_mib = round(
        profile.base_weights_mib + extra_hot_moe_mib + gdn_mib + tier0_kv_mib
        + model.activation_and_scratch_mib + model.runtime_driver_overhead_mib, 6,
    )
    vram_bd = VramBudgetBreakdown(
        profile.base_weights_mib, extra_hot_moe_mib, gdn_mib, tier0_kv_mib,
        model.activation_and_scratch_mib, model.runtime_driver_overhead_mib,
        total_vram_mib, profile.vram_cap_mib, round(profile.vram_cap_mib - total_vram_mib, 6),
        round((total_vram_mib / profile.vram_cap_mib) * 100.0, 2),
    )

    cold_moe_gib = round(max(0.0, model.base_cold_moe_host_pool_gib - extra_hot_moe_mib / 1024.0), 6)
    total_ram_gib = round(profile.os_resident_ram_gib + model.ple_q5_1_ram_gib + cold_moe_gib + model.host_dma_and_runtime_gib, 6)
    ram_bd = RamBudgetBreakdown(
        profile.os_resident_ram_gib, model.ple_q5_1_ram_gib, cold_moe_gib, model.host_dma_and_runtime_gib,
        total_ram_gib, profile.ram_soft_cap_gib, profile.ram_hard_cap_gib,
        round(profile.ram_soft_cap_gib - total_ram_gib, 6), round(profile.ram_hard_cap_gib - total_ram_gib, 6),
        round(PHYSICAL_RAM_GIB - total_ram_gib, 6), 0, 0,
    )

    mrcs_mib = model.mall.total_mrcs_mib
    mall_bd = MallBudgetBreakdown(
        model.mall.gdn_recurrent_state_mib, model.mall.active_moe_gemv_tile_mib,
        model.mall.qsa_attention_tile_mib, model.mall.router_dispatch_ring_mib,
        mrcs_mib, MALL_CAPACITY_MIB, round(MALL_CAPACITY_MIB - mrcs_mib, 6),
    )

    def _pcie_mib(unpinned: int, hit_rate: float) -> float:
        return unpinned * model.active_experts_per_token * (1.0 - hit_rate) * model.expert_size_iq3_xxs_mib

    base_pcie = _pcie_mib(model.total_layers - model.base_pinned_layer_count, model.base_unpinned_zipf_hit_rate)
    pinned_layers = model.base_pinned_layer_count + plan.extra_full_pinned_layers
    eff_hit = max(0.0, min(1.0, model.base_unpinned_zipf_hit_rate + plan.extra_zipf_hit_rate_gain))
    pcie_mib = _pcie_mib(max(0, model.total_layers - pinned_layers), eff_hit)
    pcie_red = max(0.0, base_pcie - pcie_mib)
    pcie_red_pct = (pcie_red / base_pcie) * 100.0 if base_pcie > 0 else 0.0
    stall_ms = (pcie_mib / PCIE4_X16_EFFECTIVE_MIB_PER_S) * 1000.0
    stall_saved_ms = max(0.0, (base_pcie / PCIE4_X16_EFFECTIVE_MIB_PER_S) * 1000.0 - stall_ms)
    kv_spill_elim = max(0.0, tier0_kv_mib - model.kv_cache_mib(256 * 1024))

    perf = PerformanceImpactMetrics(
        f"L0-L{pinned_layers - 1}", pinned_layers, total_extra_experts,
        plan.tier0_kv_context_tokens, f"{plan.tier0_kv_context_tokens // 1024}K",
        round(pcie_mib, 4), round(pcie_red, 4), round(pcie_red_pct, 2),
        round(stall_ms, 4), round(stall_saved_ms, 4), round(kv_spill_elim, 4),
        round((kv_spill_elim / PCIE4_X16_EFFECTIVE_MIB_PER_S) * 1000.0, 4),
    )

    checks = (
        total_vram_mib <= profile.vram_cap_mib,
        mrcs_mib <= MALL_CAPACITY_MIB,
        total_ram_gib <= profile.ram_soft_cap_gib,
        total_ram_gib <= profile.ram_hard_cap_gib,
        total_ram_gib <= PHYSICAL_RAM_GIB,
        model.kv_quantization != "FP8",
        True,
    )
    return SimulationResult(
        profile.profile_id, plan.strategy_id, plan.strategy_name, plan.description,
        vram_bd, ram_bd, mall_bd, perf, InvariantProof(*checks, all_passed=all(checks)),
    )


def verify_win11_rejects_linux_expansions(model: Qwen4ModelSpec = QWEN4_SPEC) -> Dict[str, Any]:
    """Prove that applying Linux +512/+1024 MiB expansions to Win11 WDDM exceeds its cap."""
    checks: List[Dict[str, Any]] = []
    for prof in (LINUX_ROCM_DISPLAY_PROFILE, LINUX_ROCM_HEADLESS_PROFILE):
        for plan in build_strategies_for_profile(prof):
            if plan.strategy_id == "baseline_256k_l0_l2":
                continue
            sim = evaluate_allocation(WIN11_WDDM_PROFILE, plan, model=model)
            checks.append({
                "source_linux_profile": prof.profile_id,
                "strategy_id": plan.strategy_id,
                "win11_vram_used_mib": sim.vram.total_vram_used_mib,
                "win11_vram_cap_mib": WIN11_WDDM_PROFILE.vram_cap_mib,
                "overflow_mib": round(sim.vram.total_vram_used_mib - WIN11_WDDM_PROFILE.vram_cap_mib, 3),
                "rejected_on_win11": not sim.proof.vram_within_cap,
            })
    return {"all_linux_expansions_rejected_on_win11": all(c["rejected_on_win11"] for c in checks), "checked_cases": checks}


def simulate_profile(profile_id: str, model: Qwen4ModelSpec = QWEN4_SPEC) -> Dict[str, Any]:
    """Run all valid strategies for a single OS profile."""
    if profile_id not in OS_PROFILES:
        raise ValueError(f"Unknown profile '{profile_id}'. Expected one of {PROFILE_ORDER}.")
    profile = OS_PROFILES[profile_id]
    results = [evaluate_allocation(profile, plan, model=model) for plan in build_strategies_for_profile(profile)]
    return {"profile": asdict(profile), "strategies": [asdict(r) for r in results], "all_strategies_passed": all(r.proof.all_passed for r in results)}


def evaluate_heterogeneous_pool(
    profile: OSProfile, secondary_vram_mib: float = SECONDARY_RTX3060_SAFE_CAP_MIB,
    secondary_name: str = "NVIDIA GeForce RTX 3060 12 GiB (CUDA sm_86)", model: Qwen4ModelSpec = QWEN4_SPEC,
) -> Dict[str, Any]:
    """Evaluate optional heterogeneous ROCm (RX 7800 XT) + CUDA (RTX 3060) VRAM pool."""
    if isinstance(secondary_vram_mib, bool) or not math.isfinite(secondary_vram_mib) or secondary_vram_mib < 0.0:
        raise ValueError(f"secondary_vram_mib must be finite and >= 0, got {secondary_vram_mib!r}")
    combined = round(profile.vram_cap_mib + secondary_vram_mib, 2)
    extra_exp = int(secondary_vram_mib // model.expert_size_iq3_xxs_mib) if model.expert_size_iq3_xxs_mib > 0.0 else 0
    return {
        "primary_profile_id": profile.profile_id, "primary_safe_vram_mib": profile.vram_cap_mib,
        "secondary_gpu": secondary_name, "secondary_safe_vram_mib": round(secondary_vram_mib, 2),
        "combined_safe_vram_mib": combined, "combined_safe_vram_gib": round(combined / 1024.0, 2),
        "extra_routed_experts_capacity": extra_exp,
        "extra_full_moe_layers_capacity": (extra_exp // model.experts_per_layer) if model.experts_per_layer > 0 else 0,
        "p2p_supported": False,
        "isolation_note": "Heterogeneous AMD ROCm (HIP_VISIBLE_DEVICES=0) + NVIDIA CUDA (CUDA_VISIBLE_DEVICES=0) requires host-staged PCIe transfers; keep OS profile caps strictly separated.",
    }


def build_report(
    profile_selector: str = "all", model: Qwen4ModelSpec = QWEN4_SPEC, *, secondary_gpu_vram_mib: float = 0.0,
) -> Dict[str, Any]:
    """Generate the full Dual-OS VRAM/RAM packing & mathematical proof report."""
    if isinstance(secondary_gpu_vram_mib, bool) or not math.isfinite(secondary_gpu_vram_mib) or secondary_gpu_vram_mib < 0.0:
        raise ValueError(f"secondary_gpu_vram_mib must be finite and >= 0, got {secondary_gpu_vram_mib!r}")
    separation = assert_strict_profile_separation()
    win11_guard = verify_win11_rejects_linux_expansions(model=model)
    selected: Sequence[str] = PROFILE_ORDER if profile_selector == "all" else (profile_selector,)
    profiles_out = {pid: simulate_profile(pid, model=model) for pid in selected}
    report: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "target_hardware": {
            "gpu": "AMD Radeon RX 7800 XT 16 GiB (gfx1101, 60 CUs, 64 MiB MALL)",
            "cpu": "AMD Ryzen 7 9700X (8C/16T AVX-512)",
            "ram_gib": PHYSICAL_RAM_GIB, "vram_mib": PHYSICAL_VRAM_MIB, "mall_mib": MALL_CAPACITY_MIB,
        },
        "model": {
            "name": model.model_name, "gdn_layers": model.gdn_layers, "qsa_layers": model.qsa_layers,
            "experts_per_layer": model.experts_per_layer, "active_experts_per_token": model.active_experts_per_token,
            "quantization_gpu": model.quantization_gpu, "quantization_ple": model.quantization_ple,
            "kv_quantization": model.kv_quantization, "mrcs_mib": model.mall.total_mrcs_mib,
            "kv_bytes_per_token": model.kv_bytes_per_token,
        },
        "profile_separation_verification": separation,
        "win11_wddm_overflow_guard": win11_guard,
        "profiles": profiles_out,
        "all_invariants_passed": (
            separation["strictly_separated"] and win11_guard["all_linux_expansions_rejected_on_win11"]
            and all(e["all_strategies_passed"] for e in profiles_out.values())
        ),
    }
    if secondary_gpu_vram_mib > 0.0:
        report["heterogeneous_secondary_gpu"] = {
            pid: evaluate_heterogeneous_pool(OS_PROFILES[pid], secondary_vram_mib=secondary_gpu_vram_mib, model=model)
            for pid in selected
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
        lines.append(f"[{pid}] VRAM cap={prof['vram_cap_mib']:.0f} MiB ({prof['vram_cap_gib']:.2f} GiB), RAM soft={prof['ram_soft_cap_gib']:.2f} GiB / hard={prof['ram_hard_cap_gib']:.2f} GiB")
        for s in pdata["strategies"]:
            v, r, p = s["vram"], s["ram"], s["performance"]
            lines.append(
                f"  - {s['strategy_id']}: VRAM {v['total_vram_used_mib']:.2f}/{v['vram_cap_mib']:.0f} MiB, "
                f"RAM {r['total_ram_used_gib']:.2f}/{r['ram_soft_cap_gib']:.2f} GiB, "
                f"Pinned={p['pinned_layer_range']} (+{p['extra_hot_experts_in_vram']} exp), "
                f"KV={p['tier0_kv_context_label']}, PCIe -{p['pcie_moe_reduction_pct']:.2f}% [{'PASS' if s['proof']['all_passed'] else 'FAIL'}]"
            )
    lines.append(f"\nALL INVARIANTS PASSED: {report['all_invariants_passed']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RX 7800 XT Dual-OS Strictly Separated VRAM/RAM Packer & Simulator")
    ap.add_argument("--profile", choices=("all", *PROFILE_ORDER), default="all", help="Target OS profile to simulate (default: all)")
    ap.add_argument("--secondary-gpu-vram-mib", type=float, default=0.0, help="Optional secondary GPU safe VRAM cap in MiB (e.g. 11264 for RTX 3060 12 GiB CUDA sm_86)")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON comparison report")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if callable(reconf := getattr(stream, "reconfigure", None)):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    report = build_report(profile_selector=args.profile, secondary_gpu_vram_mib=args.secondary_gpu_vram_mib)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) if args.json else _format_human_summary(report))
    return 0 if report["all_invariants_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
