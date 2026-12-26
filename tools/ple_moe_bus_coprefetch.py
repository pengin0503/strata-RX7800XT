#!/usr/bin/env python3
"""PLE-MoE Joint Bus-Aware Prefetch Pipeline (PM-BAPP) Simulator & CLI.

Target Hardware & Workload (Round 33 Task R33-T5):
  - GPU: AMD Radeon RX 7800 XT (gfx1101), 16 GiB VRAM / 14.50 GiB (14,848 MiB) WDDM cap
  - Interconnect: PCIe 4.0 x16 (~25.0 GB/s effective H2D), WDDM sdmaInflight <= 2
  - Host: AMD Ryzen 7 9700X + 32 GiB DDR5 (strict 0-SSD, RAM <= 25.50 GiB light / 23.50 GiB heavy)
  - Model: Qwen4-35B-A3B (40 layers: 30 GDN + 10 QSA, PLE Q4/Q5_1 in DDR5 + cold MoE experts in DDR5)

Compares three bus/prefetch execution pipelines:
  1. sync               : Synchronous PLE + Synchronous cold MoE (uniform pinning, no dlc=1)
  2. uncoordinated_async: Uncoordinated async PLE + MoE on shared 2-slot FIFO SDMA queue (HoL blocking)
  3. pm_bapp            : Joint 2-slot priority SDMA arbiter + Layer 0-2 100% VRAM pin +
                          compute-window-aware nonuniform 40-layer hot-expert pinning +
                          MALL dlc=1 bypass + dynamic admission (defers MoE prefetch if PLE slack < 0.08 ms)

Pure Python standard library only.
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import json
import math
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Hardware & Model Constants
# ---------------------------------------------------------------------------

VRAM_TOTAL_MIB: float = 16384.0
VRAM_WDDM_CAP_MIB: float = 15872.0  # 15.50 GiB headless ROCm 10.2 cap
HOST_RAM_TOTAL_GIB: float = 32.0
HOST_RAM_LIGHT_CAP_GIB: float = 25.50  # => free_ram >= 6.50 GiB
HOST_RAM_HEAVY_CAP_GIB: float = 23.50
MIN_FREE_RAM_GIB: float = 6.50
MAX_SDMA_INFLIGHT: int = 2

PCIE4_X16_H2D_GBPS: float = 25.0  # ~25 GB/s effective H2D
PCIE4_X16_MIB_PER_MS: float = (PCIE4_X16_H2D_GBPS * 1000.0) / 1048.576  # ~23.8419 MiB/ms
MALL_NO_DLC_H2D_EFFICIENCY: float = 0.88  # MALL write-allocate backpressure without dlc=1
SDMA_DOORBELL_OVERHEAD_MS: float = 0.012
PLE_SLACK_ADMISSION_THRESHOLD_MS: float = 0.08

NUM_LAYERS: int = 40
NUM_EXPERTS_PER_LAYER: int = 128
TOP_K_EXPERTS: int = 8
EXPERT_SIZE_MIB: float = 3.60  # 128 * 3.60 * 40 = 18,432 MiB (18.0 GiB total MoE Q4_K_M)
PLE_ROW_SIZE_MIB: float = 0.50  # Q4/Q5_1 PLE lookup row + projection slice per token-layer
PLE_DDR5_TOTAL_GIB: float = 4.50  # Full 40-layer Q4/Q5_1 PLE tables resident in DDR5

SUPPORTED_CONTEXTS: Tuple[int, ...] = (32, 256, 512)
MODES: Tuple[str, ...] = ("sync", "uncoordinated_async", "pm_bapp")


@dataclasses.dataclass(frozen=True)
class ContextProfile:
    """Memory and compute profile for a given context length (in K tokens)."""

    ctx_k: int
    kv_cache_vram_mib: float
    dense_weights_vram_mib: float
    runtime_scratch_vram_mib: float
    vram_moe_pin_budget_mib: float
    os_and_runtime_ram_gib: float
    gdn_attn_compute_ms: float
    qsa_attn_compute_ms: float
    moe_ffn_base_compute_ms: float
    zipf_skew: float


CONTEXT_PROFILES: Dict[int, ContextProfile] = {
    32: ContextProfile(
        ctx_k=32,
        kv_cache_vram_mib=512.0,
        dense_weights_vram_mib=2450.0,
        runtime_scratch_vram_mib=1150.0,
        vram_moe_pin_budget_mib=11524.0,  # Total VRAM <= 15,636 MiB <= 15,872 MiB
        os_and_runtime_ram_gib=5.20,
        gdn_attn_compute_ms=0.19,
        qsa_attn_compute_ms=0.28,
        moe_ffn_base_compute_ms=0.22,
        zipf_skew=1.18,
    ),
    256: ContextProfile(
        ctx_k=256,
        kv_cache_vram_mib=2560.0,
        dense_weights_vram_mib=2450.0,
        runtime_scratch_vram_mib=1150.0,
        vram_moe_pin_budget_mib=9474.0,  # Total VRAM <= 15,634 MiB <= 15,872 MiB
        os_and_runtime_ram_gib=5.20,
        gdn_attn_compute_ms=0.19,
        qsa_attn_compute_ms=0.58,
        moe_ffn_base_compute_ms=0.22,
        zipf_skew=1.15,
    ),
    512: ContextProfile(
        ctx_k=512,
        kv_cache_vram_mib=4608.0,
        dense_weights_vram_mib=2450.0,
        runtime_scratch_vram_mib=1150.0,
        vram_moe_pin_budget_mib=7424.0,  # Total VRAM <= 15,632 MiB <= 15,872 MiB
        os_and_runtime_ram_gib=5.20,
        gdn_attn_compute_ms=0.19,
        qsa_attn_compute_ms=0.92,
        moe_ffn_base_compute_ms=0.22,
        zipf_skew=1.12,
    ),
}


@dataclasses.dataclass
class MemoryBudgetReport:
    """Verified VRAM, DDR5 RAM, and 0-SSD memory accounting."""

    vram_used_mib: float
    vram_cap_mib: float
    vram_ok: bool
    ram_used_gib: float
    free_ram_gib: float
    ram_light_ok: bool
    ram_heavy_ok: bool
    ssd_spill_mib: float
    zero_ssd_ok: bool
    pinned_experts_per_layer: List[int]
    total_pinned_experts: int
    total_cold_experts_ddr5: int


@dataclasses.dataclass
class ModeSimulationResult:
    """Metrics produced by simulating one pipeline mode at one context length."""

    mode: str
    ctx_k: int
    num_tokens: int
    num_layers: int
    total_compute_ms: float
    ple_stall_ms: float
    moe_bus_stall_ms: float
    mall_thrash_penalty_ms: float
    total_pcie_bus_stall_ms: float
    total_decode_ms: float
    tokens_per_sec: float
    ple_deadline_misses: int
    layer_0_2_cold_moe_misses: int
    total_cold_moe_misses: int
    deferred_moe_prefetches: int
    dlc_mall_bypass_enabled: bool
    max_observed_sdma_inflight: int
    sdma_invariant_ok: bool
    vram_used_mib: float
    vram_ok: bool
    ram_used_gib: float
    free_ram_gib: float
    free_ram_ok: bool
    zero_ssd_ok: bool
    all_invariants_ok: bool


# ---------------------------------------------------------------------------
# Expert Pinning & Workload Generation
# ---------------------------------------------------------------------------


def _layer_attn_compute_ms(profile: ContextProfile, layer_idx: int) -> float:
    return profile.qsa_attn_compute_ms if (layer_idx % 4 == 3) else profile.gdn_attn_compute_ms


def compute_layer_pin_allocation(
    profile: ContextProfile,
    nonuniform_l0_2_pin: bool,
) -> MemoryBudgetReport:
    """Allocate VRAM-pinned MoE experts across 40 layers under the 15,872 MiB headless ROCm 10.2 cap.

    Under PM-BAPP (`nonuniform_l0_2_pin=True`):
      - Layers 0-2 are 100% VRAM-pinned (0 cold MoE misses -> early-layer bus blackout).
      - Layers 3-39 receive compute-window-aware nonuniform allocation: layers with tight
        GDN prefetch-hiding windows get MORE VRAM-pinned hot experts, while layers preceded
        by or running wide QSA attention windows (which easily hide Slot 1 cold MoE DMA)
        need fewer pinned experts.
    """
    max_pin_experts = int(profile.vram_moe_pin_budget_mib // EXPERT_SIZE_MIB)

    pinned: List[int] = [0] * NUM_LAYERS
    if nonuniform_l0_2_pin:
        # Layers 0-2 are 100% VRAM-pinned (0 cold MoE misses, bus blackout for early layers).
        for layer_idx in range(3):
            pinned[layer_idx] = NUM_EXPERTS_PER_LAYER
        remaining = max(0, max_pin_experts - 3 * NUM_EXPERTS_PER_LAYER)

        # Compute-window-aware nonuniform weights across layers 3..39:
        # A layer's 1-layer-ahead prefetch window spans prev_layer (attn + ffn) + curr_layer attn.
        # Tighter hiding window => higher pin priority so Slot 1 rarely overflows into bus stall.
        weights: List[float] = []
        for layer_idx in range(3, NUM_LAYERS):
            prev_attn = _layer_attn_compute_ms(profile, layer_idx - 1)
            curr_attn = _layer_attn_compute_ms(profile, layer_idx)
            hiding_window_ms = prev_attn + profile.moe_ffn_base_compute_ms + curr_attn
            if not math.isfinite(hiding_window_ms) or hiding_window_ms <= 0.0:
                raise ValueError(f"Invalid non-positive hiding_window_ms: {hiding_window_ms}")
            weights.append(1.0 / (hiding_window_ms ** 1.35))
        weight_sum = sum(weights)
        if not math.isfinite(weight_sum) or weight_sum <= 0.0:
            raise ValueError(f"Invalid layer weight sum: {weight_sum}")

        allocated_rest = [
            min(NUM_EXPERTS_PER_LAYER, int(math.floor(remaining * (w / weight_sum))))
            for w in weights
        ]
        leftover = remaining - sum(allocated_rest)
        ranked_indices = sorted(range(len(weights)), key=lambda i: weights[i], reverse=True)
        while leftover > 0:
            progressed = False
            for idx in ranked_indices:
                if leftover == 0:
                    break
                if allocated_rest[idx] < NUM_EXPERTS_PER_LAYER:
                    allocated_rest[idx] += 1
                    leftover -= 1
                    progressed = True
            if not progressed:
                break

        for offset, count in enumerate(allocated_rest):
            pinned[3 + offset] = count
    else:
        # Uniform pinning across all 40 layers (Layers 0-2 are NOT 100% pinned).
        per_layer = min(NUM_EXPERTS_PER_LAYER, max_pin_experts // NUM_LAYERS)
        leftover = max_pin_experts - per_layer * NUM_LAYERS
        for layer_idx in range(NUM_LAYERS):
            extra = 1 if (layer_idx < leftover and per_layer < NUM_EXPERTS_PER_LAYER) else 0
            pinned[layer_idx] = per_layer + extra

    total_pinned = sum(pinned)
    total_experts = NUM_LAYERS * NUM_EXPERTS_PER_LAYER
    total_cold = total_experts - total_pinned

    vram_moe_mib = total_pinned * EXPERT_SIZE_MIB
    vram_used_mib = (
        profile.dense_weights_vram_mib
        + profile.runtime_scratch_vram_mib
        + profile.kv_cache_vram_mib
        + vram_moe_mib
    )
    vram_ok = vram_used_mib <= VRAM_WDDM_CAP_MIB

    cold_moe_ddr5_gib = (total_cold * EXPERT_SIZE_MIB) / 1024.0
    ram_used_gib = profile.os_and_runtime_ram_gib + PLE_DDR5_TOTAL_GIB + cold_moe_ddr5_gib
    free_ram_gib = HOST_RAM_TOTAL_GIB - ram_used_gib
    ram_light_ok = ram_used_gib <= HOST_RAM_LIGHT_CAP_GIB and free_ram_gib >= MIN_FREE_RAM_GIB
    ram_heavy_ok = ram_used_gib <= HOST_RAM_HEAVY_CAP_GIB
    ssd_spill_mib = 0.0
    zero_ssd_ok = (ssd_spill_mib == 0.0) and ram_light_ok

    return MemoryBudgetReport(
        vram_used_mib=round(vram_used_mib, 2),
        vram_cap_mib=VRAM_WDDM_CAP_MIB,
        vram_ok=vram_ok,
        ram_used_gib=round(ram_used_gib, 3),
        free_ram_gib=round(free_ram_gib, 3),
        ram_light_ok=ram_light_ok,
        ram_heavy_ok=ram_heavy_ok,
        ssd_spill_mib=ssd_spill_mib,
        zero_ssd_ok=zero_ssd_ok,
        pinned_experts_per_layer=pinned,
        total_pinned_experts=total_pinned,
        total_cold_experts_ddr5=total_cold,
    )


def build_zipf_cdf(n: int, skew: float) -> List[float]:
    """Build normalized cumulative distribution for Zipf(n, skew)."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if not math.isfinite(skew) or skew < 0.0:
        raise ValueError(f"skew must be finite and >= 0.0, got {skew}")
    weights = [1.0 / ((rank + 1) ** skew) for rank in range(n)]
    total = sum(weights)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Invalid Zipf total weight: {total}")
    cdf: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def sample_top_k_experts(rng: random.Random, cdf: Sequence[float], k: int) -> List[int]:
    """Sample k distinct expert indices in [0, len(cdf)-1] following the Zipf CDF."""
    n = len(cdf)
    if k < 0 or k > n:
        raise ValueError(f"k={k} must be in [0, {n}]")
    if k == 0:
        return []
    chosen: List[int] = []
    seen = set()
    while len(chosen) < k:
        idx = bisect.bisect_left(cdf, rng.random())
        if idx >= n:
            idx = n - 1
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
    return chosen


def generate_decode_trace(
    profile: ContextProfile,
    num_tokens: int,
    seed: int,
) -> List[List[List[int]]]:
    """Generate deterministic [token][layer] -> list of top-K routed expert IDs."""
    rng = random.Random(seed + profile.ctx_k * 1009)
    cdf = build_zipf_cdf(NUM_EXPERTS_PER_LAYER, profile.zipf_skew)
    trace: List[List[List[int]]] = []
    for _ in range(num_tokens):
        token_layers: List[List[int]] = []
        for _ in range(NUM_LAYERS):
            token_layers.append(sample_top_k_experts(rng, cdf, TOP_K_EXPERTS))
        trace.append(token_layers)
    return trace


# ---------------------------------------------------------------------------
# 2-Slot WDDM SDMA Queue Models
# ---------------------------------------------------------------------------


class UncoordinatedTwoSlotSDMA:
    """Shared FIFO 2-slot WDDM SDMA engine without priority arbitration or dlc=1.

    Models head-of-line (HoL) contention: when both slots are occupied by large
    cold MoE DMAs, a newly submitted mandatory PLE transfer must wait until a
    slot frees up, and concurrent transfers split PCIe 4.0 x16 bandwidth with
    bus-arbitration overhead and MALL write-allocate backpressure.
    """

    def __init__(self) -> None:
        self.slot_free_at: List[float] = [0.0, 0.0]
        self.max_observed_inflight: int = 0

    def _active_count_at(self, t: float) -> int:
        return sum(1 for free_t in self.slot_free_at if free_t > t + 1e-12)

    def submit(self, issue_time_ms: float, size_mib: float, is_cold_moe: bool = False) -> float:
        """Submit an H2D DMA and return its completion timestamp (ms)."""
        if not math.isfinite(issue_time_ms) or not math.isfinite(size_mib) or size_mib < 0.0:
            raise ValueError(f"Invalid DMA submission: issue_time_ms={issue_time_ms}, size_mib={size_mib}")
        slot_idx = 0 if self.slot_free_at[0] <= self.slot_free_at[1] else 1
        other_idx = 1 - slot_idx

        start_t = max(issue_time_ms, self.slot_free_at[slot_idx])
        concurrent_with_other = self.slot_free_at[other_idx] > start_t + 1e-12

        base_rate = (
            PCIE4_X16_MIB_PER_MS * MALL_NO_DLC_H2D_EFFICIENCY
            if is_cold_moe
            else PCIE4_X16_MIB_PER_MS
        )

        if concurrent_with_other:
            overlap_window = self.slot_free_at[other_idx] - start_t
            shared_rate = base_rate * 0.46
            mib_during_overlap = min(size_mib, overlap_window * shared_rate)
            t_overlap = mib_during_overlap / shared_rate
            rem_mib = size_mib - mib_during_overlap
            t_solo = rem_mib / base_rate if rem_mib > 0.0 else 0.0
            xfer_ms = SDMA_DOORBELL_OVERHEAD_MS + t_overlap + t_solo
            self.slot_free_at[other_idx] += min(t_overlap * 0.55, overlap_window * 0.55)
        else:
            xfer_ms = SDMA_DOORBELL_OVERHEAD_MS + (size_mib / base_rate)

        finish_t = start_t + xfer_ms
        self.slot_free_at[slot_idx] = finish_t

        inflight = self._active_count_at(start_t + 1e-9)
        if inflight > self.max_observed_inflight:
            self.max_observed_inflight = inflight
        return finish_t


class PriorityTwoSlotSDMAArbiter:
    """PM-BAPP Joint 2-Slot Priority SDMA Arbiter (WDDM sdmaInflight <= 2).

    - Slot 0 (Critical Path): Strictly reserved for mandatory PLE row transfers
      and Layer 0-2 early-token transfers. Never head-of-line blocked by MoE.
    - Slot 1 (Opportunistic Lookahead): 1-layer-ahead cold MoE prefetch packed
      into GDN/QSA compute windows with MALL dlc=1 bypass (full PCIe 4.0 x16
      throughput) and dynamic admission control (defers MoE prefetch if PLE
      deadline slack < 0.08 ms).
    """

    def __init__(self, slack_threshold_ms: float = PLE_SLACK_ADMISSION_THRESHOLD_MS) -> None:
        if not math.isfinite(slack_threshold_ms) or slack_threshold_ms < 0.0:
            raise ValueError(f"slack_threshold_ms must be finite and >= 0, got {slack_threshold_ms!r}")
        self.slot0_free_at: float = 0.0  # Critical path (PLE / L0-2)
        self.slot1_free_at: float = 0.0  # Opportunistic lookahead (cold MoE)
        self.slack_threshold_ms: float = slack_threshold_ms
        self.max_observed_inflight: int = 0
        self.deferred_moe_count: int = 0

    def _record_inflight(self, t: float) -> None:
        inflight = int(self.slot0_free_at > t + 1e-12) + int(self.slot1_free_at > t + 1e-12)
        if inflight > self.max_observed_inflight:
            self.max_observed_inflight = inflight

    def submit_critical_ple(self, issue_time_ms: float, size_mib: float) -> float:
        """Submit mandatory PLE transfer on dedicated Slot 0 (preemptive PCIe priority)."""
        if not math.isfinite(issue_time_ms) or not math.isfinite(size_mib) or size_mib < 0.0:
            raise ValueError(f"Invalid PLE DMA submission: issue_time_ms={issue_time_ms}, size_mib={size_mib}")
        start_t = max(issue_time_ms, self.slot0_free_at)
        slot1_busy = self.slot1_free_at > start_t + 1e-12
        eff_rate = PCIE4_X16_MIB_PER_MS * (0.85 if slot1_busy else 1.0)
        xfer_ms = SDMA_DOORBELL_OVERHEAD_MS + (size_mib / eff_rate)
        finish_t = start_t + xfer_ms
        self.slot0_free_at = finish_t
        if slot1_busy:
            overlap = min(xfer_ms, self.slot1_free_at - start_t)
            self.slot1_free_at += overlap * 0.85
        self._record_inflight(start_t + 1e-9)
        return finish_t

    def submit_opportunistic_moe(
        self,
        issue_time_ms: float,
        size_mib: float,
        next_ple_deadline_ms: float,
    ) -> float:
        """Submit 1-layer-ahead cold MoE prefetch on Slot 1 with dlc=1 & slack admission."""
        if not math.isfinite(issue_time_ms) or not math.isfinite(size_mib) or size_mib < 0.0 or not math.isfinite(next_ple_deadline_ms):
            raise ValueError(
                f"Invalid MoE DMA submission: issue_time_ms={issue_time_ms}, size_mib={size_mib}, next_ple_deadline_ms={next_ple_deadline_ms}"
            )
        start_t = max(issue_time_ms, self.slot1_free_at)

        # Dynamic admission: defer low-priority MoE prefetch if PLE deadline slack < 0.08 ms.
        ple_slack_ms = next_ple_deadline_ms - max(start_t, self.slot0_free_at)
        if ple_slack_ms < self.slack_threshold_ms:
            self.deferred_moe_count += 1
            start_t = max(start_t, self.slot0_free_at)

        slot0_busy = self.slot0_free_at > start_t + 1e-12
        if slot0_busy:
            overlap = self.slot0_free_at - start_t
            yield_rate = PCIE4_X16_MIB_PER_MS * 0.15
            mib_overlap = min(size_mib, overlap * yield_rate)
            t_overlap = mib_overlap / yield_rate
            rem_mib = size_mib - mib_overlap
            t_solo = rem_mib / PCIE4_X16_MIB_PER_MS if rem_mib > 0.0 else 0.0
            xfer_ms = SDMA_DOORBELL_OVERHEAD_MS + t_overlap + t_solo
        else:
            xfer_ms = SDMA_DOORBELL_OVERHEAD_MS + (size_mib / PCIE4_X16_MIB_PER_MS)

        finish_t = start_t + xfer_ms
        self.slot1_free_at = finish_t
        self._record_inflight(start_t + 1e-9)
        return finish_t


# ---------------------------------------------------------------------------
# Pipeline Simulators
# ---------------------------------------------------------------------------


def simulate_mode(
    mode: str,
    ctx_k: int,
    num_tokens: int = 32,
    seed: int = 20261209,
    *,
    _trace: Optional[List[List[List[int]]]] = None,
) -> ModeSimulationResult:
    """Run discrete-event simulation for a given mode and context length."""
    if mode not in MODES:
        raise ValueError(f"Unsupported mode: {mode!r}. Expected one of {MODES}.")
    if ctx_k not in CONTEXT_PROFILES:
        raise ValueError(f"Unsupported ctx_k: {ctx_k}. Expected one of {SUPPORTED_CONTEXTS}.")
    if num_tokens < 1:
        raise ValueError(f"num_tokens must be >= 1, got {num_tokens}")

    profile = CONTEXT_PROFILES[ctx_k]
    is_pm_bapp = mode == "pm_bapp"
    dlc_enabled = is_pm_bapp
    budget = compute_layer_pin_allocation(profile, nonuniform_l0_2_pin=is_pm_bapp)
    trace = _trace if _trace is not None else generate_decode_trace(profile, num_tokens=num_tokens, seed=seed)

    # MALL thrash penalty per cold expert transferred when dlc=1 is disabled vs enabled.
    mall_penalty_per_cold_ms = 0.004 if dlc_enabled else 0.045

    total_compute_ms = 0.0
    ple_stall_ms = 0.0
    moe_bus_stall_ms = 0.0
    mall_thrash_penalty_ms = 0.0
    ple_deadline_misses = 0
    layer_0_2_cold_moe_misses = 0
    total_cold_moe_misses = 0
    deferred_moe_prefetches = 0

    now_ms = 0.0

    if mode == "sync":
        max_inflight = 1
        no_dlc_rate = PCIE4_X16_MIB_PER_MS * MALL_NO_DLC_H2D_EFFICIENCY
        for tok in range(num_tokens):
            for layer_idx in range(NUM_LAYERS):
                # 1. Synchronous PLE transfer
                ple_xfer = SDMA_DOORBELL_OVERHEAD_MS + (PLE_ROW_SIZE_MIB / PCIE4_X16_MIB_PER_MS)
                ple_stall_ms += ple_xfer
                ple_deadline_misses += 1
                now_ms += ple_xfer

                # 2. Attention compute (GDN or QSA)
                attn_ms = _layer_attn_compute_ms(profile, layer_idx)
                total_compute_ms += attn_ms
                now_ms += attn_ms

                # 3. Synchronous cold MoE transfer (no dlc=1)
                pinned_limit = budget.pinned_experts_per_layer[layer_idx]
                n_cold = sum(1 for e in trace[tok][layer_idx] if e >= pinned_limit)
                total_cold_moe_misses += n_cold
                if layer_idx <= 2:
                    layer_0_2_cold_moe_misses += n_cold

                if n_cold > 0:
                    moe_xfer = SDMA_DOORBELL_OVERHEAD_MS + (
                        (n_cold * EXPERT_SIZE_MIB) / no_dlc_rate
                    )
                    moe_bus_stall_ms += moe_xfer
                    now_ms += moe_xfer
                    mall_pen = n_cold * mall_penalty_per_cold_ms
                    mall_thrash_penalty_ms += mall_pen
                    now_ms += mall_pen

                # 4. MoE FFN compute
                ffn_ms = profile.moe_ffn_base_compute_ms
                total_compute_ms += ffn_ms
                now_ms += ffn_ms

    elif mode == "uncoordinated_async":
        sdma = UncoordinatedTwoSlotSDMA()
        ple_ready: Dict[Tuple[int, int], float] = {}
        moe_ready: Dict[Tuple[int, int], float] = {}

        ple_ready[(0, 0)] = sdma.submit(0.0, PLE_ROW_SIZE_MIB, is_cold_moe=False)

        for tok in range(num_tokens):
            for layer_idx in range(NUM_LAYERS):
                # 1. Wait for current layer's PLE row (HoL stall if blocked behind MoE)
                ple_arrival = ple_ready.pop((tok, layer_idx), now_ms)
                if ple_arrival > now_ms + 1e-9:
                    ple_stall_ms += ple_arrival - now_ms
                    ple_deadline_misses += 1
                    now_ms = ple_arrival

                next_tok = tok if (layer_idx + 1 < NUM_LAYERS) else tok + 1
                next_layer = (layer_idx + 1) % NUM_LAYERS

                if next_tok < num_tokens:
                    next_pinned = budget.pinned_experts_per_layer[next_layer]
                    n_next_cold = sum(1 for e in trace[next_tok][next_layer] if e >= next_pinned)
                    if n_next_cold:
                        last_arrival = now_ms
                        for _ in range(n_next_cold):
                            last_arrival = sdma.submit(now_ms, EXPERT_SIZE_MIB, is_cold_moe=True)
                        moe_ready[(next_tok, next_layer)] = last_arrival
                    else:
                        moe_ready[(next_tok, next_layer)] = now_ms

                    # Mandatory PLE for next layer submitted into shared 2-slot FIFO queue
                    # after cold MoE DMAs -> suffers head-of-line blocking.
                    ple_ready[(next_tok, next_layer)] = sdma.submit(
                        now_ms + 0.015, PLE_ROW_SIZE_MIB, is_cold_moe=False
                    )

                # 2. Attention compute (GDN or QSA)
                attn_ms = _layer_attn_compute_ms(profile, layer_idx)
                total_compute_ms += attn_ms
                now_ms += attn_ms

                # 3. Current layer cold MoE arrival check
                pinned_limit = budget.pinned_experts_per_layer[layer_idx]
                n_cold = sum(1 for e in trace[tok][layer_idx] if e >= pinned_limit)
                total_cold_moe_misses += n_cold
                if layer_idx <= 2:
                    layer_0_2_cold_moe_misses += n_cold

                if n_cold > 0:
                    moe_arrival = moe_ready.pop((tok, layer_idx), None)
                    if moe_arrival is None:
                        moe_arrival = now_ms
                        for _ in range(n_cold):
                            moe_arrival = sdma.submit(now_ms, EXPERT_SIZE_MIB, is_cold_moe=True)
                    if moe_arrival > now_ms + 1e-9:
                        moe_bus_stall_ms += moe_arrival - now_ms
                        now_ms = moe_arrival
                    mall_pen = n_cold * mall_penalty_per_cold_ms
                    mall_thrash_penalty_ms += mall_pen
                    now_ms += mall_pen

                # 4. MoE FFN compute
                ffn_ms = profile.moe_ffn_base_compute_ms
                total_compute_ms += ffn_ms
                now_ms += ffn_ms

        max_inflight = sdma.max_observed_inflight

    else:  # pm_bapp
        arbiter = PriorityTwoSlotSDMAArbiter(slack_threshold_ms=PLE_SLACK_ADMISSION_THRESHOLD_MS)
        ple_ready = {}
        moe_ready = {}

        # Pre-stage Token 0 Layer 0 PLE during prompt-to-decode handoff.
        ple_ready[(0, 0)] = 0.0

        for tok in range(num_tokens):
            for layer_idx in range(NUM_LAYERS):
                # 1. Verify current layer PLE readiness (Slot 0 guarantees 0 deadline misses)
                ple_arrival = ple_ready.pop((tok, layer_idx), now_ms)
                if ple_arrival > now_ms + 1e-9:
                    ple_stall_ms += ple_arrival - now_ms
                    ple_deadline_misses += 1
                    now_ms = ple_arrival

                attn_ms = _layer_attn_compute_ms(profile, layer_idx)
                ffn_ms = profile.moe_ffn_base_compute_ms
                next_layer_start_deadline = now_ms + attn_ms + ffn_ms

                next_tok = tok if (layer_idx + 1 < NUM_LAYERS) else tok + 1
                next_layer = (layer_idx + 1) % NUM_LAYERS

                if next_tok < num_tokens:
                    # Slot 0 (Critical Path): Issue mandatory PLE for next layer FIRST.
                    ple_ready[(next_tok, next_layer)] = arbiter.submit_critical_ple(
                        now_ms, PLE_ROW_SIZE_MIB
                    )

                    # Slot 1 (Opportunistic Lookahead): 1-layer-ahead cold MoE prefetch
                    # packed into GDN/QSA + FFN compute window with dlc=1 MALL bypass.
                    # Layers 0-2 are 100% VRAM-pinned (0 cold experts -> bus blackout).
                    next_pinned = budget.pinned_experts_per_layer[next_layer]
                    n_next_cold = sum(1 for e in trace[next_tok][next_layer] if e >= next_pinned)
                    if n_next_cold:
                        batch_mib = n_next_cold * EXPERT_SIZE_MIB
                        moe_ready[(next_tok, next_layer)] = arbiter.submit_opportunistic_moe(
                            issue_time_ms=now_ms,
                            size_mib=batch_mib,
                            next_ple_deadline_ms=next_layer_start_deadline,
                        )
                    else:
                        moe_ready[(next_tok, next_layer)] = now_ms

                # 2. Attention compute (GDN or QSA)
                total_compute_ms += attn_ms
                now_ms += attn_ms

                # 3. Current layer cold MoE arrival check
                pinned_limit = budget.pinned_experts_per_layer[layer_idx]
                n_cold = sum(1 for e in trace[tok][layer_idx] if e >= pinned_limit)
                total_cold_moe_misses += n_cold
                if layer_idx <= 2:
                    layer_0_2_cold_moe_misses += n_cold

                if n_cold > 0:
                    moe_arrival = moe_ready.pop((tok, layer_idx), now_ms)
                    if moe_arrival > now_ms + 1e-9:
                        moe_bus_stall_ms += moe_arrival - now_ms
                        now_ms = moe_arrival
                    mall_pen = n_cold * mall_penalty_per_cold_ms
                    mall_thrash_penalty_ms += mall_pen
                    now_ms += mall_pen

                # 4. MoE FFN compute
                total_compute_ms += ffn_ms
                now_ms += ffn_ms

        max_inflight = arbiter.max_observed_inflight
        deferred_moe_prefetches = arbiter.deferred_moe_count

    total_pcie_bus_stall_ms = ple_stall_ms + moe_bus_stall_ms
    total_decode_ms = now_ms
    tokens_per_sec = (num_tokens / (total_decode_ms / 1000.0)) if total_decode_ms > 0 else 0.0

    sdma_ok = max_inflight <= MAX_SDMA_INFLIGHT
    free_ram_ok = budget.free_ram_gib >= MIN_FREE_RAM_GIB
    all_invariants_ok = (
        sdma_ok
        and budget.vram_ok
        and free_ram_ok
        and budget.zero_ssd_ok
        and (not is_pm_bapp or (layer_0_2_cold_moe_misses == 0 and ple_deadline_misses == 0))
    )

    return ModeSimulationResult(
        mode=mode,
        ctx_k=ctx_k,
        num_tokens=num_tokens,
        num_layers=NUM_LAYERS,
        total_compute_ms=round(total_compute_ms, 4),
        ple_stall_ms=round(ple_stall_ms, 4),
        moe_bus_stall_ms=round(moe_bus_stall_ms, 4),
        mall_thrash_penalty_ms=round(mall_thrash_penalty_ms, 4),
        total_pcie_bus_stall_ms=round(total_pcie_bus_stall_ms, 4),
        total_decode_ms=round(total_decode_ms, 4),
        tokens_per_sec=round(tokens_per_sec, 2),
        ple_deadline_misses=ple_deadline_misses,
        layer_0_2_cold_moe_misses=layer_0_2_cold_moe_misses,
        total_cold_moe_misses=total_cold_moe_misses,
        deferred_moe_prefetches=deferred_moe_prefetches,
        dlc_mall_bypass_enabled=dlc_enabled,
        max_observed_sdma_inflight=max_inflight,
        sdma_invariant_ok=sdma_ok,
        vram_used_mib=budget.vram_used_mib,
        vram_ok=budget.vram_ok,
        ram_used_gib=budget.ram_used_gib,
        free_ram_gib=budget.free_ram_gib,
        free_ram_ok=free_ram_ok,
        zero_ssd_ok=budget.zero_ssd_ok,
        all_invariants_ok=all_invariants_ok,
    )


def run_benchmark(
    contexts: Sequence[int],
    num_tokens: int = 32,
    seed: int = 20261209,
) -> Dict[str, Any]:
    """Run all three modes across the requested context lengths and assemble structured report."""
    results_by_ctx: Dict[str, Any] = {}
    overall_pass = True

    for ctx_k in contexts:
        if ctx_k not in CONTEXT_PROFILES:
            raise ValueError(f"Unsupported ctx_k: {ctx_k}. Expected one of {SUPPORTED_CONTEXTS}.")
        shared_trace = generate_decode_trace(CONTEXT_PROFILES[ctx_k], num_tokens=num_tokens, seed=seed)
        sync_res = simulate_mode("sync", ctx_k=ctx_k, num_tokens=num_tokens, seed=seed, _trace=shared_trace)
        async_res = simulate_mode(
            "uncoordinated_async", ctx_k=ctx_k, num_tokens=num_tokens, seed=seed, _trace=shared_trace
        )
        pm_res = simulate_mode("pm_bapp", ctx_k=ctx_k, num_tokens=num_tokens, seed=seed, _trace=shared_trace)

        stall_reduction_vs_sync_pct = (
            (1.0 - pm_res.total_pcie_bus_stall_ms / sync_res.total_pcie_bus_stall_ms) * 100.0
            if sync_res.total_pcie_bus_stall_ms > 0
            else 0.0
        )
        stall_reduction_vs_async_pct = (
            (1.0 - pm_res.total_pcie_bus_stall_ms / async_res.total_pcie_bus_stall_ms) * 100.0
            if async_res.total_pcie_bus_stall_ms > 0
            else 0.0
        )
        speedup_vs_sync = (
            sync_res.total_decode_ms / pm_res.total_decode_ms if pm_res.total_decode_ms > 0 else 0.0
        )
        speedup_vs_async = (
            async_res.total_decode_ms / pm_res.total_decode_ms
            if pm_res.total_decode_ms > 0
            else 0.0
        )

        strictly_better_than_both = (
            pm_res.total_pcie_bus_stall_ms < sync_res.total_pcie_bus_stall_ms
            and pm_res.total_pcie_bus_stall_ms < async_res.total_pcie_bus_stall_ms
        )
        ctx_pass = (
            strictly_better_than_both
            and sync_res.all_invariants_ok
            and async_res.all_invariants_ok
            and pm_res.all_invariants_ok
        )
        if not ctx_pass:
            overall_pass = False

        results_by_ctx[f"{ctx_k}K"] = {
            "ctx_k": ctx_k,
            "modes": {
                "sync": dataclasses.asdict(sync_res),
                "uncoordinated_async": dataclasses.asdict(async_res),
                "pm_bapp": dataclasses.asdict(pm_res),
            },
            "comparison": {
                "pm_bapp_strictly_lower_bus_stall": strictly_better_than_both,
                "stall_reduction_vs_sync_pct": round(stall_reduction_vs_sync_pct, 2),
                "stall_reduction_vs_uncoordinated_async_pct": round(
                    stall_reduction_vs_async_pct, 2
                ),
                "decode_speedup_vs_sync": round(speedup_vs_sync, 3),
                "decode_speedup_vs_uncoordinated_async": round(speedup_vs_async, 3),
            },
            "passed": ctx_pass,
        }

    return {
        "pipeline": "PM-BAPP",
        "title": "PLE-MoE Joint Bus-Aware Prefetch Pipeline",
        "hardware": {
            "gpu": "AMD Radeon RX 7800 XT (gfx1101)",
            "vram_total_mib": VRAM_TOTAL_MIB,
            "vram_wddm_cap_mib": VRAM_WDDM_CAP_MIB,
            "pcie_h2d_gbps": PCIE4_X16_H2D_GBPS,
            "max_sdma_inflight": MAX_SDMA_INFLIGHT,
            "cpu": "AMD Ryzen 7 9700X",
            "host_ram_total_gib": HOST_RAM_TOTAL_GIB,
            "min_free_ram_gib": MIN_FREE_RAM_GIB,
            "zero_ssd_required": True,
        },
        "model": {
            "name": "Qwen4-35B-A3B",
            "num_layers": NUM_LAYERS,
            "experts_per_layer": NUM_EXPERTS_PER_LAYER,
            "top_k": TOP_K_EXPERTS,
            "expert_size_mib": EXPERT_SIZE_MIB,
            "ple_row_size_mib": PLE_ROW_SIZE_MIB,
            "ple_slack_admission_threshold_ms": PLE_SLACK_ADMISSION_THRESHOLD_MS,
        },
        "num_tokens": num_tokens,
        "seed": seed,
        "contexts": results_by_ctx,
        "all_checks_passed": overall_pass,
    }


def format_human_report(report: Dict[str, Any]) -> str:
    """Format benchmark report as a concise human-readable table."""
    lines: List[str] = [
        f"=== {report['pipeline']}: {report['title']} ===",
        (
            f"Target: {report['hardware']['gpu']} | WDDM Cap: {VRAM_WDDM_CAP_MIB:.0f} MiB | "
            f"PCIe 4.0 x16 ~{PCIE4_X16_H2D_GBPS:.0f} GB/s | sdmaInflight <= {MAX_SDMA_INFLIGHT} | "
            f"0-SSD | free_ram >= {MIN_FREE_RAM_GIB:.2f} GiB"
        ),
        "",
    ]
    header = (
        f"{'Ctx':<5} {'Mode':<20} {'BusStall(ms)':>12} {'PLEStall':>9} {'MoEStall':>9} "
        f"{'PLEMiss':>7} {'L0-2Miss':>8} {'SDMA':>4} {'VRAM(MiB)':>10} {'FreeRAM':>8} {'tok/s':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for ctx_label, ctx_data in report["contexts"].items():
        for mode_key in MODES:
            m = ctx_data["modes"][mode_key]
            lines.append(
                f"{ctx_label:<5} {mode_key:<20} {m['total_pcie_bus_stall_ms']:>12.2f} "
                f"{m['ple_stall_ms']:>9.2f} {m['moe_bus_stall_ms']:>9.2f} "
                f"{m['ple_deadline_misses']:>7d} {m['layer_0_2_cold_moe_misses']:>8d} "
                f"{m['max_observed_sdma_inflight']:>4d} {m['vram_used_mib']:>10.1f} "
                f"{m['free_ram_gib']:>7.2f}G {m['tokens_per_sec']:>7.2f}"
            )
        comp = ctx_data["comparison"]
        lines.append(
            f"  -> {ctx_label} PM-BAPP bus stall reduction: "
            f"-{comp['stall_reduction_vs_sync_pct']:.2f}% vs sync, "
            f"-{comp['stall_reduction_vs_uncoordinated_async_pct']:.2f}% vs uncoordinated_async "
            f"(decode speedup: {comp['decode_speedup_vs_sync']:.2f}x / "
            f"{comp['decode_speedup_vs_uncoordinated_async']:.2f}x)"
        )
    lines.append("")
    lines.append(f"All invariants & dominance checks passed: {report['all_checks_passed']}")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PM-BAPP: PLE-MoE Joint Bus-Aware Prefetch Pipeline Simulator"
    )
    parser.add_argument(
        "--ctx",
        choices=("32", "256", "512", "all"),
        default="all",
        help="Context length in K tokens (32, 256, 512, or all).",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=32,
        help="Number of decode tokens to simulate per context (default: 32).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261209,
        help="Deterministic RNG seed (default: 20261209).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    contexts = list(SUPPORTED_CONTEXTS) if args.ctx == "all" else [int(args.ctx)]
    report = run_benchmark(contexts=contexts, num_tokens=args.tokens, seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(format_human_report(report))
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
