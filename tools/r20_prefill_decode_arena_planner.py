#!/usr/bin/env python3
"""R20 Lane 05: Prefill vs Decode VRAM Lifetime & Arena Separation Planner.

Targets `pengin0503/strata-RX7800XT` (`rx7800xt-opt`) on AMD Radeon RX 7800 XT
(`gfx1101`, 16 GiB GDDR6, headless cap 15,872 MiB / display cap 15,360 MiB) for
Swift-Qwen4-35B-A3B under Track A Exact (Delta-KLD = 0.0) and strict 0-SSD spill.

Core design (Pillars #1 & #3):
  - Compact Decode weight slabs (HC Q8_0 + GDN Q8_0 + hot MoE expert cache +
    INT8 KV) live in a persistent Decode arena and NEVER duplicate persistent
    Prefill BF16 weights (`duplicate_bf16_mib == 0.0`).
  - Prefill unpacks active projection tiles on demand into a strictly bounded
    scoped Prefill view (`4.0 <= prefill_scoped_view_mib <= 16.0` MiB), which
    is reused per layer/tile and never retains full-model BF16 weights.
  - Strictly enforces `total_vram_mib <= cap_mib` and `0-SSD` unintended spill,
    rejecting any overflow, duplicate BF16 allocation, or out-of-bounds scoped
    view with explicit exceptions and non-zero CLI exit codes.

Zero external dependencies (Python 3.10+ standard library only).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import sys
from typing import Any

# ---------------------------------------------------------------------------
# Hardware & Cap Constants (RX 7800 XT gfx1101, Ubuntu 24.04.5 ROCm 10.2)
# ---------------------------------------------------------------------------
BYTES_PER_MIB: int = 1024 * 1024  # 1,048,576
TOTAL_VRAM_MIB: int = 16384       # 16 GiB physical GDDR6
HEADLESS_CAP_MIB: int = 15872     # 15.50 GiB (STRATA_HIP_SAFE_CAP_MIB)
DISPLAY_CAP_MIB: int = 15360      # 15.00 GiB (display-attached dGPU)

CAP_PROFILES_MIB: dict[str, int] = {
    "headless": HEADLESS_CAP_MIB,
    "display": DISPLAY_CAP_MIB,
}

# Bounded Prefill Scoped View contract (MiB)
MIN_PREFILL_SCOPED_VIEW_MIB: float = 4.0
MAX_PREFILL_SCOPED_VIEW_MIB: float = 16.0
DEFAULT_HC_SCOPED_VIEW_MIB: float = 8.0      # Double-buffered HC tile (4.0625 MiB/mat)
DEFAULT_HC_GDN_SCOPED_VIEW_MIB: float = 16.0  # HC + tiled GDN BF16 unpack view

# ---------------------------------------------------------------------------
# Swift-Qwen4-35B-A3B Exact Architecture Constants
# Grounded in tools/swift_projection_budget.py & SWIFT_ROOFLINE_R8_2026_12_16.md
# ---------------------------------------------------------------------------
NUM_MOE_LAYERS: int = 40
NUM_EXPERTS_PER_LAYER: int = 256
TOTAL_ROUTED_EXPERTS: int = NUM_MOE_LAYERS * NUM_EXPERTS_PER_LAYER  # 10,240
MOE_TOP_K: int = 8

NUM_GDN_LAYERS: int = 30
NUM_QSA_KV_LAYERS: int = 10
QSA_KV_HEADS: int = 2
QSA_HEAD_DIM: int = 256

# GGML exact block geometry
BF16_BYTES_PER_ELEM: int = 2
Q8_0_BLOCK_ELEMS: int = 32
Q8_0_BLOCK_BYTES: int = 34  # 2B fp16 scale + 32B int8 weights (1.0625 B/elem)

# HC (Hyper-Connections, 40 layers):
#   hc_attn_down_inject (8192 x 260) + hc_attn_up (256 x 8192)
# + hc_ffn_down_inject  (8192 x 260) + hc_ffn_up  (256 x 8192)
HC_ELEMENTS_PER_LAYER: int = 2 * (8192 * 260) + 2 * (256 * 8192)  # 8,454,144
HC_TOTAL_ELEMENTS: int = NUM_MOE_LAYERS * HC_ELEMENTS_PER_LAYER   # 338,165,760
HC_BF16_BYTES: int = HC_TOTAL_ELEMENTS * BF16_BYTES_PER_ELEM      # 676,331,520 (645.00 MiB)
HC_Q8_0_BYTES: int = (HC_TOTAL_ELEMENTS // Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES  # 359,301,120 (342.65625 MiB)

# GDN (Gated DeltaNet, 30 layers):
#   attn_qkv_gate (2048 x 12288) + ssm_out (4096 x 2048) + ssm_beta_alpha (2048 x 64)
GDN_ELEMENTS_PER_LAYER: int = (2048 * 12288) + (4096 * 2048) + (2048 * 64)  # 33,685,504
GDN_TOTAL_ELEMENTS: int = NUM_GDN_LAYERS * GDN_ELEMENTS_PER_LAYER           # 1,010,565,120
GDN_BF16_BYTES: int = GDN_TOTAL_ELEMENTS * BF16_BYTES_PER_ELEM              # 2,021,130,240 (1,927.50 MiB)
GDN_Q8_0_BYTES: int = (GDN_TOTAL_ELEMENTS // Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES  # 1,073,725,440 (1,023.984375 MiB)

# Other persistent non-expert trunk weights (R8 verified byte inventory)
TARGET_HEAD_AND_FINAL_HC_BYTES: int = 425_566_208
QSA_10L_BYTES: int = 201_719_808
SHARED_EXPERTS_BYTES: int = 133_857_280
ROUTER_BYTES: int = 41_943_040
PLE_PROJECTIONS_BYTES: int = 41_943_040
NORMS_CONV_MISC_BYTES: int = 25_165_824  # 24.0 MiB (RMSNorm, conv1d, ssm_a, dt.bias)

OTHER_TRUNK_BYTES: int = (
    TARGET_HEAD_AND_FINAL_HC_BYTES
    + QSA_10L_BYTES
    + SHARED_EXPERTS_BYTES
    + ROUTER_BYTES
    + PLE_PROJECTIONS_BYTES
    + NORMS_CONV_MISC_BYTES
)  # 870,195,200 bytes = 829.8828125 MiB

# Persistent runtime & recurrent state (RX 7800 XT blueprint constants)
ACTIVE_GDN_FP32_STATE_MIB: float = 61.4    # 30 active GDN layers MUST stay FP32
HIP_RUNTIME_SCRATCH_BASE_MIB: float = 950.0  # HIP runtime + activations + compute workspace
LEAN_SPARSE_INDEXER_BASE_MIB: float = 16.0
LEAN_SPARSE_INDEXER_MIB_PER_256K: float = 40.0

# INT8 (Q8_0) KV Cache (PR #9012 zero-spill):
#   Per head (dim 256): K = 8 blocks * 34 B = 272 B; V = 272 B -> 544 B/tok/head
INT8_KV_BYTES_PER_TOK_PER_HEAD: int = 544
INT8_KV_BYTES_PER_TOK: int = (
    NUM_QSA_KV_LAYERS * QSA_KV_HEADS * INT8_KV_BYTES_PER_TOK_PER_HEAD
)  # 10,880 B/tok

# Routed MoE expert cache geometry (Swift-Qwen4-35B-A3B R8 IQ3_XXS verified):
#   routed_moe_40l_top8 = 378,404,864 bytes across 40 layers * 8 experts (320 experts)
ROUTED_MOE_40L_TOP8_BYTES: int = 378_404_864
EXPERT_BYTES_MEAN: float = ROUTED_MOE_40L_TOP8_BYTES / (NUM_MOE_LAYERS * MOE_TOP_K)  # 1,182,515.2 B
SLOT_PER_LAYER_BYTES: float = EXPERT_BYTES_MEAN * NUM_MOE_LAYERS  # 47,300,608 B (45.109375 MiB)
EXPERT_MIB_MEAN: float = EXPERT_BYTES_MEAN / BYTES_PER_MIB
SLOT_PER_LAYER_MIB: float = SLOT_PER_LAYER_BYTES / BYTES_PER_MIB

DEFAULT_CONTEXTS: tuple[int, ...] = (8192, 32768, 131072, 524288)
CONTEXT_ALIASES: dict[str, int] = {
    "8k": 8192,
    "32k": 32768,
    "128k": 131072,
    "512k": 524288,
}

MODES: tuple[str, ...] = ("stock_bf16", "hc_compact_q8", "hc_gdn_compact_q8")
MODE_LABELS: dict[str, str] = {
    "stock_bf16": "Stock BF16",
    "hc_compact_q8": "HC Compact Q8",
    "hc_gdn_compact_q8": "HC+GDN Compact Q8",
}


# ---------------------------------------------------------------------------
# Strict Guardrail Exceptions
# ---------------------------------------------------------------------------
class ArenaInvariantError(ValueError):
    """Raised when an arena separation or duplicate-BF16 invariant is violated."""


class VramOverflowError(RuntimeError):
    """Raised when planned VRAM exceeds cap_mib or triggers unintended SSD spill."""


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ArenaResidencyPlan:
    cap_profile: str
    cap_mib: float
    ctx_tokens: int
    mode: str
    mode_label: str
    # Arena A: Persistent Decode Weight Slabs
    hc_slab_mib: float
    gdn_slab_mib: float
    other_trunk_mib: float
    duplicate_bf16_mib: float
    # Arena B: Persistent State & INT8 KV Cache
    gdn_fp32_state_mib: float
    int8_kv_mib: float
    lean_sparse_indexer_mib: float
    # Arena C: Runtime Workspace & Bounded Prefill Scoped View
    hip_runtime_scratch_mib: float
    prefill_scoped_view_mib: float
    # Arena D: Hot MoE Expert Cache
    expert_cache_slots_per_layer: int
    expert_cache_total_experts: int
    expert_cache_mib: float
    # Totals & Invariant Audits
    non_expert_total_mib: float
    total_vram_mib: float
    headroom_mib: float
    vram_spill_mib: float
    ssd_spill_mib: float
    full_moe_resident: bool
    # Comparison vs Stock BF16 baseline (populated by compare_modes)
    delta_non_expert_mib_vs_stock: float = 0.0
    recovered_slots_per_layer_vs_stock: int = 0
    recovered_total_experts_vs_stock: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Core Computation Functions
# ---------------------------------------------------------------------------
def bytes_to_mib(n_bytes: float) -> float:
    return n_bytes / BYTES_PER_MIB


def compute_int8_kv_mib(ctx_tokens: int) -> float:
    if isinstance(ctx_tokens, bool) or ctx_tokens <= 0:
        raise ArenaInvariantError(f"ctx_tokens must be a positive integer, got {ctx_tokens!r}")
    return bytes_to_mib(ctx_tokens * INT8_KV_BYTES_PER_TOK)


def compute_lean_sparse_indexer_mib(ctx_tokens: int) -> float:
    if isinstance(ctx_tokens, bool) or ctx_tokens <= 0:
        raise ArenaInvariantError(f"ctx_tokens must be a positive integer, got {ctx_tokens!r}")
    return LEAN_SPARSE_INDEXER_BASE_MIB + LEAN_SPARSE_INDEXER_MIB_PER_256K * (ctx_tokens / 262144.0)


def resolve_scoped_view_mib(mode: str, prefill_scoped_view_mib: float | None) -> float:
    if mode not in MODES:
        raise ArenaInvariantError(f"Unknown mode {mode!r}; expected one of {MODES}")
    if mode == "stock_bf16":
        if prefill_scoped_view_mib is not None and prefill_scoped_view_mib != 0.0:
            raise ArenaInvariantError(
                "stock_bf16 uses persistent BF16 weights and must not allocate a separate "
                f"prefill scoped view (got {prefill_scoped_view_mib} MiB)"
            )
        return 0.0

    view_mib = (
        DEFAULT_HC_SCOPED_VIEW_MIB
        if mode == "hc_compact_q8"
        else DEFAULT_HC_GDN_SCOPED_VIEW_MIB
    ) if prefill_scoped_view_mib is None else float(prefill_scoped_view_mib)

    if not (MIN_PREFILL_SCOPED_VIEW_MIB <= view_mib <= MAX_PREFILL_SCOPED_VIEW_MIB):
        raise ArenaInvariantError(
            f"prefill_scoped_view_mib must be within [{MIN_PREFILL_SCOPED_VIEW_MIB}, "
            f"{MAX_PREFILL_SCOPED_VIEW_MIB}] MiB for {mode}, got {view_mib:.2f} MiB"
        )
    return view_mib


def plan_arena_residency(
    *,
    cap_mib: float,
    ctx_tokens: int,
    mode: str,
    cap_profile: str = "custom",
    prefill_scoped_view_mib: float | None = None,
    requested_slots_per_layer: int | None = None,
    allow_duplicate_bf16: bool = False,
) -> ArenaResidencyPlan:
    """Compute exact VRAM residency across Arenas A-D with strict invariant checks."""
    if isinstance(cap_mib, bool) or cap_mib <= 0 or cap_mib > TOTAL_VRAM_MIB:
        raise ArenaInvariantError(
            f"cap_mib must be in (0, {TOTAL_VRAM_MIB}], got {cap_mib!r}"
        )
    if mode not in MODES:
        raise ArenaInvariantError(f"Unknown mode {mode!r}; expected one of {MODES}")

    # Track A / Pillar #1 hard invariant: compact Decode slabs must NEVER
    # coexist with persistent Prefill BF16 weight copies.
    if allow_duplicate_bf16:
        raise ArenaInvariantError(
            "Invariant violation: persistent Prefill BF16 duplication alongside "
            "compact Decode slabs is strictly forbidden (duplicate_bf16_mib must be 0.0)."
        )

    scoped_view = resolve_scoped_view_mib(mode, prefill_scoped_view_mib)

    # Arena A: Persistent Decode weight slabs (zero duplicate BF16)
    hc_bytes = HC_BF16_BYTES if mode == "stock_bf16" else HC_Q8_0_BYTES
    gdn_bytes = GDN_Q8_0_BYTES if mode == "hc_gdn_compact_q8" else GDN_BF16_BYTES
    hc_slab_mib = bytes_to_mib(hc_bytes)
    gdn_slab_mib = bytes_to_mib(gdn_bytes)
    other_trunk_mib = bytes_to_mib(OTHER_TRUNK_BYTES)
    duplicate_bf16_mib = 0.0

    # Arena B: Persistent state & INT8 KV cache
    gdn_fp32_state_mib = ACTIVE_GDN_FP32_STATE_MIB
    int8_kv_mib = compute_int8_kv_mib(ctx_tokens)
    lean_sparse_mib = compute_lean_sparse_indexer_mib(ctx_tokens)

    # Arena C: Runtime workspace & bounded Prefill scoped view
    hip_runtime_mib = HIP_RUNTIME_SCRATCH_BASE_MIB

    non_expert_total_mib = (
        hc_slab_mib
        + gdn_slab_mib
        + other_trunk_mib
        + duplicate_bf16_mib
        + gdn_fp32_state_mib
        + int8_kv_mib
        + lean_sparse_mib
        + hip_runtime_mib
        + scoped_view
    )

    if non_expert_total_mib > cap_mib:
        overflow = non_expert_total_mib - cap_mib
        raise VramOverflowError(
            f"VRAM overflow / 0-SSD spill violation in {mode} @ {ctx_tokens} ctx: "
            f"non-expert residency {non_expert_total_mib:.2f} MiB exceeds cap "
            f"{cap_mib:.2f} MiB by {overflow:.2f} MiB."
        )

    # Arena D: Hot MoE expert cache slots per layer
    available_for_experts_mib = cap_mib - non_expert_total_mib
    max_feasible_slots = min(
        NUM_EXPERTS_PER_LAYER,
        math.floor(available_for_experts_mib / SLOT_PER_LAYER_MIB),
    )

    if requested_slots_per_layer is not None:
        if isinstance(requested_slots_per_layer, bool) or requested_slots_per_layer < 0:
            raise ArenaInvariantError(
                f"requested_slots_per_layer must be >= 0, got {requested_slots_per_layer!r}"
            )
        if requested_slots_per_layer > NUM_EXPERTS_PER_LAYER:
            raise ArenaInvariantError(
                f"requested_slots_per_layer ({requested_slots_per_layer}) exceeds "
                f"architecture max ({NUM_EXPERTS_PER_LAYER})"
            )
        req_expert_mib = requested_slots_per_layer * SLOT_PER_LAYER_MIB
        req_total_mib = non_expert_total_mib + req_expert_mib
        if req_total_mib > cap_mib:
            overflow = req_total_mib - cap_mib
            raise VramOverflowError(
                f"Requested --expert-cache-slots={requested_slots_per_layer} overflows "
                f"{cap_profile} cap {cap_mib:.2f} MiB by {overflow:.2f} MiB "
                f"(max feasible: {max_feasible_slots}, 0-SSD spill invariant violated)."
            )
        slots_per_layer = requested_slots_per_layer
    else:
        slots_per_layer = max_feasible_slots

    expert_cache_mib = slots_per_layer * SLOT_PER_LAYER_MIB
    total_vram_mib = non_expert_total_mib + expert_cache_mib
    headroom_mib = cap_mib - total_vram_mib

    # Final hard invariant assertion: never exceed cap_mib and never spill
    if total_vram_mib > cap_mib + 1e-9 or headroom_mib < -1e-9:
        raise VramOverflowError(
            f"Final residency {total_vram_mib:.2f} MiB exceeds cap {cap_mib:.2f} MiB."
        )

    return ArenaResidencyPlan(
        cap_profile=cap_profile,
        cap_mib=float(cap_mib),
        ctx_tokens=ctx_tokens,
        mode=mode,
        mode_label=MODE_LABELS[mode],
        hc_slab_mib=hc_slab_mib,
        gdn_slab_mib=gdn_slab_mib,
        other_trunk_mib=other_trunk_mib,
        duplicate_bf16_mib=duplicate_bf16_mib,
        gdn_fp32_state_mib=gdn_fp32_state_mib,
        int8_kv_mib=int8_kv_mib,
        lean_sparse_indexer_mib=lean_sparse_mib,
        hip_runtime_scratch_mib=hip_runtime_mib,
        prefill_scoped_view_mib=scoped_view,
        expert_cache_slots_per_layer=slots_per_layer,
        expert_cache_total_experts=slots_per_layer * NUM_MOE_LAYERS,
        expert_cache_mib=expert_cache_mib,
        non_expert_total_mib=non_expert_total_mib,
        total_vram_mib=total_vram_mib,
        headroom_mib=max(0.0, headroom_mib),
        vram_spill_mib=0.0,
        ssd_spill_mib=0.0,
        full_moe_resident=(slots_per_layer == NUM_EXPERTS_PER_LAYER),
    )


def compare_modes(
    *,
    cap_mib: float,
    ctx_tokens: int,
    cap_profile: str = "custom",
    hc_scoped_view_mib: float | None = None,
    hc_gdn_scoped_view_mib: float | None = None,
) -> dict[str, ArenaResidencyPlan]:
    """Plan all 3 modes for a (cap, context) point and compute exact gains vs Stock BF16."""
    stock = plan_arena_residency(
        cap_mib=cap_mib,
        ctx_tokens=ctx_tokens,
        mode="stock_bf16",
        cap_profile=cap_profile,
    )
    hc_q8_raw = plan_arena_residency(
        cap_mib=cap_mib,
        ctx_tokens=ctx_tokens,
        mode="hc_compact_q8",
        cap_profile=cap_profile,
        prefill_scoped_view_mib=hc_scoped_view_mib,
    )
    hc_gdn_q8_raw = plan_arena_residency(
        cap_mib=cap_mib,
        ctx_tokens=ctx_tokens,
        mode="hc_gdn_compact_q8",
        cap_profile=cap_profile,
        prefill_scoped_view_mib=hc_gdn_scoped_view_mib,
    )

    def _with_deltas(plan: ArenaResidencyPlan) -> ArenaResidencyPlan:
        return ArenaResidencyPlan(
            **{
                **plan.to_dict(),
                "delta_non_expert_mib_vs_stock": stock.non_expert_total_mib - plan.non_expert_total_mib,
                "recovered_slots_per_layer_vs_stock": (
                    plan.expert_cache_slots_per_layer - stock.expert_cache_slots_per_layer
                ),
                "recovered_total_experts_vs_stock": (
                    plan.expert_cache_total_experts - stock.expert_cache_total_experts
                ),
            }
        )

    return {
        "stock_bf16": stock,
        "hc_compact_q8": _with_deltas(hc_q8_raw),
        "hc_gdn_compact_q8": _with_deltas(hc_gdn_q8_raw),
    }


def build_full_matrix(
    cap_profiles: tuple[str, ...] = ("headless", "display"),
    contexts: tuple[int, ...] = DEFAULT_CONTEXTS,
) -> dict[str, dict[str, dict[str, ArenaResidencyPlan]]]:
    matrix: dict[str, dict[str, dict[str, ArenaResidencyPlan]]] = {}
    for prof in cap_profiles:
        cap_mib = CAP_PROFILES_MIB[prof]
        matrix[prof] = {}
        for ctx in contexts:
            ctx_key = f"{ctx // 1024}k"
            matrix[prof][ctx_key] = compare_modes(
                cap_mib=cap_mib,
                ctx_tokens=ctx,
                cap_profile=prof,
            )
    return matrix


# ---------------------------------------------------------------------------
# Formatting & CLI
# ---------------------------------------------------------------------------
def format_summary_text(
    matrix: dict[str, dict[str, dict[str, ArenaResidencyPlan]]],
) -> str:
    lines: list[str] = [
        "=== R20 Lane 05: Prefill vs Decode VRAM Lifetime & Arena Separation Planner ===",
        f"Model: Swift-Qwen4-35B-A3B (40 MoE layers x 256 experts, 30 GDN, 10 QSA INT8 KV)",
        f"Expert slot cost: {SLOT_PER_LAYER_MIB:.4f} MiB / slot-per-layer ({EXPERT_MIB_MEAN:.4f} MiB/expert)",
        f"Invariants: duplicate_bf16_mib = 0.0 | prefill_scoped_view in [4, 16] MiB | 0-SSD spill",
        "",
    ]
    for prof, ctx_map in matrix.items():
        cap_mib = CAP_PROFILES_MIB[prof]
        lines.append(f"[{prof.upper()} CAP: {cap_mib:,} MiB]")
        header = (
            f"{'Ctx':>5} | {'Mode':<18} | {'HC':>7} | {'GDN':>8} | {'KV(I8)':>7} | "
            f"{'View':>5} | {'NonExp':>8} | {'Slots/L':>7} | {'+Slots':>6} | "
            f"{'Total':>8} | {'Free':>7} | {'Spill':>5}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for ctx_key, mode_map in ctx_map.items():
            for mode in MODES:
                p = mode_map[mode]
                delta_str = (
                    "base"
                    if mode == "stock_bf16"
                    else f"+{p.recovered_slots_per_layer_vs_stock}"
                )
                lines.append(
                    f"{ctx_key.upper():>5} | {p.mode_label:<18} | {p.hc_slab_mib:7.2f} | "
                    f"{p.gdn_slab_mib:8.2f} | {p.int8_kv_mib:7.2f} | "
                    f"{p.prefill_scoped_view_mib:5.1f} | {p.non_expert_total_mib:8.2f} | "
                    f"{p.expert_cache_slots_per_layer:7d} | {delta_str:>6} | "
                    f"{p.total_vram_mib:8.2f} | {p.headroom_mib:7.2f} | {p.ssd_spill_mib:5.1f}"
                )
        lines.append("")
    return "\n".join(lines).rstrip()


def _parse_ctx(value: str) -> int:
    key = value.strip().lower()
    if key in CONTEXT_ALIASES:
        return CONTEXT_ALIASES[key]
    try:
        parsed = int(key)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid context '{value}'. Use 8k/32k/128k/512k or positive integer."
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Context length must be positive.")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "RX 7800 XT Prefill vs Decode VRAM Lifetime & Arena Separation Planner "
            "for Swift-Qwen4-35B-A3B (0-SSD spill, zero duplicate BF16)."
        )
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print full residency and slot-recovery tables for headless & display caps.",
    )
    parser.add_argument(
        "--cap-profile",
        choices=("headless", "display", "both"),
        default="both",
        help="Target VRAM cap profile (default: both).",
    )
    parser.add_argument(
        "--cap-mib",
        type=float,
        default=None,
        help="Override VRAM cap in MiB (strictly validated against <= 16384 MiB).",
    )
    parser.add_argument(
        "--ctx",
        type=_parse_ctx,
        default=None,
        help="Single context length (8k, 32k, 128k, 512k, or integer tokens).",
    )
    parser.add_argument(
        "--mode",
        choices=(*MODES, "all"),
        default="all",
        help="Weight slab mode (default: all).",
    )
    parser.add_argument(
        "--prefill-view-mib",
        type=float,
        default=None,
        help="Explicit bounded Prefill scoped view size in MiB (4.0-16.0 for compact modes).",
    )
    parser.add_argument(
        "--requested-slots",
        type=int,
        default=None,
        help="Validate an explicit --expert-cache-slots value (fails non-zero on overflow).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.summary or (args.cap_mib is None and args.ctx is None and args.requested_slots is None):
            profiles = ("headless", "display") if args.cap_profile == "both" else (args.cap_profile,)
            matrix = build_full_matrix(cap_profiles=profiles, contexts=DEFAULT_CONTEXTS)
            if args.json:
                payload = {
                    prof: {
                        ctx_k: {m: p.to_dict() for m, p in mode_map.items()}
                        for ctx_k, mode_map in ctx_map.items()
                    }
                    for prof, ctx_map in matrix.items()
                }
                print(json.dumps(payload, indent=2))
            else:
                print(format_summary_text(matrix))
            return 0

        ctx_tokens = args.ctx if args.ctx is not None else 32768
        if args.cap_mib is not None:
            cap_profile = "custom"
            cap_mib = args.cap_mib
        else:
            cap_profile = "headless" if args.cap_profile == "both" else args.cap_profile
            cap_mib = float(CAP_PROFILES_MIB[cap_profile])

        if args.mode == "all":
            if args.requested_slots is not None:
                plans = {
                    m: plan_arena_residency(
                        cap_mib=cap_mib,
                        ctx_tokens=ctx_tokens,
                        mode=m,
                        cap_profile=cap_profile,
                        prefill_scoped_view_mib=None if m == "stock_bf16" else args.prefill_view_mib,
                        requested_slots_per_layer=args.requested_slots,
                    )
                    for m in MODES
                }
            else:
                plans = compare_modes(
                    cap_mib=cap_mib,
                    ctx_tokens=ctx_tokens,
                    cap_profile=cap_profile,
                    hc_scoped_view_mib=args.prefill_view_mib,
                    hc_gdn_scoped_view_mib=args.prefill_view_mib,
                )
            if args.json:
                print(json.dumps({m: p.to_dict() for m, p in plans.items()}, indent=2))
            else:
                for p in plans.values():
                    print(
                        f"{p.cap_profile} ({p.cap_mib:.0f} MiB) | ctx={p.ctx_tokens} | "
                        f"{p.mode_label:<18} | slots/L={p.expert_cache_slots_per_layer:3d} "
                        f"(+{p.recovered_slots_per_layer_vs_stock:2d}) | "
                        f"total={p.total_vram_mib:.2f} MiB | free={p.headroom_mib:.2f} MiB | "
                        f"dup_bf16={p.duplicate_bf16_mib:.1f} | spill={p.ssd_spill_mib:.1f}"
                    )
        else:
            plan = plan_arena_residency(
                cap_mib=cap_mib,
                ctx_tokens=ctx_tokens,
                mode=args.mode,
                cap_profile=cap_profile,
                prefill_scoped_view_mib=args.prefill_view_mib,
                requested_slots_per_layer=args.requested_slots,
            )
            if args.json:
                print(json.dumps(plan.to_dict(), indent=2))
            else:
                print(
                    f"{plan.cap_profile} ({plan.cap_mib:.0f} MiB) | ctx={plan.ctx_tokens} | "
                    f"{plan.mode_label} | slots/L={plan.expert_cache_slots_per_layer} | "
                    f"total={plan.total_vram_mib:.2f} MiB | free={plan.headroom_mib:.2f} MiB | "
                    f"view={plan.prefill_scoped_view_mib:.1f} MiB | "
                    f"dup_bf16={plan.duplicate_bf16_mib:.1f} | spill={plan.ssd_spill_mib:.1f}"
                )
        return 0
    except (ArenaInvariantError, VramOverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
