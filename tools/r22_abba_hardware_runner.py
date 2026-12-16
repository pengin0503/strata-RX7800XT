#!/usr/bin/env python3
"""R22 Lane 09: Physical-Hardware ABBA Benchmark Orchestrator & Receipt Generator.

Target: pengin0503/strata-RX7800XT (rx7800xt-opt)
Hardware: AMD Radeon RX 7800 XT (gfx1101, 16 GiB GDDR6, 64 MiB MALL)
OS/Stack: Ubuntu 24.04.5 LTS, ROCm 10.2
Safe Caps: STRATA_HIP_SAFE_CAP_MIB=15872 (headless) / 15360 (display)

Zero external dependencies (Python 3.10+ stdlib only).

Capabilities:
- Full opt-in environment flag catalog covering R20 + R21 + R22 (plus core RX 7800 XT
  baseline opt-ins) with Track A / Track B classification and mutual-exclusion rules.
- Interleaved A-B-B-A trial scheduling (configurable repeats) to cancel linear
  thermal and clock drift on RX 7800 XT.
- Strict pre-flight & post-flight gates:
  * STRATA_HIP_SAFE_CAP_MIB enforcement (15872 headless / 15360 display)
  * Forbidden environment stripping/blocking (GPU_MAX_HW_QUEUES)
  * 0-SSD spill & 0-swap invariant check
  * Delta-KLD == 0.0 gate for Track A arms (configurable tolerance for Track B)
  * Prompt/output token identity, expert_cache_slots parity, wall-vs-round gap,
    and optional B-only dispatch receipt verification
- Paired median/mean delta (both pair-level and drift-cancelled block-level),
  geometric mean ratio, sign consistency, linear drift slope estimator, and
  deterministic bootstrap 95% confidence intervals.
- Statistical PROMOTE / HOLD / REJECT screen with legacy exit codes; no permission to promote.
- Dual execution backends: live SubprocessExecutor and deterministic
  SimulatedExecutor (dry-run / CI mode without GPU).
- Machine-readable JSON receipt (schema r22.abba.receipt.v1) and concise
  Markdown summary table output.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import random
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "r22.abba.receipt.v1"
TARGET_REPO = "pengin0503/strata-RX7800XT"
TARGET_GPU = "AMD Radeon RX 7800 XT (gfx1101)"
TARGET_OS = "Ubuntu 24.04.5 LTS"
TARGET_ROCM = "ROCm 10.2"

SAFE_CAP_HEADLESS_MIB = 15872
SAFE_CAP_DISPLAY_MIB = 15360
MODE_SAFE_CAPS: Dict[str, int] = {
    "headless": SAFE_CAP_HEADLESS_MIB,
    "display": SAFE_CAP_DISPLAY_MIB,
}

FORBIDDEN_ENV_VARS: Tuple[str, ...] = ("GPU_MAX_HW_QUEUES",)

# Exit codes aligned with R20/R21 governance loops:
EXIT_PROMOTE = 0
EXIT_REJECT_PERF = 1
EXIT_REJECT_GATE = 2
EXIT_HOLD = 3

VERDICT_PROMOTE = "PROMOTE"
VERDICT_HOLD = "HOLD"
VERDICT_REJECT = "REJECT"


@dataclass(frozen=True)
class FlagSpec:
    """Metadata for a single opt-in environment flag in Strata RX 7800 XT."""

    arm_id: str
    env_var: str
    enabled_value: str
    default_value: str
    round_id: str
    lane: str
    track: str  # "A" (Delta-KLD == 0.0) or "B" (bounded KLD experimental)
    description: str
    exact_q8: bool = False
    lossy_q8: bool = False
    conflicts_with: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "env_var": self.env_var,
            "enabled_value": self.enabled_value,
            "default_value": self.default_value,
            "round": self.round_id,
            "lane": self.lane,
            "track": self.track,
            "description": self.description,
            "exact_q8": self.exact_q8,
            "lossy_q8": self.lossy_q8,
            "conflicts_with": list(self.conflicts_with),
        }


# Master R20 + R21 + R22 (plus core R8-R19 baseline) opt-in flag catalog.
FLAG_CATALOG: Tuple[FlagSpec, ...] = (
    # --- Core RX 7800 XT Opt-Ins (R8-R19) ---
    FlagSpec(
        arm_id="hip-bf16-short-w32",
        env_var="STRATA_HIP_BF16_SHORT_W32",
        enabled_value="1",
        default_value="0",
        round_id="R8",
        lane="R8_CORE",
        track="A",
        description="RDNA3 Wave32 short-vector BF16 HIP kernel path",
    ),
    FlagSpec(
        arm_id="hip-mmvq-il-rdna3",
        env_var="STRATA_HIP_MMVQ_IL_RDNA3",
        enabled_value="1",
        default_value="0",
        round_id="R9",
        lane="R9_CORE",
        track="A",
        description="RDNA3 interleaved MMVQ decode kernel",
    ),
    FlagSpec(
        arm_id="q8-inplace",
        env_var="STRATA_Q8_INPLACE",
        enabled_value="1",
        default_value="0",
        round_id="R10",
        lane="R10_CORE",
        track="A",
        description="In-place exact Q8 activation quantization (PR #9013)",
        exact_q8=True,
        conflicts_with=("hc-lossy-q8",),
    ),
    FlagSpec(
        arm_id="hip-graph-linux",
        env_var="STRATA_HIP_GRAPH",
        enabled_value="1",
        default_value="0",
        round_id="R11",
        lane="R11_CORE",
        track="A",
        description="Linux ROCm HIP Graph decode capture",
    ),
    FlagSpec(
        arm_id="mall-prefetch-l2",
        env_var="STRATA_MALL_PREFETCH",
        enabled_value="1",
        default_value="0",
        round_id="R12",
        lane="R12_CORE",
        track="A",
        description="64 MiB Infinity Cache (MALL) prefetch hints",
    ),
    FlagSpec(
        arm_id="prefill-auto-16k",
        env_var="STRATA_PREFILL_CHUNK",
        enabled_value="16384",
        default_value="4096",
        round_id="R13",
        lane="R13_CORE",
        track="A",
        description="16K prefill chunking for gfx1101 hipBLASLt",
    ),
    FlagSpec(
        arm_id="hc-lossy-q8",
        env_var="STRATA_HC_Q8",
        enabled_value="1",
        default_value="0",
        round_id="R14",
        lane="R14_CORE",
        track="B",
        description="Lossy Q8 hyper-connection path (mutually exclusive with exact Q8)",
        lossy_q8=True,
        conflicts_with=("q8-inplace", "hc-up-exact-q8", "hc-up-compact-q8"),
    ),
    FlagSpec(
        arm_id="hc-up-exact-q8",
        env_var="STRATA_HC_UP_EXACT_Q8",
        enabled_value="1",
        default_value="0",
        round_id="R15",
        lane="R15_CORE",
        track="A",
        description="Exact Q8 upward hyper-connection path",
        exact_q8=True,
        conflicts_with=("hc-lossy-q8",),
    ),
    FlagSpec(
        arm_id="hc-up-compact-q8",
        env_var="STRATA_HC_UP_COMPACT_Q8",
        enabled_value="1",
        default_value="0",
        round_id="R16",
        lane="R16_CORE",
        track="A",
        description="Compact exact Q8 upward hyper-connection slab",
        exact_q8=True,
        conflicts_with=("hc-lossy-q8",),
    ),
    FlagSpec(
        arm_id="mtp-round-chain",
        env_var="STRATA_MTP_ROUND_CHAIN",
        enabled_value="1",
        default_value="0",
        round_id="R17",
        lane="R17_CORE",
        track="A",
        description="MTP multi-round chained decode dispatch",
    ),
    FlagSpec(
        arm_id="mtp-tail-relay",
        env_var="STRATA_MTP_TAIL_RELAY",
        enabled_value="1",
        default_value="0",
        round_id="R18",
        lane="R18_CORE",
        track="A",
        description="MTP tail relay overlapping verify & draft",
    ),
    FlagSpec(
        arm_id="r19-adaptive-spec-depth",
        env_var="STRATA_R19_ADAPTIVE_SPEC_DEPTH",
        enabled_value="1",
        default_value="0",
        round_id="R19",
        lane="R19_CORE",
        track="A",
        description="Adaptive speculative depth controller (exact verification)",
    ),
    FlagSpec(
        arm_id="r19-kv-int8-zero-spill",
        env_var="STRATA_KV_INT8_ZERO_SPILL",
        enabled_value="1",
        default_value="0",
        round_id="R19",
        lane="R19_CORE",
        track="B",
        description="INT8 KV cache zero-spill mode (PR #9012)",
    ),
    # --- R20 Opt-In Flags ---
    FlagSpec(
        arm_id="r20-gdn-compact-q8",
        env_var="STRATA_R20_GDN_COMPACT_Q8",
        enabled_value="1",
        default_value="0",
        round_id="R20",
        lane="R20_L01",
        track="A",
        description="GDN 30L compact Q8_0 static weight slab (-300.53 MB/tok T1)",
        exact_q8=True,
        conflicts_with=("hc-lossy-q8",),
    ),
    FlagSpec(
        arm_id="r20-q6-head-prune",
        env_var="STRATA_R20_Q6_HEAD_PRUNE",
        enabled_value="1",
        default_value="0",
        round_id="R20",
        lane="R20_L02",
        track="A",
        description="Q6_K output head exact Cauchy-Schwarz norm pruner",
    ),
    FlagSpec(
        arm_id="r20-moe-cross-row-dma",
        env_var="STRATA_R20_MOE_CROSS_ROW_DMA",
        enabled_value="1",
        default_value="0",
        round_id="R20",
        lane="R20_L03",
        track="A",
        description="Cross-row MoE expert dedup & async DMA",
    ),
    FlagSpec(
        arm_id="r20-moe-shared-fusion",
        env_var="STRATA_R20_MOE_SHARED_FUSION",
        enabled_value="1",
        default_value="0",
        round_id="R20",
        lane="R20_L04",
        track="A",
        description="MoE shared + routed combine epilogue fusion (-80 launches/tok)",
    ),
    FlagSpec(
        arm_id="r20-prefill-decode-arena",
        env_var="STRATA_R20_ARENA_PLANNER",
        enabled_value="1",
        default_value="0",
        round_id="R20",
        lane="R20_L05",
        track="A",
        description="Prefill vs decode VRAM residency arena planner",
    ),
    FlagSpec(
        arm_id="r20-spec-tree-codesign",
        env_var="STRATA_R20_SPEC_TREE_CODESIGN",
        enabled_value="1",
        default_value="0",
        round_id="R20",
        lane="R20_L06",
        track="B",
        description="Adaptive speculative horizon & cutoff co-design",
    ),
    FlagSpec(
        arm_id="r20-qsa-kv-hot-window",
        env_var="STRATA_R20_QSA_KV_HOT_WINDOW",
        enabled_value="1",
        default_value="0",
        round_id="R20",
        lane="R20_L07",
        track="B",
        description="Long-context QSA 2-tier INT8 KV hot window",
    ),
    FlagSpec(
        arm_id="r20-fa-w32-fused",
        env_var="STRATA_R20_FA_W32_FUSED",
        enabled_value="1",
        default_value="0",
        round_id="R20",
        lane="R20_FA",
        track="A",
        description="RDNA3 Wave32 fused flash-attention decode path",
    ),
    # --- R21 Opt-In Flags ---
    FlagSpec(
        arm_id="r21-gdn-state-vgpr-fuse",
        env_var="STRATA_R21_GDN_STATE_VGPR_FUSE",
        enabled_value="1",
        default_value="0",
        round_id="R21",
        lane="R21_L01",
        track="A",
        description="GDN state in-place Wave32 VGPR + Conv1D fusion",
    ),
    FlagSpec(
        arm_id="r21-qsa-qknorm-rope-fuse",
        env_var="STRATA_R21_QSA_QKNORM_ROPE_FUSE",
        enabled_value="1",
        default_value="0",
        round_id="R21",
        lane="R21_L02",
        track="A",
        description="QSA QK-Norm + RoPE fused Wave32 kernel",
    ),
    FlagSpec(
        arm_id="r21-router-w32-top8",
        env_var="STRATA_R21_ROUTER_W32_TOP8",
        enabled_value="1",
        default_value="0",
        round_id="R21",
        lane="R21_L03",
        track="A",
        description="Wave32 warp-local Top-8 MoE router",
    ),
    FlagSpec(
        arm_id="r21-shared-q8-act-reuse",
        env_var="STRATA_R21_SHARED_Q8_ACT_REUSE",
        enabled_value="1",
        default_value="0",
        round_id="R21",
        lane="R21_L04",
        track="A",
        description="Shared Q8 activation reuse across MoE/HC projections",
        exact_q8=True,
        conflicts_with=("hc-lossy-q8",),
    ),
    FlagSpec(
        arm_id="r21-mtp-draft-head-prune",
        env_var="STRATA_R21_MTP_DRAFT_HEAD_PRUNE",
        enabled_value="1",
        default_value="0",
        round_id="R21",
        lane="R21_L05",
        track="A",
        description="MTP draft head exact norm pruning",
    ),
    FlagSpec(
        arm_id="r21-prefill-prefix-elision",
        env_var="STRATA_R21_PREFILL_PREFIX_ELISION",
        enabled_value="1",
        default_value="0",
        round_id="R21",
        lane="R21_L06",
        track="A",
        description="Prefill causal prefix tile elision for 8K+ WMMA",
    ),
    FlagSpec(
        arm_id="r21-ple-window-dedup",
        env_var="STRATA_R21_PLE_WINDOW_DEDUP",
        enabled_value="1",
        default_value="0",
        round_id="R21",
        lane="R21_L07",
        track="B",
        description="PLE sliding-window expert deduplication",
    ),
    FlagSpec(
        arm_id="r21-hip-graph-supernode",
        env_var="STRATA_R21_HIP_GRAPH_SUPERNODE",
        enabled_value="1",
        default_value="0",
        round_id="R21",
        lane="R21_L08",
        track="A",
        description="Linux HIP Graph supernode launch compaction (-140 launches/tok)",
    ),
    FlagSpec(
        arm_id="r21-residual-delta-gate",
        env_var="STRATA_R21_RESIDUAL_DELTA_GATE",
        enabled_value="1",
        default_value="0",
        round_id="R21",
        lane="R21_L09",
        track="B",
        description="Residual delta gating for cold MoE paths",
    ),
    # --- R22 Opt-In Flags ---
    FlagSpec(
        arm_id="r22-gdn-mfma-recurrence",
        env_var="STRATA_R22_GDN_MFMA_RECURRENCE",
        enabled_value="1",
        default_value="0",
        round_id="R22",
        lane="R22_L01",
        track="A",
        description="RDNA3 WMMA-tiled GDN recurrence state update",
    ),
    FlagSpec(
        arm_id="r22-qsa-w32-splitk-kv",
        env_var="STRATA_R22_QSA_W32_SPLITK_KV",
        enabled_value="1",
        default_value="0",
        round_id="R22",
        lane="R22_L02",
        track="A",
        description="Wave32 Split-K QSA KV decode with deterministic reduction",
    ),
    FlagSpec(
        arm_id="r22-moe-persistent-dispatch",
        env_var="STRATA_R22_MOE_PERSISTENT_DISPATCH",
        enabled_value="1",
        default_value="0",
        round_id="R22",
        lane="R22_L03",
        track="A",
        description="Persistent workgroup MoE expert dispatch on 60 CUs",
    ),
    FlagSpec(
        arm_id="r22-shared-expert-q8-pack",
        env_var="STRATA_R22_SHARED_EXPERT_Q8_PACK",
        enabled_value="1",
        default_value="0",
        round_id="R22",
        lane="R22_L04",
        track="A",
        description="Shared expert 40L packed exact Q8_0 slab",
        exact_q8=True,
        conflicts_with=("hc-lossy-q8",),
    ),
    FlagSpec(
        arm_id="r22-mtp-spec-fused-verify",
        env_var="STRATA_R22_MTP_SPEC_FUSED_VERIFY",
        enabled_value="1",
        default_value="0",
        round_id="R22",
        lane="R22_L05",
        track="A",
        description="Fused MTP speculative token verification & commit",
    ),
    FlagSpec(
        arm_id="r22-mall-pin-hot-slabs",
        env_var="STRATA_R22_MALL_PIN_HOT_SLABS",
        enabled_value="1",
        default_value="0",
        round_id="R22",
        lane="R22_L06",
        track="A",
        description="64 MiB MALL residency pinning for hot expert slabs",
    ),
    FlagSpec(
        arm_id="r22-hip-graph-decode-loop",
        env_var="STRATA_R22_HIP_GRAPH_DECODE_LOOP",
        enabled_value="1",
        default_value="0",
        round_id="R22",
        lane="R22_L07",
        track="A",
        description="Multi-step HIP Graph decode loop capture on ROCm 10.2",
    ),
    FlagSpec(
        arm_id="r22-adaptive-kv-prune",
        env_var="STRATA_R22_ADAPTIVE_KV_PRUNE",
        enabled_value="1",
        default_value="0",
        round_id="R22",
        lane="R22_L08",
        track="B",
        description="Adaptive long-context KV eviction (Track B bounded KLD)",
    ),
    FlagSpec(
        arm_id="r22-prefill-wmma-stage",
        env_var="STRATA_R22_PREFILL_WMMA_STAGE",
        enabled_value="1",
        default_value="0",
        round_id="R22",
        lane="R22_L10",
        track="A",
        description="Double-buffered WMMA prefill staging for gfx1101",
    ),
)

CATALOG_BY_ARM: Dict[str, FlagSpec] = {f.arm_id: f for f in FLAG_CATALOG}
CATALOG_BY_ENV: Dict[str, FlagSpec] = {f.env_var: f for f in FLAG_CATALOG}


def get_suite_arms(suite_name: str) -> List[FlagSpec]:
    """Return a list of FlagSpecs belonging to a named suite."""
    key = suite_name.strip().lower()
    if key == "r20-track-a":
        return [f for f in FLAG_CATALOG if f.round_id == "R20" and f.track == "A"]
    if key == "r21-track-a":
        return [f for f in FLAG_CATALOG if f.round_id == "R21" and f.track == "A"]
    if key == "r22-track-a":
        return [f for f in FLAG_CATALOG if f.round_id == "R22" and f.track == "A"]
    if key == "r20-r21-r22-track-a" or key == "all-track-a":
        return [
            f
            for f in FLAG_CATALOG
            if f.round_id in ("R20", "R21", "R22") and f.track == "A"
        ]
    if key == "all-track-b":
        return [
            f
            for f in FLAG_CATALOG
            if f.round_id in ("R20", "R21", "R22") and f.track == "B"
        ]
    if key == "all-r20-r21-r22":
        return [f for f in FLAG_CATALOG if f.round_id in ("R20", "R21", "R22")]
    raise ValueError(f"Unknown suite: {suite_name!r}")


@dataclass(frozen=True)
class GateConfig:
    """Configuration for pre-flight, post-flight, and statistical promotion gates."""

    mode: str = "headless"  # "headless" (15872 MiB) or "display" (15360 MiB)
    track: str = "A"  # "A" (strict Delta-KLD == 0.0) or "B" (configurable tolerance)
    kld_tolerance: float = 0.0
    min_needle_score: Optional[float] = None
    max_wall_round_gap: float = 0.05
    promote_min_pct: float = 2.0
    reject_max_pct: float = -1.0
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 20261216
    ci_level: float = 0.95
    require_b_dispatch_receipt: bool = False
    strip_forbidden_env: bool = True

    @property
    def safe_cap_mib(self) -> int:
        if self.mode not in MODE_SAFE_CAPS:
            raise ValueError(
                f"Invalid mode {self.mode!r}; expected one of {sorted(MODE_SAFE_CAPS)}"
            )
        return MODE_SAFE_CAPS[self.mode]


@dataclass(frozen=True)
class ArmConfig:
    """Defines a candidate benchmark arm (env overrides over baseline A)."""

    name: str
    env_overrides: Dict[str, str]
    track: str = "A"
    flag_ids: Tuple[str, ...] = ()
    baseline_env_overrides: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ScheduledTrial:
    """Single scheduled slot in an interleaved A-B-B-A trial sequence."""

    trial_index: int
    block_index: int
    slot_in_block: int  # 0=A, 1=B, 2=B, 3=A
    pair_index: int
    arm: str  # "A" or "B"
    run_id: str
    is_warmup: bool = False


@dataclass
class TrialMetrics:
    """Measured telemetry from a single benchmark trial execution."""

    run_id: str
    arm: str
    trial_index: int
    block_index: int
    slot_in_block: int
    pair_index: int
    decode_tok_s: float
    peak_vram_mib: float
    ssd_spill_bytes: int = 0
    swap_bytes: int = 0
    delta_kld: float = 0.0
    decode_wall_ms: Optional[float] = None
    round_sum_ms: Optional[float] = None
    expert_cache_slots: Optional[int] = None
    b_only_dispatch_receipts: Optional[int] = None
    prompt_sha256: Optional[str] = None
    output_sha256: Optional[str] = None
    needle_score: Optional[float] = None
    gpu_temp_c: Optional[float] = None
    sclk_mhz: Optional[float] = None
    mclk_mhz: Optional[float] = None
    exit_code: int = 0
    elapsed_wall_s: float = 0.0
    env_applied: Dict[str, str] = field(default_factory=dict)
    raw_stdout_excerpt: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class GateViolation:
    """Structured pre-flight or post-flight gate violation."""

    stage: str  # "PRE_FLIGHT" or "POST_FLIGHT"
    code: str
    message: str
    run_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "stage": self.stage,
            "code": self.code,
            "message": self.message,
        }
        if self.run_id is not None:
            d["run_id"] = self.run_id
        return d


@dataclass
class PairedStats:
    """Paired statistical summary for an ABBA run."""

    num_blocks: int
    num_pairs: int
    baseline_mean_tok_s: float
    baseline_median_tok_s: float
    candidate_mean_tok_s: float
    candidate_median_tok_s: float
    paired_deltas_tok_s: List[float]
    paired_deltas_pct: List[float]
    block_deltas_tok_s: List[float]
    block_deltas_pct: List[float]
    paired_mean_delta_tok_s: float
    paired_median_delta_tok_s: float
    paired_mean_pct: float
    paired_median_pct: float
    block_mean_pct: float
    block_median_pct: float
    geomean_ratio: float
    wins: int
    losses: int
    ties: int
    sign_consistency: float
    ci95_low_pct: float
    ci95_high_pct: float
    ci95_low_tok_s: float
    ci95_high_tok_s: float
    linear_drift_tok_s_per_trial: float
    bootstrap_resamples: int
    bootstrap_seed: int

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def build_abba_schedule(repeats: int, warmup_per_arm: int = 0) -> List[ScheduledTrial]:
    """Generate an interleaved A-B-B-A trial schedule.

    Each repeat produces one 4-trial block: [A, B, B, A] = 2 pairs:
      - Pair 2*b + 0: slot 0 (A) vs slot 1 (B)
      - Pair 2*b + 1: slot 3 (A) vs slot 2 (B)

    In every block, A occupies slots {0, 3} (mean position 1.5) and B occupies
    slots {1, 2} (mean position 1.5), cancelling linear thermal/clock drift.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if warmup_per_arm < 0:
        raise ValueError(f"warmup_per_arm must be >= 0, got {warmup_per_arm}")

    schedule: List[ScheduledTrial] = []
    trial_idx = 0

    for w in range(warmup_per_arm):
        for arm in ("A", "B"):
            schedule.append(
                ScheduledTrial(
                    trial_index=trial_idx,
                    block_index=-1,
                    slot_in_block=-1,
                    pair_index=-1,
                    arm=arm,
                    run_id=f"WARMUP_{w}_{arm}",
                    is_warmup=True,
                )
            )
            trial_idx += 1

    pattern = (("A", 0), ("B", 0), ("B", 1), ("A", 1))
    for block_idx in range(repeats):
        for slot_idx, (arm, pair_offset) in enumerate(pattern):
            pair_idx = block_idx * 2 + pair_offset
            schedule.append(
                ScheduledTrial(
                    trial_index=trial_idx,
                    block_index=block_idx,
                    slot_in_block=slot_idx,
                    pair_index=pair_idx,
                    arm=arm,
                    run_id=f"B{block_idx}_S{slot_idx}_{arm}",
                    is_warmup=False,
                )
            )
            trial_idx += 1

    return schedule


def prepare_trial_env(
    base_env: Mapping[str, str],
    arm_cfg: ArmConfig,
    trial_arm: str,
    gate_cfg: GateConfig,
) -> Dict[str, str]:
    """Construct the exact sanitized environment for a single A or B trial."""
    env = dict(base_env)
    if gate_cfg.strip_forbidden_env:
        for forbidden in FORBIDDEN_ENV_VARS:
            env.pop(forbidden, None)

    # Always enforce STRATA_HIP_SAFE_CAP_MIB for the active mode.
    env["STRATA_HIP_SAFE_CAP_MIB"] = str(gate_cfg.safe_cap_mib)

    # Reset all candidate override keys to their catalog defaults (or "0") on Arm A
    # so ambient shell state can never contaminate the baseline.
    for key in arm_cfg.env_overrides:
        spec = CATALOG_BY_ENV.get(key)
        env[key] = spec.default_value if spec is not None else "0"

    # Apply any explicit baseline overrides.
    for key, val in arm_cfg.baseline_env_overrides.items():
        env[key] = str(val)

    if trial_arm == "B":
        for key, val in arm_cfg.env_overrides.items():
            env[key] = str(val)

    return env


def run_preflight_gates(
    arm_cfg: ArmConfig,
    gate_cfg: GateConfig,
    repeats: int,
    base_env: Mapping[str, str],
) -> List[GateViolation]:
    """Validate all pre-flight invariants before launching any trials."""
    violations: List[GateViolation] = []

    if gate_cfg.mode not in MODE_SAFE_CAPS:
        violations.append(
            GateViolation(
                stage="PRE_FLIGHT",
                code="INVALID_MODE",
                message=f"Unsupported mode {gate_cfg.mode!r}; expected 'headless' or 'display'.",
            )
        )
        return violations

    expected_cap = gate_cfg.safe_cap_mib
    if repeats < 1:
        violations.append(
            GateViolation(
                stage="PRE_FLIGHT",
                code="INVALID_REPEATS",
                message=f"repeats must be >= 1, got {repeats}.",
            )
        )

    # Check if caller explicitly overrode STRATA_HIP_SAFE_CAP_MIB in arm overrides or base_env
    for source_name, mapping in (
        ("arm_env_overrides", arm_cfg.env_overrides),
        ("baseline_env_overrides", arm_cfg.baseline_env_overrides),
    ):
        if "STRATA_HIP_SAFE_CAP_MIB" in mapping:
            try:
                val = int(mapping["STRATA_HIP_SAFE_CAP_MIB"])
            except ValueError:
                violations.append(
                    GateViolation(
                        stage="PRE_FLIGHT",
                        code="INVALID_SAFE_CAP_MIB",
                        message=f"{source_name} sets non-integer STRATA_HIP_SAFE_CAP_MIB={mapping['STRATA_HIP_SAFE_CAP_MIB']!r}.",
                    )
                )
            else:
                if val != expected_cap:
                    violations.append(
                        GateViolation(
                            stage="PRE_FLIGHT",
                            code="SAFE_CAP_MISMATCH",
                            message=(
                                f"{source_name} sets STRATA_HIP_SAFE_CAP_MIB={val}, "
                                f"which violates {gate_cfg.mode} cap {expected_cap} MiB."
                            ),
                        )
                    )

    if "STRATA_HIP_SAFE_CAP_MIB" in base_env:
        raw_cap = base_env["STRATA_HIP_SAFE_CAP_MIB"].strip()
        if raw_cap:
            try:
                env_cap = int(raw_cap)
            except ValueError:
                violations.append(
                    GateViolation(
                        stage="PRE_FLIGHT",
                        code="INVALID_SAFE_CAP_MIB",
                        message=f"Ambient STRATA_HIP_SAFE_CAP_MIB={raw_cap!r} is not an integer.",
                    )
                )
            else:
                if env_cap > expected_cap:
                    violations.append(
                        GateViolation(
                            stage="PRE_FLIGHT",
                            code="SAFE_CAP_EXCEEDS_MODE_LIMIT",
                            message=(
                                f"Ambient STRATA_HIP_SAFE_CAP_MIB={env_cap} exceeds "
                                f"{gate_cfg.mode} limit {expected_cap} MiB."
                            ),
                        )
                    )

    # Check forbidden env vars in arm overrides (always rejected) or base_env (if not stripped)
    for forbidden in FORBIDDEN_ENV_VARS:
        if forbidden in arm_cfg.env_overrides or forbidden in arm_cfg.baseline_env_overrides:
            violations.append(
                GateViolation(
                    stage="PRE_FLIGHT",
                    code="FORBIDDEN_ENV_VAR",
                    message=f"Forbidden env var {forbidden} must never be set in arm configuration.",
                )
            )
        elif not gate_cfg.strip_forbidden_env and forbidden in base_env:
            violations.append(
                GateViolation(
                    stage="PRE_FLIGHT",
                    code="FORBIDDEN_ENV_VAR",
                    message=f"Forbidden env var {forbidden} is present in ambient environment.",
                )
            )

    # Track A KLD tolerance must be strictly 0.0
    track = gate_cfg.track.upper()
    if track not in ("A", "B"):
        violations.append(
            GateViolation(
                stage="PRE_FLIGHT",
                code="INVALID_TRACK",
                message=f"Track must be 'A' or 'B', got {gate_cfg.track!r}.",
            )
        )
    elif track == "A" and gate_cfg.kld_tolerance != 0.0:
        violations.append(
            GateViolation(
                stage="PRE_FLIGHT",
                code="TRACK_A_NONZERO_KLD_TOLERANCE",
                message=f"Track A requires kld_tolerance == 0.0, got {gate_cfg.kld_tolerance}.",
            )
        )
    elif gate_cfg.kld_tolerance < 0.0:
        violations.append(
            GateViolation(
                stage="PRE_FLIGHT",
                code="NEGATIVE_KLD_TOLERANCE",
                message=f"kld_tolerance must be >= 0.0, got {gate_cfg.kld_tolerance}.",
            )
        )

    # Active flag conflict & Track A isolation checks
    active_specs: List[FlagSpec] = []
    for env_key, env_val in arm_cfg.env_overrides.items():
        spec = CATALOG_BY_ENV.get(env_key)
        if spec is not None and str(env_val) != spec.default_value:
            active_specs.append(spec)

    if track == "A":
        for spec in active_specs:
            if spec.track != "A":
                violations.append(
                    GateViolation(
                        stage="PRE_FLIGHT",
                        code="TRACK_A_ISOLATION_VIOLATION",
                        message=(
                            f"Track B flag {spec.env_var} ({spec.arm_id}) cannot run under Track A."
                        ),
                    )
                )

    has_lossy_q8 = any(s.lossy_q8 for s in active_specs) or (
        arm_cfg.env_overrides.get("STRATA_HC_Q8") == "1"
    )
    exact_q8_specs = [s for s in active_specs if s.exact_q8]
    if has_lossy_q8 and exact_q8_specs:
        names = ", ".join(s.env_var for s in exact_q8_specs)
        violations.append(
            GateViolation(
                stage="PRE_FLIGHT",
                code="MUTUAL_EXCLUSION_VIOLATION",
                message=f"Lossy STRATA_HC_Q8=1 cannot be stacked with exact Q8 flags: {names}.",
            )
        )

    active_arm_ids = {s.arm_id for s in active_specs}
    for spec in active_specs:
        for conflict in spec.conflicts_with:
            if conflict in active_arm_ids and not (has_lossy_q8 and exact_q8_specs):
                violations.append(
                    GateViolation(
                        stage="PRE_FLIGHT",
                        code="MUTUAL_EXCLUSION_VIOLATION",
                        message=f"Flag {spec.arm_id} conflicts with {conflict}.",
                    )
                )

    if not arm_cfg.env_overrides:
        violations.append(
            GateViolation(
                stage="PRE_FLIGHT",
                code="EMPTY_CANDIDATE_OVERRIDES",
                message="Candidate arm must define at least one environment flag override.",
            )
        )

    return violations


def run_postflight_gates(
    trials: Sequence[TrialMetrics],
    gate_cfg: GateConfig,
    repeats: int,
) -> List[GateViolation]:
    """Validate all post-flight invariants across the completed ABBA trials."""
    violations: List[GateViolation] = []
    expected_count = repeats * 4
    if len(trials) != expected_count:
        violations.append(
            GateViolation(
                stage="POST_FLIGHT",
                code="INCOMPLETE_ABBA_TRIALS",
                message=f"Expected {expected_count} ABBA trials, got {len(trials)}.",
            )
        )

    # Verify exact ABBA ordering
    expected_pattern = ("A", "B", "B", "A")
    for idx, t in enumerate(trials):
        expected_arm = expected_pattern[idx % 4]
        if t.arm != expected_arm:
            violations.append(
                GateViolation(
                    stage="POST_FLIGHT",
                    code="ABBA_ORDER_MISMATCH",
                    message=f"Trial {idx} ({t.run_id}) has arm {t.arm!r}, expected {expected_arm!r}.",
                    run_id=t.run_id,
                )
            )

    safe_cap = gate_cfg.safe_cap_mib
    track = gate_cfg.track.upper()

    expert_slots_seen: set[int] = set()
    prompt_hashes_seen: set[str] = set()
    baseline_output_hashes: set[str] = set()
    candidate_output_hashes: set[str] = set()

    for t in trials:
        if t.exit_code != 0:
            violations.append(
                GateViolation(
                    stage="POST_FLIGHT",
                    code="TRIAL_NONZERO_EXIT",
                    message=f"Trial exited with code {t.exit_code}.",
                    run_id=t.run_id,
                )
            )
        if not math.isfinite(t.decode_tok_s) or t.decode_tok_s <= 0.0:
            violations.append(
                GateViolation(
                    stage="POST_FLIGHT",
                    code="INVALID_THROUGHPUT",
                    message=f"Invalid decode_tok_s={t.decode_tok_s}.",
                    run_id=t.run_id,
                )
            )

        # VRAM safe cap check
        if not math.isfinite(t.peak_vram_mib) or t.peak_vram_mib > float(safe_cap):
            violations.append(
                GateViolation(
                    stage="POST_FLIGHT",
                    code="VRAM_CAP_EXCEEDED",
                    message=(
                        f"Peak VRAM {t.peak_vram_mib:.1f} MiB exceeds "
                        f"{gate_cfg.mode} cap {safe_cap} MiB."
                    ),
                    run_id=t.run_id,
                )
            )

        # 0-SSD spill & 0-swap check
        if t.ssd_spill_bytes != 0:
            violations.append(
                GateViolation(
                    stage="POST_FLIGHT",
                    code="SSD_SPILL_DETECTED",
                    message=f"Unintended SSD spill detected: {t.ssd_spill_bytes} bytes (must be 0).",
                    run_id=t.run_id,
                )
            )
        if t.swap_bytes != 0:
            violations.append(
                GateViolation(
                    stage="POST_FLIGHT",
                    code="SWAP_DETECTED",
                    message=f"Swap activity detected: {t.swap_bytes} bytes (must be 0).",
                    run_id=t.run_id,
                )
            )

        # Delta-KLD gate
        if not math.isfinite(t.delta_kld) or t.delta_kld < 0.0:
            violations.append(
                GateViolation(
                    stage="POST_FLIGHT",
                    code="INVALID_DELTA_KLD",
                    message=f"Invalid delta_kld={t.delta_kld}.",
                    run_id=t.run_id,
                )
            )
        elif track == "A" and t.delta_kld != 0.0:
            violations.append(
                GateViolation(
                    stage="POST_FLIGHT",
                    code="KLD_DRIFT_TRACK_A",
                    message=f"Track A requires Delta-KLD == 0.0, got {t.delta_kld:.6g}.",
                    run_id=t.run_id,
                )
            )
        elif track == "B" and t.delta_kld > gate_cfg.kld_tolerance:
            violations.append(
                GateViolation(
                    stage="POST_FLIGHT",
                    code="KLD_DRIFT_TRACK_B",
                    message=(
                        f"Track B Delta-KLD {t.delta_kld:.6g} exceeds tolerance "
                        f"{gate_cfg.kld_tolerance:.6g}."
                    ),
                    run_id=t.run_id,
                )
            )

        # Optional needle score check (Track B)
        if gate_cfg.min_needle_score is not None and t.needle_score is not None:
            if t.needle_score < gate_cfg.min_needle_score:
                violations.append(
                    GateViolation(
                        stage="POST_FLIGHT",
                        code="NEEDLE_BELOW_THRESHOLD",
                        message=(
                            f"Needle score {t.needle_score:.4f} < minimum "
                            f"{gate_cfg.min_needle_score:.4f}."
                        ),
                        run_id=t.run_id,
                    )
                )

        # Wall vs round-sum gap check
        if (
            t.decode_wall_ms is not None
            and t.round_sum_ms is not None
            and t.decode_wall_ms > 0.0
        ):
            gap = abs(t.decode_wall_ms - t.round_sum_ms) / t.decode_wall_ms
            if gap > gate_cfg.max_wall_round_gap:
                violations.append(
                    GateViolation(
                        stage="POST_FLIGHT",
                        code="WALL_ROUND_GAP_EXCEEDED",
                        message=(
                            f"Wall-vs-round gap {gap * 100:.2f}% exceeds "
                            f"{gate_cfg.max_wall_round_gap * 100:.2f}%."
                        ),
                        run_id=t.run_id,
                    )
                )

        # Optional B-only dispatch receipt check
        if gate_cfg.require_b_dispatch_receipt or t.b_only_dispatch_receipts is not None:
            if t.b_only_dispatch_receipts is None:
                violations.append(
                    GateViolation(
                        stage="POST_FLIGHT",
                        code="MISSING_DISPATCH_RECEIPT",
                        message="Missing b_only_dispatch_receipts telemetry.",
                        run_id=t.run_id,
                    )
                )
            elif t.arm == "A" and t.b_only_dispatch_receipts != 0:
                violations.append(
                    GateViolation(
                        stage="POST_FLIGHT",
                        code="CONTAMINATED_BASELINE_RECEIPT",
                        message=(
                            f"Baseline arm A recorded {t.b_only_dispatch_receipts} "
                            "B-only dispatch receipts."
                        ),
                        run_id=t.run_id,
                    )
                )
            elif t.arm == "B" and t.b_only_dispatch_receipts <= 0:
                violations.append(
                    GateViolation(
                        stage="POST_FLIGHT",
                        code="INACTIVE_CANDIDATE_FLAG",
                        message="Candidate arm B recorded 0 B-only dispatch receipts.",
                        run_id=t.run_id,
                    )
                )

        if t.expert_cache_slots is not None:
            expert_slots_seen.add(t.expert_cache_slots)
        if t.prompt_sha256 is not None:
            prompt_hashes_seen.add(t.prompt_sha256)
        if t.output_sha256 is not None:
            if t.arm == "A":
                baseline_output_hashes.add(t.output_sha256)
            else:
                candidate_output_hashes.add(t.output_sha256)

    if len(expert_slots_seen) > 1:
        violations.append(
            GateViolation(
                stage="POST_FLIGHT",
                code="EXPERT_CACHE_SLOT_MISMATCH",
                message=f"Mismatched expert_cache_slots across trials: {sorted(expert_slots_seen)}.",
            )
        )
    if len(prompt_hashes_seen) > 1:
        violations.append(
            GateViolation(
                stage="POST_FLIGHT",
                code="PROMPT_TOKEN_MISMATCH",
                message="Prompt token hash differed across trials.",
            )
        )
    if track == "A" and baseline_output_hashes and candidate_output_hashes:
        if baseline_output_hashes != candidate_output_hashes:
            violations.append(
                GateViolation(
                    stage="POST_FLIGHT",
                    code="OUTPUT_TOKEN_MISMATCH_TRACK_A",
                    message="Track A output token hash differed between baseline A and candidate B.",
                )
            )

    return violations


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile on a pre-sorted non-empty sequence."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def deterministic_bootstrap_ci(
    samples: Sequence[float],
    *,
    resamples: int = 2000,
    seed: int = 20261216,
    ci_level: float = 0.95,
    stat_fn: Callable[[Sequence[float]], float] = statistics.mean,
) -> Tuple[float, float]:
    """Compute a deterministic percentile bootstrap CI using stdlib random.Random."""
    return _bootstrap_intervals((samples,), resamples=resamples, seed=seed,
                                ci_level=ci_level, stat_fn=stat_fn)[0]


def _bootstrap_intervals(series, *, resamples, seed, ci_level, stat_fn=statistics.mean):
    """Reuse each seeded resample across metrics without changing their intervals."""
    n = len(series[0])
    if any(len(samples) != n for samples in series):
        raise ValueError("bootstrap metrics must share paired sample indices")
    if n < 2:
        return tuple((float(samples[0]),) * 2 if n else (0.0, 0.0)
                     for samples in series)
    rng = random.Random(seed)
    draws = [[] for _ in series]
    for _ in range(max(1, resamples)):
        indices = [rng.randrange(n) for _ in range(n)]
        for samples, stats in zip(series, draws, strict=True):
            stats.append(float(stat_fn([samples[i] for i in indices])))
    alpha = max(0.0, min(1.0, 1.0 - ci_level)) / 2.0
    for stats in draws:
        stats.sort()
    return tuple((_percentile(stats, alpha), _percentile(stats, 1.0 - alpha)) for stats in draws)


def _estimate_linear_drift_slope(trials: Sequence[TrialMetrics]) -> float:
    """Estimate linear throughput drift (tok/s per trial) from Arm A trials alone."""
    a_points = [(float(t.trial_index), float(t.decode_tok_s)) for t in trials if t.arm == "A"]
    if len(a_points) < 2:
        return 0.0
    mean_x = sum(x for x, _ in a_points) / len(a_points)
    mean_y = sum(y for _, y in a_points) / len(a_points)
    denom = sum((x - mean_x) ** 2 for x, _ in a_points)
    if denom == 0.0:
        return 0.0
    numer = sum((x - mean_x) * (y - mean_y) for x, y in a_points)
    return numer / denom


def compute_paired_stats(
    trials: Sequence[TrialMetrics],
    gate_cfg: GateConfig,
) -> PairedStats:
    """Compute pair-level and drift-cancelled block-level statistics + bootstrap 95% CI."""
    by_pair: Dict[int, Dict[str, TrialMetrics]] = {}
    by_block: Dict[int, Dict[str, List[TrialMetrics]]] = {}
    a_vals: List[float] = []
    b_vals: List[float] = []

    for t in trials:
        if t.arm == "A":
            a_vals.append(t.decode_tok_s)
        elif t.arm == "B":
            b_vals.append(t.decode_tok_s)
        by_pair.setdefault(t.pair_index, {})[t.arm] = t
        by_block.setdefault(t.block_index, {"A": [], "B": []})[t.arm].append(t)

    paired_deltas_tok_s: List[float] = []
    paired_deltas_pct: List[float] = []
    ratios: List[float] = []
    wins = 0
    losses = 0
    ties = 0

    for pair_idx in sorted(by_pair):
        pair = by_pair[pair_idx]
        if "A" not in pair or "B" not in pair:
            continue
        a_tps = pair["A"].decode_tok_s
        b_tps = pair["B"].decode_tok_s
        if a_tps <= 0.0 or b_tps <= 0.0:
            continue
        delta_tok_s = b_tps - a_tps
        ratio = b_tps / a_tps
        delta_pct = (ratio - 1.0) * 100.0
        paired_deltas_tok_s.append(delta_tok_s)
        paired_deltas_pct.append(delta_pct)
        ratios.append(ratio)
        if delta_tok_s > 0.0:
            wins += 1
        elif delta_tok_s < 0.0:
            losses += 1
        else:
            ties += 1

    # Block-level drift-cancelled deltas: mean(B1, B2) vs mean(A1, A2) per ABBA block
    block_deltas_tok_s: List[float] = []
    block_deltas_pct: List[float] = []
    for blk_idx in sorted(by_block):
        blk = by_block[blk_idx]
        if len(blk["A"]) == 2 and len(blk["B"]) == 2:
            a_blk = (blk["A"][0].decode_tok_s + blk["A"][1].decode_tok_s) / 2.0
            b_blk = (blk["B"][0].decode_tok_s + blk["B"][1].decode_tok_s) / 2.0
            if a_blk > 0.0:
                block_deltas_tok_s.append(b_blk - a_blk)
                block_deltas_pct.append(((b_blk / a_blk) - 1.0) * 100.0)

    num_pairs = len(paired_deltas_pct)
    if num_pairs == 0:
        return PairedStats(
            num_blocks=len(block_deltas_pct),
            num_pairs=0,
            baseline_mean_tok_s=0.0,
            baseline_median_tok_s=0.0,
            candidate_mean_tok_s=0.0,
            candidate_median_tok_s=0.0,
            paired_deltas_tok_s=[],
            paired_deltas_pct=[],
            block_deltas_tok_s=[],
            block_deltas_pct=[],
            paired_mean_delta_tok_s=0.0,
            paired_median_delta_tok_s=0.0,
            paired_mean_pct=0.0,
            paired_median_pct=0.0,
            block_mean_pct=0.0,
            block_median_pct=0.0,
            geomean_ratio=1.0,
            wins=0,
            losses=0,
            ties=0,
            sign_consistency=0.0,
            ci95_low_pct=0.0,
            ci95_high_pct=0.0,
            ci95_low_tok_s=0.0,
            ci95_high_tok_s=0.0,
            linear_drift_tok_s_per_trial=0.0,
            bootstrap_resamples=gate_cfg.bootstrap_resamples,
            bootstrap_seed=gate_cfg.bootstrap_seed,
        )

    geomean_ratio = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    (ci_low_pct, ci_high_pct), (ci_low_tok, ci_high_tok) = _bootstrap_intervals(
        (paired_deltas_pct, paired_deltas_tok_s),
        resamples=gate_cfg.bootstrap_resamples,
        seed=gate_cfg.bootstrap_seed,
        ci_level=gate_cfg.ci_level,
    )


    return PairedStats(
        num_blocks=len(block_deltas_pct),
        num_pairs=num_pairs,
        baseline_mean_tok_s=statistics.mean(a_vals),
        baseline_median_tok_s=statistics.median(a_vals),
        candidate_mean_tok_s=statistics.mean(b_vals),
        candidate_median_tok_s=statistics.median(b_vals),
        paired_deltas_tok_s=[round(x, 6) for x in paired_deltas_tok_s],
        paired_deltas_pct=[round(x, 6) for x in paired_deltas_pct],
        block_deltas_tok_s=[round(x, 6) for x in block_deltas_tok_s],
        block_deltas_pct=[round(x, 6) for x in block_deltas_pct],
        paired_mean_delta_tok_s=statistics.mean(paired_deltas_tok_s),
        paired_median_delta_tok_s=statistics.median(paired_deltas_tok_s),
        paired_mean_pct=statistics.mean(paired_deltas_pct),
        paired_median_pct=statistics.median(paired_deltas_pct),
        block_mean_pct=statistics.mean(block_deltas_pct) if block_deltas_pct else 0.0,
        block_median_pct=statistics.median(block_deltas_pct) if block_deltas_pct else 0.0,
        geomean_ratio=geomean_ratio,
        wins=wins,
        losses=losses,
        ties=ties,
        sign_consistency=wins / num_pairs,
        ci95_low_pct=ci_low_pct,
        ci95_high_pct=ci_high_pct,
        ci95_low_tok_s=ci_low_tok,
        ci95_high_tok_s=ci_high_tok,
        linear_drift_tok_s_per_trial=_estimate_linear_drift_slope(trials),
        bootstrap_resamples=gate_cfg.bootstrap_resamples,
        bootstrap_seed=gate_cfg.bootstrap_seed,
    )


def decide_verdict(
    preflight_violations: Sequence[GateViolation],
    postflight_violations: Sequence[GateViolation],
    stats: Optional[PairedStats],
    gate_cfg: GateConfig,
) -> Tuple[str, int, List[str]]:
    """Return (verdict, exit_code, reason_codes) following PROMOTE/HOLD/REJECT rules."""
    if preflight_violations:
        return (
            VERDICT_REJECT,
            EXIT_REJECT_GATE,
            sorted({v.code for v in preflight_violations}),
        )
    if postflight_violations:
        return (
            VERDICT_REJECT,
            EXIT_REJECT_GATE,
            sorted({v.code for v in postflight_violations}),
        )
    if stats is None or stats.num_pairs == 0:
        return (VERDICT_REJECT, EXIT_REJECT_GATE, ["NO_VALID_PAIRS"])

    # Performance regression check
    if stats.paired_median_pct <= gate_cfg.reject_max_pct or stats.ci95_high_pct < 0.0:
        reasons = []
        if stats.paired_median_pct <= gate_cfg.reject_max_pct:
            reasons.append("MEDIAN_REGRESSION")
        if stats.ci95_high_pct < 0.0:
            reasons.append("CI95_STRICTLY_NEGATIVE")
        return (VERDICT_REJECT, EXIT_REJECT_PERF, reasons)

    # Promotion criteria:
    # 1. Both paired median & mean % delta >= promote_min_pct (default +2.0%)
    # 2. Bootstrap 95% CI lower bound strictly > 0.0%
    # 3. Sign consistency: 100% for <= 3 pairs, >= 75% for >= 4 pairs
    min_sign = 1.0 if stats.num_pairs <= 3 else 0.75
    if (
        stats.paired_median_pct >= gate_cfg.promote_min_pct
        and stats.paired_mean_pct >= gate_cfg.promote_min_pct
        and stats.ci95_low_pct > 0.0
        and stats.sign_consistency >= min_sign
    ):
        return (VERDICT_PROMOTE, EXIT_PROMOTE, ["ALL_GATES_PASSED_SIGNIFICANT_GAIN"])

    # Otherwise valid receipt in noise band or inconclusive CI -> HOLD
    hold_reasons: List[str] = []
    if stats.paired_median_pct < gate_cfg.promote_min_pct:
        hold_reasons.append("MEDIAN_BELOW_PROMOTE_THRESHOLD")
    if stats.paired_mean_pct < gate_cfg.promote_min_pct:
        hold_reasons.append("MEAN_BELOW_PROMOTE_THRESHOLD")
    if stats.ci95_low_pct <= 0.0:
        hold_reasons.append("CI95_STRADDLES_ZERO")
    if stats.sign_consistency < min_sign:
        hold_reasons.append("MIXED_PAIR_SIGNS")
    return (VERDICT_HOLD, EXIT_HOLD, hold_reasons or ["INCONCLUSIVE_HOLD"])


@dataclass
class SimulationProfile:
    """Deterministic simulation parameters for dry-run / CI testing."""

    baseline_tok_s: float = 52.0
    speedup_pct: float = 5.0
    linear_drift_tok_s_per_trial: float = -0.35  # simulates thermal clock droop
    noise_std_tok_s: float = 0.15
    baseline_vram_mib: float = 14200.0
    candidate_vram_mib: float = 14200.0
    baseline_ssd_spill_bytes: int = 0
    candidate_ssd_spill_bytes: int = 0
    baseline_swap_bytes: int = 0
    candidate_swap_bytes: int = 0
    candidate_delta_kld: float = 0.0
    expert_cache_slots: int = 32
    candidate_expert_cache_slots: Optional[int] = None
    emit_dispatch_receipts: bool = True
    baseline_dispatch_receipts: int = 0
    candidate_dispatch_receipts: int = 128
    needle_score: float = 0.99
    wall_round_gap_pct: float = 0.8
    gpu_temp_start_c: float = 64.0
    gpu_temp_slope_c: float = 1.2
    sclk_start_mhz: float = 2430.0
    sclk_slope_mhz: float = -8.0
    mclk_mhz: float = 1218.0
    seed: int = 20261216
    output_hash_mismatch: bool = False


class TrialExecutor:
    """Abstract interface for executing a single scheduled trial."""

    def execute(
        self,
        trial: ScheduledTrial,
        env: Mapping[str, str],
        arm_cfg: ArmConfig,
    ) -> TrialMetrics:
        raise NotImplementedError


class SimulatedExecutor(TrialExecutor):
    """Deterministic, GPU-free trial executor for dry-run & CI verification."""

    def __init__(self, profile: Optional[SimulationProfile] = None) -> None:
        self.profile = profile or SimulationProfile()
        self._rng = random.Random(self.profile.seed)

    def execute(
        self,
        trial: ScheduledTrial,
        env: Mapping[str, str],
        arm_cfg: ArmConfig,
    ) -> TrialMetrics:
        p = self.profile
        drift = p.linear_drift_tok_s_per_trial * trial.trial_index
        noise = self._rng.gauss(0.0, p.noise_std_tok_s) if p.noise_std_tok_s > 0 else 0.0

        base_speed = p.baseline_tok_s + drift
        if trial.arm == "B":
            tps = base_speed * (1.0 + p.speedup_pct / 100.0) + noise
            vram = p.candidate_vram_mib
            ssd_spill = p.candidate_ssd_spill_bytes
            swap_bytes = p.candidate_swap_bytes
            delta_kld = p.candidate_delta_kld
            slots = (
                p.candidate_expert_cache_slots
                if p.candidate_expert_cache_slots is not None
                else p.expert_cache_slots
            )
            receipts = p.candidate_dispatch_receipts if p.emit_dispatch_receipts else None
        else:
            tps = base_speed + noise
            vram = p.baseline_vram_mib
            ssd_spill = p.baseline_ssd_spill_bytes
            swap_bytes = p.baseline_swap_bytes
            delta_kld = 0.0
            slots = p.expert_cache_slots
            receipts = p.baseline_dispatch_receipts if p.emit_dispatch_receipts else None

        tps = max(0.001, tps)
        decode_tokens = 128
        decode_wall_ms = (decode_tokens / tps) * 1000.0
        round_sum_ms = decode_wall_ms * (1.0 - p.wall_round_gap_pct / 100.0)

        prompt_hash = hashlib.sha256(b"strata-r22-abba-canonical-prompt").hexdigest()[:16]
        if trial.arm == "B" and (p.output_hash_mismatch or delta_kld > 0.0):
            output_hash = hashlib.sha256(b"strata-r22-abba-output-diverged").hexdigest()[:16]
        else:
            output_hash = hashlib.sha256(b"strata-r22-abba-output-exact").hexdigest()[:16]

        env_diff = {k: env[k] for k in sorted(arm_cfg.env_overrides) if k in env}
        env_diff["STRATA_HIP_SAFE_CAP_MIB"] = env.get("STRATA_HIP_SAFE_CAP_MIB", "")

        return TrialMetrics(
            run_id=trial.run_id,
            arm=trial.arm,
            trial_index=trial.trial_index,
            block_index=trial.block_index,
            slot_in_block=trial.slot_in_block,
            pair_index=trial.pair_index,
            decode_tok_s=round(tps, 4),
            peak_vram_mib=round(vram, 2),
            ssd_spill_bytes=ssd_spill,
            swap_bytes=swap_bytes,
            delta_kld=delta_kld,
            decode_wall_ms=round(decode_wall_ms, 3),
            round_sum_ms=round(round_sum_ms, 3),
            expert_cache_slots=slots,
            b_only_dispatch_receipts=receipts,
            prompt_sha256=prompt_hash,
            output_sha256=output_hash,
            needle_score=p.needle_score,
            gpu_temp_c=round(p.gpu_temp_start_c + p.gpu_temp_slope_c * trial.trial_index, 1),
            sclk_mhz=round(p.sclk_start_mhz + p.sclk_slope_mhz * trial.trial_index, 1),
            mclk_mhz=p.mclk_mhz,
            exit_code=0,
            elapsed_wall_s=round(decode_wall_ms / 1000.0, 4),
            env_applied=env_diff,
        )


def parse_trial_stdout(stdout: str) -> Dict[str, Any]:
    """Parse JSON telemetry from benchmark stdout (last JSON object or full JSON)."""
    text = stdout.strip()
    if not text:
        raise ValueError("Benchmark command produced empty stdout")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: scan lines from bottom for a JSON object line
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    raise ValueError("Could not parse JSON telemetry object from benchmark stdout")


class SubprocessExecutor(TrialExecutor):
    """Executes a physical-hardware benchmark command via subprocess."""

    def __init__(self, command_template: str, timeout_s: float = 600.0) -> None:
        self.command_template = command_template
        self.timeout_s = timeout_s

    def execute(
        self,
        trial: ScheduledTrial,
        env: Mapping[str, str],
        arm_cfg: ArmConfig,
    ) -> TrialMetrics:
        rendered = self.command_template
        for token, value in (
            ("{arm}", trial.arm),
            ("{run_id}", trial.run_id),
            ("{trial_index}", str(trial.trial_index)),
            ("{block_index}", str(trial.block_index)),
            ("{pair_index}", str(trial.pair_index)),
        ):
            rendered = rendered.replace(token, value)
        argv = shlex.split(rendered)
        t0 = time.monotonic()
        proc = subprocess.run(
            argv,
            env=dict(env),
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        elapsed = time.monotonic() - t0

        env_diff = {k: env[k] for k in sorted(arm_cfg.env_overrides) if k in env}
        env_diff["STRATA_HIP_SAFE_CAP_MIB"] = env.get("STRATA_HIP_SAFE_CAP_MIB", "")

        if proc.returncode != 0:
            return TrialMetrics(
                run_id=trial.run_id,
                arm=trial.arm,
                trial_index=trial.trial_index,
                block_index=trial.block_index,
                slot_in_block=trial.slot_in_block,
                pair_index=trial.pair_index,
                decode_tok_s=0.0,
                peak_vram_mib=0.0,
                exit_code=proc.returncode,
                elapsed_wall_s=round(elapsed, 4),
                env_applied=env_diff,
                raw_stdout_excerpt=(proc.stderr or proc.stdout)[:300],
            )

        data = parse_trial_stdout(proc.stdout)
        return TrialMetrics(
            run_id=trial.run_id,
            arm=trial.arm,
            trial_index=trial.trial_index,
            block_index=trial.block_index,
            slot_in_block=trial.slot_in_block,
            pair_index=trial.pair_index,
            decode_tok_s=float(data["decode_tok_s"]),
            peak_vram_mib=float(data["peak_vram_mib"]),
            ssd_spill_bytes=int(data.get("ssd_spill_bytes", 0)),
            swap_bytes=int(data.get("swap_bytes", 0)),
            delta_kld=float(data.get("delta_kld", 0.0)),
            decode_wall_ms=(
                float(data["decode_wall_ms"]) if data.get("decode_wall_ms") is not None else None
            ),
            round_sum_ms=(
                float(data["round_sum_ms"]) if data.get("round_sum_ms") is not None else None
            ),
            expert_cache_slots=(
                int(data["expert_cache_slots"])
                if data.get("expert_cache_slots") is not None
                else None
            ),
            b_only_dispatch_receipts=(
                int(data["b_only_dispatch_receipts"])
                if data.get("b_only_dispatch_receipts") is not None
                else None
            ),
            prompt_sha256=data.get("prompt_sha256"),
            output_sha256=data.get("output_sha256"),
            needle_score=(
                float(data["needle_score"]) if data.get("needle_score") is not None else None
            ),
            gpu_temp_c=(
                float(data["gpu_temp_c"]) if data.get("gpu_temp_c") is not None else None
            ),
            sclk_mhz=float(data["sclk_mhz"]) if data.get("sclk_mhz") is not None else None,
            mclk_mhz=float(data["mclk_mhz"]) if data.get("mclk_mhz") is not None else None,
            exit_code=0,
            elapsed_wall_s=round(elapsed, 4),
            env_applied=env_diff,
            raw_stdout_excerpt=proc.stdout[:200],
        )


def run_abba_experiment(
    arm_cfg: ArmConfig,
    gate_cfg: GateConfig,
    executor: TrialExecutor,
    *,
    repeats: int = 2,
    warmup_per_arm: int = 0,
    base_env: Optional[Mapping[str, str]] = None,
    timestamp_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a complete ABBA experiment with pre-flight, execution, post-flight, and receipt."""
    ambient_env = dict(os.environ if base_env is None else base_env)
    ts = timestamp_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    preflight_violations = run_preflight_gates(arm_cfg, gate_cfg, repeats, ambient_env)
    trials: List[TrialMetrics] = []
    warmup_trials: List[TrialMetrics] = []
    postflight_violations: List[GateViolation] = []
    stats: Optional[PairedStats] = None

    if not preflight_violations:
        schedule = build_abba_schedule(repeats=repeats, warmup_per_arm=warmup_per_arm)
        for slot in schedule:
            trial_env = prepare_trial_env(ambient_env, arm_cfg, slot.arm, gate_cfg)
            result = executor.execute(slot, trial_env, arm_cfg)
            if slot.is_warmup:
                warmup_trials.append(result)
            else:
                trials.append(result)

        postflight_violations = run_postflight_gates(trials, gate_cfg, repeats)
        stats = compute_paired_stats(trials, gate_cfg)

    verdict, exit_code, reason_codes = decide_verdict(
        preflight_violations, postflight_violations, stats, gate_cfg
    )

    max_vram_mib = max((t.peak_vram_mib for t in trials), default=0.0)
    max_ssd_spill = max((t.ssd_spill_bytes for t in trials), default=0)
    max_delta_kld = max((t.delta_kld for t in trials), default=0.0)

    receipt: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        # This generic adapter accepts caller stdout and does not bind the
        # actual GPU, benchmark binary or model assets. Its legacy verdict is
        # a statistical screen, never approval to change production defaults.
        "execution_evidence": "simulated" if isinstance(executor, SimulatedExecutor) else "unverified",
        "promotion_allowed": False,
        "generated_at_utc": ts,
        "target": {
            "repo": TARGET_REPO,
            "gpu": TARGET_GPU,
            "os": TARGET_OS,
            "rocm": TARGET_ROCM,
            "mode": gate_cfg.mode,
            "safe_cap_mib": gate_cfg.safe_cap_mib if gate_cfg.mode in MODE_SAFE_CAPS else None,
        },
        "arm": {
            "name": arm_cfg.name,
            "track": gate_cfg.track.upper(),
            "flag_ids": list(arm_cfg.flag_ids),
            "env_overrides": dict(arm_cfg.env_overrides),
            "baseline_env_overrides": dict(arm_cfg.baseline_env_overrides),
        },
        "schedule": {
            "pattern": "A-B-B-A",
            "repeats": repeats,
            "warmup_per_arm": warmup_per_arm,
            "measured_trials": len(trials),
            "warmup_trials": len(warmup_trials),
        },
        "gates": {
            "preflight_passed": len(preflight_violations) == 0,
            "postflight_passed": len(preflight_violations) == 0
            and len(postflight_violations) == 0,
            "kld_tolerance": gate_cfg.kld_tolerance,
            "max_peak_vram_mib": round(max_vram_mib, 2),
            "max_ssd_spill_bytes": max_ssd_spill,
            "max_delta_kld": max_delta_kld,
            "violations": [v.to_dict() for v in (*preflight_violations, *postflight_violations)],
        },
        "statistics": stats.to_dict() if stats is not None else None,
        "verdict": verdict,
        "exit_code": exit_code,
        "reason_codes": reason_codes,
        "trials": [t.to_dict() for t in trials],
    }
    return receipt


def render_markdown_summary(receipts: Sequence[Dict[str, Any]]) -> str:
    """Render one or more ABBA receipts as a concise Markdown summary table."""
    lines: List[str] = [
        "| Arm | Track | Mode (Cap MiB) | Pairs | Base tok/s | Cand tok/s | Median Δ% | Mean Δ% | 95% CI% | Peak VRAM | SSD Spill | Max ΔKLD | Gates | Screening Result |",
        "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :---: | :---: |",
    ]
    for r in receipts:
        arm_name = r["arm"]["name"]
        track = r["arm"]["track"]
        mode = r["target"]["mode"]
        cap = r["target"]["safe_cap_mib"]
        gates = r["gates"]
        stats = r.get("statistics")
        gates_ok = gates["preflight_passed"] and gates["postflight_passed"]
        gate_label = "PASS" if gates_ok else "FAIL"
        verdict = r["verdict"]

        if stats and stats["num_pairs"] > 0:
            pairs = str(stats["num_pairs"])
            base_tps = f"{stats['baseline_mean_tok_s']:.2f}"
            cand_tps = f"{stats['candidate_mean_tok_s']:.2f}"
            med_pct = f"{stats['paired_median_pct']:+.2f}%"
            mean_pct = f"{stats['paired_mean_pct']:+.2f}%"
            ci_str = f"[{stats['ci95_low_pct']:+.2f}%, {stats['ci95_high_pct']:+.2f}%]"
        else:
            pairs = "0"
            base_tps = "-"
            cand_tps = "-"
            med_pct = "-"
            mean_pct = "-"
            ci_str = "-"

        vram_str = f"{gates['max_peak_vram_mib']:.0f} MiB"
        spill_str = f"{gates['max_ssd_spill_bytes']} B"
        kld_str = f"{gates['max_delta_kld']:.4g}"

        lines.append(
            f"| `{arm_name}` | {track} | {mode} ({cap}) | {pairs} | {base_tps} | {cand_tps} "
            f"| {med_pct} | {mean_pct} | {ci_str} | {vram_str} | {spill_str} | {kld_str} "
            f"| {gate_label} | {verdict} ({r.get('execution_evidence', 'unverified')} screening only) |"
        )
    return "\n".join(lines)


def render_flag_catalog_markdown(flags: Sequence[FlagSpec] = FLAG_CATALOG) -> str:
    """Render the R20+R21+R22 opt-in flag catalog as a Markdown table."""
    lines: List[str] = [
        "| Arm ID | Env Flag | Round | Lane | Track | Default | Enabled | Description |",
        "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |",
    ]
    for f in flags:
        lines.append(
            f"| `{f.arm_id}` | `{f.env_var}` | {f.round_id} | {f.lane} | {f.track} "
            f"| `{f.default_value}` | `{f.enabled_value}` | {f.description} |"
        )
    return "\n".join(lines)


def resolve_arms_from_args(args: argparse.Namespace) -> List[ArmConfig]:
    """Resolve CLI --arm, --flag, or --suite into a list of ArmConfig objects."""
    if args.suite:
        specs = get_suite_arms(args.suite)
        return [
            ArmConfig(
                name=s.arm_id,
                env_overrides={s.env_var: s.enabled_value},
                track=s.track,
                flag_ids=(s.arm_id,),
            )
            for s in specs
        ]

    env_overrides: Dict[str, str] = {}
    flag_ids: List[str] = []
    inferred_track = "A"

    for arm_id in args.arm or []:
        if arm_id not in CATALOG_BY_ARM:
            raise ValueError(f"Unknown arm_id {arm_id!r}; use --list-flags to inspect catalog.")
        spec = CATALOG_BY_ARM[arm_id]
        env_overrides[spec.env_var] = spec.enabled_value
        flag_ids.append(spec.arm_id)
        if spec.track == "B":
            inferred_track = "B"

    for kv in args.flag or []:
        if "=" not in kv:
            raise ValueError(f"Invalid --flag {kv!r}; expected KEY=VALUE.")
        k, v = kv.split("=", 1)
        k = k.strip()
        v = v.strip()
        env_overrides[k] = v
        spec = CATALOG_BY_ENV.get(k)
        if spec is not None:
            flag_ids.append(spec.arm_id)
            if spec.track == "B" and v != spec.default_value:
                inferred_track = "B"

    if not env_overrides:
        raise ValueError("Provide at least one --arm, --flag KEY=VAL, or --suite.")

    arm_name = args.name or ("+".join(flag_ids) if flag_ids else "custom-arm")
    track = args.track.upper() if args.track else inferred_track
    return [
        ArmConfig(
            name=arm_name,
            env_overrides=env_overrides,
            track=track,
            flag_ids=tuple(flag_ids),
        )
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="R22 Lane 09: RX 7800 XT Physical-Hardware ABBA Benchmark Runner & Receipt Generator"
    )
    p.add_argument("--list-flags", action="store_true", help="List all R20+R21+R22 opt-in flags and exit")
    p.add_argument("--arm", action="append", help="Catalog arm_id to enable (repeatable to stack flags)")
    p.add_argument("--flag", action="append", help="Explicit KEY=VALUE env override (repeatable)")
    p.add_argument(
        "--suite",
        choices=[
            "r20-track-a",
            "r21-track-a",
            "r22-track-a",
            "r20-r21-r22-track-a",
            "all-track-a",
            "all-track-b",
            "all-r20-r21-r22",
        ],
        help="Run a suite of individual ABBA experiments for each flag in the group",
    )
    p.add_argument("--name", help="Custom arm name for receipt")
    p.add_argument("--mode", choices=["headless", "display"], default="headless")
    p.add_argument("--track", choices=["A", "B", "a", "b"], default=None)
    p.add_argument("--kld-tolerance", type=float, default=None, help="Max Delta-KLD (0.0 for Track A)")
    p.add_argument("--repeats", type=int, default=2, help="Number of A-B-B-A blocks (2 pairs per block)")
    p.add_argument("--warmup", type=int, default=0, help="Warmup A/B pairs before measured ABBA blocks")
    p.add_argument("--promote-min-pct", type=float, default=2.0)
    p.add_argument("--reject-max-pct", type=float, default=-1.0)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261216)

    # Execution mode
    p.add_argument("--cmd", help="Physical benchmark command template (must print JSON metrics)")
    p.add_argument("--dry-run", action="store_true", help="Use deterministic SimulatedExecutor (no GPU)")
    p.add_argument("--sim-baseline-tok-s", type=float, default=52.0)
    p.add_argument("--sim-speedup-pct", type=float, default=5.0)
    p.add_argument("--sim-drift", type=float, default=-0.35)
    p.add_argument("--sim-noise", type=float, default=0.15)
    p.add_argument("--sim-vram-mib", type=float, default=14200.0)
    p.add_argument("--sim-ssd-spill", type=int, default=0)
    p.add_argument("--sim-delta-kld", type=float, default=0.0)

    # Outputs
    p.add_argument("--json-out", help="Write machine-readable JSON receipt to path")
    p.add_argument("--md-out", help="Write concise Markdown summary table to path")
    p.add_argument("--format", choices=["markdown", "json"], default="markdown")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_flags:
        if args.format == "json":
            print(json.dumps([f.to_dict() for f in FLAG_CATALOG], indent=2))
        else:
            print(render_flag_catalog_markdown())
        return 0

    try:
        arms = resolve_arms_from_args(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_REJECT_GATE

    if not args.dry_run and not args.cmd:
        print("ERROR: Provide either --dry-run or --cmd '<benchmark command>'.", file=sys.stderr)
        return EXIT_REJECT_GATE

    receipts: List[Dict[str, Any]] = []
    worst_exit = EXIT_PROMOTE

    for idx, arm_cfg in enumerate(arms):
        track = (args.track.upper() if args.track else arm_cfg.track.upper())
        if args.kld_tolerance is not None:
            kld_tol = args.kld_tolerance
        else:
            kld_tol = 0.0 if track == "A" else 0.01

        gate_cfg = GateConfig(
            mode=args.mode,
            track=track,
            kld_tolerance=kld_tol,
            promote_min_pct=args.promote_min_pct,
            reject_max_pct=args.reject_max_pct,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.seed,
        )

        if args.dry_run:
            sim_profile = SimulationProfile(
                baseline_tok_s=args.sim_baseline_tok_s,
                speedup_pct=args.sim_speedup_pct,
                linear_drift_tok_s_per_trial=args.sim_drift,
                noise_std_tok_s=args.sim_noise,
                baseline_vram_mib=min(args.sim_vram_mib, float(gate_cfg.safe_cap_mib - 512)),
                candidate_vram_mib=args.sim_vram_mib,
                candidate_ssd_spill_bytes=args.sim_ssd_spill,
                candidate_delta_kld=args.sim_delta_kld,
                seed=args.seed + idx,
            )
            executor: TrialExecutor = SimulatedExecutor(sim_profile)
        else:
            executor = SubprocessExecutor(args.cmd)

        receipt = run_abba_experiment(
            arm_cfg=arm_cfg,
            gate_cfg=gate_cfg,
            executor=executor,
            repeats=args.repeats,
            warmup_per_arm=args.warmup,
        )
        receipts.append(receipt)
        if receipt["exit_code"] > worst_exit:
            worst_exit = receipt["exit_code"]

    payload: Any = receipts[0] if len(receipts) == 1 else {
        "schema_version": SCHEMA_VERSION,
        "suite": args.suite,
        "count": len(receipts),
        "receipts": receipts,
    }
    md_summary = render_markdown_summary(receipts)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_summary + "\n", encoding="utf-8")

    if args.format == "json":
        print(json.dumps(payload, indent=2))
    else:
        print(md_summary)

    return worst_exit


if __name__ == "__main__":
    raise SystemExit(main())
