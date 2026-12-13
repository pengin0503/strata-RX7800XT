#!/usr/bin/env python3
"""SpecVocab (Jul 2026) + UC Berkeley MLSys 2026 ("Speculative Decoding: Performance or Illusion?")
Verification-Cost-First Draft Vocabulary & Optimal-k Optimizer for Qwen4-35B-A3B on RX 7800 XT.

Core components:
  1. Verification-cost-first throughput model (MLSys 2026):
     - Enforces monotonic verify_lut_ms[4][7] via Pool Adjacent Violators (PAV).
     - Demonstrates and detects the "acceptance-length illusion": cases where higher k
       strictly increases E[L(k)] while lowering tok/s because marginal T_verify(k) + T_draft
       exceeds marginal accepted-token gain.
     - Globally optimizes (draft_vocab_size, k) under the 64 MiB MALL hard cap
       (default target <= 56.625 MiB = 49,152 Q4_K rows at 1,208 B/row).
  2. SpecVocab domain-mixture allocator:
     - Default mixture: JA 40% / Code 40% / Long-Context+Reasoning 20%.
     - Maximizes weighted token coverage per MiB of MALL (<= 56.625 MiB < 64 MiB)
       while preserving mandatory Qwen4 byte-fallback and special control IDs.
     - Supports per-domain coverage floor enforcement and PR #8282 binary export.
  3. CurveKEvictController integration helper & CLI (`--json`):
     - Exports optimal k ceilings per (DecodePhase, ctx_bucket) and wraps any
       CurveKEvictController instance to enforce verification-cost-first k ceilings.

Python standard library only.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Iterable, Mapping, Protocol, Sequence

# ---------------------------------------------------------------------------
# Exact Qwen4-35B-A3B & RX 7800 XT Constants
# (Synchronized with tools/spec_curvek_sam.py & tools/build_draft_vocab_ja_code.py)
# ---------------------------------------------------------------------------

QWEN4_VOCAB_SIZE = 248_320
FR_SPEC_VOCAB_SIZE = 49_152  # 48K IDs -> 59,375,616 B = 56.625 MiB < 64 MiB MALL
UPSTREAM_DRAFT_VOCAB_SIZE = 106_299
RX7800XT_MALL_BYTES = 64 * 1024 * 1024  # 64 MiB Infinity Cache (MALL)
RX7800XT_MALL_MIB = 64.0
Q4_K_DRAFT_ROW_BYTES = 1_208  # Effective Q4_K bytes/row
FR_SPEC_TARGET_BYTES = FR_SPEC_VOCAB_SIZE * Q4_K_DRAFT_ROW_BYTES  # 59,375,616 B
FR_SPEC_TARGET_MIB = FR_SPEC_TARGET_BYTES / (1024 * 1024)  # 56.625 MiB
MAX_MALL_RESIDENT_VOCAB = (RX7800XT_MALL_BYTES - 1) // Q4_K_DRAFT_ROW_BYTES  # 55,553 rows

CURVEK_CTX_BUCKETS = 4
CURVEK_LUT_WIDTH = 7  # T in {0..6}, active verify widths T = k + 1 in {1..6}
CURVEK_MAX_K = 5

CTX_BUCKET_THRESHOLDS: tuple[int, int, int] = (4_096, 16_384, 65_536)
CTX_BUCKET_LABELS: tuple[str, ...] = ("<4K", "4K-16K", "16K-64K", ">=64K")

# Default RX 7800 XT verify latency LUT [4][7] in ms (T=0 sentinel, T=1..6 -> k=0..5)
DEFAULT_VERIFY_LUT_MS: tuple[tuple[float, ...], ...] = (
    (0.0, 5.10, 5.45, 5.85, 6.40, 7.20, 7.95),  # ctx < 4K
    (0.0, 5.40, 5.78, 6.22, 6.82, 7.68, 8.48),  # 4K <= ctx < 16K
    (0.0, 6.10, 6.55, 7.08, 7.80, 8.80, 9.72),  # 16K <= ctx < 64K
    (0.0, 7.40, 7.98, 8.65, 9.55, 10.80, 11.95),  # ctx >= 64K
)

# Draft step latency calibration (matches CurveKEvictController default 0.14 ms at 49,152 IDs)
DRAFT_BASE_LAYER_MS = 0.04
DRAFT_LM_HEAD_MS_AT_48K = 0.10  # 0.04 + 0.10 = 0.14 ms at 49,152 MALL-resident rows
MALL_SPILL_LM_HEAD_MULTIPLIER = 2.60  # DRAM spill penalty when draft head >= 64 MiB
MALL_SPILL_VERIFY_PENALTY_MS = 0.35  # Cache thrashing penalty on verify when MALL spills

# SpecVocab domain mixture defaults (JA 40% / Code 40% / Long-Context+Reasoning 20%)
DOMAIN_JA = "ja"
DOMAIN_CODE = "code"
DOMAIN_LCR = "long_context_reasoning"

DEFAULT_DOMAIN_WEIGHTS: dict[str, float] = {
    DOMAIN_JA: 0.40,
    DOMAIN_CODE: 0.40,
    DOMAIN_LCR: 0.20,
}

DEFAULT_DOMAIN_MIN_COVERAGE: dict[str, float] = {
    DOMAIN_JA: 0.975,
    DOMAIN_CODE: 0.990,
    DOMAIN_LCR: 0.960,
}

DEFAULT_CANDIDATE_VOCAB_SIZES: tuple[int, ...] = (
    8_192,
    16_384,
    24_576,
    32_768,
    40_960,
    49_152,
    53_248,
    65_536,  # Exceeds 64 MiB MALL (75.5 MiB) - evaluated for contrast, rejected by hard cap
    UPSTREAM_DRAFT_VOCAB_SIZE,  # 106,299 (122.46 MiB) - rejected by hard cap
)


class DecodePhase(str, Enum):
    """Execution phase matching tools/spec_curvek_sam.py."""

    JA_THINK = "JA_THINK"
    JA_ANSWER = "JA_ANSWER"
    CODE_THINK = "CODE_THINK"
    CODE_ANSWER = "CODE_ANSWER"
    JSON_TOOL = "JSON_TOOL"


# Calibrated e45bb952 MTP conditional per-position acceptance priors (pos 1..5)
DEFAULT_PHASE_ACCEPT_PRIORS: dict[DecodePhase, tuple[float, ...]] = {
    DecodePhase.JA_THINK: (0.76, 0.52, 0.22, 0.14, 0.10),
    DecodePhase.JA_ANSWER: (0.85, 0.80, 0.79, 0.24, 0.16),
    DecodePhase.CODE_THINK: (0.84, 0.79, 0.76, 0.26, 0.18),
    DecodePhase.CODE_ANSWER: (0.91, 0.89, 0.86, 0.80, 0.22),
    DecodePhase.JSON_TOOL: (0.96, 0.95, 0.94, 0.93, 0.92),
}

# Mapping from DecodePhase to its dominant SpecVocab domain
PHASE_TO_DOMAIN: dict[DecodePhase, str] = {
    DecodePhase.JA_THINK: DOMAIN_LCR,
    DecodePhase.JA_ANSWER: DOMAIN_JA,
    DecodePhase.CODE_THINK: DOMAIN_LCR,
    DecodePhase.CODE_ANSWER: DOMAIN_CODE,
    DecodePhase.JSON_TOOL: DOMAIN_CODE,
}

# Representative workload weights across DecodePhases aligned with 40/40/20 mixture
DEFAULT_PHASE_WEIGHTS: dict[DecodePhase, float] = {
    DecodePhase.JA_ANSWER: 0.40,
    DecodePhase.CODE_ANSWER: 0.30,
    DecodePhase.JSON_TOOL: 0.10,
    DecodePhase.JA_THINK: 0.10,
    DecodePhase.CODE_THINK: 0.10,
}


# ---------------------------------------------------------------------------
# Core Utility & Monotonicity Helpers
# ---------------------------------------------------------------------------


def context_length_to_bucket(context_len: int) -> int:
    """Map KV context length to bucket index in {0, 1, 2, 3}."""
    if context_len < CTX_BUCKET_THRESHOLDS[0]:
        return 0
    if context_len < CTX_BUCKET_THRESHOLDS[1]:
        return 1
    if context_len < CTX_BUCKET_THRESHOLDS[2]:
        return 2
    return 3


def draft_head_bytes(
    draft_vocab_size: int, *, bytes_per_row: int = Q4_K_DRAFT_ROW_BYTES
) -> int:
    """Exact Q4_K draft LM-head size in bytes."""
    if draft_vocab_size < 0 or bytes_per_row <= 0:
        raise ValueError("draft_vocab_size >= 0 and bytes_per_row > 0 required")
    return int(draft_vocab_size) * int(bytes_per_row)


def draft_head_mib(
    draft_vocab_size: int, *, bytes_per_row: int = Q4_K_DRAFT_ROW_BYTES
) -> float:
    """Exact Q4_K draft LM-head size in MiB."""
    return draft_head_bytes(draft_vocab_size, bytes_per_row=bytes_per_row) / (1024 * 1024)


def is_mall_resident(
    draft_vocab_size: int,
    *,
    mall_budget_bytes: int = RX7800XT_MALL_BYTES,
    bytes_per_row: int = Q4_K_DRAFT_ROW_BYTES,
) -> bool:
    """Return True iff draft LM-head fits strictly inside the 64 MiB MALL."""
    return draft_head_bytes(draft_vocab_size, bytes_per_row=bytes_per_row) < int(mall_budget_bytes)


def default_qwen4_mandatory_ids(vocab_size: int = QWEN4_VOCAB_SIZE) -> list[int]:
    """Byte-fallback IDs (0..255) + Qwen4 special control tokens (576 IDs total)."""
    ids: list[int] = list(range(min(256, vocab_size)))
    for tid in range(151_640, min(151_680, vocab_size)):
        ids.append(tid)
    for tid in range(248_040, min(248_320, vocab_size)):
        ids.append(tid)
    return ids


def pav_isotonic_nondecreasing(values: Sequence[float]) -> list[float]:
    """Pool Adjacent Violators (PAV) isotonic regression for non-decreasing order."""
    blocks: list[list[float]] = []
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite value in PAV isotonic regression: {v!r}")
        blocks.append([fv, 1.0])
        while len(blocks) >= 2:
            prev_avg = blocks[-2][0] / blocks[-2][1]
            curr_avg = blocks[-1][0] / blocks[-1][1]
            if prev_avg > curr_avg:
                blocks[-2][0] += blocks[-1][0]
                blocks[-2][1] += blocks[-1][1]
                blocks.pop()
            else:
                break
    out: list[float] = []
    for total, count in blocks:
        avg = total / count
        out.extend([avg] * int(count))
    return out


def validate_verify_lut_monotonicity(
    verify_lut_ms: Sequence[Sequence[float]],
    *,
    check_across_buckets: bool = True,
) -> tuple[bool, list[str]]:
    """Verify shape [4][7], sentinel lut[b][0] == 0.0, and non-decreasing verify costs."""
    errors: list[str] = []
    if len(verify_lut_ms) != CURVEK_CTX_BUCKETS:
        return False, [f"Expected {CURVEK_CTX_BUCKETS} context buckets, got {len(verify_lut_ms)}"]

    for b, row in enumerate(verify_lut_ms):
        if len(row) != CURVEK_LUT_WIDTH:
            errors.append(f"Bucket {b}: expected {CURVEK_LUT_WIDTH} entries, got {len(row)}")
            continue
        if abs(float(row[0])) > 1e-12:
            errors.append(f"Bucket {b}: sentinel T=0 must be 0.0, got {row[0]}")
        for w in range(1, CURVEK_LUT_WIDTH):
            val = float(row[w])
            if not math.isfinite(val) or val <= 0.0:
                errors.append(f"Bucket {b}, T={w}: verify_ms must be positive finite, got {val}")
            if w > 1 and val < float(row[w - 1]) - 1e-12:
                errors.append(
                    f"Bucket {b}: non-monotonic verify cost at T={w} ({val} < {row[w - 1]})"
                )

    if check_across_buckets and not errors:
        for w in range(1, CURVEK_LUT_WIDTH):
            for b in range(1, CURVEK_CTX_BUCKETS):
                if float(verify_lut_ms[b][w]) < float(verify_lut_ms[b - 1][w]) - 1e-12:
                    errors.append(
                        f"T={w}: bucket {b} ({verify_lut_ms[b][w]}) < bucket {b - 1} ({verify_lut_ms[b - 1][w]})"
                    )

    return (len(errors) == 0), errors


def enforce_verify_lut_monotonicity(
    verify_lut_ms: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Project each row of verify_lut_ms[4][7] onto non-decreasing order via PAV."""
    if len(verify_lut_ms) != CURVEK_CTX_BUCKETS:
        raise ValueError(f"Expected {CURVEK_CTX_BUCKETS} buckets, got {len(verify_lut_ms)}")
    cleaned: list[list[float]] = []
    for b, row in enumerate(verify_lut_ms):
        if len(row) != CURVEK_LUT_WIDTH:
            raise ValueError(f"Bucket {b}: expected {CURVEK_LUT_WIDTH} entries, got {len(row)}")
        tail: list[float] = []
        for x in row[1:]:
            fx = float(x)
            if not math.isfinite(fx):
                raise ValueError(f"Bucket {b}: non-finite verify latency {x!r}")
            tail.append(max(1e-6, fx))
        mono_tail = pav_isotonic_nondecreasing(tail)
        cleaned.append([0.0, *mono_tail])
    return cleaned


def estimate_draft_step_ms(
    draft_vocab_size: int,
    *,
    mall_budget_bytes: int = RX7800XT_MALL_BYTES,
    bytes_per_row: int = Q4_K_DRAFT_ROW_BYTES,
    base_layer_ms: float = DRAFT_BASE_LAYER_MS,
    lm_head_ms_at_48k: float = DRAFT_LM_HEAD_MS_AT_48K,
    spill_multiplier: float = MALL_SPILL_LM_HEAD_MULTIPLIER,
) -> float:
    """Estimate single draft step latency (ms) as a function of draft_vocab_size.

    Calibrated to 0.14 ms at 49,152 MALL-resident rows (CurveKEvictController default).
    Exceeding 64 MiB MALL incurs a DRAM-spill bandwidth penalty.
    """
    if draft_vocab_size <= 0:
        return 0.0
    scale = float(draft_vocab_size) / float(FR_SPEC_VOCAB_SIZE)
    lm_head_ms = lm_head_ms_at_48k * scale
    if not is_mall_resident(
        draft_vocab_size, mall_budget_bytes=mall_budget_bytes, bytes_per_row=bytes_per_row
    ):
        lm_head_ms *= spill_multiplier
    return base_layer_ms + lm_head_ms


# ---------------------------------------------------------------------------
# 1. Verification-Cost-First Throughput Model (UC Berkeley MLSys 2026)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KPointMetrics:
    """Throughput & verification-cost breakdown for a single (draft_vocab_size, k) point."""

    k: int
    verify_width: int
    expected_accepted: float
    draft_total_ms: float
    verify_ms: float
    step_ms: float
    tok_per_s: float
    verify_cost_share: float
    marginal_accept_gain: float
    marginal_cost_ratio: float


@dataclass(frozen=True)
class AcceptanceIllusionAnalysis:
    """Proof/detection of MLSys 2026 'acceptance-length illusion' on a k-sweep."""

    phase: str
    ctx_bucket: int
    draft_vocab_size: int
    vocab_coverage: float
    mall_resident: bool
    throughput_optimal_k: int
    acceptance_optimal_k: int
    optimal_tok_per_s: float
    acceptance_max_tok_per_s: float
    optimal_expected_accepted: float
    acceptance_max_expected_accepted: float
    illusion_detected: bool
    illusion_penalty_tok_s: float
    illusion_penalty_pct: float
    curve: tuple[KPointMetrics, ...]


@dataclass(frozen=True)
class VocabKGlobalResult:
    """Global joint optimization result over (draft_vocab_size, k) under 64 MiB MALL cap."""

    optimal_draft_vocab_size: int
    optimal_draft_head_bytes: int
    optimal_draft_head_mib: float
    mall_budget_mib: float
    target_budget_mib: float
    mall_resident: bool
    optimal_draft_step_ms: float
    weighted_tok_per_s: float
    weighted_expected_accepted: float
    weighted_coverage: float
    k_ceilings: dict[str, list[int]]
    phase_bucket_analyses: dict[str, list[AcceptanceIllusionAnalysis]]
    vocab_sweep: tuple[dict[str, Any], ...]


def analytic_zipf_coverage(
    draft_vocab_size: int,
    *,
    domain: str,
    full_vocab_size: int = QWEN4_VOCAB_SIZE,
) -> float:
    """Smooth calibrated Zipfian coverage model cov(V) for Qwen4-35B-A3B domains.

    Calibrated so at V = 49,152 (FR-Spec 48K):
      - Code: ~0.993 (>= 99.0%)
      - JA:   ~0.981 (>= 97.5%)
      - LCR:  ~0.969 (>= 96.0%)
    """
    if draft_vocab_size <= 0:
        return 0.0
    if draft_vocab_size >= full_vocab_size:
        return 1.0

    # Domain-specific Zipf tail exponent alpha > 1 (steeper tail -> higher coverage at small V)
    alpha_map = {
        DOMAIN_CODE: 1.54,
        DOMAIN_JA: 1.42,
        DOMAIN_LCR: 1.35,
    }
    alpha = alpha_map.get(domain, 1.40)
    # Monotonic concave Zipfian CDF: 1 - ((V + c)^-(s) - (N + c)^-(s)) / ((1 + c)^-(s) - (N + c)^-(s))
    s = alpha - 1.0
    c = 12.0
    if full_vocab_size <= 1:
        return 1.0
    num = (float(draft_vocab_size) + c) ** (-s) - (float(full_vocab_size) + c) ** (-s)
    den = (1.0 + c) ** (-s) - (float(full_vocab_size) + c) ** (-s)
    if not math.isfinite(den) or den == 0.0:
        return 1.0
    cov = 1.0 - (num / den)
    if not math.isfinite(cov):
        return 0.0
    return min(max(cov, 0.0), 1.0)


def expected_accepted_length(
    base_accept_probs: Sequence[float],
    k: int,
    *,
    vocab_coverage: float = 1.0,
) -> float:
    """Compute E[L(k, V)] = 1 + sum_{i=1..k} prod_{j=1..i} (p_j * cov(V))."""
    if k <= 0:
        return 1.0
    raw_cov = float(vocab_coverage)
    if not math.isfinite(raw_cov):
        raise ValueError(f"vocab_coverage must be finite, got {vocab_coverage}")
    cov = min(max(raw_cov, 0.0), 1.0)
    exp_len = 1.0
    surv = 1.0
    for idx in range(min(int(k), len(base_accept_probs))):
        raw_p = float(base_accept_probs[idx])
        if not math.isfinite(raw_p):
            raise ValueError(f"base_accept_probs[{idx}] must be finite, got {base_accept_probs[idx]!r}")
        p_eff = min(max(raw_p * cov, 0.0), 1.0)
        surv *= p_eff
        exp_len += surv
    return exp_len


class VerificationCostOptimizer:
    """UC Berkeley MLSys 2026 verification-cost-first optimizer for (draft_vocab_size, k)."""

    def __init__(
        self,
        *,
        verify_lut_ms: Sequence[Sequence[float]] = DEFAULT_VERIFY_LUT_MS,
        phase_accept_priors: Mapping[DecodePhase, Sequence[float]] | None = None,
        mall_budget_bytes: int = RX7800XT_MALL_BYTES,
        target_budget_bytes: int = FR_SPEC_TARGET_BYTES,
        bytes_per_row: int = Q4_K_DRAFT_ROW_BYTES,
        max_k: int = CURVEK_MAX_K,
    ) -> None:
        if bytes_per_row <= 0 or mall_budget_bytes <= 0 or target_budget_bytes <= 0:
            raise ValueError("bytes_per_row, mall_budget_bytes, and target_budget_bytes must be > 0")
        if target_budget_bytes >= mall_budget_bytes:
            raise ValueError(
                f"target_budget_bytes ({target_budget_bytes}) must be strictly < mall_budget_bytes ({mall_budget_bytes})"
            )
        if not (0 <= max_k <= CURVEK_MAX_K):
            raise ValueError(f"max_k must be in 0..{CURVEK_MAX_K}")

        self.verify_lut_ms = enforce_verify_lut_monotonicity(verify_lut_ms)
        self.phase_accept_priors: dict[DecodePhase, tuple[float, ...]] = {
            phase: tuple(float(p) for p in probs)
            for phase, probs in (
                phase_accept_priors if phase_accept_priors is not None else DEFAULT_PHASE_ACCEPT_PRIORS
            ).items()
        }
        self.mall_budget_bytes = int(mall_budget_bytes)
        self.target_budget_bytes = int(target_budget_bytes)
        self.bytes_per_row = int(bytes_per_row)
        self.max_k = int(max_k)

    def analyze_k_curve(
        self,
        *,
        phase: DecodePhase,
        ctx_bucket: int,
        draft_vocab_size: int = FR_SPEC_VOCAB_SIZE,
        vocab_coverage: float | None = None,
        override_accept_probs: Sequence[float] | None = None,
        draft_step_ms_override: float | None = None,
    ) -> AcceptanceIllusionAnalysis:
        """Evaluate k in {0..max_k} under verification-cost-first tok/s and detect illusion."""
        if not (0 <= ctx_bucket < CURVEK_CTX_BUCKETS):
            raise ValueError(f"ctx_bucket must be in 0..{CURVEK_CTX_BUCKETS - 1}")

        probs = (
            tuple(float(p) for p in override_accept_probs)
            if override_accept_probs is not None
            else self.phase_accept_priors[phase]
        )
        domain = PHASE_TO_DOMAIN[phase]
        if vocab_coverage is None:
            cov = analytic_zipf_coverage(draft_vocab_size, domain=domain)
        else:
            raw_cov = float(vocab_coverage)
            if not math.isfinite(raw_cov):
                raise ValueError(f"vocab_coverage must be finite, got {vocab_coverage!r}")
            cov = min(max(raw_cov, 0.0), 1.0)
        resident = is_mall_resident(
            draft_vocab_size,
            mall_budget_bytes=self.mall_budget_bytes,
            bytes_per_row=self.bytes_per_row,
        )
        d_ms = (
            estimate_draft_step_ms(
                draft_vocab_size,
                mall_budget_bytes=self.mall_budget_bytes,
                bytes_per_row=self.bytes_per_row,
            )
            if draft_step_ms_override is None
            else float(draft_step_ms_override)
        )
        if not math.isfinite(d_ms) or d_ms < 0.0:
            raise ValueError(f"draft_step_ms must be finite and >= 0, got {d_ms!r}")
        spill_verify_penalty = 0.0 if resident else MALL_SPILL_VERIFY_PENALTY_MS

        points: list[KPointMetrics] = []
        prev_exp = 0.0
        prev_step = 0.0
        for k in range(self.max_k + 1):
            verify_w = k + 1
            exp_len = expected_accepted_length(probs, k, vocab_coverage=cov)
            draft_total = k * d_ms
            verify_ms = self.verify_lut_ms[ctx_bucket][verify_w] + (
                spill_verify_penalty if k > 0 else 0.0
            )
            step_ms = draft_total + verify_ms
            tok_s = (1000.0 * exp_len / step_ms) if step_ms > 0.0 else 0.0
            v_share = verify_ms / step_ms if step_ms > 0.0 else 0.0
            if k == 0:
                marg_acc = 0.0
                marg_cost = 0.0
            else:
                marg_acc = (exp_len - prev_exp) / prev_exp if prev_exp > 0.0 else 0.0
                marg_cost = (step_ms - prev_step) / prev_step if prev_step > 0.0 else 0.0

            points.append(
                KPointMetrics(
                    k=k,
                    verify_width=verify_w,
                    expected_accepted=exp_len,
                    draft_total_ms=draft_total,
                    verify_ms=verify_ms,
                    step_ms=step_ms,
                    tok_per_s=tok_s,
                    verify_cost_share=v_share,
                    marginal_accept_gain=marg_acc,
                    marginal_cost_ratio=marg_cost,
                )
            )
            prev_exp = exp_len
            prev_step = step_ms

        best_tps_pt = max(points, key=lambda pt: (pt.tok_per_s, -pt.k))
        best_acc_pt = max(points, key=lambda pt: (pt.expected_accepted, -pt.k))

        illusion = (
            best_acc_pt.k > best_tps_pt.k
            and best_acc_pt.expected_accepted > best_tps_pt.expected_accepted + 1e-12
            and best_tps_pt.tok_per_s > best_acc_pt.tok_per_s + 1e-9
        )
        penalty_tps = max(0.0, best_tps_pt.tok_per_s - best_acc_pt.tok_per_s)
        penalty_pct = (
            (penalty_tps / best_tps_pt.tok_per_s) * 100.0 if best_tps_pt.tok_per_s > 0.0 else 0.0
        )

        return AcceptanceIllusionAnalysis(
            phase=phase.value,
            ctx_bucket=ctx_bucket,
            draft_vocab_size=int(draft_vocab_size),
            vocab_coverage=cov,
            mall_resident=resident,
            throughput_optimal_k=best_tps_pt.k,
            acceptance_optimal_k=best_acc_pt.k,
            optimal_tok_per_s=best_tps_pt.tok_per_s,
            acceptance_max_tok_per_s=best_acc_pt.tok_per_s,
            optimal_expected_accepted=best_tps_pt.expected_accepted,
            acceptance_max_expected_accepted=best_acc_pt.expected_accepted,
            illusion_detected=illusion,
            illusion_penalty_tok_s=penalty_tps,
            illusion_penalty_pct=penalty_pct,
            curve=tuple(points),
        )

    def optimize_global(
        self,
        *,
        candidate_vocab_sizes: Sequence[int] = DEFAULT_CANDIDATE_VOCAB_SIZES,
        phase_weights: Mapping[DecodePhase, float] | None = None,
        bucket_weights: Sequence[float] = (0.35, 0.30, 0.20, 0.15),
        coverage_by_vocab_domain: Mapping[int, Mapping[str, float]] | None = None,
        enforce_target_budget: bool = True,
    ) -> VocabKGlobalResult:
        """Globally optimize (draft_vocab_size, k) under the strict < 64 MiB MALL constraint."""
        if len(bucket_weights) != CURVEK_CTX_BUCKETS:
            raise ValueError(f"bucket_weights must have length {CURVEK_CTX_BUCKETS}")
        if any(not math.isfinite(w) or w < 0.0 for w in bucket_weights):
            raise ValueError("bucket_weights must be finite and >= 0")
        b_sum = sum(bucket_weights)
        if not math.isfinite(b_sum) or b_sum <= 0.0:
            raise ValueError("bucket_weights must sum to > 0")
        b_norm = [float(w) / b_sum for w in bucket_weights]

        p_weights = phase_weights if phase_weights is not None else DEFAULT_PHASE_WEIGHTS
        if any(not math.isfinite(float(w)) or float(w) < 0.0 for w in p_weights.values()):
            raise ValueError("phase_weights must be finite and >= 0")
        p_sum = sum(float(w) for w in p_weights.values())
        if not math.isfinite(p_sum) or p_sum <= 0.0:
            raise ValueError("phase_weights must sum to > 0")
        p_norm = {phase: float(w) / p_sum for phase, w in p_weights.items()}

        budget_cap_bytes = (
            min(self.target_budget_bytes, self.mall_budget_bytes - 1)
            if enforce_target_budget
            else self.mall_budget_bytes - 1
        )

        sweep_rows: list[dict[str, Any]] = []
        best_eligible: tuple[float, int, float, float, dict[str, list[AcceptanceIllusionAnalysis]]] | None = None

        for v_size in sorted(set(int(v) for v in candidate_vocab_sizes if int(v) > 0)):
            h_bytes = draft_head_bytes(v_size, bytes_per_row=self.bytes_per_row)
            h_mib = h_bytes / (1024 * 1024)
            resident = h_bytes < self.mall_budget_bytes
            eligible = resident and (h_bytes <= budget_cap_bytes)

            analyses: dict[str, list[AcceptanceIllusionAnalysis]] = {}
            w_tok_s = 0.0
            w_exp = 0.0
            w_cov = 0.0
            illusions_count = 0

            for phase, pw in p_norm.items():
                domain = PHASE_TO_DOMAIN[phase]
                cov_override = (
                    coverage_by_vocab_domain[v_size][domain]
                    if (
                        coverage_by_vocab_domain is not None
                        and v_size in coverage_by_vocab_domain
                        and domain in coverage_by_vocab_domain[v_size]
                    )
                    else None
                )
                bucket_list: list[AcceptanceIllusionAnalysis] = []
                for b in range(CURVEK_CTX_BUCKETS):
                    an = self.analyze_k_curve(
                        phase=phase,
                        ctx_bucket=b,
                        draft_vocab_size=v_size,
                        vocab_coverage=cov_override,
                    )
                    bucket_list.append(an)
                    joint_w = pw * b_norm[b]
                    w_tok_s += joint_w * an.optimal_tok_per_s
                    w_exp += joint_w * an.optimal_expected_accepted
                    w_cov += joint_w * an.vocab_coverage
                    if an.illusion_detected:
                        illusions_count += 1
                analyses[phase.value] = bucket_list

            d_ms = estimate_draft_step_ms(
                v_size,
                mall_budget_bytes=self.mall_budget_bytes,
                bytes_per_row=self.bytes_per_row,
            )
            sweep_rows.append(
                {
                    "draft_vocab_size": v_size,
                    "draft_head_bytes": h_bytes,
                    "draft_head_mib": round(h_mib, 4),
                    "mall_resident": resident,
                    "eligible": eligible,
                    "draft_step_ms": round(d_ms, 4),
                    "weighted_coverage": round(w_cov, 5),
                    "weighted_expected_accepted": round(w_exp, 4),
                    "weighted_tok_per_s": round(w_tok_s, 3),
                    "illusions_caught": illusions_count,
                }
            )

            if eligible:
                if best_eligible is None or w_tok_s > best_eligible[0] + 1e-12:
                    best_eligible = (w_tok_s, v_size, w_exp, w_cov, analyses)

        if best_eligible is None:
            raise ValueError(
                "No candidate draft_vocab_size satisfied the strict MALL/target budget constraint."
            )

        best_tps, best_v, best_exp, best_cov, best_analyses = best_eligible
        k_ceilings: dict[str, list[int]] = {
            phase_name: [an.throughput_optimal_k for an in an_list]
            for phase_name, an_list in best_analyses.items()
        }
        best_bytes = draft_head_bytes(best_v, bytes_per_row=self.bytes_per_row)
        best_mib = best_bytes / (1024 * 1024)

        return VocabKGlobalResult(
            optimal_draft_vocab_size=best_v,
            optimal_draft_head_bytes=best_bytes,
            optimal_draft_head_mib=best_mib,
            mall_budget_mib=self.mall_budget_bytes / (1024 * 1024),
            target_budget_mib=self.target_budget_bytes / (1024 * 1024),
            mall_resident=best_bytes < self.mall_budget_bytes,
            optimal_draft_step_ms=estimate_draft_step_ms(
                best_v,
                mall_budget_bytes=self.mall_budget_bytes,
                bytes_per_row=self.bytes_per_row,
            ),
            weighted_tok_per_s=best_tps,
            weighted_expected_accepted=best_exp,
            weighted_coverage=best_cov,
            k_ceilings=k_ceilings,
            phase_bucket_analyses=best_analyses,
            vocab_sweep=tuple(sweep_rows),
        )


# ---------------------------------------------------------------------------
# 2. SpecVocab Domain-Mixture Allocator (JA 40% / Code 40% / LCR 20%)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainAllocationReport:
    """Result of SpecVocab domain-mixture vocabulary allocation under MALL budget."""

    vocab_size: int
    draft_vocab_size: int
    mandatory_count: int
    draft_head_bytes: int
    draft_head_mib: float
    mall_budget_mib: float
    target_budget_mib: float
    mall_resident: bool
    within_target_budget: bool
    domain_weights: dict[str, float]
    domain_coverages: dict[str, float]
    domain_min_targets: dict[str, float]
    domain_passes: dict[str, bool]
    weighted_coverage: float
    coverage_per_mib: float
    specvocab_active_k: int
    selected_ids: tuple[int, ...]

    @property
    def passed(self) -> bool:
        return (
            self.mall_resident
            and self.within_target_budget
            and all(self.domain_passes.values())
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "draft_vocab_size": self.draft_vocab_size,
            "mandatory_count": self.mandatory_count,
            "draft_head_bytes": self.draft_head_bytes,
            "draft_head_mib": round(self.draft_head_mib, 4),
            "mall_budget_mib": round(self.mall_budget_mib, 4),
            "target_budget_mib": round(self.target_budget_mib, 4),
            "mall_resident": self.mall_resident,
            "within_target_budget": self.within_target_budget,
            "domain_weights": dict(self.domain_weights),
            "domain_coverages": {k: round(v, 5) for k, v in self.domain_coverages.items()},
            "domain_min_targets": dict(self.domain_min_targets),
            "domain_passes": dict(self.domain_passes),
            "weighted_coverage": round(self.weighted_coverage, 5),
            "coverage_per_mib": round(self.coverage_per_mib, 5),
            "specvocab_active_k": self.specvocab_active_k,
            "passed": self.passed,
        }


def build_synthetic_domain_distributions(
    *,
    vocab_size: int = QWEN4_VOCAB_SIZE,
    active_per_domain: int = 30_000,
) -> dict[str, dict[int, float]]:
    """Generate deterministic Zipfian token distributions for JA, Code, and LCR domains.

    Uses disjoint + shared token bands inside [256, vocab_size) so tests and CLI
    diagnostics exercise realistic multi-domain contention under the 49,152-token cap.
    """
    mandatory = set(default_qwen4_mandatory_ids(vocab_size))
    # Shared core tokens (ASCII/common subwords) + domain-specialized bands
    shared_core = [t for t in range(256, min(6_256, vocab_size)) if t not in mandatory]

    ja_only_start = 10_000
    code_only_start = 60_000
    lcr_only_start = 110_000

    def _make_zipf(band_start: int, exponent: float, shared_share: float) -> dict[int, float]:
        dist: dict[int, float] = {}
        # Mandatory byte/special tokens carry small baseline probability mass
        for idx, tid in enumerate(sorted(mandatory)):
            dist[tid] = 0.02 / ((idx + 1.0) ** 1.35)

        # Shared core tokens
        for idx, tid in enumerate(shared_core):
            dist[tid] = shared_share / ((idx + 1.0) ** exponent)

        # Domain-specific tail
        domain_share = max(0.05, 1.0 - shared_share - 0.02)
        count = 0
        tid = band_start
        while count < active_per_domain and tid < vocab_size:
            if tid not in mandatory and tid not in dist:
                dist[tid] = domain_share / ((count + 1.0) ** exponent)
                count += 1
            tid += 1

        total = sum(dist.values())
        return {t: w / total for t, w in dist.items()}

    return {
        DOMAIN_JA: _make_zipf(ja_only_start, exponent=1.55, shared_share=0.28),
        DOMAIN_CODE: _make_zipf(code_only_start, exponent=1.68, shared_share=0.45),
        DOMAIN_LCR: _make_zipf(lcr_only_start, exponent=1.50, shared_share=0.40),
    }


class SpecVocabDomainAllocator:
    """SpecVocab domain-mixture allocator maximizing token coverage per MiB of MALL."""

    def __init__(
        self,
        *,
        vocab_size: int = QWEN4_VOCAB_SIZE,
        domain_weights: Mapping[str, float] | None = None,
        domain_min_coverage: Mapping[str, float] | None = None,
        mall_budget_bytes: int = RX7800XT_MALL_BYTES,
        target_budget_bytes: int = FR_SPEC_TARGET_BYTES,
        bytes_per_row: int = Q4_K_DRAFT_ROW_BYTES,
        specvocab_active_k: int = 2_048,
    ) -> None:
        if bytes_per_row <= 0 or mall_budget_bytes <= 0 or target_budget_bytes <= 0:
            raise ValueError("bytes_per_row, mall_budget_bytes, and target_budget_bytes must be > 0")
        if target_budget_bytes >= mall_budget_bytes:
            raise ValueError(
                f"target_budget_bytes ({target_budget_bytes}) must be strictly < mall_budget_bytes ({mall_budget_bytes})"
            )
        weights = dict(DEFAULT_DOMAIN_WEIGHTS if domain_weights is None else domain_weights)
        if any(not math.isfinite(float(v)) or float(v) < 0.0 for v in weights.values()):
            raise ValueError("domain_weights must be finite and non-negative")
        w_sum = sum(float(v) for v in weights.values())
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            raise ValueError("domain_weights must be non-negative and sum to > 0")
        self.domain_weights: dict[str, float] = {k: float(v) / w_sum for k, v in weights.items()}
        self.domain_min_coverage: dict[str, float] = {
            k: float(
                (DEFAULT_DOMAIN_MIN_COVERAGE if domain_min_coverage is None else domain_min_coverage).get(
                    k, 0.0
                )
            )
            for k in self.domain_weights
        }
        self.vocab_size = int(vocab_size)
        self.mall_budget_bytes = int(mall_budget_bytes)
        self.target_budget_bytes = int(target_budget_bytes)
        self.bytes_per_row = int(bytes_per_row)
        self.specvocab_active_k = int(specvocab_active_k)

    @property
    def max_target_vocab_size(self) -> int:
        return min(self.vocab_size, self.target_budget_bytes // self.bytes_per_row)

    @property
    def max_mall_vocab_size(self) -> int:
        return min(self.vocab_size, (self.mall_budget_bytes - 1) // self.bytes_per_row)

    @staticmethod
    def _normalize_distribution(
        raw: Mapping[int, float] | Sequence[float], vocab_size: int
    ) -> dict[int, float]:
        norm: dict[int, float] = {}
        if isinstance(raw, Mapping):
            for tid, cnt in raw.items():
                itid = int(tid)
                val = float(cnt)
                if 0 <= itid < vocab_size and math.isfinite(val) and val > 0.0:
                    norm[itid] = val
        else:
            for tid, cnt in enumerate(raw):
                val = float(cnt)
                if tid < vocab_size and math.isfinite(val) and val > 0.0:
                    norm[tid] = val
        total = sum(norm.values())
        if total <= 0.0:
            return {}
        return {tid: val / total for tid, val in norm.items()}

    def allocate(
        self,
        domain_distributions: Mapping[str, Mapping[int, float] | Sequence[float]],
        *,
        target_vocab_size: int | None = None,
        mandatory_ids: Iterable[int] | None = None,
    ) -> DomainAllocationReport:
        """Select optimal draft vocabulary IDs maximizing weighted coverage per MiB.

        Hard guarantees:
          - draft_head_bytes <= target_budget_bytes (default 56.625 MiB) < mall_budget_bytes (64 MiB)
          - Strictly ascending unique token IDs in [0, vocab_size)
        """
        max_allowed = self.max_target_vocab_size
        k_budget = max_allowed if target_vocab_size is None else int(target_vocab_size)
        if k_budget <= 0:
            raise ValueError("target_vocab_size must be > 0")
        if k_budget * self.bytes_per_row >= self.mall_budget_bytes:
            raise ValueError(
                f"Requested target_vocab_size={k_budget} ({draft_head_mib(k_budget, bytes_per_row=self.bytes_per_row):.3f} MiB) "
                f"violates hard < {self.mall_budget_bytes / (1024 * 1024):.1f} MiB MALL cap."
            )
        if k_budget > max_allowed:
            raise ValueError(
                f"Requested target_vocab_size={k_budget} exceeds target budget cap {max_allowed} "
                f"({self.target_budget_bytes / (1024 * 1024):.3f} MiB)."
            )

        norm_dists: dict[str, dict[int, float]] = {}
        for domain in self.domain_weights:
            if domain not in domain_distributions:
                raise ValueError(f"Missing distribution for domain '{domain}'")
            norm_dists[domain] = self._normalize_distribution(
                domain_distributions[domain], self.vocab_size
            )

        mand_list = (
            default_qwen4_mandatory_ids(self.vocab_size)
            if mandatory_ids is None
            else [int(t) for t in mandatory_ids if 0 <= int(t) < self.vocab_size]
        )

        selected: set[int] = set()
        for tid in mand_list:
            if len(selected) >= k_budget:
                break
            selected.add(tid)
        mandatory_count = len(selected)

        # Compute exact marginal coverage gain per token across weighted domains
        # Since every Q4_K row has identical size (1,208 B), sorting by gain(t) is
        # mathematically identical to sorting by coverage-gain-per-MiB.
        combined_gain: dict[int, float] = {}
        for domain, weight in self.domain_weights.items():
            if weight <= 0.0:
                continue
            for tid, prob in norm_dists[domain].items():
                if tid in selected:
                    continue
                combined_gain[tid] = combined_gain.get(tid, 0.0) + weight * prob

        ranked = sorted(combined_gain.items(), key=lambda kv: (-kv[1], kv[0]))
        for tid, _ in ranked:
            if len(selected) >= k_budget:
                break
            selected.add(tid)

        # Deterministic padding if distributions had fewer unique tokens than k_budget
        if len(selected) < k_budget:
            for tid in range(self.vocab_size):
                if tid not in selected:
                    selected.add(tid)
                    if len(selected) >= k_budget:
                        break

        sorted_ids = tuple(sorted(selected))
        h_bytes = draft_head_bytes(len(sorted_ids), bytes_per_row=self.bytes_per_row)
        h_mib = h_bytes / (1024 * 1024)

        domain_covs: dict[str, float] = {}
        domain_passes: dict[str, bool] = {}
        weighted_cov = 0.0
        for domain, weight in self.domain_weights.items():
            dist = norm_dists[domain]
            cov = sum(prob for tid, prob in dist.items() if tid in selected)
            domain_covs[domain] = cov
            domain_passes[domain] = cov >= self.domain_min_coverage.get(domain, 0.0)
            weighted_cov += weight * cov

        cov_per_mib = weighted_cov / h_mib if h_mib > 0.0 else 0.0

        return DomainAllocationReport(
            vocab_size=self.vocab_size,
            draft_vocab_size=len(sorted_ids),
            mandatory_count=mandatory_count,
            draft_head_bytes=h_bytes,
            draft_head_mib=h_mib,
            mall_budget_mib=self.mall_budget_bytes / (1024 * 1024),
            target_budget_mib=self.target_budget_bytes / (1024 * 1024),
            mall_resident=h_bytes < self.mall_budget_bytes,
            within_target_budget=h_bytes <= self.target_budget_bytes,
            domain_weights=dict(self.domain_weights),
            domain_coverages=domain_covs,
            domain_min_targets=dict(self.domain_min_coverage),
            domain_passes=domain_passes,
            weighted_coverage=weighted_cov,
            coverage_per_mib=cov_per_mib,
            specvocab_active_k=min(self.specvocab_active_k, len(sorted_ids)),
            selected_ids=sorted_ids,
        )

    def write_draft_vocab_bin(self, path: Path, token_ids: Sequence[int]) -> int:
        """Write headerless little-endian uint32_t[] draft_vocab.bin (PR #8282 format)."""
        ids = sorted(set(int(t) for t in token_ids))
        if not ids:
            raise ValueError("token_ids must not be empty")
        if ids[0] < 0 or ids[-1] >= self.vocab_size:
            raise ValueError(f"Token IDs must be in [0, {self.vocab_size})")
        if draft_head_bytes(len(ids), bytes_per_row=self.bytes_per_row) >= self.mall_budget_bytes:
            raise ValueError("Refusing to write draft_vocab.bin that exceeds 64 MiB MALL cap")
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = struct.pack(f"<{len(ids)}I", *ids)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        tmp_path = Path(tmp_name)
        fd_owned = True
        try:
            fh = os.fdopen(fd, "wb")
            fd_owned = False
            with fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
        except BaseException:
            if fd_owned:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return len(blob)


# ---------------------------------------------------------------------------
# 3. CurveKEvictController Integration Helper
# ---------------------------------------------------------------------------


class _CurveKControllerLike(Protocol):
    draft_step_ms: float
    verify_lut_ms: list[list[float]]

    def select_optimal_k(
        self,
        phase: Any,
        context_len: int,
        *,
        max_k: int = ...,
        draft_step_ms_override: float | None = ...,
        override_accept_probs: Sequence[float] | None = ...,
    ) -> Any: ...


def export_curvek_k_ceilings(result: VocabKGlobalResult) -> dict[str, Any]:
    """Export verification-cost-first k ceilings for CurveKEvictController."""
    return {
        "schema": "strata.spec_vocab_optimizer.curvek_ceilings.v1",
        "draft_vocab_size": result.optimal_draft_vocab_size,
        "draft_head_bytes": result.optimal_draft_head_bytes,
        "draft_head_mib": round(result.optimal_draft_head_mib, 4),
        "mall_budget_mib": round(result.mall_budget_mib, 4),
        "mall_resident": result.mall_resident,
        "draft_step_ms": round(result.optimal_draft_step_ms, 5),
        "ctx_bucket_thresholds": list(CTX_BUCKET_THRESHOLDS),
        "ctx_bucket_labels": list(CTX_BUCKET_LABELS),
        "k_ceilings": {
            phase_name: list(buckets) for phase_name, buckets in result.k_ceilings.items()
        },
    }


class CurveKCeilingAdapter:
    """Adapter enforcing verification-cost-first k ceilings on a CurveKEvictController."""

    def __init__(
        self,
        controller: _CurveKControllerLike,
        ceilings_payload: Mapping[str, Any],
        *,
        sync_draft_step_ms: bool = True,
    ) -> None:
        self.controller = controller
        raw_ceilings = ceilings_payload.get("k_ceilings", {})
        if not isinstance(raw_ceilings, Mapping) or not raw_ceilings:
            raise ValueError("ceilings_payload must contain a non-empty 'k_ceilings' mapping")

        self.k_ceilings: dict[str, tuple[int, ...]] = {}
        for phase_name, bucket_vals in raw_ceilings.items():
            if len(bucket_vals) != CURVEK_CTX_BUCKETS:
                raise ValueError(
                    f"Phase '{phase_name}' must have {CURVEK_CTX_BUCKETS} bucket ceilings"
                )
            self.k_ceilings[str(phase_name)] = tuple(
                max(0, min(int(k), CURVEK_MAX_K)) for k in bucket_vals
            )

        self.draft_vocab_size = int(ceilings_payload.get("draft_vocab_size", FR_SPEC_VOCAB_SIZE))
        if sync_draft_step_ms and "draft_step_ms" in ceilings_payload:
            synced_ms = float(ceilings_payload["draft_step_ms"])
            if not math.isfinite(synced_ms) or synced_ms < 0.0:
                raise ValueError(f"draft_step_ms must be finite and >= 0, got {synced_ms!r}")
            self.controller.draft_step_ms = synced_ms

    def ceiling_for(self, phase: Any, context_len: int) -> int:
        """Return the verification-cost-first k ceiling for (phase, context_len)."""
        phase_key = phase.value if isinstance(phase, Enum) else str(phase)
        bucket = context_length_to_bucket(int(context_len))
        if phase_key not in self.k_ceilings:
            return CURVEK_MAX_K
        return self.k_ceilings[phase_key][bucket]

    def select_optimal_k(
        self,
        phase: Any,
        context_len: int,
        *,
        max_k: int = CURVEK_MAX_K,
        draft_step_ms_override: float | None = None,
        override_accept_probs: Sequence[float] | None = None,
    ) -> Any:
        """Delegate to CurveKEvictController with max_k clamped to the exported ceiling."""
        k_cap = min(int(max_k), self.ceiling_for(phase, context_len))
        return self.controller.select_optimal_k(
            phase,
            context_len,
            max_k=k_cap,
            draft_step_ms_override=draft_step_ms_override,
            override_accept_probs=override_accept_probs,
        )


def apply_k_ceilings_to_controller(
    controller: _CurveKControllerLike,
    result_or_payload: VocabKGlobalResult | Mapping[str, Any],
    *,
    sync_draft_step_ms: bool = True,
) -> CurveKCeilingAdapter:
    """Attach verification-cost-first k ceilings to an existing CurveKEvictController."""
    payload = (
        export_curvek_k_ceilings(result_or_payload)
        if isinstance(result_or_payload, VocabKGlobalResult)
        else result_or_payload
    )
    return CurveKCeilingAdapter(
        controller, payload, sync_draft_step_ms=sync_draft_step_ms
    )


# ---------------------------------------------------------------------------
# 4. CLI Entrypoint (`--json` supported)
# ---------------------------------------------------------------------------


def build_cli_report(
    *,
    max_mib: float = FR_SPEC_TARGET_MIB,
    mall_mib: float = RX7800XT_MALL_MIB,
    ja_weight: float = 0.40,
    code_weight: float = 0.40,
    reasoning_weight: float = 0.20,
    write_vocab_bin: Path | None = None,
) -> dict[str, Any]:
    """Run full verification-cost-first optimization + SpecVocab mixture allocation."""
    if not (math.isfinite(mall_mib) and mall_mib > 0.0 and math.isfinite(max_mib) and max_mib > 0.0):
        raise ValueError(f"--max-mib ({max_mib}) and --mall-mib ({mall_mib}) must be finite and > 0")
    mall_bytes = int(round(mall_mib * 1024 * 1024))
    target_bytes = int(round(max_mib * 1024 * 1024))
    if target_bytes >= mall_bytes:
        raise ValueError(f"--max-mib ({max_mib}) must be strictly less than --mall-mib ({mall_mib})")

    weights = {
        DOMAIN_JA: float(ja_weight),
        DOMAIN_CODE: float(code_weight),
        DOMAIN_LCR: float(reasoning_weight),
    }

    optimizer = VerificationCostOptimizer(
        verify_lut_ms=DEFAULT_VERIFY_LUT_MS,
        mall_budget_bytes=mall_bytes,
        target_budget_bytes=target_bytes,
    )
    global_res = optimizer.optimize_global(enforce_target_budget=True)
    ceilings_export = export_curvek_k_ceilings(global_res)

    synth_dists = build_synthetic_domain_distributions()
    allocator = SpecVocabDomainAllocator(
        domain_weights=weights,
        mall_budget_bytes=mall_bytes,
        target_budget_bytes=target_bytes,
    )
    alloc_report = allocator.allocate(
        synth_dists, target_vocab_size=global_res.optimal_draft_vocab_size
    )

    written_bin_bytes: int | None = None
    if write_vocab_bin is not None:
        written_bin_bytes = allocator.write_draft_vocab_bin(
            write_vocab_bin, alloc_report.selected_ids
        )

    illusion_examples: list[dict[str, Any]] = []
    for phase_name, bucket_list in global_res.phase_bucket_analyses.items():
        for an in bucket_list:
            if an.illusion_detected:
                illusion_examples.append(
                    {
                        "phase": phase_name,
                        "ctx_bucket": an.ctx_bucket,
                        "ctx_label": CTX_BUCKET_LABELS[an.ctx_bucket],
                        "throughput_optimal_k": an.throughput_optimal_k,
                        "acceptance_optimal_k": an.acceptance_optimal_k,
                        "optimal_tok_per_s": round(an.optimal_tok_per_s, 3),
                        "acceptance_max_tok_per_s": round(an.acceptance_max_tok_per_s, 3),
                        "optimal_expected_accepted": round(an.optimal_expected_accepted, 4),
                        "acceptance_max_expected_accepted": round(
                            an.acceptance_max_expected_accepted, 4
                        ),
                        "illusion_penalty_tok_s": round(an.illusion_penalty_tok_s, 3),
                        "illusion_penalty_pct": round(an.illusion_penalty_pct, 2),
                    }
                )

    return {
        "model": "Qwen4-35B-A3B",
        "hardware": "RX 7800 XT (64 MiB MALL)",
        "constants": {
            "full_vocab_size": QWEN4_VOCAB_SIZE,
            "fr_spec_vocab_size": FR_SPEC_VOCAB_SIZE,
            "q4_k_row_bytes": Q4_K_DRAFT_ROW_BYTES,
            "fr_spec_mib": FR_SPEC_TARGET_MIB,
            "mall_mib": mall_mib,
        },
        "global_optimization": {
            "optimal_draft_vocab_size": global_res.optimal_draft_vocab_size,
            "optimal_draft_head_bytes": global_res.optimal_draft_head_bytes,
            "optimal_draft_head_mib": round(global_res.optimal_draft_head_mib, 4),
            "mall_resident": global_res.mall_resident,
            "optimal_draft_step_ms": round(global_res.optimal_draft_step_ms, 5),
            "weighted_tok_per_s": round(global_res.weighted_tok_per_s, 3),
            "weighted_expected_accepted": round(global_res.weighted_expected_accepted, 4),
            "weighted_coverage": round(global_res.weighted_coverage, 5),
            "vocab_sweep": list(global_res.vocab_sweep),
        },
        "acceptance_illusion_cases": illusion_examples,
        "specvocab_domain_allocation": alloc_report.to_summary_dict(),
        "curvek_k_ceilings": ceilings_export,
        "written_vocab_bin_bytes": written_bin_bytes,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="spec_vocab_optimizer.py",
        description=(
            "SpecVocab (Jul 2026) + MLSys 2026 verification-cost-first draft vocabulary "
            "& optimal-k optimizer for Qwen4-35B-A3B on RX 7800 XT."
        ),
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout.")
    parser.add_argument(
        "--max-mib",
        type=float,
        default=FR_SPEC_TARGET_MIB,
        help=f"Target draft head MiB ceiling (default {FR_SPEC_TARGET_MIB:.3f}, must be < --mall-mib).",
    )
    parser.add_argument(
        "--mall-mib",
        type=float,
        default=RX7800XT_MALL_MIB,
        help=f"Hardware MALL cache size in MiB (default {RX7800XT_MALL_MIB:.1f}).",
    )
    parser.add_argument("--ja-weight", type=float, default=0.40, help="JA domain weight (default 0.40).")
    parser.add_argument("--code-weight", type=float, default=0.40, help="Code domain weight (default 0.40).")
    parser.add_argument(
        "--reasoning-weight",
        type=float,
        default=0.20,
        help="Long-Context+Reasoning domain weight (default 0.20).",
    )
    parser.add_argument(
        "--write-vocab-bin",
        type=Path,
        default=None,
        help="Optional output path for PR #8282 uint32_t[] draft_vocab.bin.",
    )
    args = parser.parse_args(argv)

    report = build_cli_report(
        max_mib=args.max_mib,
        mall_mib=args.mall_mib,
        ja_weight=args.ja_weight,
        code_weight=args.code_weight,
        reasoning_weight=args.reasoning_weight,
        write_vocab_bin=args.write_vocab_bin,
    )

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        g = report["global_optimization"]
        a = report["specvocab_domain_allocation"]
        print(
            f"SpecVocab + MLSys 2026 Optimizer | Optimal V={g['optimal_draft_vocab_size']:,} "
            f"({g['optimal_draft_head_mib']:.3f} MiB < {args.mall_mib:.1f} MiB MALL) | "
            f"Weighted tok/s={g['weighted_tok_per_s']:.2f} | "
            f"Illusions caught={len(report['acceptance_illusion_cases'])}"
        )
        print(
            f"Domain Coverage (40/40/20): JA={a['domain_coverages']['ja']:.4f}, "
            f"Code={a['domain_coverages']['code']:.4f}, "
            f"LCR={a['domain_coverages']['long_context_reasoning']:.4f} | "
            f"Cov/MiB={a['coverage_per_mib']:.5f}"
        )
        print("CurveK k ceilings:", json.dumps(report["curvek_k_ceilings"]["k_ceilings"], ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
