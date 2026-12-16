#!/usr/bin/env python3
"""Sub-second Physical ABBA Receipt & Invariant Verifier for strata-RX7800XT.

Validates paired A/B/B/A JSON receipts emitted by `bench_swift_q4lite.py` and
`swift_structural_search.py` on RX 7800 XT (gfx1101, Ubuntu 24.04.5 / ROCm 10.2).

Zero external dependencies (Python 3.10+ standard library only).

Exit codes:
  0 - PROMOTE_CANDIDATE (all invariants passed, statistically consistent speedup)
  1 - REJECT_SLOWER     (all invariants passed, candidate regressed)
  2 - INVALID_RECEIPT   (one or more hard physical/correctness invariants failed)
  3 - HOLD              (all invariants passed, speedup inconclusive / in noise band)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

VERDICT_PROMOTE = "PROMOTE_CANDIDATE"
VERDICT_HOLD = "HOLD"
VERDICT_REJECT = "REJECT_SLOWER"
VERDICT_INVALID = "INVALID_RECEIPT"

EXIT_CODES: dict[str, int] = {
    VERDICT_PROMOTE: 0,
    VERDICT_REJECT: 1,
    VERDICT_INVALID: 2,
    VERDICT_HOLD: 3,
}


@dataclasses.dataclass(frozen=True)
class VerifierConfig:
    """Thresholds and rules for ABBA receipt verification."""

    track: str = "auto"  # "auto", "A", or "B"
    min_pairs: int = 2  # Default 2 pairs = 4-run ABBA
    promote_min_ratio: float = 1.02  # >= +2.0% speedup to promote
    reject_max_ratio: float = 0.99  # <= -1.0% regression to reject
    track_a_max_delta_kld: float = 0.0  # Hard zero-drift invariant for Track A
    track_b_max_delta_kld: float = 0.01  # Default KLD ceiling for Track B
    track_b_min_needle: float = 0.95  # Default Needle pass rate / score floor for Track B
    max_wall_round_gap_ratio: float = 0.05  # Max |decode_wall_ms - round_sum_ms| / decode_wall_ms
    min_sign_consistency: float = 0.75  # Minimum fraction of winning pairs for >= 4 pairs (1.0 for <= 3)
    require_abba_order: bool = False  # If True, enforce strict A,B,B,A sequence pattern
    metric_key: str = "decode_tok_s"  # Higher-is-better throughput metric


@dataclasses.dataclass(frozen=True)
class Violation:
    """Single hard invariant violation."""

    code: str
    message: str
    run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "run_id": self.run_id,
        }


@dataclasses.dataclass(frozen=True)
class RunReceipt:
    """Normalized representation of a single benchmark run receipt."""

    run_id: str
    arm: str  # "A" (baseline) or "B" (candidate)
    pair_id: int | None
    order_index: int
    track: str | None
    decode_tok_s: float | None
    decode_wall_ms: float | None
    round_sum_ms: float | None
    expert_cache_slots: int | None
    b_only_dispatch_receipts: int | None
    ssd_spill_bytes: int | None
    swap_bytes: int | None
    prompt_token_ids: tuple[int, ...] | None
    output_token_ids: tuple[int, ...] | None
    prompt_token_sha256: str | None
    output_token_sha256: str | None
    delta_kld: float | None
    needle_score: float | None
    needle_passed: bool | None


@dataclasses.dataclass(frozen=True)
class StatsSummary:
    """Statistical summary of paired B/A measurements."""

    pair_count: int
    paired_ratios: tuple[float, ...]
    geomean_ratio: float | None
    median_ratio: float | None
    overall_median_ratio: float | None
    a_median: float | None
    b_median: float | None
    wins: int
    losses: int
    ties: int
    sign_consistency: float | None
    mann_whitney_u: float | None
    mann_whitney_p_two_sided: float | None
    rank_biserial: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_count": self.pair_count,
            "paired_ratios": [round(r, 6) for r in self.paired_ratios],
            "geomean_ratio": round(self.geomean_ratio, 6) if self.geomean_ratio is not None else None,
            "median_ratio": round(self.median_ratio, 6) if self.median_ratio is not None else None,
            "overall_median_ratio": (
                round(self.overall_median_ratio, 6) if self.overall_median_ratio is not None else None
            ),
            "a_median": round(self.a_median, 6) if self.a_median is not None else None,
            "b_median": round(self.b_median, 6) if self.b_median is not None else None,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "sign_consistency": (
                round(self.sign_consistency, 6) if self.sign_consistency is not None else None
            ),
            "mann_whitney_u": (
                round(self.mann_whitney_u, 6) if self.mann_whitney_u is not None else None
            ),
            "mann_whitney_p_two_sided": (
                round(self.mann_whitney_p_two_sided, 6)
                if self.mann_whitney_p_two_sided is not None
                else None
            ),
            "rank_biserial": (
                round(self.rank_biserial, 6) if self.rank_biserial is not None else None
            ),
        }


@dataclasses.dataclass(frozen=True)
class VerificationReport:
    """Final verification report returned by verify_abba_payload."""

    verdict: str
    exit_code: int
    track: str
    reason: str
    violations: tuple[Violation, ...]
    stats: StatsSummary
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            "track": self.track,
            "reason": self.reason,
            "violation_count": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
            "stats": self.stats.to_dict(),
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        if math.isfinite(f):
            return f
    return None


def _as_int_tuple(value: Any) -> tuple[int, ...] | None:
    if not isinstance(value, list):
        return None
    out: list[int] = []
    for item in value:
        iv = _as_int(item)
        if iv is None:
            return None
        out.append(iv)
    return tuple(out)


def _normalize_arm(raw_arm: Any) -> str:
    if not isinstance(raw_arm, str):
        return ""
    norm = raw_arm.strip().upper()
    if norm in {"A", "BASE", "BASELINE", "CONTROL", "REF", "REFERENCE"}:
        return "A"
    if norm in {"B", "CAND", "CANDIDATE", "OPT", "OPTIMIZED", "TREATMENT"}:
        return "B"
    return norm


def _extract_nested(record: dict[str, Any], *paths: tuple[str, ...]) -> Any:
    for path in paths:
        cur: Any = record
        found = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                found = False
                break
        if found and cur is not None:
            return cur
    return None


def _extract_dispatch_count(record: dict[str, Any]) -> int | None:
    direct = _extract_nested(
        record,
        ("b_only_dispatch_receipts",),
        ("dispatch_receipt_count",),
        ("witnessed_dispatch_receipts",),
        ("receipts", "b_only_dispatch_count"),
        ("receipts", "dispatch_count"),
        ("dispatch_receipts", "b_only_count"),
        ("dispatch_receipts", "count"),
    )
    iv = _as_int(direct)
    if iv is not None:
        return iv
    raw_receipts = _extract_nested(record, ("dispatch_receipts",), ("b_only_receipts",))
    if isinstance(raw_receipts, list):
        return len(raw_receipts)
    if isinstance(raw_receipts, dict):
        total = 0
        has_int = False
        for v in raw_receipts.values():
            cnt = _as_int(v)
            if cnt is not None:
                total += cnt
                has_int = True
        if has_int:
            return total
    return None


def _extract_round_sum_ms(record: dict[str, Any]) -> float | None:
    direct = _extract_nested(
        record,
        ("round_sum_ms",),
        ("timing", "round_sum_ms"),
        ("metrics", "round_sum_ms"),
    )
    fv = _as_float(direct)
    if fv is not None:
        return fv
    rounds = _extract_nested(
        record,
        ("round_times_ms",),
        ("timing", "round_times_ms"),
        ("rounds_ms",),
    )
    if isinstance(rounds, list) and rounds:
        vals: list[float] = []
        for item in rounds:
            rv = _as_float(item)
            if rv is None:
                return None
            vals.append(rv)
        return sum(vals)
    return None


def normalize_receipt(
    record: dict[str, Any],
    order_index: int,
    metric_key: str = "decode_tok_s",
) -> RunReceipt:
    """Normalize a raw JSON run dict from bench_swift_q4lite / swift_structural_search."""
    run_id = str(record.get("run_id") or record.get("id") or f"run_{order_index}")
    arm = _normalize_arm(
        _extract_nested(record, ("arm",), ("variant",), ("role",), ("label",))
    )
    pair_id = _as_int(_extract_nested(record, ("pair_id",), ("pair",), ("pair_index",)))

    raw_track = _extract_nested(record, ("track",), ("config", "track"))
    track = str(raw_track).strip().upper() if isinstance(raw_track, str) and raw_track.strip() else None

    decode_wall_ms = _as_float(
        _extract_nested(
            record,
            ("decode_wall_ms",),
            ("timing", "decode_wall_ms"),
            ("metrics", "decode_wall_ms"),
        )
    )
    round_sum_ms = _extract_round_sum_ms(record)

    prompt_ids = _as_int_tuple(
        _extract_nested(record, ("prompt_token_ids",), ("tokens", "prompt_ids"))
    )
    output_ids = _as_int_tuple(
        _extract_nested(record, ("output_token_ids",), ("tokens", "output_ids"))
    )

    prompt_sha = _extract_nested(record, ("prompt_token_sha256",), ("tokens", "prompt_sha256"))
    output_sha = _extract_nested(record, ("output_token_sha256",), ("tokens", "output_sha256"))
    prompt_sha_s = str(prompt_sha) if isinstance(prompt_sha, str) and prompt_sha else None
    output_sha_s = str(output_sha) if isinstance(output_sha, str) and output_sha else None

    decode_tok_s = _as_float(
        _extract_nested(
            record,
            (metric_key,),
            ("metrics", metric_key),
            ("decode_tok_s",),
            ("decode_tps",),
            ("metrics", "decode_tok_s"),
        )
    )
    if decode_tok_s is None and decode_wall_ms and decode_wall_ms > 0 and output_ids:
        decode_tok_s = len(output_ids) / (decode_wall_ms / 1000.0)

    expert_cache_slots = _as_int(
        _extract_nested(
            record,
            ("expert_cache_slots",),
            ("expert_cache_slot_count",),
            ("config", "expert_cache_slots"),
            ("args", "expert_cache_slots"),
        )
    )
    b_only_dispatch_receipts = _extract_dispatch_count(record)
    ssd_spill_bytes = _as_int(
        _extract_nested(
            record,
            ("ssd_spill_bytes",),
            ("memory", "ssd_spill_bytes"),
            ("telemetry", "ssd_spill_bytes"),
        )
    )
    swap_bytes = _as_int(
        _extract_nested(
            record,
            ("swap_bytes",),
            ("memory", "swap_bytes"),
            ("telemetry", "swap_bytes"),
        )
    )
    delta_kld = _as_float(
        _extract_nested(
            record,
            ("delta_kld",),
            ("kld", "delta_kld"),
            ("quality", "delta_kld"),
        )
    )
    needle_score = _as_float(
        _extract_nested(
            record,
            ("needle_score",),
            ("needle_pass_rate",),
            ("quality", "needle_score"),
            ("quality", "needle_pass_rate"),
        )
    )
    raw_needle_passed = _extract_nested(
        record,
        ("needle_passed",),
        ("quality", "needle_passed"),
    )
    needle_passed = raw_needle_passed if isinstance(raw_needle_passed, bool) else None

    return RunReceipt(
        run_id=run_id,
        arm=arm,
        pair_id=pair_id,
        order_index=order_index,
        track=track,
        decode_tok_s=decode_tok_s,
        decode_wall_ms=decode_wall_ms,
        round_sum_ms=round_sum_ms,
        expert_cache_slots=expert_cache_slots,
        b_only_dispatch_receipts=b_only_dispatch_receipts,
        ssd_spill_bytes=ssd_spill_bytes,
        swap_bytes=swap_bytes,
        prompt_token_ids=prompt_ids,
        output_token_ids=output_ids,
        prompt_token_sha256=prompt_sha_s,
        output_token_sha256=output_sha_s,
        delta_kld=delta_kld,
        needle_score=needle_score,
        needle_passed=needle_passed,
    )


def extract_runs_from_payload(payload: Any) -> tuple[list[dict[str, Any]], str | None]:
    """Extract raw run records and optional top-level track from JSON payload."""
    top_track: str | None = None
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)], None
    if not isinstance(payload, dict):
        return [], None

    raw_track = payload.get("track")
    if isinstance(raw_track, str) and raw_track.strip():
        top_track = raw_track.strip().upper()

    for key in ("runs", "abba", "receipts", "records"):
        val = payload.get(key)
        if isinstance(val, list):
            return [r for r in val if isinstance(r, dict)], top_track

    if isinstance(payload.get("baseline"), list) and isinstance(payload.get("candidate"), list):
        merged: list[dict[str, Any]] = []
        base_list = payload["baseline"]
        cand_list = payload["candidate"]
        max_len = max(len(base_list), len(cand_list))
        for idx in range(max_len):
            if idx < len(base_list) and isinstance(base_list[idx], dict):
                rec = dict(base_list[idx])
                rec.setdefault("arm", "A")
                rec.setdefault("pair_id", idx)
                merged.append(rec)
            if idx < len(cand_list) and isinstance(cand_list[idx], dict):
                rec = dict(cand_list[idx])
                rec.setdefault("arm", "B")
                rec.setdefault("pair_id", idx)
                merged.append(rec)
        return merged, top_track

    if "arm" in payload or "variant" in payload:
        return [payload], top_track

    return [], top_track


def mann_whitney_u_test(
    b_values: Sequence[float],
    a_values: Sequence[float],
) -> tuple[float, float, float]:
    """Compute Mann-Whitney U (for B > A), two-sided p-value, and rank-biserial r.

    Uses exact DP over rank-sum distributions when n_a + n_b <= 20 and there are
    no ties; falls back to tie-corrected normal approximation otherwise.
    """
    n_b = len(b_values)
    n_a = len(a_values)
    if n_b == 0 or n_a == 0:
        raise ValueError("Both arms must be non-empty for Mann-Whitney U test.")

    u_b = 0.0
    for b in b_values:
        for a in a_values:
            if b > a:
                u_b += 1.0
            elif b == a:
                u_b += 0.5

    u_a = float(n_b * n_a) - u_b
    u_min = min(u_b, u_a)
    rank_biserial = (2.0 * u_b) / float(n_b * n_a) - 1.0

    pooled = [(v, "B") for v in b_values] + [(v, "A") for v in a_values]
    pooled.sort(key=lambda item: item[0])
    tie_sizes: list[int] = []
    i = 0
    while i < len(pooled):
        j = i + 1
        while j < len(pooled) and pooled[j][0] == pooled[i][0]:
            j += 1
        tie_sizes.append(j - i)
        i = j

    has_ties = any(sz > 1 for sz in tie_sizes)
    n_total = n_b + n_a

    if not has_ties and n_total <= 20:
        max_u = n_b * n_a
        dp = [[0] * (max_u + 1) for _ in range(n_b + 1)]
        dp[0][0] = 1
        for idx in range(n_total):
            for k in range(min(idx + 1, n_b), 0, -1):
                a_before = (idx + 1) - k
                for u_val in range(a_before, max_u + 1):
                    dp[k][u_val] += dp[k - 1][u_val - a_before]
        total_ways = math.comb(n_total, n_b)
        u_int = int(round(u_min))
        tail_ways = sum(dp[n_b][u_val] for u_val in range(0, u_int + 1))
        p_two_sided = min(1.0, 2.0 * tail_ways / total_ways)
        return u_b, p_two_sided, rank_biserial

    mean_u = (n_b * n_a) / 2.0
    tie_term = sum(t**3 - t for t in tie_sizes)
    var_factor = (n_total + 1.0) - (
        tie_term / float(n_total * (n_total - 1)) if n_total > 1 else 0.0
    )
    var_u = (n_b * n_a / 12.0) * max(var_factor, 0.0)
    if var_u <= 0.0:
        return u_b, 1.0, rank_biserial
    z = (abs(u_b - mean_u) - 0.5) / math.sqrt(var_u)
    z = max(z, 0.0)
    p_two_sided = min(1.0, math.erfc(z / math.sqrt(2.0)))
    return u_b, p_two_sided, rank_biserial


def _pair_runs(runs: Sequence[RunReceipt]) -> tuple[list[tuple[RunReceipt, RunReceipt]], list[Violation]]:
    """Pair A and B runs by explicit pair_id (if all present) or ABBA block order."""
    violations: list[Violation] = []
    a_runs = [r for r in runs if r.arm == "A"]
    b_runs = [r for r in runs if r.arm == "B"]
    unknown = [r for r in runs if r.arm not in {"A", "B"}]

    for r in unknown:
        violations.append(
            Violation(
                code="INVALID_ARM",
                message=f"Run '{r.run_id}' has unrecognized arm '{r.arm}' (expected A or B).",
                run_id=r.run_id,
            )
        )

    if len(a_runs) != len(b_runs):
        violations.append(
            Violation(
                code="UNBALANCED_ARMS",
                message=f"Unbalanced arm counts: A={len(a_runs)}, B={len(b_runs)}.",
            )
        )
        return [], violations

    if not a_runs:
        violations.append(
            Violation(
                code="EMPTY_RECEIPTS",
                message="No A/B run receipts found.",
            )
        )
        return [], violations

    if all(r.pair_id is not None for r in runs):
        a_by_pair: dict[int, list[RunReceipt]] = {}
        b_by_pair: dict[int, list[RunReceipt]] = {}
        for r in a_runs:
            assert r.pair_id is not None
            a_by_pair.setdefault(r.pair_id, []).append(r)
        for r in b_runs:
            assert r.pair_id is not None
            b_by_pair.setdefault(r.pair_id, []).append(r)

        all_pair_ids = sorted(set(a_by_pair.keys()) | set(b_by_pair.keys()))
        pairs: list[tuple[RunReceipt, RunReceipt]] = []
        for pid in all_pair_ids:
            alist = a_by_pair.get(pid, [])
            blist = b_by_pair.get(pid, [])
            if len(alist) != 1 or len(blist) != 1:
                violations.append(
                    Violation(
                        code="BROKEN_PAIR_ID",
                        message=f"pair_id={pid} must contain exactly 1 A and 1 B (got A={len(alist)}, B={len(blist)}).",
                    )
                )
            else:
                pairs.append((alist[0], blist[0]))
        return pairs, violations

    pairs = list(zip(a_runs, b_runs))
    return pairs, violations


def _check_abba_sequence(runs: Sequence[RunReceipt]) -> Violation | None:
    if len(runs) % 4 != 0:
        return Violation(
            code="NON_ABBA_LENGTH",
            message=f"Strict ABBA order requires a multiple of 4 runs (got {len(runs)}).",
        )
    expected = ("A", "B", "B", "A")
    for idx, r in enumerate(runs):
        want = expected[idx % 4]
        if r.arm != want:
            return Violation(
                code="ABBA_ORDER_MISMATCH",
                message=f"Run index {idx} ('{r.run_id}') has arm '{r.arm}', expected '{want}' in ABBA order.",
                run_id=r.run_id,
            )
    return None


def _resolve_track(runs: Sequence[RunReceipt], top_track: str | None, config: VerifierConfig) -> str:
    if config.track.upper() in {"A", "B"}:
        return config.track.upper()
    if top_track in {"A", "B"}:
        return top_track
    for r in runs:
        if r.track in {"A", "B"}:
            return r.track
    return "A"


def _empty_stats() -> StatsSummary:
    return StatsSummary(
        pair_count=0,
        paired_ratios=(),
        geomean_ratio=None,
        median_ratio=None,
        overall_median_ratio=None,
        a_median=None,
        b_median=None,
        wins=0,
        losses=0,
        ties=0,
        sign_consistency=None,
        mann_whitney_u=None,
        mann_whitney_p_two_sided=None,
        rank_biserial=None,
    )


def verify_abba_payload(
    payload: Any,
    config: VerifierConfig | None = None,
) -> VerificationReport:
    """Verify an ABBA JSON payload and return a structured VerificationReport."""
    t0 = time.perf_counter()
    cfg = config or VerifierConfig()
    raw_records, top_track = extract_runs_from_payload(payload)
    runs = [normalize_receipt(rec, idx, cfg.metric_key) for idx, rec in enumerate(raw_records)]
    track = _resolve_track(runs, top_track, cfg)

    violations: list[Violation] = []

    if not runs:
        violations.append(
            Violation(code="EMPTY_RECEIPTS", message="Input payload contains no run receipts.")
        )
        return VerificationReport(
            verdict=VERDICT_INVALID,
            exit_code=EXIT_CODES[VERDICT_INVALID],
            track=track,
            reason="No run receipts found in input.",
            violations=tuple(violations),
            stats=_empty_stats(),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if cfg.require_abba_order:
        order_err = _check_abba_sequence(runs)
        if order_err is not None:
            violations.append(order_err)

    pairs, pair_violations = _pair_runs(runs)
    violations.extend(pair_violations)

    if len(pairs) < cfg.min_pairs:
        violations.append(
            Violation(
                code="INSUFFICIENT_PAIRS",
                message=f"Found {len(pairs)} paired runs, fewer than required min_pairs={cfg.min_pairs}.",
            )
        )

    # 1. Per-run hard physical invariants.
    observed_slots: dict[int, list[str]] = {}
    for r in runs:
        if r.decode_tok_s is None or r.decode_tok_s <= 0.0:
            violations.append(
                Violation(
                    code="INVALID_THROUGHPUT",
                    message=f"Run '{r.run_id}' missing or non-positive '{cfg.metric_key}' ({r.decode_tok_s}).",
                    run_id=r.run_id,
                )
            )

        if r.expert_cache_slots is None or r.expert_cache_slots < 0:
            violations.append(
                Violation(
                    code="MISSING_EXPERT_CACHE_SLOTS",
                    message=f"Run '{r.run_id}' missing valid expert_cache_slots.",
                    run_id=r.run_id,
                )
            )
        else:
            observed_slots.setdefault(r.expert_cache_slots, []).append(r.run_id)

        if r.ssd_spill_bytes is None:
            violations.append(
                Violation(
                    code="MISSING_SSD_SPILL_TELEMETRY",
                    message=f"Run '{r.run_id}' missing ssd_spill_bytes telemetry.",
                    run_id=r.run_id,
                )
            )
        elif r.ssd_spill_bytes != 0:
            violations.append(
                Violation(
                    code="SSD_SPILL_DETECTED",
                    message=f"Run '{r.run_id}' reported ssd_spill_bytes={r.ssd_spill_bytes} (hard invariant: 0).",
                    run_id=r.run_id,
                )
            )

        if r.swap_bytes is None:
            violations.append(
                Violation(
                    code="MISSING_SWAP_TELEMETRY",
                    message=f"Run '{r.run_id}' missing swap_bytes telemetry.",
                    run_id=r.run_id,
                )
            )
        elif r.swap_bytes != 0:
            violations.append(
                Violation(
                    code="SWAP_DETECTED",
                    message=f"Run '{r.run_id}' reported swap_bytes={r.swap_bytes} (hard invariant: 0).",
                    run_id=r.run_id,
                )
            )

        if r.arm == "B":
            if r.b_only_dispatch_receipts is None or r.b_only_dispatch_receipts <= 0:
                violations.append(
                    Violation(
                        code="MISSING_DISPATCH_RECEIPT",
                        message=(
                            f"Candidate run '{r.run_id}' must witness b_only_dispatch_receipts > 0 "
                            f"(got {r.b_only_dispatch_receipts})."
                        ),
                        run_id=r.run_id,
                    )
                )
        elif r.arm == "A":
            if r.b_only_dispatch_receipts is not None and r.b_only_dispatch_receipts > 0:
                violations.append(
                    Violation(
                        code="CONTAMINATED_BASELINE_RECEIPT",
                        message=(
                            f"Baseline run '{r.run_id}' witnessed B-only dispatch receipts "
                            f"({r.b_only_dispatch_receipts} > 0)."
                        ),
                        run_id=r.run_id,
                    )
                )

        if r.decode_wall_ms is not None and r.round_sum_ms is not None:
            if r.decode_wall_ms <= 0.0:
                violations.append(
                    Violation(
                        code="INVALID_WALL_TIME",
                        message=f"Run '{r.run_id}' has non-positive decode_wall_ms={r.decode_wall_ms}.",
                        run_id=r.run_id,
                    )
                )
            else:
                gap_ratio = abs(r.decode_wall_ms - r.round_sum_ms) / r.decode_wall_ms
                if gap_ratio > cfg.max_wall_round_gap_ratio:
                    violations.append(
                        Violation(
                            code="WALL_ROUND_GAP_EXCEEDED",
                            message=(
                                f"Run '{r.run_id}' decode_wall_ms={r.decode_wall_ms:.2f} vs "
                                f"round_sum_ms={r.round_sum_ms:.2f} gap={gap_ratio:.2%} > "
                                f"{cfg.max_wall_round_gap_ratio:.2%}."
                            ),
                            run_id=r.run_id,
                        )
                    )

    if len(observed_slots) > 1:
        slot_summary = ", ".join(
            f"{slots} ({','.join(rids)})" for slots, rids in sorted(observed_slots.items())
        )
        violations.append(
            Violation(
                code="EXPERT_CACHE_SLOT_MISMATCH",
                message=f"Mismatched expert_cache_slots across runs: {slot_summary}.",
            )
        )

    # 2. Pairwise correctness invariants (Track A exact tokens + KLD=0; Track B KLD + Needle).
    for idx, (a_run, b_run) in enumerate(pairs):
        if a_run.prompt_token_ids is not None and b_run.prompt_token_ids is not None:
            if not a_run.prompt_token_ids:
                violations.append(
                    Violation(
                        code="EMPTY_PROMPT_TOKENS",
                        message=f"Pair {idx} ('{a_run.run_id}') has empty prompt_token_ids.",
                        run_id=a_run.run_id,
                    )
                )
            elif a_run.prompt_token_ids != b_run.prompt_token_ids:
                violations.append(
                    Violation(
                        code="PROMPT_TOKEN_MISMATCH",
                        message=(
                            f"Pair {idx} ('{a_run.run_id}' vs '{b_run.run_id}') prompt_token_ids differ."
                        ),
                        run_id=b_run.run_id,
                    )
                )
        elif a_run.prompt_token_sha256 and b_run.prompt_token_sha256:
            if a_run.prompt_token_sha256 != b_run.prompt_token_sha256:
                violations.append(
                    Violation(
                        code="PROMPT_TOKEN_MISMATCH",
                        message=(
                            f"Pair {idx} ('{a_run.run_id}' vs '{b_run.run_id}') prompt_token_sha256 differ."
                        ),
                        run_id=b_run.run_id,
                    )
                )
        else:
            violations.append(
                Violation(
                    code="MISSING_PROMPT_TOKENS",
                    message=f"Pair {idx} ('{a_run.run_id}' vs '{b_run.run_id}') missing prompt_token_ids/sha256.",
                    run_id=b_run.run_id,
                )
            )

        if track == "A":
            if a_run.output_token_ids is not None and b_run.output_token_ids is not None:
                if not a_run.output_token_ids:
                    violations.append(
                        Violation(
                            code="EMPTY_OUTPUT_TOKENS",
                            message=f"Pair {idx} ('{a_run.run_id}') has empty output_token_ids.",
                            run_id=a_run.run_id,
                        )
                    )
                elif a_run.output_token_ids != b_run.output_token_ids:
                    violations.append(
                        Violation(
                            code="OUTPUT_TOKEN_MISMATCH",
                            message=(
                                f"Track A pair {idx} ('{a_run.run_id}' vs '{b_run.run_id}') "
                                f"output_token_ids differ."
                            ),
                            run_id=b_run.run_id,
                        )
                    )
            elif a_run.output_token_sha256 and b_run.output_token_sha256:
                if a_run.output_token_sha256 != b_run.output_token_sha256:
                    violations.append(
                        Violation(
                            code="OUTPUT_TOKEN_MISMATCH",
                            message=(
                                f"Track A pair {idx} ('{a_run.run_id}' vs '{b_run.run_id}') "
                                f"output_token_sha256 differ."
                            ),
                            run_id=b_run.run_id,
                        )
                    )
            else:
                violations.append(
                    Violation(
                        code="MISSING_OUTPUT_TOKENS",
                        message=f"Track A pair {idx} ('{a_run.run_id}' vs '{b_run.run_id}') missing output_token_ids/sha256.",
                        run_id=b_run.run_id,
                    )
                )

            if b_run.delta_kld is not None and b_run.delta_kld > cfg.track_a_max_delta_kld:
                violations.append(
                    Violation(
                        code="KLD_DRIFT",
                        message=(
                            f"Track A run '{b_run.run_id}' delta_kld={b_run.delta_kld:.6g} > "
                            f"{cfg.track_a_max_delta_kld:.6g}."
                        ),
                        run_id=b_run.run_id,
                    )
                )
        else:
            if b_run.delta_kld is None:
                violations.append(
                    Violation(
                        code="MISSING_KLD_METRIC",
                        message=f"Track B run '{b_run.run_id}' missing delta_kld.",
                        run_id=b_run.run_id,
                    )
                )
            elif b_run.delta_kld > cfg.track_b_max_delta_kld:
                violations.append(
                    Violation(
                        code="KLD_DRIFT",
                        message=(
                            f"Track B run '{b_run.run_id}' delta_kld={b_run.delta_kld:.6g} > "
                            f"{cfg.track_b_max_delta_kld:.6g}."
                        ),
                        run_id=b_run.run_id,
                    )
                )

            if b_run.needle_passed is False:
                violations.append(
                    Violation(
                        code="NEEDLE_FAILED",
                        message=f"Track B run '{b_run.run_id}' reported needle_passed=False.",
                        run_id=b_run.run_id,
                    )
                )
            elif b_run.needle_score is not None:
                if b_run.needle_score < cfg.track_b_min_needle:
                    violations.append(
                        Violation(
                            code="NEEDLE_BELOW_THRESHOLD",
                            message=(
                                f"Track B run '{b_run.run_id}' needle_score={b_run.needle_score:.4f} < "
                                f"{cfg.track_b_min_needle:.4f}."
                            ),
                            run_id=b_run.run_id,
                        )
                    )
            elif b_run.needle_passed is None:
                violations.append(
                    Violation(
                        code="MISSING_NEEDLE_METRIC",
                        message=f"Track B run '{b_run.run_id}' missing needle_score / needle_passed.",
                        run_id=b_run.run_id,
                    )
                )

    # 3. Paired statistics.
    valid_pairs = [
        (a, b)
        for a, b in pairs
        if a.decode_tok_s is not None
        and a.decode_tok_s > 0.0
        and b.decode_tok_s is not None
        and b.decode_tok_s > 0.0
    ]
    if valid_pairs:
        a_vals = [float(a.decode_tok_s) for a, _ in valid_pairs]  # type: ignore[arg-type]
        b_vals = [float(b.decode_tok_s) for _, b in valid_pairs]  # type: ignore[arg-type]
        ratios = [b / a for a, b in zip(a_vals, b_vals)]
        geomean_ratio = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        median_ratio = float(statistics.median(ratios))
        a_med = float(statistics.median(a_vals))
        b_med = float(statistics.median(b_vals))
        overall_median_ratio = b_med / a_med
        wins = sum(1 for r in ratios if r > 1.0)
        losses = sum(1 for r in ratios if r < 1.0)
        ties = sum(1 for r in ratios if r == 1.0)
        sign_consistency = wins / len(ratios)
        u_b, p_val, rank_biserial = mann_whitney_u_test(b_vals, a_vals)
        stats = StatsSummary(
            pair_count=len(valid_pairs),
            paired_ratios=tuple(ratios),
            geomean_ratio=geomean_ratio,
            median_ratio=median_ratio,
            overall_median_ratio=overall_median_ratio,
            a_median=a_med,
            b_median=b_med,
            wins=wins,
            losses=losses,
            ties=ties,
            sign_consistency=sign_consistency,
            mann_whitney_u=u_b,
            mann_whitney_p_two_sided=p_val,
            rank_biserial=rank_biserial,
        )
    else:
        stats = _empty_stats()

    # 4. Verdict synthesis.
    if violations:
        verdict = VERDICT_INVALID
        codes = ", ".join(dict.fromkeys(v.code for v in violations))
        reason = f"Failed {len(violations)} hard invariant(s): {codes}."
    else:
        assert stats.geomean_ratio is not None
        assert stats.median_ratio is not None
        assert stats.sign_consistency is not None
        assert stats.rank_biserial is not None

        required_sign = 1.0 if stats.pair_count <= 3 else cfg.min_sign_consistency
        loss_consistency = stats.losses / stats.pair_count

        if (
            stats.geomean_ratio >= cfg.promote_min_ratio
            and stats.median_ratio >= cfg.promote_min_ratio
            and stats.sign_consistency >= required_sign
            and stats.rank_biserial > 0.0
        ):
            verdict = VERDICT_PROMOTE
            pct = (stats.geomean_ratio - 1.0) * 100.0
            reason = (
                f"Consistent speedup: geomean={stats.geomean_ratio:.4f}x ({pct:+.2f}%), "
                f"median={stats.median_ratio:.4f}x, wins={stats.wins}/{stats.pair_count}, "
                f"r_rb={stats.rank_biserial:+.2f}."
            )
        elif (
            stats.geomean_ratio <= cfg.reject_max_ratio
            or (
                stats.median_ratio <= cfg.reject_max_ratio
                and loss_consistency >= required_sign
                and stats.rank_biserial < 0.0
            )
        ):
            verdict = VERDICT_REJECT
            pct = (stats.geomean_ratio - 1.0) * 100.0
            reason = (
                f"Candidate regressed: geomean={stats.geomean_ratio:.4f}x ({pct:+.2f}%), "
                f"median={stats.median_ratio:.4f}x, losses={stats.losses}/{stats.pair_count}, "
                f"r_rb={stats.rank_biserial:+.2f}."
            )
        else:
            verdict = VERDICT_HOLD
            pct = (stats.geomean_ratio - 1.0) * 100.0
            reason = (
                f"Inconclusive / noise band: geomean={stats.geomean_ratio:.4f}x ({pct:+.2f}%), "
                f"median={stats.median_ratio:.4f}x, wins={stats.wins}/{stats.pair_count}, "
                f"r_rb={stats.rank_biserial:+.2f}. Collect additional ABBA pairs."
            )

    return VerificationReport(
        verdict=verdict,
        exit_code=EXIT_CODES[verdict],
        track=track,
        reason=reason,
        violations=tuple(violations),
        stats=stats,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def load_payload_from_paths(paths: Iterable[Path]) -> Any:
    """Load one combined ABBA JSON file or merge multiple per-run JSON files."""
    path_list = list(paths)
    if len(path_list) == 1:
        return json.loads(path_list[0].read_text(encoding="utf-8"))

    merged_runs: list[dict[str, Any]] = []
    detected_track: str | None = None
    for path in path_list:
        data = json.loads(path.read_text(encoding="utf-8"))
        runs, track = extract_runs_from_payload(data)
        if track and not detected_track:
            detected_track = track
        merged_runs.extend(runs)
    result: dict[str, Any] = {"runs": merged_runs}
    if detected_track:
        result["track"] = detected_track
    return result


def format_human_report(report: VerificationReport) -> str:
    """Render a compact, terminal-friendly report."""
    lines = [
        f"VERDICT: {report.verdict} (track={report.track}, elapsed={report.elapsed_ms:.2f} ms)",
        f"REASON : {report.reason}",
    ]
    st = report.stats
    if st.pair_count > 0 and st.geomean_ratio is not None and st.median_ratio is not None:
        lines.append(
            f"STATS  : pairs={st.pair_count} | geomean={st.geomean_ratio:.4f}x | "
            f"median={st.median_ratio:.4f}x | A_med={st.a_median:.2f} | B_med={st.b_median:.2f} | "
            f"W/L/T={st.wins}/{st.losses}/{st.ties} | U={st.mann_whitney_u:.1f} "
            f"(p={st.mann_whitney_p_two_sided:.4f}, r_rb={st.rank_biserial:+.2f})"
        )
    if report.violations:
        lines.append(f"VIOLATIONS ({len(report.violations)}):")
        for v in report.violations:
            prefix = f"[{v.run_id}] " if v.run_id else ""
            lines.append(f"  - {v.code}: {prefix}{v.message}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sub-second Physical ABBA Receipt & Invariant Verifier for strata-RX7800XT."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Path(s) to a combined ABBA JSON receipt file or multiple per-run JSON files.",
    )
    parser.add_argument(
        "--track",
        choices=("auto", "A", "B"),
        default="auto",
        help="Verification track: A (exact token IDs, Delta-KLD=0), B (KLD + Needle), or auto.",
    )
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=2,
        help="Minimum number of A/B pairs required (default: 2 for ABBA).",
    )
    parser.add_argument(
        "--promote-min-ratio",
        type=float,
        default=1.02,
        help="Minimum B/A geomean & median ratio for PROMOTE_CANDIDATE (default: 1.02).",
    )
    parser.add_argument(
        "--reject-max-ratio",
        type=float,
        default=0.99,
        help="Maximum B/A ratio for REJECT_SLOWER (default: 0.99).",
    )
    parser.add_argument(
        "--max-kld",
        type=float,
        default=None,
        help="Override Delta-KLD ceiling (defaults: 0.0 for Track A, 0.01 for Track B).",
    )
    parser.add_argument(
        "--min-needle",
        type=float,
        default=0.95,
        help="Minimum Needle pass rate / score for Track B (default: 0.95).",
    )
    parser.add_argument(
        "--max-wall-round-gap",
        type=float,
        default=0.05,
        help="Maximum allowed |decode_wall_ms - round_sum_ms| / decode_wall_ms ratio (default: 0.05).",
    )
    parser.add_argument(
        "--require-abba-order",
        action="store_true",
        help="Enforce strict A, B, B, A ordering across runs.",
    )
    parser.add_argument(
        "--metric",
        default="decode_tok_s",
        help="Throughput metric key to evaluate (default: decode_tok_s).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON report to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        payload = load_payload_from_paths(args.inputs)
    except (OSError, json.JSONDecodeError) as exc:
        err = {
            "verdict": VERDICT_INVALID,
            "exit_code": EXIT_CODES[VERDICT_INVALID],
            "error": f"Failed to read input receipt JSON: {exc}",
        }
        if args.json_output:
            print(json.dumps(err, indent=2))
        else:
            print(f"VERDICT: {VERDICT_INVALID}\nERROR  : {err['error']}", file=sys.stderr)
        return EXIT_CODES[VERDICT_INVALID]

    cfg = VerifierConfig(
        track=args.track,
        min_pairs=args.min_pairs,
        promote_min_ratio=args.promote_min_ratio,
        reject_max_ratio=args.reject_max_ratio,
        track_a_max_delta_kld=0.0 if args.max_kld is None else args.max_kld,
        track_b_max_delta_kld=0.01 if args.max_kld is None else args.max_kld,
        track_b_min_needle=args.min_needle,
        max_wall_round_gap_ratio=args.max_wall_round_gap,
        require_abba_order=args.require_abba_order,
        metric_key=args.metric,
    )

    report = verify_abba_payload(payload, cfg)
    if args.json_output:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_human_report(report))
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
