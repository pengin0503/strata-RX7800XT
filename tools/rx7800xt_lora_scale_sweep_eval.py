#!/usr/bin/env python3
"""M9 6-Axis JA LoRA Scale Sweep & Pareto Auto-Selector CLI (hardware-free).

Evaluates candidate LoRA scales (default: 0.0, 0.5, 0.75, 1.0, 1.25) across 6 axes:
  1. ja_naturalness       (0..100, higher is better)
  2. ja_keigo             (0..100, higher is better)
  3. ja_code_mixed        (0..100, higher is better)
  4. en_regression_kld    (>= 0.0, hard gate <= 0.01)
  5. longctx_needle_pass  (0..3, hard gate == 3)
  6. latency_overhead_pct (>= 0.0, hard gate <= 3.0%)

Designed to generalize to any future model + JA LoRA pair on RX 7800 XT.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

MAX_EN_REGRESSION_KLD = 0.01
REQUIRED_NEEDLE_PASS = 3
MAX_LATENCY_OVERHEAD_PCT = 3.0


@dataclass(frozen=True)
class LoraScaleCandidate:
    scale: float
    ja_naturalness: float
    ja_keigo: float
    ja_code_mixed: float
    en_regression_kld: float
    longctx_needle_pass: int
    latency_overhead_pct: float


@dataclass(frozen=True)
class LoraScaleEvaluation:
    scale: float
    passed_gates: bool
    composite_ja_score: float
    failed_gates: Tuple[str, ...]


def evaluate_candidate(c: LoraScaleCandidate) -> LoraScaleEvaluation:
    failed: List[str] = []
    if c.en_regression_kld > MAX_EN_REGRESSION_KLD:
        failed.append(
            f"en_regression_kld={c.en_regression_kld:.4f} > {MAX_EN_REGRESSION_KLD:.4f}"
        )
    if c.longctx_needle_pass < REQUIRED_NEEDLE_PASS:
        failed.append(
            f"longctx_needle_pass={c.longctx_needle_pass} < {REQUIRED_NEEDLE_PASS}"
        )
    if c.latency_overhead_pct > MAX_LATENCY_OVERHEAD_PCT:
        failed.append(
            f"latency_overhead_pct={c.latency_overhead_pct:.2f}% > {MAX_LATENCY_OVERHEAD_PCT:.2f}%"
        )

    # Weighted 3-axis Japanese quality score (naturalness 40%, code-mixed 35%, keigo 25%)
    composite = round(
        0.40 * c.ja_naturalness + 0.35 * c.ja_code_mixed + 0.25 * c.ja_keigo, 3
    )
    return LoraScaleEvaluation(
        scale=c.scale,
        passed_gates=(len(failed) == 0),
        composite_ja_score=composite,
        failed_gates=tuple(failed),
    )


def select_best_lora_scale(
    candidates: Sequence[LoraScaleCandidate],
) -> Dict[str, Any]:
    evals = [evaluate_candidate(c) for c in candidates]
    passing = [e for e in evals if e.passed_gates]
    # Rank passing candidates by highest composite JA score, tie-breaking by lowest scale.
    passing.sort(key=lambda e: (-e.composite_ja_score, e.scale))

    recommended = passing[0] if passing else None
    return {
        "recommended_scale": recommended.scale if recommended else 0.0,
        "recommended_score": recommended.composite_ja_score if recommended else 0.0,
        "all_failed_fallback_to_zero": recommended is None,
        "evaluations": [asdict(e) for e in evals],
    }


def load_candidates(path: pathlib.Path) -> List[LoraScaleCandidate]:
    raw: List[Mapping[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    out: List[LoraScaleCandidate] = []
    for item in raw:
        out.append(
            LoraScaleCandidate(
                scale=float(item["scale"]),
                ja_naturalness=float(item["ja_naturalness"]),
                ja_keigo=float(item["ja_keigo"]),
                ja_code_mixed=float(item["ja_code_mixed"]),
                en_regression_kld=float(item["en_regression_kld"]),
                longctx_needle_pass=int(item["longctx_needle_pass"]),
                latency_overhead_pct=float(item["latency_overhead_pct"]),
            )
        )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="M9 6-Axis JA LoRA Scale Sweep & Pareto Auto-Selector"
    )
    parser.add_argument("--input", required=True, help="JSON file of scale sweep metrics")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    candidates = load_candidates(pathlib.Path(args.input))
    result = select_best_lora_scale(candidates)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(
            f"Recommended --lora-scale: {result['recommended_scale']} "
            f"(composite JA score={result['recommended_score']:.2f})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
