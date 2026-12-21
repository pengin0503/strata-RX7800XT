#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 kusuriya-labs
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
# dest: tools/streaming_gap_gate.py
#
# Streaming 300 ms max inter-token gap validator (STALL_GAP_MS) derived from
# MistVVK/XeStrata commit 56253eba5da656417677d34fc490acdc85ba2eba and
# kusuriya-labs/shelf (0a70273cc1c2a86bfe54079f9fde51d755da6916, MIT).
"""Validate streaming inter-token gap latency against the 300 ms stall gate."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

STALL_GAP_MS: float = 300.0


@dataclass(frozen=True)
class GapGateReport:
    token_count: int
    max_gap_ms: float
    stall_count: int
    threshold_ms: float
    passed: bool


def evaluate_timestamps_ms(
    timestamps_ms: Sequence[float],
    threshold_ms: float = STALL_GAP_MS,
) -> GapGateReport:
    """Compute max inter-token gap and count gaps strictly > threshold_ms."""
    if len(timestamps_ms) < 2:
        return GapGateReport(
            token_count=len(timestamps_ms),
            max_gap_ms=0.0,
            stall_count=0,
            threshold_ms=threshold_ms,
            passed=True,
        )
    max_gap = 0.0
    stalls = 0
    prev = float(timestamps_ms[0])
    for cur_raw in timestamps_ms[1:]:
        cur = float(cur_raw)
        gap = cur - prev
        if gap < 0.0:
            raise ValueError(f"timestamps must be non-decreasing: {prev} -> {cur}")
        if gap > max_gap:
            max_gap = gap
        if gap > threshold_ms:
            stalls += 1
        prev = cur
    return GapGateReport(
        token_count=len(timestamps_ms),
        max_gap_ms=round(max_gap, 3),
        stall_count=stalls,
        threshold_ms=threshold_ms,
        passed=(stalls == 0),
    )


def parse_input_text(text: str) -> list[float]:
    """Parse either a JSON array of millisecond timestamps or JSONL records."""
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        data = json.loads(stripped)
        if not isinstance(data, list):
            raise ValueError("JSON input must be a list of timestamps in ms")
        return [float(x) for x in data]

    timestamps: list[float] = []
    for lineno, line in enumerate(stripped.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("data:"):
            line = line[5:].strip()
            if line == "[DONE]":
                continue
        obj = json.loads(line)
        if isinstance(obj, (int, float)):
            timestamps.append(float(obj))
        elif isinstance(obj, dict):
            if "t_ms" in obj:
                timestamps.append(float(obj["t_ms"]))
            elif "ts_ms" in obj:
                timestamps.append(float(obj["ts_ms"]))
            elif "timestamp_ms" in obj:
                timestamps.append(float(obj["timestamp_ms"]))
            elif "t_s" in obj:
                timestamps.append(float(obj["t_s"]) * 1000.0)
            else:
                raise ValueError(f"line {lineno}: missing t_ms/ts_ms/timestamp_ms/t_s field")
        else:
            raise ValueError(f"line {lineno}: unsupported JSONL value type")
    return timestamps


def _run_self_test() -> int:
    # 1. Exactly at boundary (300.0 ms) must pass (gate flags > 300.0 ms).
    r_ok = evaluate_timestamps_ms([0.0, 120.0, 420.0, 719.9])
    assert r_ok.passed and r_ok.stall_count == 0 and r_ok.max_gap_ms == 300.0, r_ok

    # 2. Strictly over boundary (300.1 ms) must fail.
    r_fail = evaluate_timestamps_ms([0.0, 50.0, 350.1, 400.0])
    assert not r_fail.passed and r_fail.stall_count == 1 and r_fail.max_gap_ms == 300.1, r_fail

    # 3. Multiple stalls counted accurately.
    r_multi = evaluate_timestamps_ms([0.0, 400.0, 500.0, 950.0])
    assert not r_multi.passed and r_multi.stall_count == 2 and r_multi.max_gap_ms == 450.0, r_multi

    # 4. Single / empty streams pass cleanly.
    assert evaluate_timestamps_ms([]).passed
    assert evaluate_timestamps_ms([123.0]).passed

    # 5. JSONL parsing (including t_s conversion and SSE data: prefix).
    jsonl = '\n'.join([
        'data: {"t_ms": 0.0}',
        '{"ts_ms": 150.0}',
        '{"t_s": 0.35}',
        'data: [DONE]',
    ])
    parsed = parse_input_text(jsonl)
    r_jsonl = evaluate_timestamps_ms(parsed)
    assert r_jsonl.passed and r_jsonl.token_count == 3 and r_jsonl.max_gap_ms == 200.0, r_jsonl

    # 6. JSON array parsing.
    r_arr = evaluate_timestamps_ms(parse_input_text("[0, 100, 405.5]"))
    assert not r_arr.passed and r_arr.stall_count == 1 and r_arr.max_gap_ms == 305.5, r_arr

    # 7. Non-monotonic timestamps raise ValueError.
    try:
        evaluate_timestamps_ms([100.0, 50.0])
        raise AssertionError("expected ValueError for decreasing timestamps")
    except ValueError:
        pass

    print(
        f"streaming_gap_gate self-test: PASS "
        f"(threshold={STALL_GAP_MS:.1f}ms, cases=7)"
    )
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate streaming inter-token gap latency.")
    parser.add_argument("input", nargs="?", help="Path to JSON array or JSONL timestamp file")
    parser.add_argument("--threshold-ms", type=float, default=STALL_GAP_MS)
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit checks")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        return _run_self_test()

    if args.input:
        text = Path(args.input).read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()

    ts = parse_input_text(text)
    report = evaluate_timestamps_ms(ts, threshold_ms=args.threshold_ms)
    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        status = "PASS" if report.passed else "FAIL"
        print(
            f"streaming_gap_gate: {status} "
            f"(tokens={report.token_count}, max_gap_ms={report.max_gap_ms:.3f}, "
            f"stalls>{report.threshold_ms:.1f}ms={report.stall_count})"
        )
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
