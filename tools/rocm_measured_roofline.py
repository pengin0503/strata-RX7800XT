#!/usr/bin/env python3
"""Window-scoped Roofline analysis using explicitly supplied measured counters."""
import argparse
import json
import math
from pathlib import Path
import sys


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def positive(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
            f'invalid {label}')
    return value


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, f'invalid {label}')
    return value


def label(value, name):
    require(isinstance(value, str) and bool(value.strip()), f'missing {name}')
    return value


def analyze(trace, counters, calibration, *, target_tok_s=None):
    """No implicit hardware peaks, invented counters, or kernel critical-path attribution."""
    start = integer(trace['start_ns'], 'start timestamp')
    end = integer(trace['end_ns'], 'end timestamp', start+1)
    window = integer(trace['window_ns'], 'window length', 1)
    busy = integer(trace['kernel_busy_ns'], 'kernel busy time', 1)
    overlap = integer(trace['kernel_overlap_ns'], 'overlap')
    gap = integer(trace['uncovered_ns'], 'uncovered time')
    require(window == end-start == busy+gap and overlap <= busy, 'inconsistent timeline')
    digest = trace['trace_sha256']
    require(isinstance(digest, str) and len(digest) == 64 and
            all(c in '0123456789abcdef' for c in digest), 'missing trace digest')
    label(trace['agent'], 'agent')
    require(all(counters[k] == trace[k] for k in ('agent', 'start_ns', 'end_ns', 'trace_sha256')),
            'counter evidence must identify the same agent and window')
    require(counters['scope'] == 'full-window', 'counter scope must be full-window')
    label(counters['source'], 'counter source')
    label(calibration['source'], 'calibration source')
    kind = label(counters['operation_kind'], 'operation kind')
    require(calibration['operation_kind'] == kind, 'operation convention mismatch')
    if target_tok_s is not None or 'agent' in calibration:
        require(calibration.get('agent') == trace['agent'], 'calibration device mismatch')
    clock = None
    if target_tok_s is not None or 'clock_profile' in counters or 'clock_profile' in calibration:
        clock = label(counters.get('clock_profile'), 'clock profile')
        require(calibration.get('clock_profile') == clock, 'calibration clock profile mismatch')
    bases = [key for key in ('committed_tokens', 'fresh_prefill_tokens') if key in counters]
    require(len(bases) == 1, 'supply exactly one of committed_tokens and fresh_prefill_tokens')
    tokens = integer(counters[bases[0]], bases[0], 1)
    bw = positive(calibration['dram_bytes_per_s'], 'calibrated DRAM rate')
    throughput = positive(calibration['operations_per_s'], 'calibrated operation rate')
    sec = window / 1e9
    dram = counters.get('dram_bytes')
    ops = counters.get('operations')
    # A zero count is not accepted as evidence of zero traffic on a verify
    # window; this also avoids zero-read counter collection failures.
    mem_sec = positive(dram, 'DRAM bytes') / bw if dram is not None else None
    comp_sec = positive(ops, 'operations') / throughput if ops is not None else None
    mem_util = mem_sec/sec if mem_sec is not None else None
    comp_util = comp_sec/sec if comp_sec is not None else None
    for value in (mem_sec, comp_sec, mem_util, comp_util):
        if value is not None:
            positive(value, 'computed time or utilization')
    observed = positive(tokens/sec, 'observed rate')
    minimum = conditional = None
    if mem_util is None or comp_util is None:
        diagnosis = 'insufficient_counters'
    elif max(mem_util, comp_util) > 1.05:
        diagnosis = 'inconsistent_calibration_or_scope'
    else:
        memory_near = mem_util >= 0.8
        compute_near = comp_util >= 0.8
        if memory_near and compute_near:
            diagnosis = 'both_near_ceiling'
        elif memory_near:
            diagnosis = 'near_memory_ceiling'
        elif compute_near:
            diagnosis = 'near_compute_ceiling'
        else:
            diagnosis = 'headroom_unattributed'
        # Calibration is empirical, not an absolute peak. Even a small
        # measured exceedance invalidates a numeric conditional speed bound.
        if max(mem_util, comp_util) <= 1.0:
            minimum = positive(max(mem_sec, comp_sec)*1000, 'conditional time bound')
            conditional = positive(tokens/max(mem_sec, comp_sec), 'conditional token bound')
    # Invert both ceilings independently. Even perfect overlap cannot
    # compensate for exceeding one resource's whole-window budget.
    target = None
    if target_tok_s is not None:
        goal = positive(target_tok_s, 'target rate')
        if minimum is not None:
            b = positive(bw / goal, 'target DRAM budget')
            o = positive(throughput / goal, 'target operations budget')
            target = dict(tok_s=goal, window_ms=positive(tokens * 1000 / goal, 'target window'),
                          dram_bytes_per_token=b, ops_per_token=o,
                          dram_excess_per_token=max(0, dram / tokens - b),
                          ops_excess_per_token=max(0, ops / tokens - o))
    return dict(diagnosis=diagnosis, token_basis=bases[0], token_count=tokens,
                clock_profile=clock, target=target,
                dram_bytes_per_token=dram / tokens if dram is not None else None,
                operations_per_token=ops / tokens if ops is not None else None,
                agent=trace['agent'], trace_sha256=digest,
                start_ns=start, end_ns=end, operation_kind=kind,
                counter_source=counters['source'], calibration_source=calibration['source'],
                memory_utilization=mem_util, compute_utilization=comp_util,
                trace_gap_fraction=gap/window, kernel_overlap_fraction=overlap/window,
                observed_tokens_per_s=observed, roofline_minimum_ms=minimum,
                conditional_tokens_per_s=conditional,
                note='Scope and calibration compatibility are operator assertions. A near-ceiling indicator is not proof of the causal bottleneck. Conditional bounds assume unchanged work and calibrated rates; uncovered time is not proven idle or host stall.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trace', 'counters', 'calibration'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--target-tok-s', type=float,
                        help='invert empirical ceilings into per-token resource budgets for this window')
    a = parser.parse_args(argv)
    try:
        result = analyze(*(json.loads(getattr(a, k).read_text(encoding='utf-8'))
                           for k in ('trace', 'counters', 'calibration')), target_tok_s=a.target_tok_s)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        print(f'roofline blocked: {exc}', file=sys.stderr)
        return 4


if __name__ == '__main__':
    sys.exit(main())
