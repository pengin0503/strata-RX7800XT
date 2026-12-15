#!/usr/bin/env python3
"""Screen an existing Swift A/B arm across JA, code and long-context reports.

Read-only, stdlib-only. A candidate is not authorization to change defaults.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

CASES = ('ja', 'code', 'needle')
METRICS = ('prefill_ms', 'decode_ms', 'ttft_ms')
KLD_LIMIT = 0.006
DRAFT_VOCAB_TOKENS = 95324
OUTPUT_TOKENS = 256
VALID_VRAM_CAPS = (15360, 15872)
NEEDLE_MIN_TOKENS = 32511
SHORT_MAX_TOKENS = 2048
QUALITY_TOKENS = 8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x, minimum=0):
    require(type(x) in (int, float) and math.isfinite(x) and x >= minimum,
            'invalid numeric evidence')
    return x


def digest_ok(digest):
    return (isinstance(digest, str) and len(digest) == 64 and
            all(c in '0123456789abcdef' for c in digest))


def inspect(report, case, *, require_needle=True):
    require(report['status'] == 'measured; not a promotion gate', 'incomplete report')
    repeats = report['repeats']
    require(type(repeats) is int and repeats >= 3, 'need at least three pairs')
    prompt = report['prompt_tokens']
    require(type(prompt) is int and (prompt >= NEEDLE_MIN_TOKENS if case == 'needle' else 1 < prompt <= SHORT_MAX_TOKENS),
            'wrong prompt length for case')
    require(report['draft_tokens'] == DRAFT_VOCAB_TOKENS, 'wrong draft vocabulary')
    cap = report['vram']['cap_mib']
    require(cap in VALID_VRAM_CAPS, 'invalid VRAM cap')
    gates = report['gates']
    kld = gates['kld']
    values = report['quality_kl']
    require(kld['pass'] is True and len(values) == QUALITY_TOKENS and
            max(number(x) for x in values) == number(kld['max']) <=
            number(kld['limit']) <= KLD_LIMIT, 'KLD gate failed')
    require(gates['zero_ssd']['pass'] is True and
            number(gates['zero_ssd']['max_swap_used_kib']) == 0, 'swap gate failed')
    needle = gates['needle']
    require(not require_needle or case != 'needle' or (needle['pass'] is True and needle['passed'] == needle['total'] == 3),
            'independent needle 3/3 not supplied')
    require(needle['pass'] is not False, 'needle failed')
    runs, quality = report['runs'], report['quality_runs']
    require(len(runs) == 2 * repeats and [r['side'] for r in quality] == ['A', 'B'],
            'incomplete runs')
    for run in runs + quality:
        require(run['zero_ssd_pass'] is True and number(run['swap_used_kib_before']) ==
                number(run['swap_used_kib_after']) == 0, 'run swap gate failed')
        for metric in METRICS:
            require(number(run[metric]) > 0, 'nonpositive timing')
    inputs = dict(report['inputs'])
    require(digest_ok(inputs[report['commands']['A'][0]]['sha256']),
            'missing binary digest')
    normalized = {}
    hashes = []
    for side in 'AB':
        cmd = list(report['commands'][side])
        require(cmd.count('--tokens-file') == 1 and cmd.count('--max-new') == 1, 'ambiguous command')
        i = cmd.index('--tokens-file') + 1
        path = cmd[i]
        digest = inputs[path]['sha256']
        require(digest_ok(digest), 'missing prompt digest')
        hashes.append((path, digest))
        cmd[i] = '<prompt>'
        require(cmd[cmd.index('--max-new') + 1] == str(OUTPUT_TOKENS), 'unexpected output token count')
        normalized[side] = cmd
        require(report['env'][side]['STRATA_HIP_SAFE_CAP_MIB'] == str(cap), 'cap/env mismatch')
    require(hashes[0] == hashes[1], 'A/B prompt mismatch')
    del inputs[hashes[0][0]]
    # The existing runner hashes the binary and small files, but only records
    # size/mtime for large weights. This is screening, not cryptographic provenance.
    identity = {k: report[k] for k in ('arm', 'vram', 'profile', 'env', 'draft_tokens', 'target_vocab')}
    identity.update(inputs=inputs, commands=normalized,
                    gpu_power_profile=report.get('gpu_power_profile'),
                    decode_bin_tokens=report.get('decode_bin_tokens'))
    ratios = {m: [] for m in (*METRICS, 'total_ms')}
    for i in range(0, len(runs), 2):
        pair_runs = runs[i:i+2]
        require([r['side'] for r in pair_runs] == list('AB' if i % 4 == 0 else 'BA'),
                'invalid alternating A/B order')
        pair = {r['side']: r for r in pair_runs}
        for metric in METRICS:
            ratios[metric].append(number(pair['B'][metric] / pair['A'][metric]))
        ratios['total_ms'].append(number(
            number(pair['B']['prefill_ms'] + pair['B']['decode_ms']) /
            number(pair['A']['prefill_ms'] + pair['A']['decode_ms'])))
    stats = {m: {'median_ratio': statistics.median(v), 'worst_ratio': max(v)} for m, v in ratios.items()}
    return identity, hashes[0][1], stats


def evaluate(reports, min_gain=0.05, max_regression=0.03):
    """Paired ratios, equal case weights, fail closed on missing evidence."""
    try:
        require(0 < number(min_gain) < 1 and 0 <= number(max_regression) < 1, 'invalid thresholds')
        require(set(reports) == set(CASES), 'require ja, code and needle reports')
        stats, digests = {}, set()
        reference = None
        for case in CASES:
            identity, digest, stats[case] = inspect(reports[case], case)
            require(digest not in digests, 'duplicate prompt')
            digests.add(digest)
            if reference is None:
                reference = identity
            require(reference == identity, 'arm, assets or configuration changed across cases')
        gain = 1 - statistics.mean(s['total_ms']['median_ratio'] for s in stats.values())
        regression = any(m['median_ratio'] > 1 + max_regression for s in stats.values() for m in s.values())
        noisy = any(s['total_ms']['worst_ratio'] >= 1 for s in stats.values())
        verdict = 'reject' if regression else 'candidate' if gain >= min_gain and not noisy else 'hold'
        return dict(verdict=verdict, arm=reference['arm'], mean_latency_gain=gain,
                    cases=stats, min_gain=min_gain, max_regression=max_regression,
                    note='Relative to this arm A only; not a default-promotion gate.')
    except (ValueError, KeyError, TypeError, IndexError, OverflowError, ZeroDivisionError) as exc:
        return dict(verdict='blocked', reason=str(exc))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for case in CASES:
        parser.add_argument('--' + case, type=Path, required=True)
    parser.add_argument('--min-gain', type=float, default=0.05)
    parser.add_argument('--max-regression', type=float, default=0.03)
    args = parser.parse_args(argv)
    try:
        result = evaluate({c: json.loads(getattr(args, c).read_text(encoding='utf-8')) for c in CASES},
                          args.min_gain, args.max_regression)
    except (OSError, ValueError) as exc:
        result = dict(verdict='blocked', reason=str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return {'candidate': 0, 'hold': 2, 'reject': 3, 'blocked': 4}[result['verdict']]


if __name__ == '__main__':
    sys.exit(main())
