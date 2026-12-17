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
from types import SimpleNamespace

if __package__:
    from . import bench_swift_q4lite as bench
else:
    import bench_swift_q4lite as bench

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


FIELDS = ('campaign_proof', 'device_filters', 'asset_layout', 'mtp_expert_layout', 'session3_controls',
          'arm', 'repeats', 'vram', 'profile', 'decode_bin_tokens', 'draft_tokens',
          'prompt_tokens', 'prompt_ids_sha256', 'target_vocab', 'inputs', 'commands', 'env')


def snapshot(report):
    return {k: report[k] for k in FIELDS} | {k: report.get(k) for k in ('gpu_power_profile', 'inplace_receipt')}


def option(cmd, flag):
    require(isinstance(cmd, list) and cmd.count(flag) == 1, f'missing or ambiguous {flag}')
    return cmd[cmd.index(flag) + 1]


def identity(report, case):
    """One contract for plans and measurements, including the actual A/B contrast."""
    normalized = snapshot(report)
    require(type(report['campaign_proof']) is int and report['campaign_proof'] == 1 and
            report['session3_controls'] is False, 'need --campaign-proof without Session 3 overrides')
    filters = normalized['device_filters']
    require(isinstance(filters, dict) and set(filters) == set(bench.CAMPAIGN_FILTERS) and
            all(v is None or isinstance(v, str) for v in filters.values()), 'unknown GPU visibility')
    inplace = normalized['inplace_receipt']
    require((report['asset_layout'] == 'packed-experts' and inplace is None) or
            (report['asset_layout'] == 'native-gguf-in-place' and isinstance(inplace, str) and inplace),
            'unverified pack layout')
    require(report['mtp_expert_layout'] in ('Q4_K/Q4_K', 'Q4_0/Q4_0'), 'unverified drafter layout')
    repeats = report['repeats']
    require(type(repeats) is int and repeats >= 3, 'need at least three pairs')
    prompt = normalized.pop('prompt_tokens')
    require(type(prompt) is int and (prompt >= NEEDLE_MIN_TOKENS if case == 'needle' else 1 < prompt <= SHORT_MAX_TOKENS),
            'wrong prompt length for case')
    require(type(report['draft_tokens']) is int and report['draft_tokens'] == DRAFT_VOCAB_TOKENS and type(report['target_vocab']) is int and
            report['target_vocab'] == 248320, 'wrong vocabulary')
    cap = report['vram']['cap_mib']
    require(type(cap) is int and cap in VALID_VRAM_CAPS, 'invalid VRAM cap')
    require(type(report['decode_bin_tokens']) is int and report['decode_bin_tokens'] == 0, 'campaign needs untraced measurements')
    expected_profile = 'headless' if cap == bench.HEADLESS_CAP_MIB else 'display'
    require(report['profile'] == 'Linux-ROCm10.2-' + expected_profile, 'cap/profile mismatch')
    arm = report['arm']
    require(arm in bench.ARMS, 'unknown campaign arm')
    env = dict(zip('AB', bench.arm_env(arm, cap)))
    for side in 'AB':
        env[side]['STRATA_DECODE_WALL_RECEIPT'] = '1'
    if arm == 'lt-warm':
        for side in 'AB':
            env[side]['STRATA_HIPBLASLT_TUNING'] = report['env']['A']['STRATA_HIPBLASLT_TUNING']
    if arm == 'nibble-layer':
        layer = report['env']['B']['STRATA_HIP_NIBBLE_LAYER']
        require(0 <= int(layer) < 40, 'invalid nibble layer')
        env['B']['STRATA_HIP_NIBBLE_LAYER'] = layer
    require(report['env'] == env, 'wrong treatment or environment')

    # Reconstruct commands using the runner, rather than accepting a different
    # B binary, prefill/context budget or spec/suffix width on every case.
    a, b = (report['commands'][side] for side in 'AB')
    require(all(isinstance(cmd, list) and all(isinstance(t, str) and t for t in cmd) for cmd in (a, b)),
            'invalid command')
    inputs = normalized['inputs'] = dict(report['inputs'])
    args = SimpleNamespace(
        arm=arm, binary=a[0], inplace_receipt=inplace, tokens=option(a, '--tokens-file'), max_new=OUTPUT_TOKENS,
        max_context=int(option(a, '--max-context')), profile=option(a, '--expert-profile'),
        candidate_profile=option(b, '--expert-profile') if arm == 'profile' else None,
        compute_card=report['gpu_power_profile']['card'] if arm == 'compute-profile' else None,
        lt_tuning=env['A'].get('STRATA_HIPBLASLT_TUNING'),
        kv_resident=int(option(a, '--kv-resident')) if '--kv-resident' in a else 0,
        pack=option(a, '--pack'), native=option(a, '--native'), ple=option(a, '--ple-gguf'),
        mtp=option(a, '--mtp'), vocab=option(a, '--mtp-draft-vocab'))
    require(prompt + OUTPUT_TOKENS <= args.max_context <= 1048576, 'insufficient context')
    required = list(map(str, bench.input_files(args, [args.tokens], args.candidate_profile)))
    require(set(required) == set(inputs) and len(set(required)) == len(required), 'campaign asset set mismatch')
    for path in required:
        entry = inputs[path]
        require(type(entry['bytes']) is int and entry['bytes'] > 0 and type(entry['mtime_ns']) is int,
                'invalid input provenance')
        require(digest_ok(entry['sha256']), 'missing input digest')
    require(report['commands'] == {s: bench.command(args, s) for s in 'AB'}, 'unexpected campaign commands')
    require(a != b or env['A'] != env['B'], 'identical treatment')
    raw = inputs.pop(args.tokens)['sha256']
    ids = normalized.pop('prompt_ids_sha256')
    require(digest_ok(raw) and digest_ok(ids), 'missing prompt digest')
    args.tokens = '<prompt>'
    normalized['commands'] = {s: bench.command(args, s) for s in 'AB'}
    return normalized, (raw, ids)


def validate_run(run, arm, prompt, count, label):
    require(run['label'] == label, 'wrong sample label')
    require(run['zero_ssd_pass'] is True and all(number(run[k]) == 0 for k in (
        'swap_used_kib_before', 'swap_used_kib_after', 'expert_prefill_file_bytes',
        'expert_file_reads', 'expert_decode_file_reads', 'expert_decode_file_mb')), 'run spill or swap')
    before, after = run['swap_before'], run['swap_after']
    require(len(before) == len(after) == 2 and before == after and
            all(type(v) is int and v >= 0 for v in (*before, *after)), 'swap counters changed')
    prefill, decode, ttft = (number(run[k]) for k in METRICS)
    wall = number(run['process_seconds']) * 1000
    require(0 < prefill <= ttft <= wall + 0.05 and 0 < decode and prefill + decode <= wall + 0.1,
            'inconsistent run times')
    bench.check_rate('prefill', prompt-1, prefill, number(run['prefill']))
    bench.check_rate('decode', count, decode, number(run['decode']))
    require('decode_bins' not in run, 'traced measurement')
    require(type(run['output_tokens']) is int and run['output_tokens'] == count and
            type(run['eos_tokens']) is int and run['eos_tokens'] == 0, 'short or post-EOS output')
    require(digest_ok(run['output_sha256_le_i32']) and digest_ok(run['prefix8_sha256_le_i32']),
            'invalid output digest')
    if count == QUALITY_TOKENS:
        require(run['output_sha256_le_i32'] == run['prefix8_sha256_le_i32'], 'invalid quality prefix')
    bench.check_native_gpu(run['native_gpu'])
    us, drain = run['decode_wall_us'], run['final_drain_us']
    require(type(us) is int and type(drain) is int and 0 <= drain < us and
            decode * 1000 <= us - drain + 51 and prefill * 1000 + us <= wall * 1000 + 51 and
            number(run['committed_per_wall_second']) == count * 1e6 / us,
            'invalid decode wall, drain or committed throughput')
    spec = run['speculation']
    rounds, width, accepted = spec['rounds'], spec['width'], spec['accepted']
    native = arm in bench.SPEC_ARMS
    offered = spec['offered' if native else 'drafts']
    bench.validate_counts(rounds, width, accepted, offered, count)
    require(width == (bench.spec_settings(arm, run['side'])[0] if native else 5), 'wrong dispatch width')
    if native:
        require(offered > 0 and number(spec['acceptance']) == accepted / offered and
                number(spec['tokens_per_round']) == 1 + accepted / rounds, 'inconsistent dispatch ratios')


def inspect(report, case, *, require_needle=True):
    require(report['status'] == 'measured; not a promotion gate', 'incomplete report')
    normalized, hashes = identity(report, case)
    repeats = report['repeats']
    gates = report['gates']
    kld = gates['kld']
    values = report['quality_kl']
    require(kld['pass'] is True and len(values) == QUALITY_TOKENS and
            max(number(x) for x in values) == number(kld['max']) <=
            number(kld['limit']) <= KLD_LIMIT, 'KLD gate failed')
    require(gates['zero_ssd']['pass'] is True and gates['zero_ssd']['prefill_measured'] is True and
            number(gates['zero_ssd']['max_swap_used_kib']) == 0, 'swap gate failed')
    needle = gates['needle']
    require(not require_needle or case != 'needle' or (needle['pass'] is True and
            type(needle['passed']) is type(needle['total']) is int and needle['passed'] == needle['total'] == 3),
            'independent needle 3/3 not supplied')
    require(needle['pass'] is None or needle['pass'] is True, 'needle failed')
    runs, quality = report['runs'], report['quality_runs']
    require(len(runs) == 2 * repeats and [r['side'] for r in quality] == ['A', 'B'],
            'incomplete runs')
    for run in quality:
        validate_run(run, report['arm'], report['prompt_tokens'], QUALITY_TOKENS, 'quality-' + run['side'])
    for i, run in enumerate(runs):
        validate_run(run, report['arm'], report['prompt_tokens'], OUTPUT_TOKENS, f"{i // 2 + 1}-{run['side']}")
    baseline = quality[0]
    require(all(r['prefix8_sha256_le_i32'] == baseline['prefix8_sha256_le_i32'] and
                r['swap_before'] == baseline['swap_before'] and r['native_gpu'] == baseline['native_gpu']
                for r in [*quality, *runs]), 'quality prefix, swap counters or native GPU changed')
    require(all(r['output_sha256_le_i32'] == runs[0]['output_sha256_le_i32'] for r in runs),
            'timed outputs differ')
    require(report['campaign_gpu'] == baseline['native_gpu'], 'inconsistent native GPU')
    normalized.update(native_gpu=baseline['native_gpu'], swap=baseline['swap_before'])
    ratios = {m: [] for m in (*METRICS, 'total_ms', 'decode_wall_us', 'total_wall_ms')}
    for i in range(0, len(runs), 2):
        pair_runs = runs[i:i+2]
        require([r['side'] for r in pair_runs] == list('AB' if i % 4 == 0 else 'BA'),
                'invalid alternating A/B order')
        pair = {r['side']: r for r in pair_runs}
        for metric in (*METRICS, 'decode_wall_us'):
            ratios[metric].append(number(pair['B'][metric] / pair['A'][metric]))
        # TTFT overlaps round one. Never add it to the decode interval.
        ratios['total_wall_ms'].append(number(
            (pair['B']['prefill_ms'] + pair['B']['decode_wall_us'] / 1000) /
            (pair['A']['prefill_ms'] + pair['A']['decode_wall_us'] / 1000)))
        ratios['total_ms'].append(number(
            number(pair['B']['prefill_ms'] + pair['B']['decode_ms']) /
            number(pair['A']['prefill_ms'] + pair['A']['decode_ms'])))
    stats = {m: {'median_ratio': statistics.median(v), 'worst_ratio': max(v)} for m, v in ratios.items()}
    return normalized, hashes, stats


def evaluate(reports, min_gain=0.05, max_regression=0.03):
    """Paired ratios, equal case weights, fail closed on missing evidence."""
    try:
        require(0 < number(min_gain) < 1 and 0 <= number(max_regression) < 1, 'invalid thresholds')
        require(set(reports) == set(CASES), 'require ja, code and needle reports')
        stats, digests = {}, set()
        reference = None
        for case in CASES:
            normalized, hashes, stats[case] = inspect(reports[case], case)
            require(digests.isdisjoint(hashes), 'duplicate prompt')
            digests.update(hashes)
            if reference is None:
                reference = normalized
            require(reference == normalized, 'arm, assets or configuration changed across cases')
        gain = 1 - statistics.mean(s['total_ms']['median_ratio'] for s in stats.values())
        wall_gain = 1 - statistics.mean(s['total_wall_ms']['median_ratio'] for s in stats.values())
        regression = any(m['median_ratio'] > 1 + max_regression for s in stats.values() for m in s.values())
        noisy = any(s[k]['worst_ratio'] >= 1 for s in stats.values() for k in ('total_ms', 'total_wall_ms'))
        verdict = 'reject' if regression else 'candidate' if min(gain, wall_gain) >= min_gain and not noisy else 'hold'
        return dict(verdict=verdict, arm=reference['arm'], mean_latency_gain=gain, mean_wall_gain=wall_gain,
                    cases=stats, min_gain=min_gain, max_regression=max_regression,
                    note='256-token screening only; not a long-generation result, significance test or default-promotion gate.')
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
