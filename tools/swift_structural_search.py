#!/usr/bin/env python3
"""Race isolated native T=3 dataflow changes, not tuning parameters.

Print an immutable-input preview by default. --run-plan PREVIEW.json rebuilds
the preview locally, then runs only fresh A/B pairs on the selected RX 7800 XT.
Each contrast has its own control. Never rank different controls or set defaults.
"""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace

if __package__:
    from . import bench_swift_long as long_suite, bench_swift_stability as stability
    from . import swift_experiment_queue as queue
else:
    import bench_swift_long as long_suite, bench_swift_stability as stability
    import swift_experiment_queue as queue

bench = long_suite.bench
require = bench.require
# All four arms already check dispatched routes and byte-exact sampled logits.
ARMS = {
    'fetch-rebase': 'publish expert addresses in the fetch, not a second launch',
    'mmvf-index-kq': 'project index K and Q together instead of two launches',
    'gdn-commit-factors': 'reuse recorded recurrent factors at commit',
    'mtp-direct-rows': 'borrow verifier rows instead of staging residuals',
}
PAIRS = 4
LAUNCHES = 2 + 2 * PAIRS  # quality pair, then AB BA AB BA
STAGES = (('ja', 'code', 'needle'), ('fresh8', 'long2'), ('long8', 'trace8'))
BUDGETS = {'ja': 256, 'code': 256, 'needle': 64, 'fresh8': 256, 'long2': 2048,
           'long8': 8192, 'trace8': 8192}
LENGTHS = {'fresh8': 8192, 'long': 32768, 'needle': 32768}
METRICS = ('decode_wall_us', 'prefill_ms', 'ttft_ms', 'process_seconds')
ANSWERS = ('TQ-81736', 'OX-49215', 'SZ-63084')


def needle_ok(ids, decode):
    end = next((i for i, x in enumerate(ids) if x in long_suite.EOS), len(ids))
    # Exactly three codes in order; a repeated code, substring, negation or
    # copying a correct sequence only *after* an end marker is not a pass.
    return bool(re.fullmatch(r'\s*' + r'[\s、,;，；]+'.join(ANSWERS) + r'[。.]?\s*', decode(ids[:end])))


def check_needle_prompt(ids, decode):
    text = decode(ids)
    for at, city, code in zip((3150, 15980, 29000), ('東京', '大阪', '札幌'), ANSWERS):
        require(text.count(code) == 1 and f'{city}の保管コードは{code}です。' in decode(ids[at:at+96]),
                'wrong or ambiguous Session 3 retrieval record')
    require('東京、大阪、札幌の保管コードをこの順で正確に3個だけ書いてください。' in text[-200:],
            'missing retrieval request')


def summarize(runs):
    require(len(runs) == PAIRS * 2, 'need two complete ABBA blocks')
    return {metric: long_suite.paired(runs, lambda r: r[metric]) for metric in METRICS}


def timing_findings(cases):
    regressions, uncertain, gains = [], [], []
    for name, case in cases.items():
        if name in ('needle', 'trace8'):
            continue
        for metric in METRICS:
            timing = case[metric]['paired_B_over_A']
            label = f'{name}.{metric}'
            # Eliminate only repeated harms. A suspect median alone means
            # hold, not a claim of harm. Only untraced decode buys more time.
            if timing['min'] > 1.03:
                regressions.append(label)
            if timing['median'] > 1:
                uncertain.append(label)
            if (metric == 'decode_wall_us' and timing['max'] < 1
                    and max(timing['abba_geomeans']) <= 0.95):
                gains.append(name)
    return regressions, uncertain, gains


def decide(cases, stage):
    """No scalar score: a fast code case cannot offset a JA regression."""
    require(0 <= stage < len(STAGES), 'invalid measurement stage')
    expected = {key for group in STAGES[:stage + 1] for key in group}
    require(set(cases) == expected and cases['needle'] == {'passed': 3, 'total': 3},
            'incomplete measurement stage or missing retrieval evidence')
    regressions, uncertain, gains = timing_findings(cases)
    trace = cases.get('trace8', {'slow_bins': []})
    require(isinstance(trace, dict) and isinstance(trace.get('slow_bins'), list),
            'missing late trace evidence')
    slow = trace['slow_bins']
    require(all(type(b) is int and 0 < b <= BUDGETS['trace8'] and b % long_suite.BIN == 0
                for b in slow) and slow == sorted(set(slow)), 'invalid late trace evidence')
    if regressions:
        state = 'eliminate'
    elif stage == 0:
        state = 'continue'  # retain neutral short controls for long-only gains
    elif not gains or uncertain or slow:
        state = 'hold'
    else:
        state = 'continue' if stage == 1 else 'retest'
    return dict(state=state, repeated_harm=regressions, slower_medians=uncertain,
                consistent_decode_gain=gains, slow_trace_bins=slow)


def run_stage(cases, stage, measure_case):
    """Skip only impossible retests, never award a pass from a prefix."""
    require(0 <= stage < len(STAGES), 'invalid measurement stage')
    eligible = not cases if stage == 0 else decide(cases, stage - 1)['state'] == 'continue'
    require(eligible, 'ineligible measurement stage')
    for name in STAGES[stage]:
        cases[name] = measure_case(name)
        if name == STAGES[stage][-1]:
            break
        # A slower median in a finished case is a permanent veto at stages
        # 1 and 2, even if all remaining measurements were arbitrarily fast.
        # No mid-pair decisions and no pruning just because a gain is absent.
        harms, slower, gains = timing_findings(cases)
        if slower:
            return dict(state='pruned', stopped_after=name, repeated_harm=harms,
                        slower_medians=slower, consistent_decode_gain=gains,
                        skipped_cases=[key for key in BUDGETS if key not in cases])
    return decide(cases, stage)


def check_samples(arm, runs, *, at_cap=False, reference=None):
    """Validate each timed child as it finishes, including against the first."""
    first = runs[0] if reference is None else reference
    for r in runs:
        spec = r['speculation']
        require(r['zero_ssd_pass'] is True and r['swap_before'] == r['swap_after'] == first['swap_before'],
                'missing zero-spill result or swap changed')
        # --spec is only the requested width. The first round has no
        # proposal; a final window may have room for just one at full cap.
        deficit = 2 * (spec['rounds'] - 1) - spec['drafts']
        require(spec['width'] == 3 and spec['drafts'] > 0 and 0 <= deficit <= int(at_cap),
                'unexpected live proposal width')
        require(all(r[k] == first[k] for k in
                ('output_sha256_le_i32', 'speculation', 'accepted_per_round', 'expert_placement', 'prefill_chunks')),
                'unmatched committed outputs, proposals, placement or chunks')
        b = r['side'] == 'B'
        if arm == 'mmvf-index-kq':
            dispatch = r['measured_candidate_dispatch']
            require(3 in dispatch if b else not dispatch, 'no isolated T=3 joint indexer')
        elif arm == 'gdn-commit-factors':
            require((r['recorded_gdn_commits'] > 0) == b, 'GDN factor path not exercised')
        else:
            require(r['measured_candidate_dispatch'] is b, 'missing or unexpected candidate dispatch')
            if arm == 'fetch-rebase':
                require(r['pcie_experts_per_layer'] > 0, 'missing PCIe work')


def match_schedule(runtime, arm, key, sample):
    """A late-bin speedup cannot substitute a different proposal or bin workload."""
    if key not in ('long8', 'trace8'):
        return
    schedules = runtime.setdefault('long8_schedule_sha256', {})
    fields = ('output_sha256_le_i32', 'prefill_chunks', 'expert_placement', 'speculation', 'accepted_per_round')
    digest = queue.sha(queue.canonical({k: sample[k] for k in fields}))
    if key == 'long8':
        schedules.setdefault(arm, digest)
    require(schedules.get(arm) == digest, 'traced and clean 8K schedules differ or missing clean control')
    if key == 'trace8':
        # Boundaries can move by up to two tokens with an identical aggregate
        # acceptance histogram. Exclude only the actual timing fields.
        workload = [(b['first_token'], b['last_token'], b['tokens'], b['rounds'],
                     [{k: v for k, v in window.items() if k != 'round_us'}
                      for window in b['verify_work']['by_window']]) for b in sample['decode_bins']]
        digest = queue.sha(queue.canonical(workload))
        require(runtime.setdefault('trace_work_sha256', {}).setdefault(arm, digest) == digest,
                'trace bins have different boundaries or verifier work')


def paths_for(a):
    return {k: getattr(a, k) for k in ('ja', 'code', 'needle', 'fresh8', 'long')}


def runner_hash():
    return queue.sha(queue.canonical({'queue_dependencies': queue.runner_digest(), **{
        p.name: bench.sha(p) for p in (Path(__file__), Path(long_suite.__file__), Path(stability.__file__),
                                      queue.RUNNER.parents[1] / 'terminal/tools/strata_tokenizer.py')}}))


def prepare(a):
    """Pin the entire slate once. Do not execute supplied commands or reports."""
    arms = a.arm or list(ARMS)
    require(len(set(arms)) == len(arms), 'duplicate arm')
    require(stability.DEVICE.fullmatch(a.card), 'expected cardN')
    for key in (*queue.ASSETS, *paths_for(a), 'receipt_root', 'inplace_receipt'):
        setattr(a, key, getattr(a, key).absolute())
    cache = dict(hash_cache={}, prompt_cache={}, header_cache={}, prompt_identity_cache={})
    paths = paths_for(a)
    stamps, vocab, draft, _ = bench.validate_assets(a, paths.values(), arms[0],
        hash_cache=cache['hash_cache'], header_cache=cache['header_cache'])
    require(vocab == 248320 and draft == 95324, 'expected Swift Qwen4 and 95,324 draft IDs')
    hashes = {str(p): bench.input_hash(p, stamp, cache['hash_cache']) for p, stamp in stamps.items()}
    ids = {key: bench.read_prompt(p, vocab, 8192 if key == 'long' else BUDGETS[key],
                                  a.max_context, stamp=stamps[p], cache=cache['prompt_cache'])
           for key, p in paths.items()}
    for key, length in LENGTHS.items():
        require(len(ids[key]) == length, f'need exactly {length} IDs for {key}')
    require(all(len(ids[key]) <= 2048 for key in ('ja', 'code')), 'short JA and code controls required')
    prompt_hashes = {k: bench.cached_prompt_identity(
        paths[k], stamps[paths[k]], v, len(v) >= 8192, cache['prompt_identity_cache'])[0]
        for k, v in ids.items()}
    require(len(set(prompt_hashes.values())) == len(ids), 'duplicate prompt IDs')
    require(tuple(ids['long'][-4:]) == long_suite.THINK or tuple(ids['long'][-5:]) == long_suite.THINK + (198,),
            'long input needs an open Qwen4 thinking turn')
    vram = bench.detect_vram() if a.vram_profile == 'auto' else {
        'cap_mib': bench.DISPLAY_CAP_MIB, 'reason': 'display default'}
    plan = dict(status='dry-run', adoption=False, runner_sha256=runner_hash(), inputs_sha256=hashes,
                prompt_ids_sha256=prompt_hashes, prompt_tokens={k: len(v) for k, v in ids.items()},
                arm_order=arms, stages=STAGES, pairs=PAIRS, trace_tokens={'trace8': long_suite.BIN},
                card=a.card, vram=vram, vram_profile=a.vram_profile,
                parallel_input_hash=a.parallel_input_hash, prune_after_complete_case=True,
                device_filters={k: os.environ.get(k) for k in long_suite.DEVICE_FILTERS},
                max_engine_launches=len(arms) * len(BUDGETS) * LAUNCHES, arms={})
    jobs = {}
    for arm in arms:
        jobs[arm] = {}
        commands = {}
        for key, budget in BUDGETS.items():
            job = SimpleNamespace(**{**vars(a), 'arm': arm, 'out': a.out / arm / key},
                                  max_new=budget, stop_eos=key != 'needle', tokens=paths.get(key, a.long),
                                  decode_bin_tokens=long_suite.BIN if key == 'trace8' else 0)
            commands[key] = bench.command(job, 'A')
            require(commands[key] == bench.command(job, 'B'), 'unexpected second command')
            jobs[arm][key] = job
        env = bench.matched_env(job, vram['cap_mib'])
        flag = 'STRATA_' + bench.ARMS[arm][0]
        require(env['A'][flag] == '0' and env['A'] | {flag: '1'} == env['B'], 'expected a single contrast')
        plan['arms'][arm] = dict(change=ARMS[arm], env=env, commands=commands)
    return plan, jobs, stamps, cache, ids


def operating_point(device):
    profiles = [line.split()[0] for line in (device / 'pp_power_profile_mode').read_text().splitlines()
                if '*' in line and line.split()[0].isdigit()]
    level = (device / 'power_dpm_force_performance_level').read_text().strip()
    require(level and len(profiles) == 1, 'ambiguous GPU power state')
    require(bench.swap_used_kib() == 0, 'swap in use')
    return dict(pci=device.name, power_profile=profiles[0], dpm=level, swap=bench.swap()[:2])


def measure(job, key, plan, stamps, cache, ids, decode, runtime, reference, unchanged):
    """Real fresh processes only, no import/replay of hand-authored measurements."""
    role = key if key in ids else 'long'
    prompt_n = len(ids[role])
    arm = plan['arms'][job.arm]
    timed = []

    def verify(output, diagnostic, metrics):
        unchanged()
        gpu = long_suite.native_diagnostics(diagnostic, prompt_n, metrics)
        require(gpu and runtime.setdefault('engine_gpu', gpu) == gpu and 'prefill_chunks' in metrics,
                'missing or changed native GPU or prefill evidence')
        pack = bench.counter(diagnostic, r'strata generate: native pack: (.*) experts \(largest blob ')
        ple = bench.counter(diagnostic, r'strata generate: PLE on, table [1-9]\d* rows of (.+)$')
        require(pack == str(job.pack) and ple == str(job.ple), 'wrong runtime pack or PLE')
        require(metrics['zero_ssd_pass'] and metrics['swap_before'] == runtime['device']['swap'],
                'swap or spill evidence failed')
        placement = metrics['expert_placement']
        require(runtime.setdefault('placements', {}).setdefault(job.arm, placement) == placement, 'changed expert placement')
        long_suite.check_times(metrics)
        quality = metrics['label'].startswith('quality-')
        require('accepted_per_round' in metrics, 'missing in-process mode evidence')
        if key == 'needle':
            if role in reference:
                require(output == reference[role][:len(output)], 'changed retrieval output across controls')
            if not quality:
                require(needle_ok(output, decode), 'retrieval failed before first EOS')
        else:
            long_suite.check_ids(output, 8 if quality else job.max_new, role == 'long', reference.get(role))
        metrics['output_sha256_le_i32'] = long_suite.id_digest(output)
        if not quality:
            check_samples(job.arm, (metrics,), reference=timed[0] if timed else None,
                          at_cap=prompt_n + job.max_new == job.max_context)
            match_schedule(runtime, job.arm, key, metrics)
            timed.append(metrics)

    unchanged()
    with tempfile.TemporaryDirectory(dir='/dev/shm', prefix='swift-search-') as tmp:
        report, output = bench.run(job, **cache, dump_dir=Path(tmp), check_run=verify, pinned_inputs=stamps,
                                   compact_stdout=prompt_n >= 8192, check_spec_sources=True)
    unchanged()
    require(report['status'] == 'measured; not a promotion gate' and report['vram'] == plan['vram']
            and report['env'] == arm['env'] and report['commands'] == dict.fromkeys('AB', arm['commands'][key])
            and report['prompt_ids_sha256'] == plan['prompt_ids_sha256'][role]
            and report['quality_kl'] == [0.0] * 8 and report['gates']['kld']['pass'] is True
            and report['gates']['zero_ssd']['pass'] is True, 'incomplete or changed comparison')
    runs = report['runs']
    require(runs == timed and [r['side'] for r in report['quality_runs']] == ['A', 'B'],
            'missing or unverified launches')
    stats = summarize(runs)
    if len(output) > len(reference.get(role, [])):
        reference[role] = output
    if key == 'needle':
        return {'passed': 3, 'total': 3}  # deliberate fixed budget: never score post-EOS speed
    if key == 'trace8':
        slow = []
        for i in range(8):
            ratios = long_suite.paired(runs, lambda r: r['decode_bins'][i]['tok_s'])
            if ratios['paired_B_over_A']['median'] < 1:
                slow.append((i+1) * long_suite.BIN)
        return {'slow_bins': slow}
    return stats


def run(a):
    plan, jobs, stamps, cache, ids = prepare(a)
    if not a.run_plan:
        return plan
    preview = a.run_plan.read_bytes()
    require(queue.canonical(json.loads(preview)) == queue.canonical(plan), 'changed inputs or settings since preview')
    device = stability.physical_device(a.card)[0]
    with a.binary.open('rb') as f:
        require(f.read(6) == b'\x7fELF\x02\x01', 'need the native Linux executable')
    from strata_tokenizer import Tokenizer
    decode = Tokenizer.from_gguf(a.native).decode
    check_needle_prompt(ids['needle'], decode)
    runtime = {'device': operating_point(device)}
    result = dict(status='incomplete', adoption=False, preview_sha256=queue.sha(preview),
                  runtime=runtime, cases={arm: {} for arm in jobs}, decisions={arm: [] for arm in jobs},
                  engine_launches=0, report_sha256={})

    def unchanged():
        require(operating_point(device) == runtime['device'], 'GPU power profile or swap counters changed')
        require(all(bench.input_stamp(p) == s for p, s in stamps.items()), 'input changed during search')

    unchanged()
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    queue.write_state(a.out / 'plan.json', plan)
    active = list(jobs)
    refs = {}

    def run_case(arm, name):
        job = jobs[arm][name]
        case = measure(job, name, plan, stamps, cache, ids, decode, runtime, refs, unchanged)
        result['report_sha256'][f'{arm}/{name}'] = bench.sha(job.out / 'report.json')
        result['engine_launches'] += LAUNCHES
        return case

    for stage in range(len(STAGES)):
        for arm in list(active):
            decision = run_stage(result['cases'][arm], stage, partial(run_case, arm))
            if decision['state'] != 'continue':
                active.remove(arm)
            result['decisions'][arm].append(decision)
            queue.write_state(a.out / 'progress.json', result)
    require(stability.physical_device(a.card)[0] == device and runner_hash() == plan['runner_sha256'],
            'physical device or runner changed')
    unchanged()
    result.update(status='screen only; no promotion', engine_launches_saved=plan['max_engine_launches'] - result['engine_launches'])
    queue.write_state(a.out / 'search.json', result)
    return result


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*queue.ASSETS, 'ja', 'code', 'fresh8', 'long', 'needle', 'inplace-receipt', 'receipt-root', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--card', required=True, help='DRM card, e.g. card1; no power settings changed')
    parser.add_argument('--vram-profile', choices=('auto', 'display'), default='display')
    parser.add_argument('--parallel-input-hash', action='store_true',
                        help='overlap the native and PLE SHA-256 reads before any engine launches')
    parser.add_argument('--arm', action='append', choices=ARMS, help='limit the slate; repeat to include more arms')
    parser.add_argument('--run-plan', type=Path, help='run only after exact comparison with saved dry-run JSON')
    parser.set_defaults(dry_run=False, session3_controls=True, decode_wall_receipt=True, mtp_expert_layout='q4-k', repeats=PAIRS, max_context=40960,
                        kv_resident=0, lt_tuning=None, compute_card=None, candidate_profile=None, nibble_layer=None)
    return parser.parse_args(argv)


def main(argv=None):
    try:
        result = run(arguments(argv))
        print(json.dumps(result, allow_nan=False, indent=2))
        return 0
    except (*queue.RUN_ERRORS, ImportError) as e:
        print(f'Swift search blocked: {e}', file=sys.stderr)
        return 4


if __name__ == '__main__':
    sys.exit(main())
