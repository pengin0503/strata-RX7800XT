#!/usr/bin/env python3
"""Serial, resumable Swift campaign (256-token outputs, not sustained decode).

Dry runs reuse hashes only while every input is pinned in this invocation.
Live cases independently validate their assets and use private /dev/shm for
temporary quality LOGS. The paired reports and engine text logs are retained.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace

if __package__:
    from . import bench_swift_q4lite as bench
    from .swift_campaign import CASES, OUTPUT_TOKENS, digest_ok, evaluate, identity, inspect, require, snapshot
else:
    import bench_swift_q4lite as bench
    from swift_campaign import CASES, OUTPUT_TOKENS, digest_ok, evaluate, identity, inspect, require, snapshot

RUN_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, EOFError,
              struct.error, subprocess.SubprocessError)
RUNNER = Path(__file__).with_name('bench_swift_q4lite.py').resolve()
ASSETS = ('binary', 'pack', 'native', 'ple', 'profile', 'mtp', 'vocab')
# Explicit, single-contrast arms without extra files, privileged power changes,
# partial-residency or streamed-KV requirements. Never enable any by default.
ARMS = frozenset(('commit-split', 'gdn-rolling', 'gdn-history', 'guard', 'commit-batch',
                  'mtp-copy', 'wait', 'hits', 'one-token', 'early-ple', 'shared', 'mixer',
                  'hc', 'q6k', 'q6k-v2', 'kquant-all', 'swiglu', 'dpp', 'swizzle',
                  'dense-fusion', 'autosam', 'spec-2', 'spec-4'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_plans(plans):
    require(set(plans) == set(CASES), 'require three cases')
    reference, digests = None, set()
    for case in CASES:
        r = plans[case]
        require(r['status'] == 'dry-run', 'expected dry-run plan')
        normalized, hashes = identity(r, case)
        require(r['arm'] in ARMS and r['repeats'] <= 9, 'unsupported queue arm or repeats')
        require(digests.isdisjoint(hashes), 'duplicate prompt')
        digests.update(hashes)
        if reference is None:
            reference = normalized
        require(normalized == reference, 'configuration changed across cases')


def fingerprint(plans, runner_sha256, machine):
    check_plans(plans)
    require(digest_ok(runner_sha256) and isinstance(machine, str) and machine.strip(),
            'missing runner or machine identity')
    return sha(canonical({'schema': 1, 'runner_sha256': runner_sha256, 'machine': machine,
                          'plans': {c: snapshot(plans[c]) for c in CASES}}))


def write_state(path, data):
    fd, tmp = tempfile.mkstemp(prefix='.state-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(canonical(data)+b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        Path(tmp).unlink(missing_ok=True)


@contextmanager
def lock_root(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.queue.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def key_path(root, key):
    require(digest_ok(key), 'invalid experiment key')
    return root / key


def execute_one(root, key, plans, launch):
    """Caller holds root lock. Never overwrite or automatically retry an attempt."""
    check_plans(plans)
    dest = key_path(root, key)
    state_path = dest / 'state.json'
    try:
        dest.mkdir()
    except FileExistsError:
        return read_json(state_path) if state_path.is_file() else {'key': key, 'state': 'interrupted'}
    state = {'schema': 1, 'key': key, 'state': 'running', 'plans': plans, 'reports': {}}
    write_state(state_path, state)
    try:
        for case in CASES:
            launch(case, dest / case)
            path = dest / case / 'report.json'
            raw = path.read_bytes()
            report = json.loads(raw)
            require(report['status'] == 'measured; not a promotion gate', 'incomplete measurement')
            require(snapshot(report) == snapshot(plans[case]), 'measurement differs from preflight')
            normalized, _, _ = inspect(report, case, require_needle=False)
            observed = {k: normalized[k] for k in ('native_gpu', 'swap')}
            require(state.setdefault('observed', observed) == observed, 'GPU or swap changed between cases')
            state['reports'][case] = sha(raw)
            write_state(state_path, state)
        state['state'] = 'pending-needle'
    except RUN_ERRORS as exc:
        state.update(state='blocked', reason=str(exc))
    except KeyboardInterrupt:
        state.update(state='interrupted', reason='operator interrupted')
        write_state(state_path, state)
        raise
    write_state(state_path, state)
    return state


def finalize(root, key, evidence):
    """Caller holds root lock. Operator must inspect both arms' decoded answers."""
    dest = key_path(root, key)
    path = dest / 'state.json'
    state = read_json(path)
    require(state['state'] == 'pending-needle' and state['key'] == key, 'not pending needle')
    require(evidence['report_sha256'] == state['reports']['needle'], 'needle evidence mismatch')
    require(type(evidence['total']) is int and evidence['total'] == 3 and
            all(type(evidence[s]) is int and 0 <= evidence[s] <= 3 for s in 'AB'),
            'invalid needle counts')
    reports = {}
    for case in CASES:
        raw = (dest / case / 'report.json').read_bytes()
        require(sha(raw) == state['reports'][case], 'report changed since run')
        reports[case] = json.loads(raw)
    passed = min(evidence[s] for s in 'AB')
    reports['needle']['gates']['needle'] = {'pass': passed == 3, 'passed': passed, 'total': 3}
    result = evaluate(reports)
    state.update(state=result['verdict'], evaluation=result, needle_evidence=evidence)
    write_state(path, state)
    return state


def manifest(path):
    m = read_json(path)
    require(set(m) <= {'assets', 'prompts', 'arms', 'max_context', 'repeats', 'vram_profile',
                       'mtp_expert_layout', 'inplace_receipt', 'receipt_root'},
            'unknown manifest field')
    require(set(m['assets']) == set(ASSETS) and set(m['prompts']) == set(CASES), 'missing assets/prompts')
    for section in ('assets', 'prompts'):
        for name, value in m[section].items():
            require(isinstance(value, str) and bool(value), 'invalid path')
            resolved = (path.parent / value).resolve(strict=True)
            require(resolved.is_dir() if section == 'assets' and name in ('pack', 'mtp') else resolved.is_file(),
                    'wrong input type')
            m[section][name] = str(resolved)
    require(type(m['arms']) is list and 0 < len(m['arms']) <= len(ARMS) and
            len(set(m['arms'])) == len(m['arms']) and set(m['arms']) <= ARMS, 'unsupported or duplicate arms')
    m.setdefault('mtp_expert_layout', 'q4-0')
    require(m['mtp_expert_layout'] in ('q4-0', 'q4-k'), 'unsupported Swift MTP layout')
    require(('inplace_receipt' in m) == ('receipt_root' in m), 'in-place receipt/root must be paired')
    if 'inplace_receipt' in m:
        for name in ('inplace_receipt', 'receipt_root'):
            require(isinstance(m[name], str) and m[name], 'invalid receipt path')
            value = (path.parent / m[name]).resolve(strict=True)
            require(value.is_file() if name == 'inplace_receipt' else value.is_dir(), 'wrong receipt path')
            m[name] = str(value)
    m.setdefault('max_context', 32768); m.setdefault('repeats', 3); m.setdefault('vram_profile', 'display')
    require(type(m['max_context']) is int and 32768 <= m['max_context'] <= 1048576, 'invalid max context')
    require(type(m['repeats']) is int and 3 <= m['repeats'] <= 9, 'invalid repeats')
    require(m['vram_profile'] in ('display', 'auto'), 'invalid VRAM profile')
    return m


def command(m, arm, case, out):
    receipt = (['--inplace-receipt', m['inplace_receipt'], '--receipt-root', m['receipt_root']]
               if 'inplace_receipt' in m else [])
    return [sys.executable, str(RUNNER), '--campaign-proof', '--mtp-expert-layout', m['mtp_expert_layout'], *receipt,
            *(v for k in ASSETS for v in ('--'+k, m['assets'][k])),
            '--arm', arm, '--tokens', m['prompts'][case], '--out', str(out), '--max-new', str(OUTPUT_TOKENS),
            '--max-context', str(m['max_context']), '--repeats', str(m['repeats']),
            '--vram-profile', m['vram_profile']]


def runner_digest():
    # Dispatch parsing and asset validation affect eligibility just as much
    # as changes to the runner itself. Do not resume across mixed revisions.
    paths = [Path(__file__), RUNNER, RUNNER.parents[1] / 'terminal/tools/gguf_reader.py',
             *(RUNNER.with_name(n) for n in ('swift_campaign.py', 'swift_spec_depth.py',
                                             'swift_vram_profile.py', 'verify_kld_gate.py'))]
    return sha(canonical({p.name: sha(p.read_bytes()) for p in paths}))


def child(argv):
    # The parent owns the scratch root even if it must kill the entire group.
    # Each live runner independently validates and rehashes its own inputs.
    with tempfile.TemporaryDirectory(dir='/dev/shm', prefix='swift-queue-') as tmp, \
            subprocess.Popen([*argv, '--scratch-dir', tmp], stdout=sys.stderr, start_new_session=True) as proc:
        try:
            proc.wait()
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        require(proc.returncode == 0, f'runner exit {proc.returncode}')


def check_no_unresolved_run(root):
    for dest in root.iterdir():
        if digest_ok(dest.name) and dest.is_dir():
            path = dest / 'state.json'
            require(path.is_file() and read_json(path)['state'] != 'running',
                    f'unresolved run {dest.name}; confirm the engine stopped before acknowledging')


def acknowledge(root, key):
    path = key_path(root, key) / 'state.json'
    state = read_json(path) if path.is_file() else {'schema':1, 'key':key, 'state':'running'}
    require(state['state'] == 'running' and state['key'] == key, 'not an unresolved run')
    state.update(state='interrupted', reason='operator confirmed engine stopped')
    write_state(path, state)
    return state


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    sub = p.add_subparsers(dest='mode', required=True)
    for mode in ('plan', 'run'):
        q = sub.add_parser(mode); q.add_argument('--manifest', type=Path, required=True)
        q.add_argument('--machine', required=True, help='stable hardware/driver/power-state label')
        if mode == 'run':
            q.add_argument('--max-arms', type=int, default=2)
    q = sub.add_parser('finalize'); q.add_argument('--key', required=True)
    q.add_argument('--needle-evidence', type=Path, required=True)
    q = sub.add_parser('ack-interrupted'); q.add_argument('--key', required=True)
    q.add_argument('--engine-stopped', action='store_true', required=True)
    a = p.parse_args(argv)
    root = a.root.resolve()
    try:
        if a.mode == 'ack-interrupted':
            with lock_root(root):
                state = acknowledge(root, a.key)
            print(json.dumps({'key':a.key, 'state':state['state']}))
            return 0
        if a.mode == 'finalize':
            with lock_root(root):
                state = finalize(root, a.key, read_json(a.needle_evidence))
            print(json.dumps({'key':a.key, 'state':state['state'], 'evaluation':state['evaluation']}, indent=2))
            return 0 if state['state'] != 'blocked' else 4
        m = manifest(a.manifest.resolve())
        runner_sha = runner_digest()

        def work():
            remaining = getattr(a, 'max_arms', 0)
            require(a.mode == 'plan' or 1 <= remaining <= len(ARMS), 'invalid max-arms')
            # One invocation-local hash cache across dry runs only. Pin even
            # metadata-only assets and all prompts, including other cases.
            assets = SimpleNamespace(**{k: Path(v) for k, v in m['assets'].items()})
            if 'inplace_receipt' in m:
                assets.inplace_receipt = Path(m['inplace_receipt'])
            files = bench.input_files(assets, map(Path, m['prompts'].values()))
            stamps = {p: bench.input_stamp(p) for p in files}
            cache, header_cache, prompt_cache, identity_cache = {}, {}, {}, {}

            def unchanged():
                require(runner_digest() == runner_sha, 'runner changed')
                for path, stamp in stamps.items():
                    require(bench.input_stamp(path) == stamp, f'input changed: {path}')

            def preflight(argv):
                args = bench.parse_args(argv[2:] + ['--dry-run'])
                plan, _ = bench.run(args, hash_cache=cache, header_cache=header_cache,
                                    prompt_cache=prompt_cache, pinned_inputs=stamps, prompt_identity_cache=identity_cache)
                unchanged()
                return plan

            for arm in m['arms']:
                plans = {c: preflight(command(m, arm, c, root/'unused'/c)) for c in CASES}
                key = fingerprint(plans, runner_sha, a.machine)
                dest = key_path(root, key)
                attempted = False
                if dest.exists():
                    state = read_json(dest/'state.json')['state'] if (dest/'state.json').is_file() else 'interrupted'
                elif a.mode == 'plan':
                    state = 'ready'
                elif remaining:
                    def launch(case, output):
                        cmd = command(m, arm, case, output)
                        require(snapshot(preflight(cmd)) == snapshot(plans[case]),
                                'preflight changed before launch')
                        child(cmd)
                        unchanged()
                    attempted = True
                    state = execute_one(root, key, plans, launch)['state']
                    remaining -= 1
                else:
                    state = 'deferred'
                print(json.dumps({'arm':arm, 'key':key, 'state':state}), flush=True)
                if attempted and state in ('running', 'interrupted', 'blocked'):
                    # Stop on a newly blocked measurement; existing entries are skipped.
                    return 4
            return 0
        if a.mode == 'run':
            with lock_root(root):
                check_no_unresolved_run(root)
                return work()
        return work()
    except RUN_ERRORS as exc:
        print(f'queue stopped: {exc}', file=sys.stderr)
        return 4
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
