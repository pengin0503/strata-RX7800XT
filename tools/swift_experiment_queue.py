#!/usr/bin/env python3
"""Serial, resumable Swift experiment queue. No defaults are modified."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

if __package__:
    from .swift_campaign import (CASES, DRAFT_VOCAB_TOKENS, OUTPUT_TOKENS, VALID_VRAM_CAPS,
                                 NEEDLE_MIN_TOKENS, SHORT_MAX_TOKENS, digest_ok, evaluate, inspect, require)
else:
    from swift_campaign import (CASES, DRAFT_VOCAB_TOKENS, OUTPUT_TOKENS, VALID_VRAM_CAPS,
                                NEEDLE_MIN_TOKENS, SHORT_MAX_TOKENS, digest_ok, evaluate, inspect, require)

RUNNER = Path(__file__).with_name('bench_swift_q4lite.py').resolve()
ASSETS = ('binary', 'pack', 'native', 'ple', 'profile', 'mtp', 'vocab')
# Explicit, single-contrast arms without extra files, privileged power changes,
# partial-residency or streamed-KV requirements. Never enable any by default.
ARMS = frozenset(('commit-split', 'gdn-rolling', 'gdn-history', 'guard', 'commit-batch',
                  'mtp-copy', 'wait', 'hits', 'one-token', 'early-ple', 'shared', 'mixer',
                  'hc', 'q6k', 'q6k-v2', 'kquant-all', 'swiglu', 'dpp', 'swizzle',
                  'dense-fusion', 'autosam', 'spec-2', 'spec-4'))
FIELDS = ('arm', 'repeats', 'vram', 'profile', 'decode_bin_tokens', 'draft_tokens',
          'prompt_tokens', 'target_vocab', 'inputs', 'commands', 'env')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(report):
    return {k: report[k] for k in FIELDS if k != 'decode_bin_tokens'} | {
        'decode_bin_tokens': report.get('decode_bin_tokens'),
        'gpu_power_profile': report.get('gpu_power_profile')}


def check_plans(plans):
    require(set(plans) == set(CASES), 'require three cases')
    reference, digests = None, set()
    for case in CASES:
        r = plans[case]
        require(r['status'] == 'dry-run', 'expected dry-run plan')
        require(type(r['repeats']) is int and 3 <= r['repeats'] <= 9, 'invalid repeats')
        n = r['prompt_tokens']
        require(type(n) is int and (n >= NEEDLE_MIN_TOKENS if case == 'needle' else 1 < n <= SHORT_MAX_TOKENS),
                'wrong case prompt length')
        require(r['draft_tokens'] == DRAFT_VOCAB_TOKENS and r['vram']['cap_mib'] in VALID_VRAM_CAPS,
                'wrong draft vocabulary or VRAM cap')
        normalized = snapshot(r)
        normalized.pop('prompt_tokens')
        normalized['inputs'] = dict(r['inputs'])
        commands, paths = {}, []
        for side in 'AB':
            cmd = list(r['commands'][side])
            require(cmd.count('--tokens-file') == cmd.count('--max-new') == 1,
                    'ambiguous command')
            i = cmd.index('--tokens-file') + 1
            paths.append(cmd[i]); cmd[i] = '<prompt>'
            require(cmd[cmd.index('--max-new')+1] == str(OUTPUT_TOKENS), 'unexpected output token count')
            require(r['env'][side]['STRATA_HIP_SAFE_CAP_MIB'] == str(r['vram']['cap_mib']),
                    'VRAM cap mismatch')
            commands[side] = cmd
        require(paths[0] == paths[1], 'A/B prompt mismatch')
        digest = normalized['inputs'].pop(paths[0])['sha256']
        require(digest_ok(digest) and digest not in digests, 'missing or duplicate prompt digest')
        require(digest_ok(normalized['inputs'][commands['A'][0]]['sha256']), 'missing binary digest')
        digests.add(digest)
        normalized['commands'] = commands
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
            inspect(report, case, require_needle=False)
            state['reports'][case] = sha(raw)
            write_state(state_path, state)
        state['state'] = 'pending-needle'
    except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.SubprocessError) as exc:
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
    require(set(m) <= {'assets', 'prompts', 'arms', 'max_context', 'repeats', 'vram_profile'},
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
    m.setdefault('max_context', 32768); m.setdefault('repeats', 3); m.setdefault('vram_profile', 'display')
    require(type(m['max_context']) is int and 32768 <= m['max_context'] <= 1048576, 'invalid max context')
    require(type(m['repeats']) is int and 3 <= m['repeats'] <= 9, 'invalid repeats')
    require(m['vram_profile'] in ('display', 'auto'), 'invalid VRAM profile')
    return m


def command(m, arm, case, out):
    return [sys.executable, str(RUNNER), *(v for k in ASSETS for v in ('--'+k, m['assets'][k])),
            '--arm', arm, '--tokens', m['prompts'][case], '--out', str(out), '--max-new', str(OUTPUT_TOKENS),
            '--max-context', str(m['max_context']), '--repeats', str(m['repeats']),
            '--vram-profile', m['vram_profile']]


def child(argv, capture=False):
    # Own process group: on interruption clean up the runner and its engine.
    with subprocess.Popen(argv, stdout=subprocess.PIPE if capture else sys.stderr,
                          text=True, start_new_session=True) as proc:
        try:
            stdout, _ = proc.communicate(timeout=120 if capture else None)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        require(proc.returncode == 0, f'runner exit {proc.returncode}')
        return stdout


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
        runner_sha = sha(RUNNER.read_bytes())
        def work():
            remaining = getattr(a, 'max_arms', 0)
            require(a.mode == 'plan' or 1 <= remaining <= len(ARMS), 'invalid max-arms')
            for arm in m['arms']:
                plans = {c:json.loads(child(command(m, arm, c, root/'unused'/c)+['--dry-run'], True)) for c in CASES}
                key = fingerprint(plans, runner_sha, a.machine)
                dest = key_path(root, key)
                attempted = False
                if dest.exists():
                    state = read_json(dest/'state.json')['state'] if (dest/'state.json').is_file() else 'interrupted'
                elif a.mode == 'plan':
                    state = 'ready'
                elif remaining:
                    def launch(case, output):
                        require(sha(RUNNER.read_bytes()) == runner_sha, 'runner changed')
                        cmd = command(m, arm, case, output)
                        require(snapshot(json.loads(child(cmd+['--dry-run'], True))) == snapshot(plans[case]),
                                'preflight changed before launch')
                        child(cmd)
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
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError) as exc:
        print(f'queue stopped: {exc}', file=sys.stderr)
        return 4
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
