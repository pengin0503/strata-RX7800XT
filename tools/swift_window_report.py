"""Check greedy replay against archived plain and matched MTP outputs."""
import hashlib
import json
import math
import sys
from array import array
from pathlib import Path


def divergence(ids, ref):
    for i, (got, want) in enumerate(zip(ids, ref), 1):
        if got != want:
            return i
    return None if len(ids) == len(ref) else min(len(ids), len(ref)) + 1


def report(root, arm):
    data = Path('docs/bench-results')
    replay = json.loads((data / 'native-lora-replay-20261216.json').read_text())
    runs = json.loads((data / replay['source']).read_text())
    cases = {tuple(v): k for k, v in replay['reconstructed_inputs'].items()}
    target = (root / 'target').read_text().strip() if (root / 'target').exists() else 'base'
    if target not in ('base', 'fix', 'stem'):
        raise ValueError('Unknown target')
    refs = {key: {r['case']: replay['verified_outputs_by_sha256'][r['sha']]
                  for r in runs[key]} for key in (target + '_plain', target + '_mtp')}
    prompts = [tuple(map(int, line.split()[-1].split(',')))
               for line in (root / 'in').read_text().splitlines() if line.startswith('GEN ')]
    if not prompts or len(set(prompts)) != len(prompts):
        raise ValueError('Missing or duplicate prompts')
    info = None
    rows = []
    ids = []
    reused = None
    for line in (root / f'{arm}.out').read_text().splitlines():
        fields = line.split()
        if line.startswith('INFO '):
            info = dict(pair.split('=', 1) for pair in fields[1:] if '=' in pair)
            width = '3' if arm in ('m', 'm2', 'narrow') else '5'
            draft = '3' if arm.startswith('m') else '1'
            if (info['spec'], info['mtp_max'], info['expert_slots']) != (width, draft, '7400'):
                raise ValueError(f'Unexpected configuration: {line}')
        elif line.startswith('REUSED '):
            reused = int(fields[1])
        elif line.startswith('T '):
            ids.append(int(fields[1]))
        elif line.startswith('ERR'):
            raise ValueError(line)
        elif line.startswith('DONE '):
            prompt = prompts[len(rows)]
            case = cases[prompt]
            if (reused != 0 or not ids or len(ids) != int(fields[1])
                    or len(prompt) != int(fields[2]) or fields[5] not in ('stop', 'length')):
                raise ValueError(f'Invalid replay of {case}: {line}')
            digest = None
            if not (root / 'pair').exists():
                raw = (root / f'{arm}.{len(rows)}').read_bytes()
                logits = array('f', raw)
                if len(logits) != 248320 or not all(map(math.isfinite, logits)):
                    raise ValueError(f'Invalid Swift logits for {case}: {len(logits)}')
                if logits.index(max(logits)) != ids[0]:
                    raise ValueError(f'Greedy pick mismatch for {case}')
                digest = hashlib.sha256(raw).hexdigest()
            rows.append(dict(case=case, first=ids[0], logits_sha256=digest,
                             tokens=len(ids), finish=fields[5], prompt_ms=float(fields[3]),
                             decode_ms=float(fields[4]), accepted=int(fields[6]), offered=int(fields[7]),
                             first_diff={k: divergence(ids, v[case]) for k, v in refs.items()}))
            ids, reused = [], None
    if not info or not rows or len(rows) != len(prompts) or ids:
        raise ValueError('Incomplete replay')
    return rows


if __name__ == '__main__':
    print(json.dumps({arm: report(Path(sys.argv[1]), arm) for arm in sys.argv[2:]}, indent=2))
