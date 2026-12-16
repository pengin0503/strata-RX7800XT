"""Check greedy replay against archived plain and matched MTP outputs."""
import hashlib
import json
import math
import sys
from array import array
from pathlib import Path


if __package__:
    from .swift_serve_receipt import check_pair, responses
else:
    from swift_serve_receipt import check_pair, responses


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
    if arm not in ('p', 'p2', 'm', 'm2', 'mwide', 'narrow'):
        raise ValueError('Unknown replay arm')
    refs = {}
    for key in (target + '_plain', target + '_mtp'):
        refs[key] = {}
        for row in runs[key]:
            case = row['case']
            ref = replay['verified_outputs_by_sha256'][row['sha']]
            if (case in refs[key] or len(ref) != row['output_tokens']
                    or hashlib.sha256(str(ref).encode()).hexdigest() != row['sha']):
                raise ValueError(f'Invalid archived output: {case}')
            refs[key][case] = ref
    lines = (root / 'in').read_text().splitlines()
    if not lines or lines[-1] != 'QUIT' or not all(
            line.startswith('GEN 384 temperature=0 ') for line in lines[:-1]):
        raise ValueError('Unexpected replay input')
    prompts = [tuple(map(int, line.removeprefix('GEN 384 temperature=0 ').split(','))) for line in lines[:-1]]
    if (not prompts or len(set(prompts)) != len(prompts) or
            any(prompt not in cases for prompt in prompts)):
        raise ValueError('Missing, unknown or duplicate prompts')
    paired = (root / 'pair').exists()
    if paired:
        if arm != 'mwide':
            raise ValueError('Unexpected paired arm')
        check_pair(root, arm, (root / 'pair').read_text().strip())
    rows = []
    replies = responses(root, arm, list(map(len, prompts)), context=32768, limit=384,
                        width=3 if arm in ('m', 'm2', 'narrow') else 5,
                        draft=3 if arm.startswith('m') else 1)
    for (ids, stats), prompt in zip(replies, prompts, strict=True):
        case = cases[prompt]
        digest = None
        if not paired:
            path = root / f'{arm}.{len(rows)}'
            if path.stat().st_size != 248320 * 4:
                raise ValueError(f'Invalid Swift logit size for {case}')
            raw = path.read_bytes()
            logits = array('f', raw)
            if sys.byteorder != 'little':
                logits.byteswap()
            if len(logits) != 248320 or not all(map(math.isfinite, logits)):
                raise ValueError(f'Invalid Swift logits for {case}: {len(logits)}')
            if logits.index(max(logits)) != ids[0]:
                raise ValueError(f'Greedy pick mismatch for {case}')
            digest = hashlib.sha256(raw).hexdigest()
        rows.append(dict(case=case, first=ids[0], logits_sha256=digest,
                         tokens=len(ids), finish=stats['finish'], prompt_ms=stats['prefill_ms'],
                         decode_ms=stats['decode_ms'], accepted=stats['accepted'], offered=stats['offered'],
                         first_diff={k: divergence(ids, v[case]) for k, v in refs.items()}))
    return rows


if __name__ == '__main__':
    print(json.dumps({arm: report(Path(sys.argv[1]), arm) for arm in sys.argv[2:]}, indent=2))
