"""Compare output and verify the first prediction plus a fixed 16-row replay."""
from pathlib import Path
import hashlib
import json
import numpy as np
import sys


def logits(key):
    log = Path(key+'.out').read_text()
    prompt = next(line for line in log.splitlines() if line.startswith('  Prompt IDs'))
    replay = next(line for line in log.splitlines() if line.startswith('  Token IDs:')).split(':')[1].split()[:16]
    assert len(replay) == 16
    raw = np.fromfile(key+'.f32', '<i4')
    assert tuple(raw[:2]) == (202048, 17)
    z = raw[2:].view('<f4').reshape(17, 202048).astype('float64')
    assert np.isfinite(z).all()
    z -= z.max(axis=1, keepdims=True)
    return (prompt, replay), z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def compare(ctx):
    a, b = [list(map(json.loads, open('tasks'+v+ctx+'.answers'))) for v in ['ref','live']]
    assert len(a) == len(b) == 38
    for x,y in zip(a,b):
        assert (x['id'],x['prefill_tok']) == (y['id'],y['prefill_tok'])
    stats = {}
    for name, section in [('tasks',slice(0,12)), ('boundaries',slice(12,None))]:
        ref, live = a[section], b[section]
        stats[name] = {
            'different': [x['id'] for x,y in zip(ref, live) if x['output_text'] != y['output_text']],
            'prefill_ms': [round(sum(x['prefill_ms'] for x in rows),3) for rows in (ref,live)],
            'decode_ms': [round(sum(x['decode_ms'] for x in rows),3) for rows in (ref,live)],
        }
    if Path('verifylive'+ctx+'.f32').exists():
        x,p = logits('verifyref'+ctx)
        y,q = logits('verifylive'+ctx)
        assert x == y
        kl = (np.exp(p)*(p-q)).sum(axis=1)
        stats['kl'] = dict(prompt_sha256=hashlib.sha256(x[0].encode()).hexdigest(),
                           verified_input_ids=x[1], max=float(kl.max()), mean=float(kl.mean()),
                           top1=int((p.argmax(axis=1)==q.argmax(axis=1)).sum()))
    return stats


if __name__ == '__main__':
    print(json.dumps({ctx:compare(ctx) for ctx in sys.argv[1:]},indent=2))
