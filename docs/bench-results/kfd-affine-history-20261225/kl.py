"""Tree16 teacher forcing with the archived PF64 rows. Run probe.sh for each side first."""
import json
from pathlib import Path
import sys

prev = Path(__file__).resolve().parent.parent / 'kfd-split-attention-20261224'
sys.path.insert(0, str(prev))
import check

ref, candidate, out = map(Path, sys.argv[1:4])
chats = check.bench.load_prompt_suites(prev.parent / 'kfd-depth-20261224/results.json')[1]
prompts = [c['prompt'] for c in chats] + [p for p, _ in check.CASES[:3]]
forced = json.loads((prev / 'probe4-kl.json').read_text())
results = {}
before = check.bench.read_pswp()
for name in (sys.argv[4:] or forced):
    prompt = ((check.CASES + check.HELD)[int(name[4:])][0] if name.startswith('new-')
              else prompts[int(name)])
    row = check.compare_logits(ref, candidate, prompt, forced[name]['forced'])
    if before != check.bench.read_pswp():
        raise RuntimeError('swap activity')
    results[name] = row
    out.write_text(json.dumps(results, indent=2) + '\n')
    print(name, row['max_kl'], row['argmax'], len(row['kl']), flush=True)
sys.exit(int(any(r['max_kl'] > 0.006 for r in results.values())))
