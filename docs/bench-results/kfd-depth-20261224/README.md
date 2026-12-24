# KFD prompt execution and primary depth, 2026-12-24

Use the same model, draft, GPU and HSACOs as [Wave A/C](../kfd-wave-ac-20261224/README.md). The checkout is dirty on top of 3d30a8817. The binary hashes in results.json distinguish runs. Stock clocks, card1 headless, ctx 4096, greedy, draft shortlist 65536. Inputs were selected before measuring. No prompt-dependent dispatch.

## Variants

- base is the frozen Wave A/C tree. depth adds trial.patch (apply in a temporary copy). The second longest consecutive primary match in the last eight neural rounds reserves that many nodes plus two. EMA >= 5 still selects a chain. The trial was removed after zero reduction in rounds.
- chat adds the single-turn template and stopping to the original tree, still running a complete M=1 forward per prompt ID. Reproduce its computation on current source with --prefill1 by temporarily passing true as the third argument to run_step in the prefill loop.
- skip is the original M=1 KV-only prefill (now --prefill1). fast is the same binary with --prefill16. Both use an aligned view ending immediately after final KV storage on nonterminal steps. Neither changes model weights. The fast variant failed the KLD gate.
- The depth records and raw replay use --dflash2 tree --max-tokens 129 --bench-verify16. Each pair was run in both orders. peak_bytes samples device-wide VRAM, device-wide GTT and process RSS in bytes at approximately 50 ms intervals. RSS includes mapped files. No dedicated SSD spill tracing.
- Chat uses --chat --max-tokens 96 with mode and input specified per record. The template uses low effort and direct user output. EOS/EOT count as generated IDs and end the turn. EOM continues. Finish length means the response exhausted its budget. Speed comparisons use only prefill time. The short Needle checks use NEEDLE_CASES in tools/rx7800xt_glimmer_i8_quality_gate.py, --chat --max-tokens 64 --dflash2 tree and substring matching. Needle records marked skip use M=1. Other Needle records use fast.

## Reproduce the quality probe

Follow the [temporary probe build](../kfd-wave-ac-20261224/README.md) with prefill-probe.patch **in place of** logits.patch. Use only temporary copies. The injected runner reads 16 forced little-endian int32 IDs on stdin and returns the first prediction plus 16 teacher-forced rows on stderr. The input prefix stays fixed even if predictions disagree. Never benchmark this probe.

Run the following from the checkout root, with d pointing to the temporary probe directory.

```bash
python3 - "$d" <<'PY'
import json, os, pathlib, subprocess, sys
import numpy as np
sys.path.insert(0, 'tools')
from verify_kld_gate import compute_row_kl
d = pathlib.Path(sys.argv[1])
r = json.load(open('docs/bench-results/kfd-depth-20261224/results.json'))
for case in r['quality']:
    if 'forced' not in case:
        continue
    prompt = next(x['prompt'] for x in r['chat'] if x['run'] == 'chat-tree-' + case['case'])
    seq = np.asarray(case['forced'], dtype='<i4')
    for variant in ['full', 'skip', 'fast', 'row']:
        cmd = [d/'runner', '--hsaco-dir', d, '--chat', '--dflash2', 'tree',
               '--max-tokens', '1', '--prompt', prompt]
        env = os.environ.copy()
        env.pop('FULL_HEAD', None)
        if variant in ['full', 'skip']:
            cmd.append('--prefill1')
        if variant == 'full':
            env['FULL_HEAD'] = '1'
        if variant == 'fast':
            cmd.append('--prefill16')
        proc = subprocess.run(cmd, env=env, input=seq.tobytes(), capture_output=True, check=True)
        logits = np.frombuffer(proc.stderr, dtype='<f4').reshape(17, 202048)
        assert np.isfinite(logits).all()
        if variant == 'full':
            ref = logits
            assert np.array_equal(ref.argmax(1)[:16], seq)
        else:
            kl = [compute_row_kl(memoryview(a), memoryview(b)) for a,b in zip(ref,logits)]
            print(case['case'], variant, max(kl), (ref == logits).all(1).sum())
PY
```

These KLs measure execution drift against the same quantization. They do not measure model task success or divergence from FP16. The additional row variant tests the new default command stream. The original 16-row tree stages its partial tail in temporary KV. Linear and AR use M=1 on tails and after the first SWA window to avoid overwriting live prefix rows. Long-context wrap has not been qualified.
