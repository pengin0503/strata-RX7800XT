"""A/B tree16 attention on a gfx1101 host with stock Glimmer model paths."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "kfd-ordered-attention-20261224"
sys.path.insert(0, str(PREV))
from compare import CASES, command, bench


# A middle span, a local source edit and an inventory calculation in unrelated logs.
HELD = [
    ("台帳のうちNo.38からNo.40を改行も含めて正確に転記してください。\n"
     + "".join(f"No.{i}　倉庫{('北','南','東','西')[i % 4]}　箱番号{101 + 7*i}\n" for i in range(75))
     + "No.38からNo.40までの3行だけ出力してください。", 96),
    ("".join(f"def add_{i}(value):\n    return value + {i}\n\n" for i in range(59))
     + "def last_or(seq, default):\n    return seq[-1]\n\n"
     + "Fix last_or to return default for an empty sequence. Keep the signature. "
       "Output only the full updated function without markdown.", 96),
    ("".join(f"出荷済み伝票{i}は集計対象外です。\n" for i in range(103))
     + "未出荷の在庫は一箱に12個の商品が17箱とばらの9個。ここから35個を出荷したら何個残りますか。式と答えを一行で示してください。", 96),
    ("配送一覧\n"
     + "".join(f"伝票{i:03d}：{['広島','青森','新潟','高松','千葉'][i%5]}発、"
               f"{['高知','仙台','山口','和歌山'][i%4]}着、{7*i%29+1}箱。\n" for i in range(574))
     + "備考：配送先と箱数は確認済みです。\n上記の伝票のうち、伝票187から伝票189の3行をそのまま転記してください。他の行や説明は含めないでください。", 160),
]


def run(folder, case, pf):
    prompt, budget = (CASES + HELD)[case]
    args = command(folder, prompt, budget, {5: 8192, 9: 9216}.get(case, 4096))
    if pf == 'auto':
        args.remove('--prefill64')
    out, _, peak = bench.run_with_telemetry(args, env=os.environ.copy())
    ids = next(line.strip() for line in out.splitlines() if "Token IDs:" in line)
    if case == 9 and bench.parse_stats(out)["prefill_tok"] != 8192:
        raise RuntimeError("Unexpected 8K token count")
    if not 0 < peak["vram_bytes"] <= 15872 * 2**20 or peak["pswpin_delta"] or peak["pswpout_delta"]:
        raise RuntimeError(peak)
    return {**bench.parse_stats(out), **peak, 'ids': ids}


def probe(folder, prompt, forced, auto=False):
    import numpy as np
    args = command(folder, prompt, 32, 9216 if prompt == HELD[3][0] else 4096)
    if auto:
        args.remove("--prefill64")
    seq = np.zeros(16, dtype="<i4")
    seq[:len(forced)] = forced
    p = subprocess.run(args, input=seq.tobytes(), capture_output=True, check=True)
    arr = np.frombuffer(p.stderr, dtype="<f4").reshape(17, bench.VOCAB_SIZE)[:len(forced)+1]
    if not np.isfinite(arr).all() or (arr.max(axis=1) == arr.min(axis=1)).any():
        raise ValueError("invalid logits")
    return arr


def compare_logits(ref, test, prompt, forced, auto=False):
    x, y = [probe(directory, prompt, forced, auto) for directory in (ref, test)]
    kl = [bench.compute_row_kl(memoryview(a), memoryview(b)) for a, b in zip(x, y)]
    return dict(forced=forced, kl=kl, max_kl=max(kl), exact=int((x == y).all(axis=1).sum()),
                argmax=int((x.argmax(1) == y.argmax(1)).sum()))


def hashes(folder):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [folder / 'runner', *sorted(folder.glob('*.hsaco'))]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('ref', type=Path)
    ap.add_argument('candidate', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--probes', type=Path, nargs=2)
    ap.add_argument('--cases', type=int, nargs='+', default=[3, 4, 5, 6, 7, 8])
    ap.add_argument('--auto', action='store_true')
    ap.add_argument('--extra-only', action='store_true', help='probe only new timing cases')
    args = ap.parse_args()
    before = bench.read_pswp()
    results = {'auto': args.auto, 'hashes': [hashes(d) for d in [args.ref, args.candidate]], 'runs': {}, 'quality': {}}
    if args.probes:
        results['probe_hashes'] = [hashes(d) for d in args.probes]
    def save():
        if before != bench.read_pswp():
            raise RuntimeError('swap activity')
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    for i, case in enumerate(args.cases):
        pair = {}
        order = [('ref', args.ref), ('candidate', args.candidate)]
        for key, directory in order[::(-1 if i % 2 else 1)]:
            pair[key] = run(directory, case, 'auto' if args.auto else '64')
        pair['same_text'] = pair['ref']['output_sha256'] == pair['candidate']['output_sha256']
        results['runs'][case] = pair
        print(case, pair['same_text'], pair['ref']['decode_tok_s'], pair['candidate']['decode_tok_s'],
              pair['candidate']['output_text'], flush=True)
        save()
    failed = any(not r["same_text"] for r in results["runs"].values())
    if not args.probes:
        return int(failed)
    chats = bench.load_prompt_suites(HERE.parent / 'kfd-depth-20261224/results.json')[1]
    prompts = [c['prompt'] for c in chats] + [p for p, _ in CASES[:3]]
    inputs = [(str(i), text, row['forced']) for i, (text, row) in
              enumerate(zip(prompts, json.loads((PREV / 'kl.json').read_text())['final'], strict=True))]
    if args.extra_only:
        inputs = []
    for case, pair in results['runs'].items():
        if case in (0, 1, 2, 3, 5):
            continue
        ids = list(map(int, pair['ref']['ids'].split()[2:18]))
        inputs.append((f'new-{case}', (CASES + HELD)[case][0], ids))
    for label, prompt, forced in inputs:
        row = compare_logits(*args.probes, prompt, forced, args.auto)
        results['quality'][label] = row
        print(label, row['max_kl'], row['argmax'], len(row['kl']), flush=True)
        failed |= row['max_kl'] > 0.006
        save()
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
