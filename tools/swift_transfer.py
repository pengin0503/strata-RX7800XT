"""Generate the short Swift transfer suite and compare paired --serve LOGS dumps.

Run with PYTHONPATH=terminal/tools. The 32K request must run first.
"""
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

if __package__:
    from .bench_swift_q4lite import committed_stream
    from .verify_kld_gate import compute_row_kl
else:
    from bench_swift_q4lite import committed_stream
    from verify_kld_gate import compute_row_kl

CASES = Path(__file__).with_name('swift_transfer_cases.json')
NEEDLE = 'TQ-81736、OX-49215、SZ-63084'
HEADER = struct.Struct('<4iq')
VOCAB = 248320


def requests(tokenizer):
    def enc(s):
        return tokenizer.encode(s, parse_special=True)

    start = '<|im_start|>user\n'
    end = '<|im_end|>\n<|im_start|>assistant\n<think></think>'
    ids = enc(start + '記録を読み、最後の質問に答えてください。\n')
    for i in range(3000):
        ids.extend(enc(f'記録{i}。本日の在庫確認は完了し、倉庫の温度は{15+i%9}度でした。\n'))
        if len(ids) >= 32768:
            break
    for at, city, code in zip((3150, 15980, 29000), ('東京', '大阪', '札幌'), NEEDLE.split('、')):
        ids[at:at] = enc(f'\n{city}の保管コードは{code}です。\n')
    tail = enc('\n以上の記録から、東京、大阪、札幌の保管コードをこの順で正確に3個だけ書いてください。' + end)
    yield ids[:32768-len(tail)] + tail
    for _, prompt, _ in json.loads(CASES.read_text()):
        yield enc(start + prompt + end)


def read_arm(root, arm, tokenizer):
    cases = [['needle', '', NEEDLE]] + json.loads(CASES.read_text())
    rows, ids = [], []
    lengths = [len(line.split()[-1].split(',')) for line in (root / 'in').read_text().splitlines()
               if line.startswith('GEN ')]
    reuse = None
    configured = False
    for line in (root / (arm + '.out')).read_text().splitlines():
        parts = line.split()
        if line.startswith('INFO '):
            info = dict(field.split('=', 1) for field in parts[1:] if '=' in field)
            configured = (info['spec'], info['mtp_max'], info['expert_slots']) == (
                '5', '3' if arm.startswith('m') else '1', '7400')
        elif line.startswith('REUSED '):
            reuse = int(parts[1])
        elif line.startswith('T '):
            ids.append(int(parts[1]))
        elif line.startswith('ERR'):
            raise ValueError(line)
        elif line.startswith('DONE '):
            name, _, expected = cases[len(rows)]
            if (not configured or reuse != 0 or not ids or len(ids) != int(parts[1])
                    or int(parts[2]) != lengths[len(rows)] or parts[5] not in ('length', 'stop')):
                raise ValueError(line)
            answer = tokenizer.decode(ids).removesuffix('<|im_end|>').strip()
            rows.append(dict(case=name, answer=answer, correct=answer == expected and parts[5] == 'stop',
                             tokens=len(ids), finish=parts[5], input_tokens=int(parts[2]),
                             accepted=int(parts[6]), offered=int(parts[7]),
                             sha256=hashlib.sha256(str(ids).encode()).hexdigest()))
            if name == 'needle':
                needle_ids = ids
            ids, reuse = [], None
    if len(rows) != len(cases) or ids or rows[0]['input_tokens'] != 32768:
        raise ValueError('Incomplete responses')
    return rows, needle_ids


def needle_rows(path, stats, ids, width):
    # Capture offsets only. Re-reading the committed rows directly avoids
    # allocating or writing a second full-vocabulary LOGS file in RAM.
    pos = 32767
    with path.open('rb') as src:
        initial = os.fstat(src.fileno())
        size = initial.st_size
        n = seq = 0
        start = first_seq = stop = 0
        while (offset := src.tell()) < size:
            header = src.read(HEADER.size)
            if len(header) != HEADER.size:
                raise ValueError('Truncated LOGS header')
            magic, t, v, index, p = HEADER.unpack(header)
            if magic != 0x53474F4C or index != seq or v != VOCAB or not 1 <= t <= 5:
                raise ValueError('Invalid LOGS header')
            if n and p < pos:
                break  # next request
            end = offset + HEADER.size + t * v * 4
            if end > size:
                raise ValueError('Truncated LOGS window')
            src.seek(end)
            seq += 1
            if not n:
                if p == 0:  # position-zero server warm-up
                    continue
                if p != pos:
                    raise ValueError('Missing first Needle window')
                start, first_seq = offset, index
            n += 1
            stop = end
        totals = dict(accepted=stats['accepted'], offered=stats['offered'], rounds=n, width=width)
        rows = committed_stream(src, pos, len(ids), VOCAB, totals, start=start, stop=stop,
                                first_seq=first_seq)
        for row, token in zip(rows, ids, strict=True):
            if not all(map(math.isfinite, row)) or row.index(max(row)) != token:
                raise ValueError('Invalid greedy needle row')
            yield row
        after = os.fstat(src.fileno())
        if (initial.st_size, initial.st_mtime_ns, initial.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('LOGS changed during Needle validation')


def compare(root, target, tokenizer):
    plain, paired = 'p' + target, 'm' + target
    if 'fixed pair QKV mode=1 ' not in (root / (paired + '.err')).read_text():
        raise ValueError('Missing paired QKV execution')
    a, x = read_arm(root, plain, tokenizer)
    b, y = read_arm(root, paired, tokenizer)
    if x != y:
        raise ValueError('Needle histories diverged')
    kl = [0.0 if r == s else compute_row_kl(r, s) for r, s in zip(
        needle_rows(root / plain, a[0], x, 1), needle_rows(root / paired, b[0], y, 3), strict=True)]
    return dict(target=target, needle_max_kl=max(kl), needle_rows=len(kl),
                plain=a, paired=b, mismatches=[r['case'] for r, s in zip(a, b)
                                             if r['sha256'] != s['sha256']])


if __name__ == '__main__':
    from strata_tokenizer import Tokenizer

    tok = Tokenizer.from_gguf(Path.home() / 'models/heretic-iq3xxs/heretic-iq3xxs-trunk40.gguf')
    lines = ['GEN 64 temperature=0 ' + ','.join(map(str, ids)) for ids in requests(tok)] + ['QUIT']
    if len(sys.argv) == 1:
        print(*lines, sep='\n')
    else:
        if len(sys.argv) < 3 or not set(sys.argv[2:]) <= {'base', 'fix', 'stem'}:
            raise SystemExit('Expected result directory and targets (base, fix, stem)')
        directory = Path(sys.argv[1])
        if (directory / 'in').read_text().splitlines() != lines:
            raise ValueError('Inputs differ from frozen suite')
        print(json.dumps([compare(directory, t, tok) for t in sys.argv[2:]], ensure_ascii=False, indent=2))
