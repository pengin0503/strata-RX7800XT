"""Compare the archived minimal template to Swift's GGUF effort-off turn."""
import json
import sys
from pathlib import Path

from strata_tokenizer import Tokenizer

SYSTEM = '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'


def schedule(tok):
    cases = json.loads(Path(__file__).with_name('swift_effort_cases.json').read_text())
    for index, (name, prompt, expected) in enumerate(cases):
        for effort in ((False, True) if index % 2 == 0 else (True, False)):
            text = (SYSTEM if effort else '') + '<|im_start|>user\n' + prompt
            text += '<|im_end|>\n<|im_start|>assistant\n<think></think>'
            yield name, expected, effort, tok.encode(text, parse_special=True)


def evaluate(root, tok, cases):
    ids, rows, reused = [], [], None
    for line in (root / 'mwide.out').read_text().splitlines():
        f = line.split()
        if line.startswith('ERR'):
            raise ValueError(line)
        if line.startswith('REUSED '):
            reused = int(f[1])
        if line.startswith('T '):
            ids.append(int(f[1]))
        if line.startswith('DONE '):
            name, expected, effort, prompt = cases[len(rows)]
            if (reused != 0 or len(ids) != int(f[1]) or int(f[2]) != len(prompt)
                    or not ids or f[5] not in ('length', 'stop')):
                raise ValueError(line)
            text = tok.decode(ids).removesuffix('<|im_end|>').strip()
            rows.append(dict(case=name, system=effort, answer=text, correct=text == expected and f[5] == 'stop',
                             input_tokens=len(prompt), tokens=len(ids), finish=f[5],
                             prompt_ms=float(f[3]), decode_ms=float(f[4])))
            ids, reused = [], None
    if len(rows) != len(cases) or ids:
        raise ValueError('Incomplete replay')
    return rows


if __name__ == '__main__':
    tokenizer = Tokenizer.from_gguf(Path.home() / 'models/heretic-iq3xxs/heretic-iq3xxs-trunk40.gguf')
    cases = list(schedule(tokenizer))
    lines = ['GEN 64 temperature=0 ' + ','.join(map(str, r[-1])) for r in cases] + ['QUIT']
    if len(sys.argv) == 1:
        print(*lines, sep='\n')
    else:
        root = Path(sys.argv[1])
        if (root / 'in').read_text().splitlines() != lines:
            raise ValueError('Unexpected suite')
        print(json.dumps(evaluate(root, tokenizer, cases), ensure_ascii=False, indent=2))
