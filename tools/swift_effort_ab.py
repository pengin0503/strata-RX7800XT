"""Compare the archived minimal template to Swift's GGUF effort-off turn."""
import json
import sys
from pathlib import Path


if __package__:
    from .swift_serve_receipt import check_pair, responses
else:
    from swift_serve_receipt import check_pair, responses


SYSTEM = '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'


def schedule(tok):
    cases = json.loads(Path(__file__).with_name('swift_effort_cases.json').read_text())
    for index, (name, prompt, expected) in enumerate(cases):
        for effort in ((False, True) if index % 2 == 0 else (True, False)):
            text = (SYSTEM if effort else '') + '<|im_start|>user\n' + prompt
            text += '<|im_end|>\n<|im_start|>assistant\n<think></think>'
            yield name, expected, effort, tok.encode(text, parse_special=True)


def evaluate(root, tok, cases):
    check_pair(root, 'mwide', '1')
    replies = responses(root, 'mwide', [len(row[-1]) for row in cases],
                        context=32768, limit=64, width=5, draft=3)
    rows = []
    for (ids, stats), (name, expected, effort, prompt) in zip(replies, cases, strict=True):
        text = tok.decode(ids).removesuffix('<|im_end|>').strip()
        rows.append(dict(case=name, system=effort, answer=text,
                         correct=text == expected and stats['finish'] == 'stop',
                         input_tokens=len(prompt), tokens=len(ids), finish=stats['finish'],
                         prompt_ms=stats['prefill_ms'], decode_ms=stats['decode_ms']))
    return rows


if __name__ == '__main__':
    from strata_tokenizer import Tokenizer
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
