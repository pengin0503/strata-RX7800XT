"""Alternate fresh chat requests against immutable runner + HSACO snapshots."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

prev = Path(__file__).resolve().parent.parent / "kfd-split-attention-20261224"
sys.path.insert(0, str(prev))
import check

edit = '''from pathlib import Path

def read_log(path: Path, limit: int = 20) -> list[str]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as stream:
        rows = [line.strip() for line in stream if line.strip()]
    return rows[:limit]
'''
table = ''.join(f'路線{i:03d}　{("秋田", "仙台", "大館", "盛岡")[i%4]}発　受付{(37*i+85)%293}件　担当 {("原田", "菊地", "高木")[i%3]}\n' for i in range(100))
tasks = {
    "edit": ("Change this function to return the last limit lines, or [] for limit <= 0. Keep all other behavior, names, formatting and import. Return the entire file, no fences.\n" + edit, 180),
    "copy": (table + "上の記録から路線056～路線061の6行を、空白も含めてそのまま抜き出してください。説明不要。", 196),
    "code": ("Write a Python function group_runs(xs) that groups consecutive equal items into (value,count) pairs. Return a list, include no imports or markdown. Handle an empty list.", 160),
    "ja": ("取引先へのお知らせを二文で書いてください。工場点検のため、納品予定を3月4日から3月6日に変更し、ご迷惑をおかけすることを謝ってください。", 128),
    "math": ("箱が21個あり、各箱には白い球が7個と黒い球が5個。6箱を丸ごと配り、残った箱からさらに白い球だけを合計9個配った。白と黒は各何個残る？ 式と答えを示してください。", 144),
    "logic": ("Four jobs P, Q, R and S run once. R runs immediately before P. Q is after P. S is before R. Give their order and one sentence explaining why.", 96),
    "transcript": check.CASES[3],
    "waybill": check.HELD[3],
}
for row in check.bench.load_prompt_suites(prev.parent / "kfd-depth-20261224/results.json")[0]:
    tasks[row["id"]] = row["prompt"], 129


def run(folder, label):
    prompt, budget = tasks[label]
    args = check.command(folder, prompt, budget, 9216 if label == "waybill" else 4096)
    if label.startswith("r"):
        args.remove('--chat')
    else:
        args.remove('--prefill64')
    out, _, peak = check.bench.run_with_telemetry(args, env=os.environ.copy())
    if not 0 < peak['vram_bytes'] <= 15872 * 2**20 or peak['pswpin_delta'] or peak['pswpout_delta']:
        raise RuntimeError(peak)
    stats = check.bench.parse_stats(out)
    report = out.split("  Output :")[0]
    counters = {k: int(v) for k, v in re.findall(r'(rounds|copy|hybrid|miscopy|hybrid_copy_wins)=(\d+)', report)}
    return {**stats, **peak, **counters}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=Path)
    ap.add_argument("test", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("cases", nargs="+", choices=tasks)
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    data = {"hashes": [check.hashes(d) for d in (a.ref, a.test)], "pairs": {}}
    for i, label in enumerate(a.cases):
        order = [('ref', a.ref), ('test', a.test)]
        if bool(i % 2) != a.reverse:
            order.reverse()
        pair = {key: run(folder, label) for key, folder in order}
        data["pairs"][label] = pair
        pair["same"] = pair["ref"]["output_sha256"] == pair["test"]["output_sha256"]
        a.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        print(label, pair["same"], [(r["rounds"], r["decode_tok_s"], r["hybrid_copy_wins"])
              for r in (pair['ref'], pair['test'])], flush=True)
    sys.exit(int(not all(p["same"] for p in data["pairs"].values())))
