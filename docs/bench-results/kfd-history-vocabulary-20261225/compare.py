"""Interleave auto-width production runs or compare every live row of a tree16 probe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kfd-affine-history-20261225"))
import pairs

check = pairs.check
bench = check.bench
tasks = dict(pairs.tasks)
tasks.update({c["id"]: (c["prompt"], 96) for c in
              bench.load_prompt_suites(HERE.parent / "kfd-depth-20261224/results.json")[1]})
tasks.update({
    "notice": ("次の連絡文を、固有名詞、日時、場所が変わらないよう取引先向けの一文に直してください。"
               "「明後日じゃなくて、12月17日午後4時に麹町分室で齋藤さんに見本を渡してね。」", 128),
    "quote": ("蔵書番号の台帳です。\n"
              + "".join(f"青葉・引渡記録／確認番号={8300+i}　閲覧室={['楓','竹','柏'][i%3]}　担当={['小野','中島'][i%2]}\n"
                        for i in range(65))
              + "確認番号8339から8341までの3行だけを、表記、記号、空白もそのままで抜き出してください。", 180),
    "patch": ("Change only the second function so an empty input returns None. Keep comments and spacing. "
              "Return the entire module, no fences.\n\n"
              "def read_head(rows):\n    # Preserve row order.\n    return rows[0]\n\n\n"
              "def read_tail(rows):\n    # Preserve row order.\n    return rows[-1]\n", 150),
    "map": ("Write only Python code for first_seen(pairs), returning a dict from keys to their first "
            "value, preserving insertion order. Do not mutate the input. Include an example assertion.", 164),
    "schedule": ("There are four slots, one per task. Z immediately follows B. M is before B. "
                 "Y is after Z. Return the unique ordering and explain it briefly.", 128),
    "stock": ("棚が9個あり、各棚に12冊あります。全体から17冊貸し出し、5冊戻りました。"
              "現在の冊数を一つの式と答えで示してください。", 128),
})


def command(folder, name):
    prompt, budget = tasks[name]
    cmd = check.command(folder, prompt, budget, 9216 if name == "waybill" else 4096)
    if name.startswith("r") or re.fullmatch(r"c\d+", name):
        if name.startswith("r"):
            cmd.remove("--chat")
    else:
        cmd.remove("--prefill64")
    return cmd


def timing(folder, name):
    out, _, peak = bench.run_with_telemetry(command(folder, name), env=os.environ.copy())
    if not 0 < peak["vram_bytes"] <= 15872 * 2**20 or peak["pswpin_delta"] or peak["pswpout_delta"]:
        raise ValueError(peak)
    header = out.split("  Output :")[0]
    counters = {k: int(v) for k, v in re.findall(
        r"\b(rounds|copy|hybrid|miscopy|hybrid_copy_wins)=(\d+)", header)}
    return {**bench.parse_stats(out), **counters, **peak,
            "finish": re.search(r"Finish\s*:\s*(\w+)", header)[1] if "Finish" in header else "fixed"}


def merge_forced(predicted, forced, expected):
    """Rebuild the complete generated sequence including non-predicted tokens."""
    import numpy as np
    if len(predicted) + len(forced) != expected:
        raise ValueError("missing or extra rows")
    ids = predicted.tolist()
    previous = 0
    for pos, token in forced:
        if not previous < pos <= len(ids) or not 0 <= token < bench.VOCAB_SIZE:
            raise ValueError("invalid forced token or position")
        ids.insert(pos, token)
        previous = pos
    return np.asarray(ids, dtype="<i4")


def probe(folder, name):
    import numpy as np
    p = subprocess.run(command(folder, name) + ["--no-head-screen"], capture_output=True, check=True)
    stats = bench.parse_stats(p.stdout.decode())
    data = np.frombuffer(p.stderr, dtype=[("id", "<i4"), ("logits", "<f4", bench.VOCAB_SIZE)])
    ids, rows = data["id"], data["logits"]
    forced = [(int(pos), int(tok)) for pos, tok in
              re.findall(rb"^\[FORCED\] (\d+) (\d+)$", p.stdout, re.MULTILINE)]
    if len(data) < 2 or not np.isfinite(rows).all():
        raise ValueError("missing or invalid logit rows")
    if (rows.max(1) == rows.min(1)).any() or not np.array_equal(rows.argmax(1), ids):
        raise ValueError("output ID disagrees with captured logits")
    stream = merge_forced(ids, forced, stats["decode_tok"] + 1)
    rounds = int(re.search(rb"\[TREE\].*rounds=(\d+)", p.stdout)[1])
    return stream, rows, rounds, forced, stats["output_sha256"]


def compare(a, b):
    import numpy as np
    ids, x, ra, forced, sha = a
    other, y, rb, forced_b, other_sha = b
    if sha != other_sha or forced != forced_b or not np.array_equal(ids, other):
        raise ValueError("unaligned target token streams")
    same = (x.view("<u4") == y.view("<u4")).all(1)
    kl = [bench.compute_row_kl(memoryview(i), memoryview(j))
          for i, j in zip(x[~same], y[~same])]
    if not np.isfinite(kl).all():
        raise ValueError("nonfinite KL")
    return {"rows": len(x), "exact": int(same.sum()), "argmax": len(x), "forced": forced,
            "max_kl": max(kl, default=0.0), "rounds": [ra, rb],
            "ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(), "output_sha256": sha}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ref", type=Path)
    ap.add_argument("test", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("cases", nargs="+", choices=tasks)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    results = {}
    report = {"hashes": [check.hashes(f) for f in (a.ref, a.test)],
              "screen": not a.probe, "pairs": results}
    start = bench.read_pswp()
    for i, name in enumerate(a.cases):
        order = [("ref", a.ref), ("test", a.test)]
        if bool(i % 2) != a.reverse:
            order.reverse()
        pair = {k: (probe if a.probe else timing)(f, name) for k, f in order}
        if a.probe:
            result = compare(pair["ref"], pair["test"])
            print(name, result, flush=True)
        else:
            result = dict(pair, same=pair["ref"]["output_sha256"] == pair["test"]["output_sha256"])
            print(name, result["same"], [(s["rounds"], s["decode_tok_s"], s["finish"])
                  for s in (pair["ref"], pair["test"])], flush=True)
        results[name] = result
        report["swap_ok"] = start == bench.read_pswp()
        a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if not report["swap_ok"] or not result.get("same", True) or result.get("max_kl", 0) > 0.006:
            raise SystemExit(1)
