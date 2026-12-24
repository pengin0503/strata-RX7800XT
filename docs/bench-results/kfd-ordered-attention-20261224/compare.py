"""Replay the long-context cases or compare teacher-forced logits on gfx1101."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import kfd_unified_bench as bench

TRANSCRIPT = (
    "文書内の各行は運送記録です。\n"
    + "".join(f"第{i}便　出発地は福岡、到着地は大阪、担当は岡田。\n" for i in range(90))
    + "上記の記録をもとに、第45便から第48便までの4行を正確に転記してください。"
)
CASES = [
    (bench.WRAP_PROMPT, 32),
    (TRANSCRIPT, 80),
    ("Write a Python generator that takes a list of integers and yields consecutive runs. Include an example.", 80),
    (TRANSCRIPT, 160),
    (
        "Existing Python module:\n"
        + "".join(f"def metric_{i}(x):\n    return x * {i}\n\n" for i in range(135))
        + "def safe_ratio(a, b):\n    return a / b\n\nChange only safe_ratio so b == 0 returns None. Output only the updated function. No Markdown.",
        80,
    ),
    (
        "".join(f"記録 {i}: 支店は金沢、状態は登録済みです。\n" for i in range(260))
        + "最後の記録の番号と支店名を一行で答えてください。",
        80,
    ),
]


def command(folder, prompt, budget, ctx=4096):
    return [str(folder / "runner"), "--hsaco-dir", str(folder), "--ctx", str(ctx),
            "--dflash2", "tree", "--prefill64", "--chat", "--max-tokens", str(budget),
            "--prompt", prompt]


def logits(folder, prompt, forced):
    import numpy as np
    proc = subprocess.run(command(folder, prompt, 32), input=np.asarray(forced, dtype="<i4").tobytes(),
                          capture_output=True, check=True)
    data = np.frombuffer(proc.stderr, dtype="<f4").reshape(17, bench.VOCAB_SIZE)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite logits")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="runner and HSACOs")
    parser.add_argument("--reference-probe", type=Path, help="use two instrumented runners instead of timing")
    args = parser.parse_args()
    failed = False
    before = bench.read_pswp()
    if args.reference_probe:
        chats = bench.load_prompt_suites(HERE.parent / "kfd-depth-20261224/results.json")[1]
        prompts = [case["prompt"] for case in chats] + [p for p, _ in CASES[:3]]
        rows = json.loads((HERE / "kl.json").read_text())["final"]
        for case, prompt in zip(rows, prompts, strict=True):
            x = logits(args.reference_probe, prompt, case["forced"])
            y = logits(args.folder, prompt, case["forced"])
            kl = [bench.compute_row_kl(memoryview(a), memoryview(b)) for a, b in zip(x, y)]
            exact = int((x == y).all(axis=1).sum())
            print(json.dumps(dict(case=case["case"], exact=exact, max_kl=max(kl))), flush=True)
            failed |= exact != 17
    else:
        baseline = json.loads((HERE / "runs.json").read_text())["base"]["runs"]
        for i, (prompt, budget) in enumerate(CASES):
            out, _, peak = bench.run_with_telemetry(
                command(args.folder, prompt, budget, 8192 if i == 5 else 4096), env=os.environ.copy())
            ids = next(line.strip() for line in out.splitlines() if "Token IDs:" in line)
            same = ids == baseline[f"{i}-a"]["ids"]
            print(json.dumps(dict(case=i, same=same, **bench.parse_stats(out), **peak), ensure_ascii=False), flush=True)
            failed |= not same or not 0 < peak["vram_bytes"] <= 15872 * 2**20
    return int(failed or before != bench.read_pswp())


if __name__ == "__main__":
    sys.exit(main())
