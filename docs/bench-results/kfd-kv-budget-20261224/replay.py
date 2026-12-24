"""Compare an instrumented PF64 tree runner against itself at two KV budgets."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from kfd_unified_bench import WRAP_PROMPT, VOCAB_SIZE, compute_row_kl, load_prompt_suites, read_pswp


def capture(probe, prompt, sequence, candidate, force_cold):
    cmd = [
        str(probe / "runner"), "--hsaco-dir", str(probe), "--dflash2", "tree",
        "--chat", "--prefill64", "--prompt", prompt,
        "--ctx", "262144" if candidate else "4096",
        "--max-tokens", "40000" if candidate and force_cold else "32",
    ]
    if candidate:
        cmd.append("--kv-2bit")
    result = subprocess.run(cmd, input=sequence.tobytes(), capture_output=True, check=True)
    if candidate and f"compressed={int(force_cold)}" not in result.stdout.decode():
        raise RuntimeError("Unexpected KV mode")
    rows = np.frombuffer(result.stderr, dtype="<f4").reshape(17, VOCAB_SIZE)
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite logits")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--force-cold", action="store_true", help="Exercise the experimental compressed stream on wrap inputs")
    args = parser.parse_args()
    data = ROOT / "docs/bench-results/kfd-depth-20261224/results.json"
    prompts = [v["prompt"] for v in load_prompt_suites(data)[1]]
    prompts.extend(WRAP_PROMPT.replace("idle " * 2060, "idle " * n) for n in (2060, 2110, 2040))
    cases = json.loads(Path(__file__).with_name("kl.json").read_text())["adaptive"]
    failed = False
    for i, (prompt, case) in enumerate(zip(prompts, cases, strict=True)):
        if args.force_cold and i < 6:
            continue
        sequence = np.array(case["forced"], dtype="<i4")
        before = read_pswp()
        rows = {}
        for candidate in ([True, False] if i % 2 else [False, True]):
            rows[candidate] = capture(args.probe, prompt, sequence, candidate, args.force_cold)
        if read_pswp() != before:
            raise RuntimeError("Swap activity")
        kl = [compute_row_kl(memoryview(a), memoryview(b)) for a, b in zip(rows[False], rows[True])]
        exact = int((rows[False] == rows[True]).all(axis=1).sum())
        print(json.dumps(dict(case=i, kl=kl, exact=exact)), flush=True)
        failed |= max(kl) > 0.006 or (not args.force_cold and exact != 17)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
