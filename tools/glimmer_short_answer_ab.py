"""Compare Glimmer CLI output formats under the same greedy generation limit.

Run from the repo root on the selected GPU. Scores exact stripped responses,
not general task ability. Model-generated code is never executed.
"""
import argparse
import os
from rx7800xt_build_loop_timer import read_swap_used_kb
import subprocess

from rx7800xt_glimmer_i8_quality_gate import build_runner_cmd, read_vmstat_swap

# First two in each category are initial cases. The rest are follow-up probes.
CASES = (
    ('ja1', '次の文の配送日だけをYYYY-MM-DD形式で答えてください。「2026年8月7日に注文し、2026年8月12日に配送した。」', '2026-08-12'),
    ('ja2', '「雨が降ったので、試合は中止になった。」この文の原因だけを原文から抜き出してください。句読点・説明は不要です。', '雨が降った'),
    ('code1', 'Return only the Python expression that slices list xs in reverse order. No Markdown or explanation.', 'xs[::-1]'),
    ('code2', 'Correct this Python condition to test whether x equals 7. Reply only with the corrected line, no Markdown.\nif x = 7:', 'if x == 7:'),
    ('logic1', 'All nims are zogs. No zogs are loms. Can any nim be a lom? Reply with only YES or NO.', 'NO'),
    ('logic2', '箱が5個あり、各箱に赤玉が3個と青玉が4個あります。青玉を合計6個取り出しました。残りの青玉の総数を半角数字のみで答えてください。', '14'),
    ('ja3', '「月曜の大阪便は運休、火曜の京都便は通常運行、水曜の神戸便は遅延。」通常運行する便の行き先を漢字二文字のみで回答してください。', '京都'),
    ('ja4', '以下の予約変更を反映した最終時刻を24時間制のHH:MMだけで返してください。「15時の面談は30分早め、その後さらに10分遅らせます」', '14:40'),
    ('code3', 'What does Python print? Output only the printed number.\na=[2,5,7,9]\nprint(sum(a[1::2]))', '14'),
    ('code4', 'Return only the missing Python operator (one or two characters) for integer floor division: 17 __ 5 == 3. No code fences.', '//'),
    ('logic3', 'A is before C. D is after C. B is before A. Write the four letters in order, no spaces, no punctuation.', 'BACD'),
    ('logic4', 'A train of length 120 m passes a 180 m platform at 15 m/s. How many seconds elapse between the front reaching the platform and the rear leaving it? Answer with digits only.', '20'),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build-glimmer-ninja/strata-glimmer")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dflash-model", required=True)
    args = parser.parse_args()
    before = read_vmstat_swap()
    if before is None or "STRATA_DRIVE_TEMP" in os.environ:
        parser.error("Require VM counters and an unset STRATA_DRIVE_TEMP")
    if read_swap_used_kb() != 0:
        parser.error("Swap in use")
    totals = [0, 0]
    for i, (case, prompt, answer) in enumerate(CASES):
        cmd = build_runner_cmd(args.binary, args.model, args.dflash_model, prompt, 48, 8192)
        for direct in (i % 2, 1 - i % 2):
            run = subprocess.run(cmd + (["--direct-answer"] if direct else []),
                                 check=True, text=True, stdout=subprocess.PIPE)
            if read_vmstat_swap() != before or read_swap_used_kb() != 0:
                raise RuntimeError("Swap counters changed, reject run")
            _, marker, output = run.stdout.partition("  Output : ")
            if not marker:
                raise RuntimeError(f"{case}: no generated output")
            passed = output.strip() == answer
            totals[direct] += int(passed)
            print(case, "direct" if direct else "raw", "PASS" if passed else "FAIL",
                  repr(output.strip()[:120]), flush=True)
    print(f"Exact answers out of {len(CASES)}: raw={totals[0]} direct={totals[1]}")


if __name__ == "__main__":
    main()
