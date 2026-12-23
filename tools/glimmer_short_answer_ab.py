"""Compare Glimmer CLI output formats under the same greedy generation limit.

Run from the repo root on the selected GPU. Scores exact stripped responses,
not general task ability. Model-generated code is never executed.
"""
import argparse
import os
import re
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


# The depot failure motivated the experiment and is excluded from held-out scores.
DEPOTS = "\n".join(f"Depot {i}: {i+3} boxes of 6 units, {i} units missing." for i in range(1, 22))
ARITHMETIC = (
    ("probe", DEPOTS + "\nOnly depot 5 matters. After replacing 2 missing units and then delivering 6 good units to a client, how many good units remain at depot 5?", "39"),
    ("parts", "Each of 7 crates should contain 12 parts. Four parts are missing overall. A shipment takes away 15 parts. How many remain?", "65"),
    ("rail", "全8両の列車で各車両の座席は36席。全体で7席が故障し、203席が予約済み。予約できる席はあと何席ですか。", "78"),
    ("budget", "A team has 143 credits. Three jobs each cost 17 credits. A refund of 9 credits arrives. What is the new balance?", "101"),
    ("stock", "赤い箱は9個、青い箱は5個。どの箱にも鉛筆が8本入っている。青い箱から合計13本を取り出した。青い箱に残った鉛筆は合計何本ですか。", "27"),
    ("batch", "A batch processor accepts 14 records per minute for 9 minutes. It drops 11 duplicate records and retries 6 previously lost records successfully. How many records are saved?", "121"),
    ("tickets", "午前に大人券を17枚、午後に大人券を26枚売った。子供券は合計19枚売った。大人券だけが6枚払い戻された。大人券の正味の販売枚数は何枚ですか。", "37"),
)


# Frozen before running the calculator policy. No retries or task-specific hints.
TRANSFER = (
    ("books", "図書室に本が214冊あり、貸出で38冊減り、返却で17冊増えた。今ある本は何冊ですか。", "193"),
    ("bus", "Four buses have 52 seats each. There are 179 passengers and 4 seats cannot be used. How many usable seats are empty?", "25"),
    ("fruit", "みかんを1袋12個ずつ9袋買った。4人にそれぞれ7個ずつ渡した。残りは何個ですか。", "80"),
    ("distance", "A courier travels east 18 km, west 7 km and east another 13 km. How many km east of the starting point is the courier?", "24"),
    ("receipt", "1個135円のパンを3個と1本98円の水を2本買い、1000円払った。税込価格とするとお釣りは何円ですか。", "399"),
    ("queue", "At noon 87 jobs await processing. In the next hour 35 finish and 2 new jobs arrive every 5 minutes. How many jobs await processing at 1 PM?", "76"),
)


# Separate from the tasks used to develop the equation+RHS policy.
EXPRESSIONS = (
    ARITHMETIC[0],
    ("freight", "A yard starts with 9 pallets holding 24 boxes each. Two pallets are shipped out. Another 15 boxes arrive. How many boxes remain?", "183"),
    ("change", "消しゴムを1個68円で4個、定規を1本152円で2本買いました。税込みで1000円を渡したとき、お釣りは何円ですか。", "424"),
    ("score", "Each win earns 11 points and each loss costs 4. Starting at 7 points, a player wins 9 times and loses 5 times. What is the final score?", "86"),
    ("seats", "劇場に座席が1列16席ずつ13列あります。故障で8席は使えず、残りのうち127席は予約済みです。空席は何席ですか。", "73"),
    ("storage", "A device starts with 500 MB free. It stores 6 files of 37 MB each, then deletes 2 of these files. How many MB are free?", "352"),
    ("boxes", "工場で毎日午前に48個、午後に35個の部品を作ります。5日間に作った部品のうち17個が不良品でした。良品は合計何個ですか。", "398"),
)


def calculated_answer(output, *, expression_only=False):
    """Recompute only a bounded integer expression. Never execute generated code."""
    if len(output) > 128:
        return None
    if expression_only:
        if len(re.findall(r"[0-9]+", output)) < 2:
            return None
    elif equation_answer(output) is None:
        return None
    expr = output if expression_only else output.partition("=")[0]
    expr = expr.strip().replace("×", "*").replace("−", "-")
    if not re.fullmatch(r"[0-9 +*()-]+", expr) or "**" in expr:
        return None
    from release_grid.cell_runner import run_tool
    value = run_tool("calculator", {"expression": expr})
    return value if re.fullmatch(r"-?[0-9]+", value) else None


_LEFT_SIDE = r"(?=[^=]*[0-9])[0-9 +*/().×÷−-]+=[ ]*"


def final_integer(output):
    """Diagnostic only. Accept digits or the last result in a chain of equations."""
    match = re.fullmatch(rf"(?:{_LEFT_SIDE})*(-?[0-9]+)", output.strip())
    return match[1] if match else None


def equation_answer(output):
    """Extract the final integer without executing or grading the expression."""
    match = re.fullmatch(_LEFT_SIDE + r"(-?[0-9]+)", output.strip())
    return match[1] if match else None


EXPRESSION_SUFFIX = (" Write only the arithmetic expression for the answer, using integers, "
                     "parentheses and +, - or *. Do not evaluate it or include an equals sign.")
LIMIT = 48


def generate(args, prompt, direct, before):
    cmd = build_runner_cmd(args.binary, args.model, args.dflash_model, prompt, LIMIT, 8192)
    if direct:
        cmd.append("--direct-answer")
    run = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE)
    if read_vmstat_swap() != before or read_swap_used_kb() != 0:
        raise RuntimeError("Swap counters changed, reject run")
    header, marker, output = run.stdout.partition("  Output : ")
    if not marker:
        raise RuntimeError("No generated output")
    count = int(re.search(r"  Decode : (\d+) tok", header)[1]) + 1
    return output.strip(), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build-glimmer-ninja/strata-glimmer")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dflash-model", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--calculate", metavar="QUESTION",
                       help="Show a proposed integer expression and its calculated value (+, -, *)")
    group.add_argument("--expression", action="store_true",
                       help="Compare digits to calculator-assisted expression-only generation")
    group.add_argument("--transfer", action="store_true", help="Score fresh arithmetic tasks")
    group.add_argument("--arithmetic", action="store_true",
                        help="Compare direct digits with an equation and final integer")
    args = parser.parse_args()
    args.arithmetic = args.arithmetic or args.transfer or args.expression
    before = read_vmstat_swap()
    if before is None or "STRATA_DRIVE_TEMP" in os.environ:
        parser.error("Require VM counters and an unset STRATA_DRIVE_TEMP")
    if read_swap_used_kb() != 0:
        parser.error("Swap in use")
    if args.calculate is not None:
        output, count = generate(args, args.calculate + EXPRESSION_SUFFIX, True, before)
        value = calculated_answer(output, expression_only=True) if count < LIMIT else None
        if value is None:
            raise ValueError("Model did not return a complete supported expression")
        print(f"{output} = {value}")
        return
    totals = [0, 0]
    labels = ("digits", "equation") if args.arithmetic else ("raw", "direct")
    cases = TRANSFER if args.transfer else (ARITHMETIC if args.arithmetic else CASES)
    if args.expression:
        labels, cases = ("digits", "expression"), EXPRESSIONS
    calculated = 0
    numeric = 0
    tokens = [0, 0]
    by_category = {}
    for i, (case, prompt, answer) in enumerate(cases):
        if not args.arithmetic:
            scores = by_category.setdefault(case.rstrip("0123456789"), [0, 0, 0])
            scores[2] += 1
        for arm in (i % 2, 1 - i % 2):
            suffix = ""
            if args.arithmetic:
                suffix = (" Write only one arithmetic expression followed by = and the final integer."
                          if arm else " Answer with digits only.")
            if arm and args.expression:
                suffix = EXPRESSION_SUFFIX
            output, count = generate(args, prompt + suffix, args.arithmetic or arm, before)
            result = output
            if case != "probe":
                tokens[arm] += count
                if args.arithmetic and not arm and count < LIMIT:
                    numeric += int(final_integer(output) == answer)
            if args.arithmetic and arm:
                value = calculated_answer(output, expression_only=args.expression) if count < LIMIT else None
                result = value if args.expression else equation_answer(output)
                print(case, "calculator", value, flush=True)
                if case != "probe":
                    calculated += int(value == answer)
            passed = result == answer
            if case != "probe":
                totals[arm] += int(passed)
            if not args.arithmetic:
                scores[arm] += int(passed)
            print(case, labels[arm], "PASS" if passed else "FAIL",
                  repr(output[:120]), flush=True)
    count = sum(case != "probe" for case, _, _ in cases)
    for category, (raw, direct, size) in by_category.items():
        print(f"{category} raw={raw}/{size} direct={direct}/{size}")
    if args.arithmetic:
        print(f"Digits arm final integer (including equations) {numeric}/{count}")
        print(f"Recomputed integers {calculated}/{count}")
    print(f"Generated tokens {labels[0]}={tokens[0]} {labels[1]}={tokens[1]}")
    print(f"Exact answers out of {count}: {labels[0]}={totals[0]} {labels[1]}={totals[1]}")


if __name__ == "__main__":
    main()
