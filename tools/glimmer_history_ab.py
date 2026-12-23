"""Compare Glimmer execution paths using full generated IDs and committed-row KL.

The compact axis keeps history enabled and only changes the prompt index.
The ar axis compares DFlash-2 (reference) to one target token per step
(candidate). It requires a runner that traces and dumps width-one steps.
"""
import argparse
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

from glimmer_short_answer_ab import ARITHMETIC
from rx7800xt_build_loop_timer import read_swap_used_kb
from rx7800xt_glimmer_i8_quality_gate import (
    build_runner_cmd, load_headered_logits, parse_speed_output, read_vmstat_swap,
)
from verify_kld_gate import compute_row_kl

EDIT = """Replace only the default limit of 50 with 75. Return the entire edited code exactly, without Markdown fences or commentary.

def collect_records(records, key, limit=50):
    selected = []
    for index, record in enumerate(records):
        if record.get("enabled", False) and record.get("key") == key:
            selected.append((index, record["value"]))
            if len(selected) >= limit:
                break
    return selected"""
TABLE = """Change only the timeout value from 250 to 400. Return the full edited Python source verbatim. No Markdown or commentary.

def make_config():
    timeout = 250
    aliases = {
        "A3": "neon-east-41",
        "F7": "amber-peak-09",
        "H2": "ivory-branch-83",
        "P8": "indigo-cross-52",
        "D5": "maple-fork-27",
        "T1": "cobalt-ridge-63",
    }
    return timeout, aliases"""
QUOTE = "青葉台の観測班は、午後三時に西側の水門を閉じた。測定器の番号は A-1742、予備電池の保管場所は第二倉庫の棚 B-09 である。記録の原本は翌朝、担当者が中央資料室へ届けた。"
ARCHIVE = [f"資料{i:03d}　定期点検は予定通り終了。設備の状態に変化はありません。" for i in range(144)]
ARCHIVE[54] = "資料054　" + QUOTE
PATCH = """Change only the HTTP status 502 to 503. Return the complete edited source unchanged otherwise. No Markdown.

export function retry(status, attempts) {
  const transient = [
    408,
    429,
    502,
    504,
  ];
  return attempts < 3 && transient.includes(status);
}"""
NOTICE = "令和八年十一月二日（月）　北棟の受付は 09:05〜11:45 です。予約票「冬-0038」を持参し、到着後に内線 702 までご連絡ください。"
REGISTER = [f"記録{i:03d}　東門の照明、通信装置、非常口の点検を完了。異常なし。" for i in range(230)]
REGISTER[132] = "記録132　西棟の交換部品の管理番号は KX-7406-B。保管庫の鍵は受付に返却済み。"
INVENTORY = next((p + " Answer with digits only.", a) for name, p, a in ARITHMETIC if name == "probe")
CASES = {
    "inventory": INVENTORY,
    "register": ("\n".join(REGISTER) + "\n記録132の交換部品の管理番号だけを答えてください。", "KX-7406-B"),
    "patch": (PATCH, PATCH.split("\n\n", 1)[1].replace("502", "503")),
    "notice": ("\n".join(f"掲示{i:03d}｜" + (NOTICE if i == 108 else "正面玄関は工事中です。西口をご利用ください。")
                        for i in range(128)) + "\n掲示108の｜より後の本文だけを、空白と記号も含めてそのまま書き写してください。", NOTICE),
    "edit": (EDIT, EDIT.split("\n\n", 1)[1].replace("limit=50", "limit=75")),
    "table": (TABLE, TABLE.split("\n\n", 1)[1].replace("timeout = 250", "timeout = 400")),
    "quote": ("\n".join(ARCHIVE) + "\n資料054の本文を一字一句そのまま転記してください。資料番号、前置き、引用符は不要です。", QUOTE),
}


LONG_PROBES = {
    "early8k": (20, "735291"),
    "middle8k": (810, "842617"),
    "late8k": (1600, "369415"),
    "zero8k": (184, "004831"),
    "repeat8k": (824, "777244"),
    "decoy8k": (1457, "583160"),
}
for name, (at, code) in LONG_PROBES.items():
    fill = "The sky is blue.\n"
    CASES[name] = (fill * at + f"The secret access number for the archive is {code}.\n"
                   + fill * (1630 - at)
                   + "What is the secret access number for the archive? Respond with only the digits.", code)


for name in ("zero8k", "repeat8k", "decoy8k"):
    prompt, answer = CASES[name]
    CASES[name] = ("The access number for the office is 971503.\n" + prompt.replace(
        "What is the secret", "The access number for the garage is 620398.\nWhat is the secret"), answer)


def case_command(args, arm):
    limit, ctx = (24, 8448) if args.case in LONG_PROBES else (128, 8192)
    if args.case == "inventory":
        limit = 48
    binary = args.binary if arm else args.reference_binary or args.binary
    ar = args.axis == "ar" and arm == 1
    cmd = build_runner_cmd(binary, args.model, "" if ar else args.dflash_model,
                           CASES[args.case][0] if args.case else args.prompt, limit, ctx)
    if ar:
        cmd.extend(["--dflash2", "off"])
    return cmd + ["--direct-answer"]


def parse_answer(text):
    # Remove only the newline appended by the runner's printf.
    return text.split("  Output : ", 1)[1].removesuffix("\n")


def check_kld(values):
    if not values or any(not math.isfinite(v) or v > 0.006 for v in values):
        raise RuntimeError("KLD gate failed")


def committed_rows(trace, emitted):
    """Map emitted tokens after the prefill anchor to physical dump rows."""
    rows = []
    offset = 0
    end = None
    for pos, width, count in trace:
        if (end is not None and pos != end) or not 0 < count <= width or len(rows) >= emitted:
            raise ValueError("Inconsistent verify trace")
        rows.extend(range(offset, offset + min(count, emitted - len(rows))))
        end = pos + count
        offset += width
    if emitted <= 0 or len(rows) != emitted:
        raise ValueError("Incomplete trace")
    return rows


def arm_env(source, axis, arm):
    env = dict(source, STRATA_GLIMMER_TRACE_ROUNDS="1")
    if axis == "compact":
        env.update(STRATA_GLIMMER_HISTORY="1", STRATA_SPEC_COMPACT_PROMPT=str(arm))
    elif axis == "ar":
        env["STRATA_GLIMMER_HISTORY"] = "0"
    elif axis in ("bn128", "q4k_xor", "prefill"):
        env.update(STRATA_GLIMMER_PREFILL_BN128="1" if axis == "q4k_xor" else str(arm),
                   STRATA_GLIMMER_Q4K_XOR="0" if axis == "bn128" else str(arm),
                   STRATA_GLIMMER_Q4K_NT_STAGGER="0", STRATA_GLIMMER_IQ3S_PF128="1",
                   STRATA_GLIMMER_XXS_XOR="1", STRATA_GLIMMER_PF64_W2="0",
                   STRATA_GLIMMER_IQ3_NT_STAGGER="0")
    elif axis == "swa":
        env.update(STRATA_GLIMMER_SWA_WMMA_PREFILL="0",
                   STRATA_GLIMMER_SWA_GQA8X="1", STRATA_GLIMMER_SWA_FLASH2="0",
                   STRATA_GLIMMER_WMMA_PREFILL="1", STRATA_GLIMMER_SWA_PREFILL_SHARE=str(arm))
    elif axis in ("xxs_gu", "xxs_xor", "xxs_all"):
        # Either competing path would leave both arms on the same kernel.
        env.update(STRATA_GLIMMER_PF64_W2="0", STRATA_GLIMMER_IQ3_NT_STAGGER="0")
        if axis != "xxs_gu":
            env["STRATA_GLIMMER_XXS_XOR"] = str(arm)
        if axis != "xxs_xor":
            env["STRATA_GLIMMER_XXS_GU_XOR"] = str(arm)
    elif axis == "pf128":
        env["STRATA_GLIMMER_IQ3S_PF128"] = str(arm)
    elif axis == "residency":
        env.pop("STRATA_GLIMMER_DF2_PREFILL_OFFLOAD_MIN", None)
        env["STRATA_GLIMMER_DF2_KEEP_IF_FITS"] = str(arm)
    else:
        env["STRATA_GLIMMER_HISTORY"] = str(arm)
    return env


def run(cmd, arm, before, dump=None, *, axis="history"):
    env = arm_env(os.environ, axis, arm)
    env.pop("STRATA_GLIMMER_DUMP_LOGITS_PATH", None)
    if dump:
        env.update(STRATA_GLIMMER_DUMP_LOGITS_PATH=str(dump),
                   STRATA_GLIMMER_DUMP_LOGITS_MAX_ROUNDS="128" if axis == "ar" else "16")
    result = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    if read_swap_used_kb() != 0 or read_vmstat_swap() != before:
        raise RuntimeError("Swap activity, reject run")
    if env.get("STRATA_GLIMMER_LLAMA4_SPLIT") == "1" and (
            "[glimmer] llama4 pre-tokenization enabled" not in result.stderr):
        raise RuntimeError("Requested llama4 split unavailable")
    if axis == "compact" and "  History:" not in result.stdout:
        raise RuntimeError("History was not active")
    if axis == "residency":
        decision = "retained" if arm else "offloaded"
        if f"[prefill] {decision} draft bytes=" not in result.stderr:
            raise RuntimeError("Residency arm inactive. Use --case register with enough VRAM.")
    text = result.stdout
    ids = list(map(int, re.search(r"  Token IDs: (.+)", text)[1].split()))
    trace = [tuple(map(int, m)) for m in re.findall(
        r"\[verify\] pos=(\d+) width=(\d+) commit=(\d+)", result.stderr)]
    if len(ids) != int(re.search(r"  Decode : (\d+) tok", text)[1]) + 1:
        raise RuntimeError("Incomplete token IDs")
    rows = committed_rows(trace, len(ids) - 1)
    if not dump:
        speed = parse_speed_output(text)[0]
        prefill = float(re.search(r"Prefill: \d+ tok in ([\d.]+) ms", text)[1])
        print(f"arm={arm} prefill_ms={prefill} decode_tps={speed} rounds={len(trace)} "
              f"bypass={result.stderr.count('history=1')}", flush=True)
        return ids, parse_answer(text), prefill if axis not in ("history", "compact", "ar") else speed
    vocab, n, logits = load_headered_logits(dump, map_readonly=True)
    if n != sum(w for _, w, _ in trace):
        raise ValueError("Incomplete verify dump")
    return ids, parse_answer(text), [logits[i*vocab:(i+1)*vocab] for i in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default="build-glimmer-ninja/strata-glimmer")
    ap.add_argument("--reference-binary", help="Optional frozen executable for arm 0")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dflash-model", required=True)
    ap.add_argument("--axis", choices=("history", "compact", "ar", "swa", "residency", "pf128", "xxs_xor", "xxs_gu", "xxs_all", "bn128", "q4k_xor", "prefill"), default="history")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--case", choices=CASES)
    source.add_argument("--files", type=Path, nargs=2, metavar=("PROMPT", "EXPECTED"),
                        help="Independent UTF-8 files. Preserve whitespace, including final newlines.")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--kld-only", action="store_true", help="Only compare a single untimed pair, including text and IDs")
    group.add_argument("--kld", action="store_true", help="Additional untimed A/B pair in tmpfs")
    args = ap.parse_args()
    before = read_vmstat_swap()
    if before is None or read_swap_used_kb() != 0 or "STRATA_DRIVE_TEMP" in os.environ:
        ap.error("Require swap counters, unused swap and unset STRATA_DRIVE_TEMP")
    if args.files:
        args.prompt, expected = (path.read_bytes().decode("utf-8") for path in args.files)
        if not args.prompt or "\x00" in args.prompt:
            ap.error("Prompt must be nonempty and contain no NUL")
    else:
        expected = CASES[args.case][1]
    cmds = [case_command(args, arm) for arm in (0, 1)]
    reference = None
    if not args.kld_only:
        speeds = [[], []]
        for arm in (0, 1, 1, 0):
            ids, output, speed = run(cmds[arm], arm, before, axis=args.axis)
            if reference is None:
                reference = ids, output
            if (ids, output) != reference:
                raise RuntimeError("Output or token mismatch")
            speeds[arm].append(speed)
        metric = "prefill_ms" if args.axis not in ("history", "compact", "ar") else "decode_tps"
        print(f"ids={len(ids)} exact_task={output == expected} metric={metric} medians={list(map(statistics.median, speeds))}")
    if args.kld or args.kld_only:
        with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
            a, output, base = run(cmds[0], 0, before, Path(tmp) / "base", axis=args.axis)
            b, other, candidate = run(cmds[1], 1, before, Path(tmp) / "candidate", axis=args.axis)
            if (a, output) != (b, other) or (reference is not None and reference != (a, output)):
                raise RuntimeError("Dump run changed tokens or output")
            if args.kld_only:
                print(f"ids={len(a)} exact_task={output == expected}")
                if output != expected:
                    print(f"observed={output!r}")
            kl = [compute_row_kl(x, y) for x, y in zip(base, candidate, strict=True)]
            print(f"committed_rows={len(kl)} mean_kld={statistics.mean(kl)} max_kld={max(kl)}")
            check_kld(kl)
    if args.case in LONG_PROBES and output != expected:
        raise RuntimeError(f"Needle exact match failed for {args.case}: {output!r}")


if __name__ == "__main__":
    main()
