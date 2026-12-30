#!/usr/bin/env python3
"""Replay reference answers and diagnose fidelity without changing adoption gates.

Run only trusted local Strata configurations. See docs/QUALITY_ADVISOR.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import verify_kld_gate as gate
    from .bench_swift_q4lite import committed, spec_totals
    from .r22_abba_hardware_runner import deterministic_bootstrap_ci
else:
    import verify_kld_gate as gate
    from bench_swift_q4lite import committed, spec_totals
    from r22_abba_hardware_runner import deterministic_bootstrap_ci

METRICS = ("kl_mean", "tv_cvar01", "tv_cvar10", "confident_flips")
RESERVED = {"--tokens", "--tokens-file", "--max-new", "--logits-stride", "--dump-logits",
            "--spec-follow", "--spec-oracle", "--serve", "--greedy"}


def summary(stdout, expected, count):
    """Strata emits one complete pair of decimal ID lists per invocation."""
    def ids(label):
        lines = re.findall(rf"^{label}[ \t]*:(.*)$", stdout, re.MULTILINE)
        if len(lines) != 1 or not re.fullmatch(r"(?:[ \t]+[0-9]+)+[ \t]*", lines[0]):
            raise ValueError(f"Missing, duplicate or invalid {label} summary")
        return list(map(int, lines[0].split()))

    answer = ids("output")
    if ids("prompt") != expected or len(answer) != count:
        raise ValueError("Replay prompt or output length mismatch")
    return answer


def diagnose(samples, controls):
    """Each prompt contributes one paired observation, regardless of length."""
    means = list(map(statistics.fmean, samples))
    baseline = list(map(statistics.fmean, controls))
    delta = [b - a for b, a in zip(means, baseline, strict=True)]
    ci = deterministic_bootstrap_ci(delta) if len(delta) >= 2 else None
    status = "INCONCLUSIVE"
    # Small panels are descriptive only. A confidence interval spanning zero
    # alone is not evidence of equivalence.
    if len(delta) >= 5 and min(map(len, controls + samples)) >= 2:
        if ci[0] > 0:
            status = "DETECTABLE"
        elif all(b <= max(a) for b, a in zip(means, controls)):
            status = "WITHIN_NOISE"
    return dict(mean=statistics.fmean(means), delta=statistics.fmean(delta),
                delta_ci95=ci, status=status)


def frontier(points):
    """Minimize every coordinate. Exact ties stay on the same frontier."""
    def dominates(left, right):
        return left != right and all(x <= y for x, y in zip(left, right, strict=True))

    return sorted(name for name, p in points.items()
                  if not any(dominates(q, p) for q in points.values()))


def _finite_prefix(values):
    # Retain stdlib-only support, and cap temporary boolean arrays for multi-GiB prompts.
    if len(values) >= 16384:
        try:
            import numpy as np
        except ImportError:
            pass
        else:
            floats = np.frombuffer(values, dtype=np.float32)
            chunk = 262144
            return all(np.isfinite(floats[i:i + chunk]).all() for i in range(0, len(floats), chunk))
    return all(map(math.isfinite, values))


def _answer_dump(path, prompt_length, answer_length, *, retain=False):
    dump = gate.load_logit_dump(path, fmt="headered", map_readonly=True)
    start = prompt_length - 1
    if dump.rows != start + answer_length:
        raise ValueError("Expected one unstrided logit row per replay input")
    offset = start * dump.vocab_size
    if not _finite_prefix(dump.values[:offset]):
        raise ValueError("Non-finite prompt logits")
    # The last prompt row predicts answer token zero. Slice bytes as well as
    # values so the byte-exact shortcut compares the same interval.
    raw = dump.raw_bytes[8 + 4 * offset:]
    values = dump.values[offset:]
    if retain and start >= answer_length:
        # Unlinking a mapped tmpfs file does not reclaim its blocks. Keep only
        # the immutable answer when the unused prefix is at least as large.
        # Candidates are short-lived and stay zero-copy. On LE, both views
        # share this one byte string; never materialize a Python list of floats.
        raw = memoryview(bytes(raw))
        values = (raw.cast("f") if sys.byteorder == "little"
                  else memoryview(values.tobytes()).cast("f"))
    return gate.LogitDump(str(path), dump.fmt, answer_length, dump.vocab_size, values, raw)


def _native_rows(logs, path, stdout, start, count):
    # The engine can widen --spec for suffix lookup. Use the actual width
    # and cross-check window totals against the independent stdout counters.
    match = re.search(r"^speculation[ \t]+[0-9]+ rounds of ([0-9]+),", stdout, re.M)
    follow = re.findall(r"^follow[ \t]+([0-9]+) of ([0-9]+) emitted tokens differ from the argmax$", stdout, re.M)
    if not match or len(follow) != 1 or int(follow[0][1]) != count or int(follow[0][0]) > count:
        raise ValueError("Expected a complete native replay")
    # --mtp-max-t 1 can emit only single-row windows, with zero drafts.
    totals = spec_totals(stdout, count, widths=(int(match[1]),))
    with logs.open("rb") as stream:
        header = stream.read(24)
    if len(header) != 24:
        raise ValueError("Truncated native dump")
    vocab = struct.unpack_from("<i", header, 8)[0]
    if vocab <= 0 or 4 * vocab * count > logs.stat().st_size:
        raise ValueError("Invalid native vocabulary or incomplete dump")
    with path.open("xb") as dest:
        dest.write(struct.pack("<ii", vocab, count))
        for row in committed(logs, start, count, vocab, totals):
            row.tofile(dest)
    logs.unlink()


def _case(binary, args, prompt, tokens, repeats, directory, timeout):
    ids_file = directory / "tokens"
    history_file = directory / "history"
    follow = directory / "answer"
    dump_path = directory / "rows.bin"
    logs = directory / "windows"
    env = os.environ.copy()
    for key in ("STRATA_LOGITS_DUMP", "STRATA_LOGITS_DUMP_RANGE", "STRATA_DUMP_FIRST_LOGITS"):
        env.pop(key, None)

    def invoke(name, ids, path, count, extra=(), native=False):
        cmd = [str(binary), *args[name], "--tokens-file", str(path),
               "--max-new", str(count), "--greedy", *extra]
        child_env = dict(env, STRATA_LOGITS_DUMP=str(logs)) if native else env
        stdout = subprocess.run(cmd, check=True, timeout=timeout, env=child_env,
                                stdout=subprocess.PIPE, text=True).stdout
        return summary(stdout, ids, count), stdout

    ids_file.write_text(" ".join(map(str, prompt)))
    answer, _ = invoke("reference", prompt, ids_file, tokens)
    history = prompt + answer[:-1]
    max_id = max(max(prompt), max(answer))
    if tokens == 1:
        history_file = ids_file
    elif any("--spec" not in flags for flags in args.values()):
        history_file.write_text(" ".join(map(str, history)))
    if any("--spec" in flags for flags in args.values()):
        follow.write_text(" ".join(map(str, answer)))

    def replay(name, *, retain=False):
        if "--spec" in args[name]:
            emitted, stdout = invoke(name, prompt, ids_file, tokens, ["--spec-follow", str(follow)], native=True)
            if emitted != answer:
                raise ValueError("Native replay diverged from reference IDs")
            _native_rows(logs, dump_path, stdout, len(prompt) - 1, tokens)
            dump = _answer_dump(dump_path, 1, tokens)
        else:
            emitted, _ = invoke(name, history, history_file, 1, ["--dump-logits", str(dump_path)])
            dump = _answer_dump(dump_path, len(prompt), tokens, retain=retain)
        # Unlink after mapping so a missing writer cannot reuse stale rows.
        dump_path.unlink()
        if max(max_id, emitted[-1]) >= dump.vocab_size:
            raise ValueError("Token outside replay vocabulary")
        return dump

    anchor = replay("reference", retain=True)
    fixed = gate._FixedBaseline(anchor)
    runs = {name: [] for name in args}
    for trial in range(repeats):
        order = list(args)
        if trial % 2:
            order.reverse()
        for name in order:
            case = gate.compare_dumps(name, "answer", anchor, replay(name), _fixed=fixed)
            runs[name].append({k: getattr(case, k) for k in
                               (*METRICS, "kl_max", "first_flip_row", "worst_tv_row")})
    # Replay can differ numerically from the original greedy generation.
    # Reuse normalized rows when available, scan only uncached exact rows.
    mismatches = []
    for i, token in enumerate(answer):
        if i in fixed.rows:
            winner = fixed.rows[i][0][2]
        else:
            row = anchor.values[i * anchor.vocab_size:(i + 1) * anchor.vocab_size]
            winner = max(range(len(row)), key=row.__getitem__)
        if winner != token:
            mismatches.append(i)
    return dict(answer=answer, vocab=anchor.vocab_size, anchor_mismatches=mismatches, runs=runs)


def _costs(candidates, performance):
    if performance is None:
        return {}
    if not isinstance(performance, dict) or performance.keys() != candidates.keys():
        raise ValueError("Performance data must cover the same candidates")
    costs = {}
    for name, row in performance.items():
        speed, peak = row["decode_tps"], row["peak_vram_mib"]
        if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (speed, peak)):
            raise ValueError("Expected positive finite speed and peak VRAM")
        costs[name] = (-speed, peak)
    return costs


def run(binary, config, *, tokens, repeats, scratch, timeout=600):
    prompts, candidates = config["prompts"], config["candidates"]
    if tokens < 1 or repeats < 1 or timeout < 1:
        raise ValueError("Expected positive tokens, repeats and timeout")
    if not isinstance(prompts, dict) or not prompts or not isinstance(candidates, dict) or not candidates:
        raise ValueError("Expected nonempty prompts and candidates")
    if "reference" in candidates:
        raise ValueError("Reserved candidate name: reference")
    args = {"reference": config["reference"], **candidates}
    for name, flags in args.items():
        if not name or not isinstance(flags, list) or any(
                not isinstance(x, str) or x.split("=")[0] in RESERVED for x in flags):
            raise ValueError(f"Bad or runner-owned arguments for {name}")
        if "--spec" in flags:
            pos = flags.index("--spec")
            if flags.count("--spec") != 1 or pos + 1 >= len(flags) or int(flags[pos + 1]) < 2 or tokens < 2:
                raise ValueError("Native replay requires --spec >= 2 and at least two tokens")
    seen = set()
    for prompt in prompts.values():
        if not isinstance(prompt, list) or not prompt or any(
                type(i) is not int or not 0 <= i < 2**31 for i in prompt):
            raise ValueError("Expected nonempty integer token ID lists")
        if tuple(prompt) in seen:
            raise ValueError("Duplicate prompts cannot count as independent samples")
        seen.add(tuple(prompt))
    costs = _costs(candidates, config.get("performance"))
    with tempfile.TemporaryDirectory(dir=scratch, prefix="strata-replay-") as tmp:
        cases = {key: _case(binary, args, prompt, tokens, repeats, Path(tmp), timeout)
                 for key, prompt in prompts.items()}

    if len({case["vocab"] for case in cases.values()}) != 1:
        raise ValueError("Vocabulary size changed between prompts")

    def series(name, metric):
        return [[r[metric] for r in c["runs"][name]] for c in cases.values()]

    controls = {k: series("reference", k) for k in METRICS}
    noise = {k: statistics.fmean(map(statistics.fmean, rows)) for k, rows in controls.items()}
    estimates = {name: {k: diagnose(series(name, k), controls[k]) for k in METRICS}
                 for name in candidates}
    quality = {name: tuple(metrics[k]["mean"] for k in METRICS)
               for name, metrics in estimates.items()}
    tradeoffs = {name: quality[name] + cost for name, cost in costs.items()}
    drift = {key: len(case["anchor_mismatches"]) for key, case in cases.items()
             if case["anchor_mismatches"]}
    return dict(schema="strata.quality-advisor.v1", advisory_only=True, binary=str(binary),
                reference_replay_drift=drift,
                config=config, tokens=tokens, repeats=repeats, cases=cases, noise=noise,
                candidates=estimates, quality_frontier=frontier(quality),
                performance_frontier=frontier(tradeoffs) if costs else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per engine invocation")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        if args.out.resolve() in (args.binary.resolve(), args.config.resolve()):
            raise ValueError("Output would overwrite an input")
        report = run(args.binary.resolve(), config, tokens=args.tokens, repeats=args.repeats,
                     scratch=Path("/dev/shm"), timeout=args.timeout)
        gate._atomic_write_text(args.out, json.dumps(report, allow_nan=False, indent=2) + "\n")
        print(json.dumps({key: report[key] for key in
                          ("reference_replay_drift", "noise", "candidates", "quality_frontier", "performance_frontier")}, indent=2))
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
