#!/usr/bin/env python3
"""Separate synchronized ROCm diagnostic for a completed Swift register<11> selector suite."""
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import secrets
import struct
import subprocess
import sys
import time

if __package__:
    from . import bench_swift_long as suite
else:
    import bench_swift_long as suite

bench = suite.bench
require = bench.require
CATEGORIES = ("qsa_score", "qsa_topk", "qsa_attn", "kv_append", "other",
              "copy_h2d", "copy_d2h", "copy_d2d", "copy_h2h")
_EVENT_BITS = {kind: index * 2 for index, kind in enumerate(CATEGORIES)}
DIRECTIONS = {
    "MEMORY_COPY_HOST_TO_DEVICE": "copy_h2d", "MEMORY_COPY_DEVICE_TO_HOST": "copy_d2h",
    "MEMORY_COPY_DEVICE_TO_DEVICE": "copy_d2d", "MEMORY_COPY_HOST_TO_HOST": "copy_h2h",
}
AXES = [k + "_Size_" + axis for k in ("Workgroup", "Grid") for axis in "XYZ"]


class Timeline:
    """Exact sweep, without retaining CSV rows or assuming ordered queue flushes."""
    def __init__(self):
        self.chunks = defaultdict(lambda: array("I"))
        self.calls = Counter()

    def add(self, kind, start, end):
        self.calls[kind] += 1
        index = _EVENT_BITS[kind]
        # 26 timestamp bits + 5 event bits; two 32-bit entries per dispatch.
        self.chunks[start >> 26].append(((start & 0x3ffffff) << 5) | index)
        self.chunks[end >> 26].append(((end & 0x3ffffff) << 5) | index | 1)

    def report(self):
        busy = busy_start = last_change = active = 0
        depth = [0] * len(CATEGORIES)
        category_start = depth.copy()
        total, solo = depth.copy(), depth.copy()
        for chunk in sorted(self.chunks):
            base = chunk << 26
            for event in sorted(self.chunks.pop(chunk)):
                now, slot = base + (event >> 5), (event & 31) >> 1
                count, previous = depth[slot], active
                if event & 1:
                    if not count:
                        raise ValueError("trace event stop without start")
                    depth[slot] = count - 1
                    if count == 1:
                        total[slot] += now - category_start[slot]
                        active ^= 1 << slot
                else:
                    depth[slot] = count + 1
                    if not count:
                        category_start[slot] = now
                        active |= 1 << slot
                if active != previous:
                    if not previous:
                        busy_start = now
                    else:
                        if not active:
                            busy += now - busy_start
                        if previous & (previous - 1) == 0:
                            solo[previous.bit_length() - 1] += now - last_change
                    last_change = now
        require(not active, "incomplete event intervals")
        return dict(observed_union_ns=busy, categories={
            k: dict(events=self.calls[k], union_ns=total[i], solo_ns=solo[i])
            for i, k in enumerate(CATEGORIES) if self.calls[k]})


_KERNEL_FN_RE = re.compile(r"(?:^|::|\s)(\w+)(?:<([^()]*)>)?\s*(?:\(|$)")
_U64_LIMIT = 1 << 64


def number(value):
    require(value.isascii() and value.isdecimal() and len(value) <= 20, "invalid integer in trace")
    n = int(value)
    require(n < _U64_LIMIT, "out of range value in trace")
    return n


def _open_indexed_trace(path, pid, fields):
    """Open a rocprofv3 CSV trace once, validating header and returning (col_idx, row_iter)."""
    f = path.open(encoding="utf-8-sig", newline="")
    try:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        required = set(fields.split()) | {"Start_Timestamp", "End_Timestamp", "Correlation_Id"}
        require(len(header) == len(set(header)) and required <= set(header), f"invalid schema: {path}")
        col_idx = {name: i for i, name in enumerate(header)}
        i_start = col_idx["Start_Timestamp"]
        i_end = col_idx["End_Timestamp"]
        i_corr = col_idx["Correlation_Id"]
        i_pid = col_idx.get("Process_Id", -1)
        ncols = len(header)
        pid_str = str(pid)
    except BaseException:
        f.close()
        raise

    def _gen():
        try:
            count = 0
            for row in reader:
                require(len(row) == ncols, f"malformed CSV row in {path}")
                if i_pid >= 0:
                    raw_pid = row[i_pid]
                    if raw_pid != pid_str:
                        require(number(raw_pid) == pid, "mismatched trace PID")
                start = number(row[i_start])
                end = number(row[i_end])
                number(row[i_corr])  # graph nodes may share it: not a unique join key
                require(start <= end, "invalid trace interval")
                count += 1
                yield start, end, row
            require(count, f"empty trace domain: {path}")
        finally:
            f.close()

    return col_idx, _gen()


def events(path, pid, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        required = set(fields.split()) | {"Start_Timestamp", "End_Timestamp", "Correlation_Id"}
        require(len(header) == len(set(header)) and required <= set(header), f"invalid schema: {path}")
        if "Process_Id" in header:
            required.add("Process_Id")
        indices = [(key, header.index(key)) for key in required]
        count = 0
        for row in reader:
            require(len(row) == len(header), f"malformed CSV row in {path}")
            v = {k: row[i] for k, i in indices}
            if "Process_Id" in v:
                require(number(v["Process_Id"]) == pid, "mismatched trace PID")
            start, end = number(v["Start_Timestamp"]), number(v["End_Timestamp"])
            number(v["Correlation_Id"])  # graph nodes may share it: not a unique join key
            require(start <= end, "invalid trace interval")
            count += 1
            yield start, end, v
        require(count, f"empty trace domain: {path}")


def anchors(path, pid, tag, rows, bins):
    markers, threads = {}, set()
    prefix = f"strata.swift.{tag}."
    idx, row_iter = _open_indexed_trace(path, pid, "Domain Function Process_Id Thread_Id")
    i_fn, i_dom, i_tid = idx["Function"], idx["Domain"], idx["Thread_Id"]
    for start, end, row in row_iter:
        name = row[i_fn]
        if not name.startswith("strata.swift."):
            continue
        require(row[i_dom] in ("MARKER_CORE_API", "MARKER_CORE_RANGE_API")
                and start < end and name.startswith(prefix) and name not in markers, "ambiguous Swift marker")
        threads.add(number(row[i_tid]))
        markers[name] = (start, end)
    require(len(threads) == 1 and 0 not in threads, "expected one engine marker thread")
    phases, windows = [], []
    for b in bins:
        key = prefix + f"phase.{b['first_token']}"
        require(key in markers, f"missing {key}")
        left, right = markers.pop(key)
        require((not phases or phases[-1][1] <= left)
                and right - left + 500 * b["rounds"] >= b["round_us"] * 1000, "inconsistent phase timing")
        phases.append((left, right))
        for _ in range(b["rounds"]):
            i = len(windows)
            emitted, t, _, suffix = rows[i]
            key = prefix + f"verify.{i+1}.{emitted}.{t}.{suffix}"
            require(key in markers, f"missing {key}")
            start, end = markers.pop(key)
            require(left <= start < end <= right and (not windows or windows[-1][1] <= start),
                    "overlap or verification outside phase")
            windows.append((start, end))
    require(not markers and len(windows) == len(rows), "unmatched Swift ranges")
    return phases, windows


@lru_cache(maxsize=2048)
def classify(name, side, arm="qsa-prefix"):
    # Match the kernel identifier, never argument types such as QsaAttnPools.
    match = _KERNEL_FN_RE.search(name.replace("(anonymous namespace)::", ""))
    fn = match[1] if match else ""
    special = {"block_topk_compact_kernel": "compact", "block_topk_shelf_wave_kernel": "shelf-wave",
               "block_topk_wave_rank_kernel": "wave-rank"}
    selector = bench.QSA_SELECTORS[arm][side == "B"]
    if fn in special:
        require(selector == special[fn] and match[2] is None, "unexpected special register selector")
        return "topk"
    if fn == "block_topk_reg_kernel":
        require(selector in (None, "prefix"), "missing special register selector")
        expected = "11,true" if selector else "11,false"
        require((match[2] or "").replace(" ", "") == expected, "wrong or truncated register selector")
        return "topk"
    if fn == "block_scores_multi_kernel":
        return "score"
    if fn in {"attn_chunk_kernel", "attn_chunk_kernel_pre75"}:
        return "chunk"
    if fn in {"attn_merge_kernel", "attn_merge_v2_kernel"}:
        return "merge"
    if fn in {"kv_append_q8_kernel", "kv_append_q8_x4_kernel"}:
        return "kv"
    return "other"


def _verify_event_axes(wx, wy, wz, x, y, z, kind, seen):
    require(wx > 0 and wy == wz == 1 and x > 0 and x % wx == 0 and y > 0 and z > 0, "bad launch grid")
    gx = x // wx  # Grid_Size_X is work-items, not workgroups
    if kind == "topk":
        require(wx == 1024 and y == z == 1, "wrong topk shape")
        seen["topk"] += gx
        seen["calls"] += 1
        return "qsa_topk"
    if kind == "score":
        require(wx == 256 and gx == 256 and y == z == 1, "wrong multi score shape")
        seen["score"] += 1
        return "qsa_score"
    if kind == "kv":
        require(gx == 2 and y in (2, 4) and z % 2 == 0, "wrong INT8 KV shape")
        seen["kv"] += z // 2
        return "kv_append"
    if kind == "chunk":
        require(gx == 33 and y == 2, "wrong attention chunk shape")
        seen["chunk"] += z
    else:
        require(gx == 16 and z == 1, "wrong attention merge shape")
        seen["merge"] += y
    return "qsa_attn"


def verify_event(v, kind, seen):
    wx, wy, wz, x, y, z = (number(v[k]) for k in AXES)
    return _verify_event_axes(wx, wy, wz, x, y, z, kind, seen)


def analyze(folder, pid, tag, side, rows, bins, arm="qsa-prefix"):
    paths = {}
    for domain in ("marker_api", "kernel", "memory_copy"):
        found = list(folder.rglob(f"*_{domain}_trace.csv"))
        require(len(found) == 1 and found[0].name == f"{pid}_{domain}_trace.csv", f"ambiguous {domain} trace")
        paths[domain] = found[0]
    require(len({p.parent for p in paths.values()}) == 1, "mixed trace directories")
    phases, windows = anchors(paths["marker_api"], pid, tag, rows, bins)
    starts = [p[0] for p in phases]
    checks = [Counter() for _ in rows]
    times = [Timeline() for _ in bins]
    verify_starts = [s for s, _ in windows]
    gpu = None
    resources = {}
    # A sparse, per-queue bitmap avoids millions of Python tuple objects.
    dispatches = defaultdict(int)
    first_start, last_end = starts[0], phases[-1][1]
    k_cols = "Kind Kernel_Name Agent_Id Dispatch_Id Queue_Id Scratch_Size VGPR_Count " + " ".join(AXES)
    k_idx, k_iter = _open_indexed_trace(paths["kernel"], pid, k_cols)
    i_kind = k_idx["Kind"]
    i_kname = k_idx["Kernel_Name"]
    i_agent = k_idx["Agent_Id"]
    i_did = k_idx["Dispatch_Id"]
    i_qid = k_idx["Queue_Id"]
    i_scratch = k_idx["Scratch_Size"]
    i_vgpr = k_idx["VGPR_Count"]
    i_wx, i_wy, i_wz, i_gx, i_gy, i_gz = (k_idx[k] for k in AXES)
    for start, end, row in k_iter:
        require(row[i_kind] == "KERNEL_DISPATCH", "wrong trace kind")
        if end <= first_start or start >= last_end:
            continue  # prefill, TTFT and teardown excluded
        b = bisect_right(starts, start) - 1
        require(b >= 0 and start < end <= phases[b][1], "activity straddles or escapes phase")
        agent = row[i_agent]
        if not gpu:
            gpu = agent
        kname = row[i_kname]
        require(gpu and gpu == agent and kname, "missing or mixed GPU dispatches")
        kind = classify(kname, side, arm)
        category = "other"
        if kind != "other":
            page, bit = divmod(number(row[i_did]), 1024)
            key = (number(row[i_qid]), page)
            require(not dispatches[key] & (1 << bit), "repeated tracked dispatch")
            dispatches[key] |= 1 << bit
            i = bisect_right(verify_starts, start) - 1
            if i >= 0 and start < windows[i][1]:
                require(end <= windows[i][1], "kernel crosses verification end")
                category = _verify_event_axes(
                    number(row[i_wx]), number(row[i_wy]), number(row[i_wz]),
                    number(row[i_gx]), number(row[i_gy]), number(row[i_gz]),
                    kind, checks[i],
                )
                if kind in ("score", "topk"):
                    # Static metadata as reported, not bytes transferred or an occupancy estimate.
                    usage = {"Scratch_Size": number(row[i_scratch]), "VGPR_Count": number(row[i_vgpr])}
                    require(resources.setdefault(category, usage) == usage, "inconsistent kernel resources")
            else:
                require(kind not in ("topk", "score") and (i + 1 == len(windows) or end <= windows[i + 1][0]),
                        "kernel outside or crossing verification")
                # Draft attention and KV have the same names. Do not charge them to verify.
        times[b].add(category, start, end)

    m_idx, m_iter = _open_indexed_trace(paths["memory_copy"], pid, "Kind Direction Source_Agent_Id Destination_Agent_Id")
    i_mkind = m_idx["Kind"]
    i_dir = m_idx["Direction"]
    i_src = m_idx["Source_Agent_Id"]
    i_dst = m_idx["Destination_Agent_Id"]
    for start, end, row in m_iter:
        require(row[i_mkind] == "MEMORY_COPY", "wrong trace kind")
        if end <= first_start or start >= last_end:
            continue  # prefill, TTFT and teardown excluded
        b = bisect_right(starts, start) - 1
        require(b >= 0 and start < end <= phases[b][1], "activity straddles or escapes phase")
        direction = row[i_dir]
        require(direction in DIRECTIONS, "unknown copy direction")
        category = DIRECTIONS[direction]
        src, dst = row[i_src], row[i_dst]
        require(src and dst and (src == gpu) == (category in ("copy_d2h", "copy_d2d"))
                and (dst == gpu) == (category in ("copy_h2d", "copy_d2d")), "copy agent mismatch")
        times[b].add(category, start, end)
    for i, (_, t, _, _) in enumerate(rows):
        c = checks[i]
        require(c["score"] == c["calls"] and c["topk"] == c["kv"] == c["chunk"] == c["merge"] == 10 * t,
                f"incomplete 10-layer verification at post-TTFT round {i+1}: {dict(c)}")
    result, offset = [], 0
    for span, (left, right), timeline in zip(bins, phases, times, strict=True):
        block = rows[offset:offset + span["rounds"]]
        offset += len(block)
        info = {k: span[k] for k in ("first_token", "last_token", "tokens", "rounds")}
        for suffix, key in enumerate(("mtp", "suffix")):
            source = [(t - 1, a) for _, t, a, s in block if s == suffix]
            drafts, accepted = sum(d for d, _ in source), sum(a for _, a in source)
            info[key] = dict(rounds=len(source), drafts=drafts, accepted=accepted,
                             acceptance=accepted / drafts if drafts else None)
        require(span["rounds"] > 0, "invalid zero-round phase")
        result.append(dict(**info, gpu=gpu, dispatch_resources=resources, phase_ns=right - left, verified_rows=sum(t for _, t, _, _ in block),
                           tokens_per_round=span["tokens"] / span["rounds"], **timeline.report()))
    return result


def run(a):
    require(a.arm in bench.QSA_SELECTORS and not a.require_plan and a.max_context == 40960,
            "profile requires a register<11> QSA contrast at --max-context 40960")
    prompt_cache = {}
    stamps, _, plan = suite.prepare(a, {}, prompt_cache)
    # A reference is data, never executable input. Recreate the commands and
    # controlled environment locally (same binary and on-disk file identities).
    reference = json.loads(a.reference_suite.read_bytes())
    keys = ("arm", "workload", "plan", "input_sha256", "input_stamps", "binary_sha256_by_side",
            "vram", "device_filters", "env", "repeats", "launch_scope")
    require(reference["status"] == "measured; timing screen only" and all(
        plan[k] == reference[k] for k in keys), f"requires matching completed local {a.arm} suite")
    for c in plan["plan"]:
        quality = reference["quality_kl"][c["name"]]
        require(len(quality) == 8, "missing reference quality pair")
        bench.check_kld_gate(quality, bench.LIMIT)
    key = f"long_{a.max_new}"
    case = reference["cases"][key]
    digest = case["output_sha256_le_i32"]
    controls = case.get("trace_controls")
    require(isinstance(controls, dict) and set(controls) == {"A", "B"},
            "missing native per-side trace controls in the reference suite")
    cmd = next(c["commands"][a.side] for c in plan["plan"] if c["name"] == key + "_trace")
    tag = secrets.token_hex(8)
    trace = a.out.absolute() / "rounds.trace"
    folder = a.out.absolute() / "rocprof"
    argv = ["rocprofv3", "--marker-trace", "--kernel-trace", "--memory-copy-trace", "--output-format",
            "csv", "-d", str(folder), "--", *cmd]
    env = {**plan["env"][a.side], "STRATA_VERIFY_ROCTX": "1", "STRATA_SWIFT_PHASE_ID": tag,
           "STRATA_SPEC_TRACE": str(trace)}
    result = dict(status="dry-run", adoption=False, arm=a.arm, side=a.side, command=argv, env=env,
                  binary_sha256=plan["binary_sha256"], reference_suite=str(a.reference_suite))
    if a.dry_run:
        return result
    prompt = bench.read_prompt(a.long, 248320, a.max_new, a.max_context, stamp=stamps[a.long], cache=prompt_cache)
    require(all(bench.input_stamp(f) == stamp for f, stamp in stamps.items()), "changed profile input")
    if a.inplace_receipt:
        bench.no_packed_override(a.pack)
    if a.vram_profile == "auto":
        require(bench.detect_vram() == plan["vram"], "changed GPU visibility or cap")
    require(not any(k.startswith("ROCPROF") for k in os.environ), "remove inherited rocprofiler settings")
    a.out.mkdir(parents=True, exist_ok=False)
    log, err = a.out / "engine.log", a.out / "engine.stderr"
    before = bench.swap()
    require(bench.swap_used_kib() == 0, "swap already in use")
    with log.open("w", encoding="utf-8") as stdout, err.open("w", encoding="utf-8") as stderr:
        started = time.perf_counter()
        proc = subprocess.run(argv, stdout=stdout, stderr=stderr, env={**bench.clean_env(), **env}, timeout=3600)
        elapsed = time.perf_counter() - started
    require(proc.returncode == 0, f"rocprofv3 failed: see {err}")
    require(all(bench.input_stamp(f) == stamp for f, stamp in stamps.items()), "changed profile input")
    diagnostic = err.read_text(encoding="utf-8", errors="replace")
    output = log.read_text(encoding="utf-8", errors="replace")
    require("not enough VRAM left for a " not in diagnostic, "insufficient VRAM for requested verify window")
    bench.check_qsa_dispatch(diagnostic, a.arm, a.side, a.max_context)
    if a.inplace_receipt:
        bench.no_packed_override(a.pack)
        require("the GGUF shards in place, no experts.bin" in diagnostic, "unconfirmed in-place pack")
    if a.mtp_expert_layout == "q4-k":
        require(re.search(r"^strata mtp: draft layer loaded \(native Q4_K/Q4_K\),", diagnostic, re.M),
                "native Q4_K drafter not confirmed")
    if a.session3_controls:
        bench.cap_route(diagnostic)
        placement = bench.expert_placement(diagnostic, None)
        require(placement == reference["runtime"]["expert_placement"], "changed expert placement")
        result["expert_placement"] = placement
    pid = int(bench.counter(diagnostic, rf"strata: Swift phases {tag} pid=(\d+) \(synchronized diagnostic only\)$"))
    require(pid > 0 and "draft head over 95324 tokens " in diagnostic
            and bench.counter(diagnostic, r"strata generate: native pack: (.*) experts \(largest blob ") == str(a.pack)
            and bench.counter(diagnostic, r"strata generate: PLE on, table [1-9]\d* rows of (.+)$") == str(a.ple),
            "invalid native Swift diagnostic")
    ids, metrics = bench.parse(output, prompt, a.max_new)
    suite.check_ids(ids, a.max_new, a.workload == "thinking", None)
    gpu = suite.native_diagnostics(diagnostic, len(prompt), metrics)
    require(gpu and gpu == reference["runtime"]["engine_gpu"], "missing or changed native GPU")
    require(suite.id_digest(ids) == digest, "profile output differs from unprofiled run")
    totals = bench.spec_totals(output, a.max_new)
    require(metrics["expert_prefill_file_bytes"] == 0 and totals["width"] == (
                3 if a.session3_controls else 5),
            "missing spill or width evidence")
    metrics["speculation"] = totals
    metrics.update(bench.mode_evidence(output, totals, a.max_new, False,
                                       quality=False, suffix_disabled=a.session3_controls))
    control = suite.trace_control(metrics)
    require(control == controls[a.side], "native profile work differs from saved clean control")
    rows = []
    bins = bench.decode_bins(trace, output, a.max_new, suite.BIN, metrics["decode_ms"],
                             context_left=a.max_context - len(prompt), windows=rows, mode_metrics=metrics)
    suite.check_times({**metrics, "process_seconds": elapsed, "decode_bins": bins})
    phases = analyze(folder, pid, tag, a.side, rows, bins, a.arm)
    after = bench.swap()
    require(before[:2] == after[:2] and after[2] >= before[2] and bench.swap_used_kib() == 0, "swap activity")
    result.update(status="synchronized diagnostic only", pid=pid, gpu=gpu,
                  output_sha256_le_i32=digest, trace_control=control, phases=phases)
    temp = a.out / ".phases.tmp"
    try:
        with temp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        temp.replace(a.out / "phases.json")
    except BaseException:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return result


def summary(phase):
    # Per verified row distinguishes extra work from fewer tokens retained
    # per speculative round. Missing observations are never zeroes.
    tokens = phase["tokens"]
    verified_rows = phase["verified_rows"]
    require(isinstance(tokens, (int, float)) and not isinstance(tokens, bool) and tokens > 0, "invalid phase tokens")
    require(isinstance(verified_rows, (int, float)) and not isinstance(verified_rows, bool) and verified_rows > 0,
            "invalid phase verified_rows")
    row = {key: phase[key] for key in ("first_token", "last_token", "tokens_per_round")}
    row.update(mtp_acceptance=phase["mtp"]["acceptance"], suffix_acceptance=phase["suffix"]["acceptance"])
    row["observed_us_per_token"] = {k: round(v["union_ns"] / (1000 * tokens), 3)
                                     for k, v in phase["categories"].items()}
    row["verify_us_per_row"] = {k: round(v["union_ns"] / (1000 * verified_rows), 3)
                                 for k, v in phase["categories"].items() if k in CATEGORIES[:4]}
    return row


def main(argv=None):
    parser = suite.argument_parser(__doc__)
    parser.add_argument("--side", required=True, choices=("A", "B"))
    parser.add_argument("--max-new", required=True, type=int, choices=(2048, 8192))
    parser.add_argument("--reference-suite", required=True, type=Path)
    a = parser.parse_args(argv)
    try:
        result = run(a)
        preview = result if a.dry_run else {"status": result["status"], "phases": [summary(p) for p in result["phases"]]}
        print(json.dumps(preview, indent=2, allow_nan=False))
    except (ValueError, OSError, IndexError, KeyError, TypeError, OverflowError, EOFError,
            csv.Error, struct.error, subprocess.TimeoutExpired) as exc:
        print(f"Swift QSA profile blocked: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
