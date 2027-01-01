#!/usr/bin/env python3
"""Matched Swift long reasoning/continuation with independent JA and code controls.

Use --candidate-binary for build B, or --arm for a single-build flag contrast.
See docs/SWIFT_LONG_AB.md. This is a timing screen,
never an adoption verdict. Compare a flag or build on the native speculative path, or plain T=1 vs MTP+suffix.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

_LONG_AT_CAP_WARN_RE = re.compile(r"^strata generate: (rope scaling|WARNING: --max-context .* is past)", re.M)
import statistics
import struct
import subprocess
import sys
import tempfile

if __package__:
    from . import bench_swift_q4lite as bench
else:
    import bench_swift_q4lite as bench

require = bench.require
BIN = 1024
LONG = 32768
MAX_NATIVE_CONTEXT = 1048576
PREFILL_8K = 8192
# Qwen4 IDs in terminal/tools/qwen4_intake.py and engine/src/program/generate_cli.hpp.
EOS = {248044, 248046}
THINK = (248045, 74455, 198, 248068)  # <|im_start|>assistant\n<think>
DEVICE_FILTERS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
# Only contrasts that can run on both short and long prompts with common
# inputs. Use bench_swift_q4lite.py alone for fixed-placement prefill arenas,
# minimum-prompt dispatches, or branches that require a witnessed copy hit.
# These live arms are valid at both lengths but require a fixed placement
# and cannot use legacy trace bins. Do not advertise them as traced tests.
UNTRACED_FIXED_ARMS = (bench.Q6_WIDE_ARMS.keys() | (bench.PINNED_MTP_ARMS - {bench.PLE_WINDOW_ARM} - bench.MTP_PREFILL_PACKET_ARMS.keys()) | bench.T4_PROB_ARMS | bench.HC_R17_MULTI |
                       {"gdn-replay-prefix", "terminal-verify-commit", "hc-fold-multi",
                        "hc-input-multi", "mtp-fuse-qkv"})
STANDALONE_ARMS = (bench.PINNED_DECODE_ARMS - UNTRACED_FIXED_ARMS) | bench.STREAMED_KV_ARMS | bench.PREFILL_LAYOUT_ARMS | bench.DRAFT_PREFILL_ARMS | bench.FIXED_T3_ARMS | bench.HC_EXACT_ARMS | bench.STRUCTURAL_PREFILL_ARMS | bench.SWIFT_LM_ARMS.keys() | {
    "ple-copy", "ple-q8-transfer", "ple-q8-image", "ple-q8-groups", "lt-warm", "nibble-layer", "shelf-qsa-dense",
    "qsa-pair-reload", "ple-compact-plan", "ple-flight-join", "ple-dense-read",
    "mtp-lookup-handoff", "h11p-iq3-wide", "gdn-register-l2", "mtp-kv-no-inject", "qsa-merge-owner",
}
ARMS = sorted(k for k, (flag, *_) in bench.ARMS.items() if flag and k not in STANDALONE_ARMS)


def check_ids(ids, count, thinking, reference):
    require(len(ids) == count and EOS.isdisjoint(ids), "short output or EOS: choose a longer task")
    if thinking:
        require({248045, 248068, 248069}.isdisjoint(ids),
                "assistant left or restarted thinking before the full budget")
    if reference is not None:
        n = min(count, len(reference))
        require(ids[:n] == reference[:n], "output differs across budgets or tracing modes")


def id_digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def native_diagnostics(text, prompt_tokens, metrics):
    """Optional generate.cpp stderr. Never infer a GPU or timer from the preset."""
    device = bench.native_gpu_evidence(text)
    chunks = re.findall(r"^strata generate: prefill (.*)$", text, re.M)
    if chunks:
        row = re.fullmatch(r"([0-9]+) tokens in ([0-9]+) chunks, ([0-9]+\.[0-9]) ms "
                           r"\(([0-9]+\.[0-9]) tok/s\); experts .*", chunks[0])
        require(len(chunks) == 1 and row, "duplicate or malformed inner prefill timing")
        tokens, count, ms, speed = int(row[1]), int(row[2]), float(row[3]), float(row[4])
        # Both stderr fields round to one decimal. PrefillStats::ms_total
        # is nested inside the stdout timer, which includes any loan refill.
        require(tokens == prompt_tokens - 1 and 1 <= count <= tokens
                and 0 < ms <= metrics["prefill_ms"] and 0 < speed < math.inf
                and (ms - 0.05) * (speed - 0.05) <= tokens * 1000 <= (ms + 0.05) * (speed + 0.05),
                "inconsistent inner prefill timing")
        metrics.update(inner_prefill_ms=ms, inner_prefill_tok_s=speed, prefill_chunks=count)
    return device


def check_times(metrics):
    # Wall time encloses both disjoint engine intervals. TTFT overlaps the
    # first decode round, so check it separately. Each printed ms rounds to 0.1.
    wall = metrics["process_seconds"] * 1000
    ttft, prefill, decode = (metrics[k] for k in ("ttft_ms", "prefill_ms", "decode_ms"))
    require(0 < prefill <= ttft <= wall + 0.05 and 0 < decode and prefill + decode <= wall + 0.1,
            "inconsistent engine and process timings")
    if "decode_bins" in metrics:
        # generate.cpp stops TTFT inside round 1. The trace starts at
        # round 2, so TTFT and these (rounded) times must fit together.
        bins = metrics["decode_bins"]
        rounding_us = 50 + 0.5 * sum(b["rounds"] for b in bins)
        require(round(ttft * 1000) + sum(b["round_us"] for b in bins) <= wall * 1000 + rounding_us,
                "TTFT plus traced rounds exceeds process duration")


def paired(runs, metric):
    """B/A per adjacent pair, not the ratio of two separately sorted medians."""
    require(len(runs) >= 6 and len(runs) % 2 == 0, "incomplete paired timing")
    values = {"A": [], "B": [], "paired_B_over_A": []}
    for i in range(0, len(runs), 2):
        order = "AB" if i % 4 == 0 else "BA"
        for side, run in zip(order, runs[i:i + 2]):
            require(run["side"] == side, "wrong pair order")
            v = metric(run)
            require(type(v) in (int, float) and math.isfinite(v) and v > 0, "invalid timing")
            values[side].append(v)
        ratio = values["B"][-1] / values["A"][-1]
        require(math.isfinite(ratio) and ratio > 0, "invalid timing ratio")
        values["paired_B_over_A"].append(ratio)
    result = {k: dict(raw=v, median=statistics.median(v), min=min(v), max=max(v)) for k, v in values.items()}
    # An odd number of pairs gives AB an extra vote. Keep the original
    # median, but also expose order and complete non-overlapping ABBA blocks.
    paired_stats = result["paired_B_over_A"]
    ratios = paired_stats["raw"]
    paired_stats.update(
        mad=statistics.median(abs(r - paired_stats["median"]) for r in ratios),
        order_medians={"AB": statistics.median(ratios[::2]), "BA": statistics.median(ratios[1::2])},
        abba_geomeans=[statistics.geometric_mean(ratios[i:i + 2]) for i in range(0, len(ratios) - 1, 2)],
        unblocked_pairs=len(ratios) % 2,
    )
    return result


def trace_control(run):
    require("speculation" in run and "accepted_per_round" in run, "missing native trace work receipt")
    return {
        "speculation": run["speculation"], "accepted_per_round": run["accepted_per_round"],
        "draft_sources": run.get("draft_sources"), "prefill_chunks": run.get("prefill_chunks"),
    }


def trace_controls(runs, expected=None):
    """Match each side to its own clean run, not to the other treatment."""
    by_side = {}
    for run in runs:
        side = run["side"]
        require(side in ("A", "B"), "missing trace control side")
        work = trace_control(run)
        require(by_side.setdefault(side, work) == work, f"{side}: native work differs across repeated runs")
    require(set(by_side) == {"A", "B"}, "missing trace control side")
    require(expected is None or by_side == expected, "native work differs between clean and traced runs")
    return by_side


def trace_summary(runs, count, untraced):
    # decode_bins already checks every window, timing and speculative total
    # against stdout. There is no timestamp at an intra-round boundary.
    for run in runs:
        bins = run["decode_bins"]
        require(len(bins) == count // BIN and bins[0]["first_token"] == 2
                and bins[-1]["last_token"] == count and sum(b["tokens"] for b in bins) == count - 1,
                "incomplete 1K bins")
    present = sum("verify_work" in b for r in runs for b in r["decode_bins"])
    require(present in (0, len(runs) * (count // BIN)), "incomplete verifier work bins")
    fields = ("first_token", "last_token", "tokens", "rounds", "round_ms")
    if present:
        fields += ("verify_work",)
    summary = []
    for i in range(count // BIN):
        row = {"target_end": (i + 1) * BIN,
               "tok_s": paired(runs, lambda r: r["decode_bins"][i]["tok_s"])}
        for field, name, scale in (("tokens", "tokens_per_round", 1), ("round_us", "ms_per_round", 1000)):
            row[name] = paired(runs, lambda r: r["decode_bins"][i][field] / (scale * r["decode_bins"][i]["rounds"]))
        # Preserve exact counts in each individual run. Whole-round
        # timing divided by discarded rows is not a measurement of row cost.
        for side in "AB":
            row[side] = {k: [r["decode_bins"][i][k] for r in runs if r["side"] == side] for k in fields}
        summary.append(row)
    # Tracing and plain runs are separate batches, NOT adjacent pairs.
    # Compare like-for-like aggregate metrics; trace writes occur outside
    # the round timer and cache state can also change between batches.
    comparison = {}
    metrics = ("decode_ms", "process_seconds") + (("decode_wall_us",) if "decode_wall_us" in untraced else ())
    for metric in metrics:
        traced = paired(runs, lambda r: r[metric])
        plain = untraced[metric]
        comparison[metric] = {
            "traced": traced,
            "traced_over_untraced_medians": {k: traced[k]["median"] / plain[k]["median"] for k in traced},
        }
    return {
        "bins": summary,
        "comparison": comparison,
        "post_first_round_tok_s": paired(runs, lambda r: (count - 1) * 1_000_000 /
                                         sum(b["round_us"] for b in r["decode_bins"])),
        "last_over_first_bin": paired(runs, lambda r: r["decode_bins"][-1]["tok_s"] /
                                       r["decode_bins"][0]["tok_s"]),
    }


def declared_unscaled_context(path, needed, stamp=None, header_cache=None):
    # Use model metadata, not the CLI's requested arena size or a name.
    # For a native-context claim, do not disable a model's built-in scaling
    # with an override or count an unvalidated extrapolated position.
    md = bench.gguf_header(path, stamp, header_cache).metadata
    require(md.get("general.architecture") == "qwen4exp", "missing qwen4exp GGUF architecture")
    limit = md.get("qwen4exp.context_length")
    require(type(limit) is int and limit >= needed, "missing or insufficient qwen4exp.context_length")
    rope_type = md.get("qwen4exp.rope.scaling.type", "none")
    factor = md.get("qwen4exp.rope.scaling.factor", 1)
    origin = md.get("qwen4exp.rope.scaling.original_context_length", limit)
    require(rope_type in ("", "none") and type(factor) in (int, float) and 0 < factor <= 1
            and type(origin) is int and origin >= needed,
            "RoPE extension or unverified original context; not a native capacity result")
    return limit


def prepare(a, cache, prompt_cache=None, header_cache=None):
    require(a.arm in ARMS or a.arm in {"binary", bench.PLAIN_SPEC},
            "this case-specific contrast requires the standalone Swift A/B runner")
    require(40960 <= a.max_context <= MAX_NATIVE_CONTEXT, "need --max-context >= 40960 (ceiling 1048576)")
    require(a.repeats >= 3, "need at least three timed pairs")
    # "strata" as argv[0] would search PATH, not necessarily launch the
    # executable whose bytes were validated in this working directory.
    a.binary = a.binary.absolute()
    if a.arm == "binary":
        a.candidate_binary = a.candidate_binary.absolute()
    modes = a.arm == bench.PLAIN_SPEC
    fixed = a.arm in UNTRACED_FIXED_ARMS
    require(modes == (a.prefill_8k is not None), "--prefill-8k is required only with --plain-vs-spec")
    require((modes or fixed) == (a.expert_cache_slots is not None),
            "--expert-cache-slots is required for --plain-vs-spec or a fixed-placement arm")
    if fixed:
        require(a.inplace_receipt and a.decode_wall_receipt and not a.session3_controls,
                "fixed placement requires pinned assets and --decode-wall-receipt, not --session3-controls")
        require(a.arm in bench.Q6_WIDE_ARMS or a.mtp_expert_layout == "q4-k",
                "fixed speculative contrasts require native --mtp-expert-layout q4-k")
    a.pin_all_inputs = fixed
    paths = {"ja": a.ja, "code": a.code, "long": a.long}
    if modes or fixed:
        require(40 <= a.expert_cache_slots <= 40 * 256 and a.expert_cache_slots % 40 == 0,
                "--expert-cache-slots must give 1..256 slots per layer across all 40 layers")
    if modes:
        paths["prefill_8192"] = a.prefill_8k
    require(not a.long_at_cap or modes, "--long-at-cap requires matched --plain-vs-spec runs")
    explicit_long=getattr(a,"long_prompt_tokens",None)
    require(not (explicit_long is not None and a.long_at_cap), "choose explicit input length or --long-at-cap")
    require(a.long_max_new is None or a.long_at_cap or explicit_long is not None,
            "--long-max-new requires --long-at-cap or --long-prompt-tokens")
    long_new = a.long_max_new or 8192
    long_prompt = a.max_context - long_new if a.long_at_cap else explicit_long if explicit_long is not None else LONG
    require(long_prompt >= LONG, "need at least 32768 input IDs in addition to the output budget")
    require(long_prompt + long_new <= a.max_context,"full input and output must fit the context; no truncation")
    if fixed and a.arm not in bench.Q6_WIDE_ARMS:
        reserve = 3 if a.arm in bench.T4_PROB_ARMS else 2
        require(long_prompt + long_new + reserve <= a.max_context,
                f"fixed speculative contrast needs {reserve} extra context cells of final-window headroom")
    stamps, vocab, draft, digests = bench.validate_assets(a, paths.values(), a.arm, hash_cache=cache, header_cache=header_cache)
    context = None
    if a.long_at_cap:
        context = dict(gguf_declared_context=declared_unscaled_context(
                           a.native, a.max_context, stamps[a.native], header_cache),
                       max_new=long_new, prompt_tokens=long_prompt, input_plus_output=a.max_context)
    binaries = {"A": a.binary, "B": a.candidate_binary if a.arm == "binary" else a.binary}
    hashes = {side: bench.input_hash(path, stamps[path], cache) for side, path in binaries.items()}
    require(vocab == 248320 and draft == 95324, "expected Swift Qwen4 and 95,324 draft IDs")
    prompts = {k: bench.read_prompt(p, vocab, long_new if k == "long" else 256, a.max_context, stamp=stamps[p], cache=prompt_cache)
               for k, p in paths.items()}
    require(len(prompts["ja"]) <= 2048 and len(prompts["code"]) <= 2048 and prompts["ja"] != prompts["code"],
            "JA and code need distinct 2..2048-token inputs")
    if modes:
        require(len(prompts["prefill_8192"]) == PREFILL_8K, "8K prefill needs exactly 8192 novel prompt IDs")
    ids = prompts["long"]
    require(len(ids) == long_prompt, f"long input must be exactly {long_prompt} IDs; no truncation or padding")
    if a.workload == "thinking":
        require(tuple(ids[-4:]) == THINK or tuple(ids[-5:]) == THINK + (198,),
                "thinking needs a final Qwen4 assistant turn opening <think>")
    vram = bench.detect_vram() if a.vram_profile == "auto" else {
        "cap_mib": bench.DISPLAY_CAP_MIB, "reason": "display default"}
    env = bench.matched_env(a, vram["cap_mib"])
    plan = []
    cases = []
    matrix = [("ja", 256, 0), ("code", 256, 0)]
    if modes:
        matrix.append(("prefill_8192", 256, 0))
    for count in (2048, long_new):
        matrix.append(("long", count, 0))
        if not fixed:
            matrix.append(("long", count, BIN))
    for role, count, step in matrix:
        key = f"long_{count}" if role == "long" else role
        name = key + ("_trace" if step else "")
        case = argparse.Namespace(**vars(a))
        case.tokens, case.out = paths[role], a.out / name
        case.max_new, case.decode_bin_tokens = count, step
        case.long_trace_control = role == "long" and not fixed
        case.stop_eos, case.kv_resident = True, 0
        case.lt_tuning = case.candidate_profile = case.nibble_layer = case.compute_card = None
        cases.append((key, case))
        commands = {s: bench.command(case, s) for s in "AB"}
        if a.arm == "binary":
            require(env["A"] == env["B"] and commands["A"][1:] == commands["B"][1:]
                    and all(commands[s][0] == str(binaries[s]) for s in "AB"),
                    "binary comparison must change only the executable")
        plan.append(dict(name=name, prompt_tokens=len(prompts[role]), max_new=count,
                         decode_bin_tokens=step, commands=commands))
    return stamps, cases, {
        **({"context_at_cap": context} if context is not None else {}),
        **({"decode_modes": {"A": "plain native T=1", "B": "native MTP+suffix"}} if modes else {}),
        **({"expert_cache_slots_requested": a.expert_cache_slots} if modes or fixed else {}),
        "status": "dry-run" if a.dry_run else "incomplete", "adoption": False,
        "binary_sha256": hashes["A"], "binary_sha256_by_side": hashes,
        "input_sha256": {str(f): digests[f] for f in stamps if f in digests},
        # Allow a separately profiled QSA replay on the same host.
        # File identity is not a content digest for un-hashed PLE / MTP files.
        **({"input_stamps": {str(f): list(s) for f, s in stamps.items()}} if a.arm in bench.QSA_SELECTORS else {}),
        "native_sha256": digests[a.native],
        "arm": a.arm, "workload": a.workload, "repeats": a.repeats, "plan": plan,
        "vram": vram, "env": env,
        "device_filters": {key: os.environ.get(key) for key in DEVICE_FILTERS},
        "launch_scope": {"process": "fresh exec per sample after separate quality pair",
                         **({"parallel_input_hash": True} if a.parallel_input_hash else {}),
                         **({"prompt_state": "fresh; no prompt or session reuse"} if modes else {}),
                         **({"late_bins_measured": False} if fixed else {
                             "trace_controls": "per-side native aggregate work matched; exact round order is not measured in the clean run"
                         }),
                         **({"long_stdout": "tmpfs; prompt IDs verified before elision"} if a.long_at_cap or fixed or explicit_long is not None else {}),
                         "cpu_page_cache": "uncontrolled after input hashing and quality launches",
                         "storage_cold_measured": False, "warm_process_measured": False},
        "quality_scope": "8 generated positions only; full greedy IDs checked separately, no corpus KLD or Needle",
        "quality_kl_limit": bench.LIMIT, "quality_kl": {}, "cases": {},
    }


def screen(cases, *, modes=False, long_new=8192, traced=True):
    # Zero tolerance by design. A median observation is not statistical
    # significance. Never average a short regression away with long wins.
    long_cases = ("long_2048", f"long_{long_new}")
    expected = {"ja", "code", *long_cases}
    if modes:
        expected.add("prefill_8192")
    require(set(cases) == expected
            and all(("trace" in cases[k]) == traced for k in long_cases)
            and all("trace" not in cases[k] for k in expected - set(long_cases)),
            "incomplete suite: need both controls and the planned traces only")
    regressions = []
    trace_slowdowns = []
    mixed, order_disagreement, trace_changed, prefill_changed = [], [], [], []

    def direction(ratio):
        return (ratio > 1) - (ratio < 1)

    def inspect(label, stat):
        ratio = stat["paired_B_over_A"]
        if ratio["min"] < 1 < ratio["max"]:
            mixed.append(label)
        order = ratio["order_medians"]
        if direction(order["AB"]) != direction(order["BA"]):
            order_disagreement.append(label)
        return direction(ratio["median"])

    for key, case in cases.items():
        directions = set()
        if "inner_prefill_ms" in case["untraced"]:
            directions.add(inspect(f"{key}.inner_prefill_ms", case["untraced"]["inner_prefill_ms"]))
        metrics = ("prefill_ms", "ttft_ms", "decode_ms", "process_seconds")
        if "decode_wall_us" in case["untraced"]:
            metrics += ("decode_wall_us",)
        for metric in metrics:
            label = f"{key}.{metric}"
            plain = inspect(label, case["untraced"][metric])
            if metric in ("prefill_ms", "ttft_ms"):
                directions.add(plain)
            if plain > 0:
                regressions.append(label)
            if "trace" in case and metric in ("decode_ms", "decode_wall_us", "process_seconds"):
                traced = case["trace"]["comparison"][metric]["traced"]
                if inspect(f"{key}.trace.{metric}", traced) != plain:
                    trace_changed.append(label)
        if len(directions) > 1:
            prefill_changed.append(key)
        if "trace" in case:
            for row in case["trace"]["bins"]:
                label = f"{key}@{row['target_end']}"
                if inspect(label, row["tok_s"]) < 0:
                    trace_slowdowns.append(label)
    return dict(untraced_regressions=regressions, trace_slowdowns=trace_slowdowns,
                mixed_pairs=mixed, order_disagreement=order_disagreement, trace_direction_changed=trace_changed,
                prefill_direction_changed=prefill_changed,
                rule="paired medians; zero tolerance, not statistical significance; traces diagnostic only")



def run(a):
    modes = a.arm == bench.PLAIN_SPEC
    fixed = a.arm in UNTRACED_FIXED_ARMS
    require(not a.require_plan or (not a.dry_run and (a.arm == "binary" or modes or fixed)),
            "--require-plan is for live fully hashed comparisons only")
    cache, prompt_cache, header_cache, identity_cache = {}, {}, {}, {}
    stamps, cases, result = prepare(a, cache, prompt_cache, header_cache)
    if a.require_plan:
        # Never execute commands or accept thresholds from a preview. Rebuild
        # the plan locally and compare even the large asset hashes afresh.
        preview = a.require_plan.read_bytes()
        require(json.loads(preview) == {**result, "status": "dry-run"},
                "inputs, binaries or settings differ from the dry-run plan")
        result["verified_dry_run_sha256"] = hashlib.sha256(preview).hexdigest()

    def unchanged():
        for path, stamp in stamps.items():
            require(bench.input_stamp(path) == stamp, f"input changed during suite: {path}")

    unchanged()
    if a.dry_run:
        return result
    a.out.mkdir(parents=True, exist_ok=False)
    host = os.uname()
    runtime = result["runtime"] = dict(host_os=host.sysname, kernel_release=host.release,
                                       machine=host.machine, python=sys.version.split()[0], hip_version=None)
    reference = None
    prefill_chunks = {}
    for (key, case), planned in zip(cases, result["plan"], strict=True):
        unchanged()
        long = case.tokens == a.long

        def check_run(ids, diagnostic, metrics):
            pack = bench.counter(diagnostic, r"strata generate: native pack: (.*) experts \(largest blob ")
            ple = bench.counter(diagnostic, r"strata generate: PLE on, table [1-9]\d* rows of (.+)$")
            require(pack == str(a.pack) and ple == str(a.ple), "wrong runtime native pack or PLE table")
            if a.long_at_cap:
                require(not _LONG_AT_CAP_WARN_RE.search(diagnostic),
                        "engine reported RoPE extension or a context beyond the trained length")
            require(metrics["zero_ssd_pass"], "missing or failed swap / spill evidence")
            check_times(metrics)
            gpu = native_diagnostics(diagnostic, planned["prompt_tokens"], metrics)
            inner = "inner_prefill_ms" in metrics
            if modes or fixed or a.session3_controls or a.arm == "fetch-rebase":
                placement = metrics["expert_placement"]
                require(runtime.setdefault("expert_placement", placement) == placement,
                        "expert cache or resident RAM placement changed")
            if modes or fixed:
                require(gpu and inner, "missing RX 7800 XT or inner prefill evidence")
                chunks = metrics["prefill_chunks"]
                require(prefill_chunks.setdefault(key, chunks) == chunks, "prefill chunk count changed")
            if modes:
                # First-token latency includes observing the final prompt
                # position; don't count it as a position in kernel prefill.
                metrics["prompt_through_first_token_tok_s"] = planned["prompt_tokens"] * 1000 / metrics["ttft_ms"]
            require(runtime.setdefault("engine_gpu", gpu) == gpu
                    and runtime.setdefault("inner_prefill_reported", inner) == inner,
                    f"{planned['name']} {metrics['label']}: native diagnostics changed")
            count = 8 if metrics["label"].startswith("quality-") else case.max_new
            check_ids(ids, count, long and a.workload == "thinking", reference if long else None)
            metrics["binary_sha256"] = result["binary_sha256_by_side"][metrics["side"]]
            metrics["output_sha256_le_i32"] = id_digest(ids)

        # Private Linux tmpfs; never persist synchronized multi-MiB LOGS.
        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="swift-long-") as tmp:
            report, ids = bench.run(case, hash_cache=cache, prompt_cache=prompt_cache, header_cache=header_cache,
                                    dump_dir=Path(tmp), check_run=check_run,
                                    pinned_inputs=stamps, compact_stdout=(a.long_at_cap or fixed or getattr(a,"long_prompt_tokens",None) is not None) and long,
                                    prompt_identity_cache=identity_cache)
        unchanged()
        require(report["status"] == "measured; not a promotion gate"
                and report["vram"] == result["vram"] and report["env"] == result["env"]
                and report["commands"] == planned["commands"], "incomplete or changed comparison")
        require(report["gates"]["zero_ssd"]["pass"] is True, "missing or failed swap / spill evidence")
        require(len(report["quality_kl"]) == 8 and report["gates"]["kld"]["pass"] is True,
                "missing eight-token quality evidence")
        result["quality_kl"][planned["name"]] = report["quality_kl"]
        runs = report["runs"]
        require(len(runs) == 2 * a.repeats, "missing timed pairs")
        if long:
            reference = ids
        if case.decode_bin_tokens:
            case_result = result["cases"][key]
            trace_controls(runs, case_result["trace_controls"])
            case_result["trace"] = trace_summary(runs, case.max_new, case_result["untraced"])
        else:
            fields = ("prefill_ms", "prefill", "ttft_ms", "decode_ms", "decode", "process_seconds")
            if getattr(a, "decode_wall_receipt", False):
                fields += ("decode_wall_us", "committed_per_wall_second")
            if runtime["inner_prefill_reported"]:
                fields += ("inner_prefill_ms", "inner_prefill_tok_s", "prefill_chunks")
            if modes:
                fields += ("prompt_through_first_token_tok_s",)
            result["cases"][key] = {
                "output_sha256_le_i32": id_digest(ids),
                **({"trace_controls": trace_controls(runs)} if case.long_trace_control else {}),
                **({"prompt_tokens": planned["prompt_tokens"], "committed_output_tokens": len(ids),
                    "input_plus_output": planned["prompt_tokens"] + len(ids)} if a.long_at_cap or (long and getattr(a,"long_prompt_tokens",None) is not None) else {}),
                "untraced": {m: paired(runs, lambda r: r[m]) for m in fields},
            }
            if fixed:
                # Keep the verdict and detailed route receipts inseparable,
                # even when the suite directory is moved to another host.
                details = case.out / "report.json"
                raw = details.read_bytes()
                expected = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
                digest = report.get("quality_all_windows_sha256")
                require(raw == expected and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest),
                        "fixed placement per-case route or full-window proof missing or altered")
                result["cases"][key]["case_report"] = {
                    "path": details.relative_to(a.out).as_posix(),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "quality_all_windows_sha256": digest,
                }
    unchanged()
    result["screen"] = screen(result["cases"], modes=modes, long_new=a.long_max_new or 8192, traced=not fixed)
    if fixed:
        result["screen"]["late_bins_measured"] = False
    result["screen"]["missing_native_diagnostics"] = [
        key for key, present in (("engine_gpu", runtime["engine_gpu"]),
                                 ("inner_prefill", runtime["inner_prefill_reported"])) if not present]
    result["status"] = "measured; timing screen only"
    # No partially written suite verdict if interrupted.
    tmp = a.out / ".suite.tmp"
    tmp.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(a.out / "suite.json")
    return result


def argument_parser(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    for arg in ("binary", "pack", "native", "ple", "profile", "mtp", "vocab", "ja", "code", "long", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    bench.add_asset_args(parser)
    contrast = parser.add_mutually_exclusive_group(required=True)
    contrast.add_argument("--arm", choices=ARMS)
    contrast.add_argument("--plain-vs-spec", action="store_true", help="compare native T=1 without a drafter against MTP+suffix")
    parser.add_argument("--prefill-8k", type=Path, help="8192 IDs of fresh input for --plain-vs-spec")
    parser.add_argument("--long-at-cap", action="store_true",
                        help="test native context exactly filled by --long plus the longest continuation")
    parser.add_argument("--long-prompt-tokens", type=int,
                        help="require exactly this many actual input IDs for all long cases; independent of context capacity")
    parser.add_argument("--long-max-new", type=int, choices=(8192, 32768, 131072),
                        help="longest continuation at cap (default 8192); keep a 2048-token control")
    parser.add_argument("--expert-cache-slots", type=int, help="matched per-layer allocation (total slots) for --plain-vs-spec or fixed-placement arms")
    contrast.add_argument("--candidate-binary", type=Path,
                          help="compare --binary (A) with this executable (B), no flag contrast")
    parser.add_argument("--require-plan", type=Path,
                        help="live fully hashed comparison: require an exact --dry-run JSON match before launch")
    parser.add_argument("--max-context", type=int, default=40960)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--vram-profile", choices=("display", "auto"), default="display")
    parser.add_argument("--workload", choices=("thinking", "generation"), default="thinking")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv=None):
    args = argument_parser().parse_args(argv)
    if args.candidate_binary:
        args.arm = "binary"
    elif args.plain_vs_spec:
        args.arm = bench.PLAIN_SPEC
    try:
        result = run(args)
        print(json.dumps(result if args.dry_run else result["screen"], indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, EOFError,
            struct.error, subprocess.TimeoutExpired) as exc:
        print(f"Swift long suite blocked: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
