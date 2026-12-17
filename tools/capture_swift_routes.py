#!/usr/bin/env python3
"""Collect healthy, fixed-T1 Swift decode traces and emit a search manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

if __package__:
    from . import bench_swift_q4lite as bench
else:
    import bench_swift_q4lite as bench

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "terminal" / "tools"))
import swift_expert_placement as placement  # noqa: E402
import swift_expert_search as search  # noqa: E402

require = bench.require


def corpus_cases(path):
    config = json.loads(path.read_text(), object_pairs_hook=placement.unique_keys)
    require(isinstance(config, dict) and config, "empty route corpus")
    cases = []
    for domain, splits in sorted(config.items()):
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", domain) and
                set(splits) == set(placement.SPLITS), "invalid domain or split")
        for split in placement.SPLITS:
            paths = splits[split]
            require(isinstance(paths, list) and len(paths) >= (2 if split == "train" else 1),
                    f"{domain}: need two training and at least one holdout token file")
            cases.extend((domain, split, (path.parent / name).resolve(strict=True)) for name in paths)
    return cases


def capture_command(a, tokens, trace):
    return bench.engine_command(a, a.profile, [
        "--mtp-max-t", 1, "--suffix-draft", 0, "--lookup-chain", 0, "--lookup-max-t", 0,
        "--pipeline-windows", 0, "--adapt-every", 0, "--adapt-swaps", 0, "--no-prefill-borrow",
        "--dump-routing", trace, "--stats",
    ], spec=5, plain=True) + ["--tokens-file", str(tokens), "--max-new", str(a.max_new)]


def receipt(stdout, stderr, tokens, count, vocab, slots, trace, echo):
    gpu = bench.native_gpu_evidence(stderr, required=True)
    place = bench.expert_placement(stderr, slots)
    # Preserve the raw log, but do not send the potentially million-ID
    # echo through the timing/counter regexes or materialize parsed IDs again.
    stdout = bench.compact_prompt_log(stdout, None, tokens, "prompt verified", echo=echo)
    ids, metrics = bench.parse_counters(stdout, len(tokens), count)
    require(metrics["expert_prefill_file_bytes"] == 0, "missing zero expert-file prefill receipt")
    require(all(0 <= i < vocab for i in ids) and {248044, 248046}.isdisjoint(ids),
            "early EOS or out-of-range completion token")
    spec = bench.spec_totals(stdout, count, widths=(5,))
    bench.mode_evidence(stdout, spec, count, plain=True, quality=False)
    _, captured = placement.read_trace(trace, count_hits=False, ordered_t1=True)
    require(captured["rows_per_layer"] == count, "trace lacks exact T1 route coverage")
    require(int(bench.counter(stdout, r"routing dumped +[^\n]+ \((\d+) records of layer, k, ids, weights\)$"))
            == count * placement.LAYERS, "routing writer row count differs from capture")
    return dict(gpu=gpu, slots=place["slots"], rows_per_layer=count, trace_sha256=captured["sha256"],
                output_sha256=hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest())


def run(a):
    require(a.inplace_receipt and a.receipt_root, "capture requires the pinned native in-place receipt")
    require(8 <= a.max_new <= 8192 and 4096 <= a.max_context <= 1048576 and 1 <= a.timeout <= 3600,
            "invalid context, continuation budget or timeout")
    require(0 < a.expert_cache_slots < placement.PAIRS and a.expert_cache_slots % placement.LAYERS == 0,
            "capture needs a fixed partial expert cache with equal slots per layer")
    require(a.display_cap in bench.VALID_CAP_MIBS, "invalid Swift VRAM cap")
    if a.display_cap == bench.HEADLESS_CAP_MIB:
        require(bench.detect_vram()["cap_mib"] == a.display_cap, "headless cap not verified")
    require(not a.out.exists(), "capture output must not exist")
    cases = corpus_cases(a.corpus)
    a.binary = a.binary.absolute()
    a.pin_all_inputs = True
    # Prompt mistakes should not trigger a multi-GiB asset scan.
    jobs, normalized, prompt_stamps = [], set(), {}
    for n, (domain, split, source) in enumerate(cases):
        stamp = bench.input_stamp(source)
        prompt_stamps[source] = stamp
        ids, sha = search.normalized_prompt(source)
        require(stamp == bench.input_stamp(source), "capture prompt changed")
        require(len(ids) >= 2 and len(ids) + a.max_new <= a.max_context, "invalid generation/context length")
        require(sha not in normalized, "duplicate token sequence across capture inputs")
        normalized.add(sha)
        jobs.append((domain, split, f"route-{n:04d}", ids, sha))
    stamps, vocab, _, digests = bench.validate_assets(a, [p for _, _, p in cases])
    require(vocab == 248320 and a.native in digests, "not a pinned Swift vocabulary / model identity")
    require(all(stamps[path] == stamp for path, stamp in prompt_stamps.items()), "capture prompt changed")
    model = digests[a.native]
    env = bench.arm_env("profile", a.display_cap)[0]
    env.update(STRATA_VERIFY_ALL_RESIDENT="0", STRATA_VERIFY_DEVICE_HITS="0", STRATA_VERIFY_DEVICE_PLAN="0",
               STRATA_EXPERT_CACHE_LFU_GUARD="0")
    if a.dry_run:
        return dict(model_sha256=model, env=env, dry_run=True, jobs=[
            dict(domain=d, split=s, tokens=len(ids), command=capture_command(a, a.out / (key + ".ids"),
                                                                           a.out / (key + ".trace")))
            for d, s, key, ids, _ in jobs])
    a.out.mkdir(mode=0o700)
    domains, runs, seen = {}, [], set()
    swap_start = bench.swap()[:2]
    for domain, split, key, ids, prompt_sha in jobs:
        require(all(bench.input_stamp(path) == stamp for path, stamp in stamps.items()), "capture input changed")
        require(bench.swap_used_kib() == 0 and bench.swap()[:2] == swap_start, "swap before capture")
        if a.display_cap == bench.HEADLESS_CAP_MIB:
            require(bench.detect_vram()["cap_mib"] == a.display_cap, "headless evidence changed")
        tokens, trace = a.out / (key + ".ids"), a.out / (key + ".trace")
        echo = tuple(" " + " ".join(map(str, ids[start:start + 4096]))
                     for start in range(0, len(ids), 4096))
        with tokens.open("x", encoding="ascii") as f:
            f.write(echo[0][1:])
            f.writelines(echo[1:])
            f.write("\n")
        stdout, stderr = a.out / (key + ".stdout"), a.out / (key + ".stderr")
        cmd = capture_command(a, tokens, trace)
        with stdout.open("xb") as out, stderr.open("xb") as err:
            child = subprocess.run(cmd, env={**bench.clean_env(), **env}, stdin=subprocess.DEVNULL,
                                   stdout=out, stderr=err, timeout=a.timeout, check=False)
        require(child.returncode == 0, f"capture exited {child.returncode}; see {stderr}")
        require(bench.swap_used_kib() == 0 and bench.swap()[:2] == swap_start, "swap during capture")
        with stdout.open() as log:
            proof = receipt(log, stderr.read_text(errors="replace"), ids, a.max_new, vocab,
                            a.expert_cache_slots, trace, echo)
        require(proof["trace_sha256"] not in seen, "duplicate trace bytes across capture inputs")
        seen.add(proof["trace_sha256"])
        domains.setdefault(domain, {}).setdefault(split, []).append(dict(
            path=trace.name, prompt_ids=tokens.name, prompt_ids_sha256=prompt_sha,
            rows_per_layer=proof["rows_per_layer"], trace_sha256=proof["trace_sha256"], ordered_t1=True))
        runs.append(dict(domain=domain, split=split, label=key, command=cmd, **proof))
    require(all(bench.input_stamp(path) == stamp for path, stamp in stamps.items()), "capture input changed")
    manifest = dict(model_sha256=model, domains=domains, capture=dict(
        purpose="T1 decode observation only", env=env,
        input_sha256={str(k): v for k, v in digests.items()}, jobs=runs))
    tmp = a.out / "routes.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, a.out / "routes.json")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for path in ("binary", "pack", "native", "ple", "profile", "mtp", "vocab", "corpus", "out"):
        p.add_argument("--" + path, type=Path, required=True)
    p.add_argument("--inplace-receipt", type=Path, required=True)
    p.add_argument("--receipt-root", type=Path, required=True)
    p.add_argument("--mtp-expert-layout", choices=("q4-0", "q4-k"), default="q4-0")
    p.add_argument("--expert-cache-slots", type=int, required=True)
    p.add_argument("--max-context", type=int, default=32768)
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--display-cap", type=int, default=15360)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--dry-run", action="store_true")
    try:
        a = p.parse_args(argv)
        result = run(a)
        print(json.dumps(result, indent=2) if a.dry_run else str(a.out / "routes.json"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error, subprocess.TimeoutExpired) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
