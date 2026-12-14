#!/usr/bin/env python3
"""Collect T4-7 routing heat on Swift q4_lite. Never modifies the baseline.

Use the same --binary/--native/--pack/--ple/--mtp/--vocab/--profile arguments
as bench_swift_q4lite.py. See docs/SWIFT_Q4LITE_AB.md for the holdout protocol.
"""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import struct
import sys
import tempfile

if __package__:
    from . import bench_swift_q4lite as bench
else:
    import bench_swift_q4lite as bench

require = bench.require
ASSETS = ("binary", "pack", "native", "ple", "profile", "mtp", "vocab")
N = 40 * 256
MAX_NEW = 256
_SERVE_RESIDENT_RE = re.compile(r"strata serve: resident RAM: .*?, (\d+) blob reads from the file")
_SERVE_READS_RE = re.compile(r"strata serve: expert tiers: GPU .*? files (\d+) blobs")


def ranking(path, *, learned=False):
    """Check the STRP v1 pairs and inverse table written by write_expert_profile."""
    require(path.is_file() and not path.is_symlink() and 24 <= path.stat().st_size <= 24 + 8 * N,
            f"missing or invalid profile: {path}")
    data = path.read_bytes()
    magic, version, layers, experts, slots, count = struct.unpack_from("<4s5I", data)
    require((magic, version, layers, experts) == (b"STRP", 1, 40, 256) and 0 < count <= slots <= N,
            "expected a Swift STRP v1 profile (40 layers x 256 experts)")
    require(not learned or count == N, "incomplete learned ranking")
    end = 24 + count * 4
    require(len(data) == end + N * 4 or (not learned and len(data) == end), "invalid STRP length")
    inverse = [-1] * N
    pairs = list(struct.iter_unpack("<HH", data[24:end]))
    for rank, (layer, expert) in enumerate(pairs):
        require(layer < 40 and expert < 256, "out-of-range STRP pair")
        i = layer * 256 + expert
        require(inverse[i] == -1, "duplicate STRP pair")
        inverse[i] = rank
    if len(data) > end:
        require(data[end:] == struct.pack(f"<{N}i", *inverse), "invalid STRP inverse table")
    return pairs


async def protocol(proc, prompts, vocab):
    async def read():
        line = await proc.stdout.readline()
        fields = line.decode().split()
        require(fields and fields[0] not in ("ERR", "FATAL"), "serve failed: " + (line.decode() or "EOF"))
        return fields

    info = {}
    while True:
        fields = await read()
        if fields[0] == "INFO":
            info.update(field.split("=", 1) for field in fields[1:] if "=" in field)
        elif fields[0] == "READY":
            require(int(fields[1]) == 32768 and info["kv"] == "int8" and int(info["experts"]) == N,
                    "wrong serving configuration")
            require(0 < int(info["expert_slots"]) < N, "need partial residency for adaptive heat")
            break

    results = []
    for kind, tokens in prompts:
        proc.stdin.write(f"GEN {MAX_NEW} {tokens}\n".encode())
        await proc.stdin.drain()
        generated = 0
        while True:
            fields = await read()
            if fields[0] in ("RESUME", "PP", "REUSED"):
                continue
            if fields[0] == "T":
                require(len(fields) == 2 and 0 <= int(fields[1]) < vocab, "invalid output token")
                generated += 1
                require(generated <= MAX_NEW, "too many tokens")
                continue
            # generate.cpp: DONE gen prompt pp_ms dec_ms finish accepted offered
            # reused hits lookups ram_blobs file_blobs file_MB read offload ...
            require(fields[0] == "DONE" and len(fields) >= 16 and fields[5] in ("length", "stop"),
                    "incomplete or failed request")
            require(int(fields[1]) == generated and int(fields[2]) == tokens.count(",") + 1,
                    "DONE counts do not match")
            # At most five IDs/window with spec=3 + two suffix rows. Give the
            # 16-window adaptation interval a chance to run before exit.
            require(generated >= 80 and (fields[5] == "stop" or generated == MAX_NEW),
                    "too little decode for adaptive sampling; use a longer continuation")
            pp_ms = float(fields[3])
            dec_ms = float(fields[4])
            require(math.isfinite(pp_ms) and pp_ms >= 0.0 and math.isfinite(dec_ms) and dec_ms >= 0.0,
                    "invalid non-finite or negative DONE timings")
            file_mb = float(fields[13])
            require(int(fields[12]) == 0 and math.isfinite(file_mb) and file_mb == 0.0,
                    "expert spill during collection")
            require(0 <= int(fields[9]) <= int(fields[10]) and int(fields[10]) > 0,
                    "no routing lookups")
            results.append({"set": kind, "generated": generated, "finish": fields[5],
                            "hits": int(fields[9]), "lookups": int(fields[10])})
            break
    proc.stdin.write(b"QUIT\n")
    await proc.stdin.drain()
    # Keep stdin open until QUIT is processed; EOF can cancel an active request.
    while line := await proc.stdout.readline():
        require(not line.startswith((b"ERR", b"FATAL", b"T ", b"DONE")), "unexpected reply after QUIT")
    require(await proc.wait() == 0, "nonzero serve exit")
    return info, results


async def serve(cmd, env, prompts, vocab, log):
    merged_env = {**bench.clean_env(), **env}
    require("STRATA_DRIVE_TEMP" not in merged_env, "0-SSD violation: STRATA_DRIVE_TEMP must remain unset")
    with log.open("xb") as stderr:
        proc = await asyncio.create_subprocess_exec(*cmd, env=merged_env,
                                                    stdin=asyncio.subprocess.PIPE,
                                                    stdout=asyncio.subprocess.PIPE, stderr=stderr)
        try:
            return await asyncio.wait_for(protocol(proc, prompts, vocab), timeout=1800)
        finally:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
            if proc.stdin:
                proc.stdin.close()


def run(a):
    training = [("ja", p) for p in a.train_ja] + [("code", p) for p in a.train_code]
    inputs = training + [("holdout", p) for p in a.holdout]
    files, vocab, draft = bench.validate_assets(a, [p for _, p in inputs])
    stamps = {f: (f.stat().st_size, f.stat().st_mtime_ns) for f in files}
    prior = ranking(a.profile)
    identities, prompts = {}, []
    for kind, path in inputs:
        tokens = ",".join(map(str, bench.read_prompt(path, vocab, MAX_NEW)))
        key = hashlib.sha256(tokens.encode()).hexdigest()
        require(key not in identities, f"duplicate token sequence in training/holdout sets: {path}")
        identities[key] = {"set": kind, "file": str(path)}
        if kind != "holdout":
            prompts.append((kind, tokens))

    vram_mode = getattr(a, "vram_profile", "display")
    vram = (bench.detect_vram() if vram_mode == "auto"
            else {"cap_mib": bench.DISPLAY_CAP_MIB, "reason": "display default"})
    require(vram["cap_mib"] in bench.VALID_CAP_MIBS, f"invalid detected VRAM cap: {vram['cap_mib']}")
    headless = vram["cap_mib"] == bench.HEADLESS_CAP_MIB

    cmd = bench.engine_command(a, a.profile, ["--suffix-draft", 3]) + [
        "--serve", "--adapt-every", "16", "--adapt-swaps", "32", "--expert-profile-save-every", "0"]
    env = bench.arm_env("profile", vram["cap_mib"])[0]
    dest = a.out / "swift.bin"
    common = [arg for k in ASSETS for arg in ("--" + k, str(getattr(a, k)))]
    vram_args = ["--vram-profile", "auto"] if vram_mode == "auto" else []
    comparisons = [[sys.executable, str(Path(bench.__file__).resolve()), *common, "--arm", "profile",
                    *vram_args, "--candidate-profile", str(dest), "--tokens", str(path),
                    "--out", str(a.out / f"ab-{i}")]
                   for i, path in enumerate(a.holdout)]
    report = {"status": "dry-run" if a.dry_run else "candidate only, not benchmarked",
              "profile": "Linux-ROCm10.2-headless" if headless else "Linux-ROCm10.2-display",
              "vram": vram, "env": env,
              "inputs_by_id_sha256": identities, "baseline_sha256": bench.sha(a.profile),
              "draft_tokens": draft, "comparisons": comparisons}
    report["command"] = cmd + ["--expert-profile-save", "<private-temporary-path>"]
    if a.dry_run:
        print(json.dumps(report, indent=2))
        return

    # The engine replaces the path supplied to --expert-profile-save. Only ever
    # give it a fresh private scratch name, even for interrupted runs.
    if headless:
        require(bench.detect_vram() == vram, "headless evidence changed; restart with display cap")
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    log = a.out / "serve.log"
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        scratch = Path(tmp) / "capture.bin"
        before = bench.swap()
        swap_used_before = bench.swap_used_kib()
        info, requests = asyncio.run(serve(cmd + ["--expert-profile-save", str(scratch)],
                                           env, prompts, vocab, log))
        after = bench.swap()
        swap_used_after = bench.swap_used_kib()
        require(before == after, f"swap changed: {before} -> {after}")
        require(swap_used_after <= swap_used_before,
                f"SwapUsed grew: {swap_used_before} KiB -> {swap_used_after} KiB")
        diagnostic = log.read_text(errors="replace")
        require(f"draft head over {draft} tokens " in diagnostic, "draft subset not loaded")
        require(f"strata serve: expert profile saved to {scratch} (exit)" in diagnostic,
                f"missing exit save; check adaptive tier in {log}")
        resident = _SERVE_RESIDENT_RE.findall(diagnostic)
        require(len(resident) == len(prompts) and not any(map(int, resident)), "missing or partial RAM residency")
        reads = _SERVE_READS_RE.findall(diagnostic)
        require(len(reads) == len(prompts) and not any(map(int, reads)), "missing or nonzero expert reads")
        for f, stamp in stamps.items():
            require((f.stat().st_size, f.stat().st_mtime_ns) == stamp, f"input changed: {f}")
        candidate = ranking(scratch, learned=True)
        changes = sum(x != y for x, y in zip(prior, candidate))
        require(changes > 0, "unchanged routing ranks")
        report.update(info=info, requests=requests, changed_prior_ranks=changes,
                      candidate_sha256=bench.sha(scratch), swap_before=before, swap_after=after,
                      swap_used_kib_before=swap_used_before, swap_used_kib_after=swap_used_after,
                      zero_ssd_pass=(before == after and swap_used_before == swap_used_after == 0))
        with (a.out / "capture.json").open("x") as stream:
            json.dump(report, stream, indent=2)
        os.link(scratch, dest)  # atomic publication, refuses any pre-existing target
    print(f"Swift candidate only: {dest}. Run held-out comparisons separately:")
    for argv in comparisons:
        print(shlex.join(argv))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (*ASSETS, "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("train-ja", "train-code", "holdout"):
        parser.add_argument("--" + arg, type=Path, action="append", required=True)
    parser.add_argument("--vram-profile", choices=("display", "auto"), default="display",
                        help="auto: 15872 MiB only with verified iGPU display and headless HIP 0; otherwise 15360")
    parser.add_argument("--dry-run", action="store_true")
    try:
        run(parser.parse_args(argv))
    except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError, struct.error,
            asyncio.TimeoutError) as exc:
        print(f"Swift profile not published: {exc or 'timeout'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
