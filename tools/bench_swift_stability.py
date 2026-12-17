#!/usr/bin/env python3
"""Private native Swift engine soak: known-answer parity and sampled stability, not a speed certification."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import closing
import json
import math
import os
from pathlib import Path
import re
import selectors
import statistics
import struct
import subprocess
import sys
import time

if __package__:
    from .swift_serve_receipt import done_receipt
    from . import bench_swift_q4lite as bench
    from . import swift_vram_profile as vram_profile
else:
    from swift_serve_receipt import done_receipt
    import bench_swift_q4lite as bench
    import swift_vram_profile as vram_profile

DAY = 24 * 3600
SAMPLE_ROWS = 4
DEVICE = re.compile(r"card[0-9]+")
_TOKEN_LINE_RE = re.compile(r"T (\d+)")
_WRITE_BYTES_RE = re.compile(r"^write_bytes: (\d+)$", re.M)
_VMRSS_RE = re.compile(r"^VmRSS:\s+(\d+) kB$", re.M)
_DRAFTER_RE = re.compile(r"^strata mtp:|^strata generate: DFlash2 drafter on", re.M)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.parent / f".{path.name}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
CASE_LIMITS = {"ja": (2, 2048, 256), "code": (2, 2048, 256), "prefill_8k": (8192, 8192, 256),
               "long": (32768, 1040376, 8192)}
NONFINITE = re.compile(r"^strata (?:serve|verify):.*(?:non-finite logits|NaN/Inf)", re.I)


def done_metrics(line, prompt, count):
    # --spec 3 plus suffix lookup is raised to width 5 by generate.cpp;
    # a pure T=1 run separately checks that no proposals were offered.
    stats = done_receipt(line, prompt, count, count, draft=5)
    bench.require(stats.pop("finish") == "length", "early finish")
    return stats


class Engine:
    """Bound input and output even if a private child stops reading mid-prompt."""
    def __init__(self, argv, env, timeout):
        self.argv, self.env, self.timeout = argv, env, timeout
        self.tail = deque(maxlen=16)
        self.startup = []
        self.buf = bytearray()

    def __enter__(self):
        self.proc = subprocess.Popen(self.argv, env=self.env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
        try:
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
        except BaseException:
            # __exit__ is not called when __enter__ raises.
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()

    def records(self, payload=b"", *, eof=False, on_tick=None):
        now = time.monotonic()
        end, poll = now + self.timeout, now + 5
        pos = 0
        with selectors.DefaultSelector() as sel:
            sel.register(self.proc.stdout, selectors.EVENT_READ)
            if payload:
                sel.register(self.proc.stdin, selectors.EVENT_WRITE)
            while True:
                now = time.monotonic()
                bench.require(now < end, "native request deadline")
                if on_tick and now >= poll:
                    on_tick()
                    poll = now + 5
                nl = self.buf.find(b"\n")
                if nl >= 0:
                    bench.require(nl < 65536, "overlong native record")
                    line = self.buf[:nl].decode("utf-8", errors="replace").rstrip("\r")
                    del self.buf[:nl + 1]
                    bench.require(not line.startswith("ERR") and not NONFINITE.search(line),
                                  f"native diagnostic failure: {line[:300]}")
                    if not eof and pos != len(payload):
                        bench.require(not line.startswith(("T ", "DONE ", "PP ", "REUSED ")),
                                      "native response before full prompt write")
                    if not line.startswith(("T ", "PP ")):
                        self.tail.append(line[:300])
                    yield line
                    continue
                bench.require(len(self.buf) < 65536, "overlong native record")
                deadline = min(end, poll) if on_tick else end
                for key, _ in sel.select(max(0, deadline - time.monotonic())):
                    if key.fileobj is self.proc.stdin:
                        try:
                            pos += os.write(key.fd, payload[pos:pos + 32768])
                        except BlockingIOError:
                            continue
                        if pos == len(payload):
                            sel.unregister(key.fd)
                    else:
                        try:
                            data = os.read(key.fd, 32768)
                        except BlockingIOError:
                            continue
                        if not data:
                            bench.require(eof and not self.buf and pos == len(payload),
                                          "unexpected native EOF")
                            return
                        self.buf.extend(data)

    def ready(self, context):
        with closing(self.records()) as records:
            for line in records:
                if line.startswith("READY "):
                    bench.require(re.fullmatch(rf"READY {context}(?: [\w-]+)*(?: idwirecap1=[1-9]\d*)?", line),
                                  "unexpected native READY capacity")
                    return
                bench.require(not line.startswith(("T ", "DONE ", "PP ", "REUSED ")), "native response before READY")
                if line.startswith(("strata generate: expert cache ", "strata generate: pre-filled ",
                                    "strata generate: resident RAM mode: ", "strata generate: GPU ",
                                    "strata generate: PLE on, ", "strata generate: native pack: ",
                                    "strata mtp:", "strata generate: DFlash2 drafter on")):
                    bench.require(len(self.startup) < 128, "too many startup diagnostics")
                    self.startup.append(line[:4096])

    def generate(self, payload, prompt, expected, on_tick=None):
        wire = f"GEN {len(expected)} temperature=0 ".encode("ascii") + payload + b"\n"
        i = 0
        reused_seen = False
        with closing(self.records(wire, on_tick=on_tick)) as records:
            for line in records:
                if line.startswith("REUSED"):
                    bench.require(not reused_seen and not i and line == "REUSED 0", "non-fresh request")
                    reused_seen = True
                elif line == "T" or line.startswith("T "):
                    m = _TOKEN_LINE_RE.fullmatch(line)
                    bench.require(m and i < len(expected) and int(m[1]) == expected[i],
                                  f"token mismatch at committed index {i}")
                    i += 1
                elif line.startswith("DONE "):
                    bench.require(i == len(expected), "missing committed IDs")
                    return done_metrics(line, prompt, i)
                else:
                    bench.require(not line.startswith("READY "), "native engine became READY during request")

    def finish(self):
        for line in self.records(b"QUIT\n", eof=True):
            bench.require(not line.startswith(("T ", "DONE ", "PP ", "REUSED ", "READY ")),
                          "late native response after final DONE")
        bench.require(self.proc.wait(timeout=3) == 0, "native engine failed to shut down cleanly")


def steady(rows, rss_growth, vram_growth, allowed_drop):
    if len(rows) < 2 * SAMPLE_ROWS:
        return None
    early, late = rows[:SAMPLE_ROWS], rows[-SAMPLE_ROWS:]
    reasons = []
    for key, margin in (("rss_kib", rss_growth), ("vram_b", vram_growth)):
        if max(row[key] for row in late) - max(row[key] for row in early) > margin:
            reasons.append(key.split("_")[0])
    for name in early[0]["cases"]:
        for key in ("prefill_ms", "decode_ms"):
            a, b = (statistics.median(row["cases"][name][key] for row in group) for group in (early, late))
            if (not math.isfinite(a) or not math.isfinite(b) or a <= 0 or b <= 0
                    or (a / b) < (1.0 - allowed_drop)):
                reasons.append(f"{name}.{key}")
    return reasons


def physical_device(card):
    bench.require(DEVICE.fullmatch(card), "--card must name a local DRM card")
    dev = (Path("/sys/class/drm") / card / "device").resolve(strict=True)
    bench.require(Path("/dev/kfd").exists() and vram_profile.hip_zero() == dev.name.lower(),
                  "HIP device 0 is not the requested local RX 7800 XT")
    hw = [p for p in (dev / "hwmon").glob("hwmon*") if (p / "name").read_text().strip() == "amdgpu"]
    bench.require(len(hw) == 1, "missing unambiguous amdgpu sensors")
    power = next((hw[0] / f for f in ("power1_average", "power1_input") if (hw[0] / f).is_file()), None)
    bench.require(power is not None and (hw[0] / "temp1_input").is_file(), "missing RX 7800 XT power/temperature sensors")
    return dev, hw[0] / "temp1_input", power


def write_bytes(pid):
    m = _WRITE_BYTES_RE.search(Path(f"/proc/{pid}/io").read_text(encoding="utf-8"))
    bench.require(m, "missing native write_bytes counter")
    return int(m[1])


def sample(pid, sensors, baseline_swap, baseline_writes):
    rss = _VMRSS_RE.search(Path(f"/proc/{pid}/status").read_text(encoding="utf-8"))
    bench.require(rss and bench.swap()[:2] == baseline_swap and bench.swap_used_kib() == 0,
                  "missing RSS or system swap used during soak")
    bench.require(write_bytes(pid) == baseline_writes, "native process wrote to storage during soak")
    dev, therm, power = sensors
    v, t, p = (int(path.read_text()) for path in (dev / "mem_info_vram_used", therm, power))
    bench.require(int(rss[1]) > 0 and v > 0 and t > 0 and p >= 0, "missing physical sample")
    return {"rss_kib": int(rss[1]), "vram_b": v, "temp_milli_c": t, "board_power_uw": p}


def prepare(a):
    files = json.loads(a.workload.read_text())
    bench.require(isinstance(files, dict) and set(files) == set(CASE_LIMITS), "expected ja/code/prefill_8k/long cases")
    prompts, expected = {}, {}
    for name in CASE_LIMITS:
        record = files[name]
        bench.require(isinstance(record, dict) and set(record) == {"prompt", "expected"}, f"invalid case {name}")
        prompts[name], expected[name] = (a.workload.parent / record[k] for k in ("prompt", "expected"))
    a.binary = a.binary.resolve()
    stamps, vocab, draft, hashes = bench.validate_assets(a, [a.workload, *prompts.values(), *expected.values()],
                                                        bench.PLAIN_SPEC)
    bench.require(vocab == 248320 and draft == 95324, "expected Swift Qwen4 vocabulary")
    cases = {}
    for name, (lo, hi, out) in CASE_LIMITS.items():
        # Serve reserves eight cells (unlike non-service context-at-cap).
        ids = bench.read_prompt(prompts[name], vocab, out, a.max_context - 8)
        target = bench.read_prompt(expected[name], vocab, 2, out + 2)
        bench.require(lo <= len(ids) <= hi and len(target) == out, f"wrong prompt/output length: {name}")
        bench.require(not {248044, 248046}.intersection(target), f"EOS found in continuation reference: {name}")
        cases[name] = (",".join(map(str, ids)).encode("ascii"), len(ids), target)
    bench.require(len({v[0] for v in cases.values()}) == len(cases), "duplicate prompt IDs")
    cmd = bench.engine_command(a, a.profile, [
        "--suffix-draft", 0 if a.mode == "plain" else 3, "--lookup-max-t", 0, "--lookup-chain", 0, "--adapt-every", 0,
        "--adapt-swaps", 0, "--no-prefill-borrow", "--prompt-cache", 0, "--conversation-cache-mib", 0,
        "--conversation-cache-slots", 0, "--conversation-spill-mib", 0, "--serve", "--stop-eos",
        *(["--mtp-max-t", 1] if a.mode == "plain" else []),
    ], spec=5 if a.mode == "plain" else 3, plain=a.mode == "plain")
    return stamps, cases, cmd, hashes


def run(a):
    stamps, cases, cmd, hashes = prepare(a)
    cap = vram_profile.detect()["cap_mib"] if a.vram_profile == "auto" and a.run else vram_profile.DISPLAY_CAP_MIB
    # STRATA_STRICT_ZERO_SSD rejects DirectFile entirely; this controlled
    # route allows deliberate Q8 PLE reads but independently rejects expert
    # file reads, any accounted engine storage writes and system swap.
    env = bench.arm_env(bench.PLAIN_SPEC, cap)[0]
    plan = {"scope": "native Swift fresh-text soak; sampled resources, not target certification",
            "mode": a.mode, "min_seconds": a.seconds, "hardware_target_certified": False, "command": cmd,
            "inputs_sha256": {str(p): v for p, v in hashes.items()}, "env": env,
            "limits": {"rss_growth_mib": a.rss_growth_mib, "vram_growth_mib": a.vram_growth_mib,
                       "rate_drop": a.rate_drop}, "token_counts": {k: [v[1], len(v[2])] for k, v in cases.items()}}
    if not a.run:
        return {**plan, "status": "dry-run", "note": "No launch; auto VRAM selection is evaluated only live."}
    sensors = physical_device(a.card)
    baseline_swap = bench.swap()[:2]
    bench.require(bench.swap_used_kib() == 0, "system swap already in use")
    a.out.mkdir(mode=0o700, parents=False, exist_ok=False)
    _atomic_write_text(a.out / "plan.json", json.dumps(plan, indent=2, allow_nan=False) + "\n")
    k, early, late = 0, [], deque(maxlen=SAMPLE_ROWS)
    regressions = set()
    peak_rss = peak_vram = peak_temp = peak_power = 0
    with (a.out / "cycles.jsonl").open("w", encoding="utf-8", buffering=1) as journal:
        with Engine(cmd, {**bench.clean_env(), **env}, a.timeout) as e:
            try:
                e.ready(a.max_context)
                startup = "\n".join(e.startup)
                gpu = bench.counter(startup, r"strata generate: GPU (0: (?:AMD )?Radeon RX 7800 XT "
                                               r"\(gfx1101(?::[a-z0-9_]+[+-])*\))$")
                placement = bench.expert_placement(startup, a.expert_cache_slots)
                pack = bench.counter(startup, r"strata generate: native pack: (.*) experts \(largest blob ")
                ple = bench.counter(startup, r"strata generate: PLE on, table [1-9]\d* rows of (.+)$")
                bench.require(pack == str(a.pack) and ple == str(a.ple), "wrong runtime Swift expert pack or PLE table")
                if a.mode == "plain":
                    bench.require(not _DRAFTER_RE.search(startup),
                                  "plain engine unexpectedly loaded a drafter")
                else:
                    bench.require("draft head over 95324 tokens " in startup, "missing Swift draft vocabulary evidence")
                plan.update(gpu=gpu, pci=sensors[0].name, placement=placement, cap_mib=cap)
                baseline_writes = write_bytes(e.proc.pid)
                start = time.monotonic()
                while time.monotonic() - start < a.seconds or k < 1 + 2 * SAMPLE_ROWS:
                    reads = {}
                    latest = {}

                    def poll():
                        point = sample(e.proc.pid, sensors, baseline_swap, baseline_writes)
                        bench.require(point["vram_b"] <= cap * 2**20, "selected GPU exceeded the VRAM profile")
                        for key, x in point.items():
                            latest[key] = max(latest.get(key, 0), x)

                    for name, (body, n, expected) in cases.items():
                        bench.require(all(bench.input_stamp(p) == t for p, t in stamps.items()),
                                      "soak inputs changed")
                        reads[name] = e.generate(body, n, expected, on_tick=poll)
                        poll()
                        bench.require(a.mode != "plain" or reads[name]["offered"] == 0, "plain engine offered drafts")
                    peak_rss = max(peak_rss, latest["rss_kib"])
                    peak_vram = max(peak_vram, latest["vram_b"])
                    peak_temp = max(peak_temp, latest["temp_milli_c"])
                    peak_power = max(peak_power, latest["board_power_uw"])
                    row = {"index": k, "elapsed_s": time.monotonic() - start, "cases": reads, **latest}
                    journal.write(json.dumps(row, allow_nan=False) + "\n")
                    if k:
                        if len(early) < SAMPLE_ROWS:
                            early.append(row)
                        else:
                            late.append(row)
                            screen = steady(early + list(late), a.rss_growth_mib * 1024,
                                            a.vram_growth_mib * 2**20, a.rate_drop)
                            regressions.update(screen or [])
                    k += 1
                bench.require(all(bench.input_stamp(p) == t for p, t in stamps.items()),
                              "soak inputs changed")
                elapsed = time.monotonic() - start
                bench.require(a.mode != "spec" or all(
                    any(row["cases"][name]["offered"] > 0 for row in early) and
                    any(row["cases"][name]["offered"] > 0 for row in late) for name in cases),
                    "no speculative proposals witnessed in both comparison windows")
                e.finish()
                bench.require(bench.swap()[:2] == baseline_swap and bench.swap_used_kib() == 0,
                              "system swap changed during shutdown")
            except Exception:
                (a.out / "diagnostics-tail.txt").write_text("\n".join(e.tail) + "\n", encoding="utf-8")
                raise
    reasons = sorted(regressions)
    result = {**plan, "status": "sampled stability passed" if reasons == [] else "stability regression",
              "observed_seconds": elapsed, "completed_cycles": k, "failures": reasons,
              "peaks": {"rss_kib": peak_rss, "vram_b": peak_vram, "temp_milli_c": peak_temp,
                        "board_power_uw": peak_power}}
    _atomic_write_text(a.out / "report.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "native", "pack", "ple", "mtp", "vocab", "profile", "workload", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--card", required=True)
    p.add_argument("--mode", choices=("plain", "spec"), required=True)
    p.add_argument("--expert-cache-slots", required=True, type=int)
    p.add_argument("--max-context", type=int, default=40968)
    p.add_argument("--vram-profile", choices=("auto", "display"), default="display")
    p.add_argument("--seconds", type=int, default=DAY)
    p.add_argument("--timeout", type=int, default=7200)
    p.add_argument("--rss-growth-mib", type=int, default=64)
    p.add_argument("--vram-growth-mib", type=int, default=64)
    p.add_argument("--rate-drop", type=float, default=.05)
    p.add_argument("--run", action="store_true", help="run the private engine on the local RX 7800 XT")
    a = p.parse_args(argv)
    if not (a.seconds >= DAY and a.timeout > 0 and 40968 <= a.max_context <= 1048576
            and 40 <= a.expert_cache_slots <= 10240 and a.expert_cache_slots % 40 == 0
            and min(a.rss_growth_mib, a.vram_growth_mib) >= 0 and 0 <= a.rate_drop < 1
            and DEVICE.fullmatch(a.card)):
        p.error("invalid profile, context, matched expert slots, duration or drift limits")
    try:
        r = run(a)
        print(json.dumps(r, indent=2, allow_nan=False))
        return 0 if r["status"] != "stability regression" else 1
    except (OSError, ValueError, IndexError, TypeError, KeyError, struct.error, subprocess.SubprocessError) as e:
        print(f"stability run incomplete: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
