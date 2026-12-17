#!/usr/bin/env python3
"""Check saved native Swift T=1 transcripts: solo HIP vs CUDA prefix + HIP tail.

Supply one fresh request per process start, capturing engine stdout and stderr as
one ordered transcript. If the worker was captured separately, give its log
with --worker-log (do not also concatenate it into --mixed-log). Use identical
model files, prompt IDs, budget, context, greedy sampling and no printed-token
forcing. This is a read-only consistency check, not hardware attestation, an
independent benchmark harness, or a VRAM / swap / speedup qualification.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

VOCAB = 248320
EOS = {248044, 248046}
N_LAYERS = 40
PREFILL_ROW = 4 * 4 * 2048
VERIFY_ROW = 4 * (4 * 2048 + 2048 + 4)
WINDOW_ROWS = 8
PAGE = 4096
MIB = 1024 * 1024
COMMIT = "strata mixed split: committed serial Swift T=1 front + tail"
HOST_READY = "strata serve: mixed split: the front stage is ready"
ROUTE = "strata mixed split: role="
MAPPING = "strata serve: mixed split: shared hand-off memory "
START = "strata serve: mixed split: front stage started "
FRONT_READY = "strata serve: front stage: layers "
FAULT = re.compile(
    r"^\s*(?:ERR(?:\s|$)|BDONE\s|YIELDED\s)|"
    r"non[- ]?finite logits|two local stages on one GPU|"
    r"strata (?:serve|generate): layer split:|"
    r"strata .*?(?:mixed split|front stage).*?(?:fallback|falling back|timed out|timeout|not ready|"
    r"did not|failed|abort|the link ended:)|"
    r"strata (?:mtp|dflash2|follow):", re.I | re.M)
HIP = re.compile(r"strata generate: GPU 0: (?:AMD )?Radeon RX 7800 XT \(gfx1101(?::[a-z0-9_]+[+-])*\)", re.I)
CUDA = re.compile(r"strata generate: GPU 0: (?:NVIDIA )?GeForce RTX 3060, compute capability 8\.6", re.I)
TOKEN_TEXT = re.compile(r"[0-9]+(?:(?:\s*,\s*|\s+)[0-9]+)*")


class ReceiptError(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise ReceiptError(reason)


def rows(text, prefix):
    return [line for line in text.splitlines() if line.startswith(prefix)]


def only(text, prefix):
    got = rows(text, prefix)
    need(len(got) == 1, f"need exactly one {prefix.strip()} receipt")
    return got[0]


def layout(chunk):
    def pages(size):
        return (size + PAGE - 1) // PAGE * PAGE
    physical = 2 * (pages(VERIFY_ROW * WINDOW_ROWS) + PAGE + pages(PREFILL_ROW * chunk))
    return dict(prefill_row_bytes=PREFILL_ROW, verify_row_bytes=VERIFY_ROW, physical_pinned_bytes=physical,
                pinned_bytes_per_process=physical, pools_vram=False)


def pack(text, total):
    entries = rows(text, "strata generate: native pack: ")
    paths = [re.fullmatch(r"strata generate: native pack: (.+) experts \(largest blob [0-9.]+ MB\), .+", line)
             for line in entries]
    need(len(entries) == total and all(paths) and len({p[1] for p in paths}) == 1,
         "missing or mismatched native pack path")
    return paths[0][1]


def gpu_rows(text):
    # Ignore other stock 'GPU ...' resource notices (e.g. memory right now).
    return re.findall(r"^strata generate: GPU \d+: [^\r\n]+", text, re.M)


def info(text, context, chunk, *, count):
    found = rows(text, "INFO ")
    need(len(found) in count, "wrong number of native INFO records")
    for line in found:
        kvs = [token.partition("=")[::2] for token in line[5:].split() if "=" in token]
        keys = dict(kvs)
        need(len(keys) == len(kvs) and keys.get("context") == str(context) and keys.get("kv") == "int8"
             and keys.get("kv_resident") == "0" and keys.get("prefill_cap") == str(chunk)
             and keys.get("experts") == "10240" and keys.get("mtp_max") == "1" and keys.get("lookup") == "0"
             and "batch_slots" not in keys, "INFO contradicts the native, nonpaged INT8 T1 control")


def request(text, prompt, count, context, chunk):
    ready = only(text, "READY ")
    need(re.fullmatch(rf"READY {context}(?: [^\r\n]+)?", ready) is not None, "READY context mismatch")
    line = only(text, "DONE ")
    need(text.index(ready) < text.index(line), "DONE preceded READY")
    m = re.fullmatch(
        r"DONE (\d+) (\d+) ([0-9]{1,14}\.[0-9]) ([0-9]{1,14}\.[0-9]) length "
        r"0 0 0 (\d+) (\d+) (\d+) 0 0(?:\.0+)? (\d+) (\d+) "
        r"chunk=(\d+) experts_streamed=(\d+) prefill_expert_bytes=0", line)
    need(m is not None, "DONE lacks a complete untruncated, fresh, zero-expert-file-read T1 budget")
    values = list(map(int, (m[1], m[2], *m.groups()[4:])))
    generated, actual_prompt, hits, lookups, ram_blobs, read, offloaded, req_chunk, streamed = values
    p_ms, d_ms = float(m[3]), float(m[4])
    need(generated == count and actual_prompt == read == prompt and hits <= lookups
         and 0 < p_ms < math.inf and 0 < d_ms < math.inf and math.isfinite(p_ms + d_ms)
         and req_chunk == min(prompt - 1, chunk),
         "DONE disagrees with the full request, fresh prompt length, chunk, or timing")
    return dict(prompt_tokens=prompt, generated_tokens=generated, prompt_ms=p_ms, decode_ms=d_ms,
                decode_tok_s=generated * 1000 / d_ms, prompt_chunk=req_chunk,
                ram_expert_blobs=ram_blobs, offloaded=offloaded, prefill_experts_streamed=streamed)


def stdout_ids(text, count):
    found = re.findall(r"^T (.*)$", text, re.M)
    if not found:
        return None
    need(all(re.fullmatch(r"[0-9]+", x) for x in found), "malformed emitted token ID")
    start, end = text.index("READY "), text.index("DONE ")
    need(not rows(text[:start], "T ") and not rows(text[end:], "T "), "emitted tokens outside the request")
    ids = list(map(int, found))
    check_ids(ids, count, output=True)
    return ids


def check_ids(ids, count, *, output):
    need(len(ids) == count and all(type(x) is int and 0 <= x < VOCAB and (not output or x not in EOS) for x in ids),
         "missing or invalid Swift token IDs")


def compare_ids(a, b, count, *, output, observed=(None, None)):
    need((a is None) == (b is None), "both arms need ID files, or neither")
    if a is not None:
        check_ids(a, count, output=output)
        check_ids(b, count, output=output)
        for given, actual in zip((a, b), observed):
            need(actual is None or given == actual, "ID file disagrees with emitted tokens")
    else:
        a, b = observed
    if a is None or b is None:
        return None
    need(a == b, f"{'output' if output else 'prompt'} IDs differ")
    return hashlib.sha256(struct.pack(f"<{len(a)}I", *a)).hexdigest()


def inspect(control, mixed, worker=None, *, cut, chunk, context, prompt_tokens, max_new,
            control_ids=None, mixed_ids=None, control_prompt=None, mixed_prompt=None):
    need(2 <= cut < N_LAYERS and 128 <= chunk <= 8192 and 2 <= prompt_tokens and 2 <= max_new
         and prompt_tokens + max_new <= context <= 1048576, "invalid Swift cut, chunk, context or request budget")
    both = mixed if worker is None else mixed + "\n" + worker
    need(not any(FAULT.search(log) for log in (control, both)), "failure, local fallback, drafting or batch evidence")
    need(not rows(control, ROUTE) and not rows(control, START) and COMMIT not in control
         and not rows(control, MAPPING) and not rows(control, FRONT_READY), "solo control contains a split")
    solo_gpu = gpu_rows(control)
    paired_gpus = gpu_rows(both)
    need(len(solo_gpu) == 1 and HIP.fullmatch(solo_gpu[0]) and len(paired_gpus) == 2
         and solo_gpu[0] in paired_gpus and sum(bool(CUDA.fullmatch(x)) for x in paired_gpus) == 1,
         "need the same RX 7800 XT host and exactly one RTX 3060 front GPU")
    need(pack(control, 1) == pack(both, 2), "control and split used different native pack paths")
    expected_tail = f"{ROUTE}hip-tail arch=gfx1101 layers=[{cut},40) chunk={chunk} context={context}"
    expected_front = f"{ROUTE}cuda-prefix arch=sm_86 layers=[0,{cut}) chunk={chunk} context={context}"
    need(sorted(rows(both, ROUTE)) == sorted((expected_tail, expected_front)), "wrong role, layers, chunk or context")
    need(expected_tail in mixed and (worker is None or expected_front in worker),
         "startup receipts associated with the wrong process")
    if worker is not None:
        need(gpu_rows(mixed) == solo_gpu and gpu_rows(worker) == [x for x in paired_gpus if CUDA.fullmatch(x)]
             and not any(rows(worker, p) for p in (START, HOST_READY, "READY ", "DONE ", "T ")),
             "worker log contains host activity or wrong device")
    start = only(mixed, START)
    need(re.fullmatch(re.escape(START) + rf"\(PID [1-9][0-9]*, .+\): layers 0-{cut-1} there, {cut}-\.\.\. here", start),
         "reported front process/cut differs from the plan")
    need(only(both, FRONT_READY) == f"{FRONT_READY}0-{cut-1} ready, serving the link",
         "no matching front runner ready receipt")
    ready = only(mixed, "READY ")
    done = only(mixed, "DONE ")
    ready_pos = mixed.index(ready)
    commit = only(mixed, COMMIT)
    need(commit == COMMIT and mixed.index(start) < ready_pos
         and mixed.index(only(mixed, HOST_READY)) < ready_pos < mixed.index(commit) < mixed.index(done),
         "serial commit not witnessed in the measured request")
    contract = layout(chunk)
    fields = [re.fullmatch(re.escape(MAPPING) +
              rf"([0-9]+\.[0-9]) MiB \({WINDOW_ROWS} window rows, {chunk} prompt rows\), "
              r"(the front stage has it|attached)", row) for row in rows(both, MAPPING)]
    need(len(fields) == 2 and all(fields) and {m[2] for m in fields} == {"the front stage has it", "attached"}
         and all(abs(float(m[1]) - contract["physical_pinned_bytes"] / MIB) <= .050000001 for m in fields)
         and all(m[0] in mixed if m[2] != "attached" else m[0] in (worker if worker is not None else mixed)
                 for m in fields), "shared handoff layout did not match both process registrations")
    info(control, context, chunk, count=(1,))
    info(both, context, chunk, count=(1, 2))
    baseline = request(control, prompt_tokens, max_new, context, chunk)
    candidate = request(mixed, prompt_tokens, max_new, context, chunk)
    prompt_sha = compare_ids(control_prompt, mixed_prompt, prompt_tokens, output=False)
    output_sha = compare_ids(control_ids, mixed_ids, max_new, output=True,
                             observed=(stdout_ids(control, max_new), stdout_ids(mixed, max_new)))
    comparison = None
    if prompt_sha and output_sha:
        comparison = dict(
            prompt_latency_ratio=candidate["prompt_ms"] / baseline["prompt_ms"],
            decode_latency_ratio=candidate["decode_ms"] / baseline["decode_ms"],
            reported_prompt_plus_decode_ratio=(candidate["prompt_ms"] + candidate["decode_ms"]) /
                                              (baseline["prompt_ms"] + baseline["decode_ms"]))
    return dict(status="route checked; not physical qualification", cut=cut, chunk=chunk, context=context,
                control=baseline, mixed=candidate, layout=contract,
                prompt_ids_sha256=prompt_sha, output_ids_sha256=output_sha, comparison=comparison,
                note="One engine-reported pair, not TTFT or end-to-end time. Logs do not attest hardware, "
                     "model bytes, actual swap/VRAM capacity, quality on other prompts, or repeatable gains.")


def load_ids(path):
    if path is None:
        return None
    text = path.read_text(encoding="utf-8").strip()
    need(TOKEN_TEXT.fullmatch(text) is not None, f"invalid token ID file: {path}")
    return list(map(int, re.findall(r"[0-9]+", text)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("control-log", "mixed-log"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("worker-log", "control-ids", "mixed-ids", "control-prompt", "mixed-prompt"):
        p.add_argument("--" + name, type=Path)
    for name in ("cut", "chunk", "context", "prompt-tokens", "max-new"):
        p.add_argument("--" + name, type=int, required=True)
    a = p.parse_args(argv)
    try:
        def read_log(path):
            return path.read_text(encoding="utf-8", errors="replace") if path else None

        result = inspect(read_log(a.control_log), read_log(a.mixed_log), read_log(a.worker_log),
                         cut=a.cut, chunk=a.chunk, context=a.context, prompt_tokens=a.prompt_tokens, max_new=a.max_new,
                         control_ids=load_ids(a.control_ids), mixed_ids=load_ids(a.mixed_ids),
                         control_prompt=load_ids(a.control_prompt), mixed_prompt=load_ids(a.mixed_prompt))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError) as e:
        print(f"Swift mixed receipts blocked: {e}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
