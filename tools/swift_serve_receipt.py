"""Shared receipt checks for fresh Swift GEN requests, lookup-chain disabled."""
import math
import re

# engine/src/program/generate.cpp emits these positional counters *before*
# the named chunk and expert measurements. Do not accept a partial receipt.
_DONE = re.compile(
    r"DONE (\d+) (\d+) (\d+(?:\.\d+)?) (\d+(?:\.\d+)?) (length|stop) (\d+) (\d+) (\d+) "
    r"(\d+) (\d+) (\d+) (\d+) (\d+(?:\.\d+)?) (\d+) (\d+)"
    r" chunk=(\d+) experts_streamed=(\d+) prefill_expert_bytes=(\d+)"
)
_PAIR = re.compile(r"^strata mtp: fixed pair QKV mode=(\d+) leg=\d+ rows=[1-9]\d*$", re.M)


def check_pair(root, arm, mode):
    err = (root / f"{arm}.err").read_text()
    if mode not in ("0", "1") or set(_PAIR.findall(err)) != {mode}:
        raise ValueError("Missing or conflicting paired QKV execution")


def done_receipt(line, prompt, count, limit, *, draft=None):
    f = _DONE.fullmatch(line)
    if not f:
        raise ValueError("invalid native DONE")
    out, seen, accepted, offered, reused = map(int, (f[1], f[2], f[6], f[7], f[8]))
    if (not 0 < count <= limit or (f[5] == "length" and count != limit)
            or (out, seen, reused, int(f[14])) != (count, prompt, 0, prompt)):
        raise ValueError("short output, different prompt or non-fresh prefix")
    # The first window never drafts. Only the last may commit beyond the cap.
    if accepted > offered or (draft is not None and offered > (count - 1) * (draft - 1)):
        raise ValueError("inconsistent speculative counts")
    if int(f[9]) > int(f[10]):
        raise ValueError("expert hits exceed lookups")
    prefill, decode = float(f[3]), float(f[4])
    if not all(math.isfinite(n) and n > 0 for n in (prefill, decode)):
        raise ValueError("bad native timings")
    if int(f[12]) or int(f[18]) or float(f[13]):
        raise ValueError("expert file reads during replay")
    return dict(prefill_ms=prefill, decode_ms=decode, accepted=accepted, offered=offered,
                expert_blobs_copied=int(f[17]), finish=f[5])


def responses(root, arm, lengths, *, context, limit, width, draft):
    """Yield only complete, ordered fresh responses from a non-batched server."""
    if not lengths or not all(0 < n <= context - limit for n in lengths):
        raise ValueError("invalid input lengths")
    config = dict(context=str(context), kv="int8", expert_slots="7400",
                  spec=str(width), mtp_max=str(draft), lookup="0")
    configured = ready = active = False
    done = 0
    ids = []
    for line in (root / f"{arm}.out").read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        tag = fields[0]
        if line.startswith("ERR"):
            raise ValueError(line)
        if tag == "INFO":
            pairs = [item.split("=", 1) for item in fields[1:] if "=" in item]
            info = dict(pairs)
            if configured or len(info) != len(pairs) or any(info.get(k) != v for k, v in config.items()):
                raise ValueError(f"unexpected Swift configuration: {line}")
            configured = True
        elif tag == "READY":
            if not configured or ready or fields[1:2] != [str(context)]:
                raise ValueError("unexpected READY")
            ready = True
        elif tag == "REUSED":
            if not ready or active or done >= len(lengths) or fields != ["REUSED", "0"]:
                raise ValueError("missing fresh request")
            active = True
        elif tag == "T":
            if not active or len(ids) >= limit or len(fields) != 2 or not fields[1].isdecimal():
                raise ValueError("unexpected token record")
            token = int(fields[1])
            if token >= 248320:
                raise ValueError("non-Swift token")
            ids.append(token)
        elif tag == "DONE":
            if not active:
                raise ValueError("unexpected DONE")
            yield ids, done_receipt(line, lengths[done], len(ids), limit, draft=draft)
            active, ids = False, []
            done += 1
    if active or done != len(lengths):
        raise ValueError("incomplete replay")
