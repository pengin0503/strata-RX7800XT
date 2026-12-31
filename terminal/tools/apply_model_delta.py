"""Apply a v0.2.48 block or tensor delta to a new path, with independent URL and SHA pins.

No automatic update, source mutation, fallback download, or catalog/model-name gate.
Without --apply, validates the plan and reports expected transfer without network I/O.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from local_delta import http_range


def integer(obj, name, minimum=0):
    value = obj[name]
    if type(value) != int or value < minimum:
        raise ValueError(f"invalid delta field: {name}")
    return value


def runs(man, src_size):
    """Yield (target offset, length, source offset or None) in target order."""
    total = integer(man, "total", 1)
    if man.get("format") == 2:
        if integer(man, "src_total") != src_size:
            raise ValueError("source length does not match manifest")
        pos = 0
        for row in man["runs"]:
            dst, n, src = integer(row, "dst"), integer(row, "len", 1), row["src"]
            if dst != pos or n > total - dst:
                raise ValueError("delta runs leave a gap, overlap, or exceed the target")
            if src is not None and (type(src) != int or src < 0 or src + n > src_size):
                raise ValueError("delta refers outside source")
            yield dst, n, src
            pos += n
        if pos != total:
            raise ValueError("incomplete target")
    elif man.get("format") == 1:
        p, s = integer(man, "piece", 1), integer(man, "sub", 1)
        count = (total + p - 1) // p
        if total != src_size or p % s or len(man["piece_from"]) != count or len(man["piece_to"]) != count:
            raise ValueError("inconsistent block delta")
        for i, (old, new) in enumerate(zip(man["piece_from"], man["piece_to"])):
            off = i * p
            length = min(p, total - off)
            if old == new:
                yield off, length, off
                continue
            entry = man["sub_hashes"][str(i)]
            subs = (length + s - 1) // s
            if len(entry["from"]) != subs or len(entry["to"]) != subs:
                raise ValueError("incomplete sub-block map")
            for j, (a, b) in enumerate(zip(entry["from"], entry["to"])):
                dst = off + j * s
                yield dst, min(s, total - dst, off + length - dst), dst if a == b else None
    else:
        raise ValueError("unknown delta format")


def apply_manifest(man, source, output, url, sha, *, apply=False, fetch=None):
    sha = sha.lower()
    if not re.fullmatch("[a-f0-9]{64}", sha) or sha != man.get("to_sha256", "").lower() or url != man.get("url"):
        raise ValueError("supply the expected URL and SHA-256 from an independently trusted release")
    size = source.stat().st_size
    transfer = sum(n for _, n, src in runs(man, size) if src is None)
    if not apply:
        return transfer
    if output is None or output.exists():
        raise ValueError("supply a new output path (the source is never overwritten)")
    total = man["total"]
    fetch = fetch or http_range(url, None, total)
    digest = hashlib.sha256()
    fd, name = tempfile.mkstemp(dir=output.parent, prefix=".strata-model-delta-")
    temp_path = Path(name)
    try:
        with os.fdopen(fd, "wb") as out, open(source, "rb") as old:
            if man.get("from_sha256"):
                actual = hashlib.file_digest(old, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else None
                if actual is None:  # Python 3.10
                    source_hash = hashlib.sha256()
                    for block in iter(lambda: old.read(1 << 20), b""):
                        source_hash.update(block)
                    actual = source_hash.hexdigest()
                if actual != man["from_sha256"].lower():
                    raise ValueError("source does not match the expected old revision")
            for dst, n, src in runs(man, size):
                if src is not None:
                    old.seek(src)
                while n:
                    take = min(n, 1 << 20)
                    data = old.read(take) if src is not None else fetch(dst, dst + take)
                    if len(data) != take:
                        raise OSError("short delta input")
                    out.write(data)
                    digest.update(data)
                    dst += take
                    n -= take
            if out.tell() != total or digest.hexdigest() != sha:
                raise ValueError("assembled model did not match target pin; nothing published")
            out.flush()
            os.fsync(out.fileno())
        os.link(temp_path, output)  # atomic publication, no clobber even on an output creation race
    finally:
        temp_path.unlink(missing_ok=True)
    return transfer


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--url", required=True, help="expected release URL; do not trust a URL just because the manifest supplies it")
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--apply", action="store_true", help="write a new model file (default: local plan only)")
    a = p.parse_args(argv)
    try:
        man = json.loads(a.manifest.read_text(encoding="utf-8"))
        n = apply_manifest(man, a.source, a.out, a.url, a.sha256, apply=a.apply)
    except (KeyError, TypeError, ValueError, OSError, AttributeError) as e:
        p.exit(2, f"No model published: {e}\n")
    print(f"{'Published ' + str(a.out) if a.apply else 'Dry run'}; {n} target bytes {'fetched' if a.apply else 'to fetch'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
