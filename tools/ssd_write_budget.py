#!/usr/bin/env python3
"""Read Linux whole-device host write counters; stop between work stages.

Linux block statistics count sectors in 512-byte units, regardless of the
logical block size. These are host writes, not NAND writes or process I/O.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

SECTOR_BYTES = 512
GIB = 1024 ** 3


def read_written_sectors(stat_path: Path) -> int:
    fields = stat_path.read_text(encoding="ascii").split()
    if len(fields) < 11 or not fields[6].isascii() or not fields[6].isdigit():
        raise ValueError("invalid Linux block stat (expected sectors written in field 7)")
    return int(fields[6])


def check_budget(baseline: int, current: int, budget_gib: int) -> tuple[int, bool]:
    if baseline < 0 or current < baseline or budget_gib <= 0:
        raise ValueError("invalid budget or write counter decreased; cannot establish write usage")
    written = (current - baseline) * SECTOR_BYTES
    return written, written >= budget_gib * GIB


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", help="whole block device name, e.g. nvme0n1 (not a partition)")
    parser.add_argument("--baseline", type=int)
    parser.add_argument("--budget-gib", type=int)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.device):
        parser.error("expected a block device name, not a path")
    if (args.baseline is None) != (args.budget_gib is None):
        parser.error("--baseline and --budget-gib must be supplied together")
    try:
        current = read_written_sectors(Path("/sys/block") / args.device / "stat")
        if args.baseline is None:
            print(current)
            return 0
        written, reached = check_budget(args.baseline, current, args.budget_gib)
        print(f"[SSD WRITE BUDGET] {args.device}: {written / GIB:.3f} / {args.budget_gib} GiB host writes ({written} bytes)")
        if reached:
            print("[SSD WRITE BUDGET] Threshold reached; no further heavy stages.", file=sys.stderr)
            return 3
        return 0
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"[SSD WRITE BUDGET] Counter unavailable or invalid: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
