#!/usr/bin/env python3
"""Measure kernel interval coverage, not dependency critical path, on one ROCm agent."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import os
import json
import sys
from pathlib import Path

COLUMNS = ('Agent_Id', 'Kernel_Name', 'Start_Timestamp', 'End_Timestamp')


def summarize(stream, agent, start, end):
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError('invalid observation window')
    reader = csv.DictReader(stream)
    if not reader.fieldnames or any(reader.fieldnames.count(c) != 1 for c in COLUMNS):
        raise ValueError('expected rocprofv3 dispatch CSV columns: ' + ', '.join(COLUMNS))
    events = defaultdict(Counter)
    kernels = {}
    for row in reader:
        if row['Agent_Id'] != agent:
            continue
        name = row['Kernel_Name']
        a, b = int(row['Start_Timestamp']), int(row['End_Timestamp'])
        if not name or not 0 <= a < b:
            raise ValueError('invalid kernel interval')
        a, b = max(a, start), min(b, end)
        if a >= b:
            continue
        events[a][name] += 1
        events[b][name] -= 1
        entry = kernels.setdefault(name, {'calls': 0, 'summed_ns': 0, 'exclusive_ns': 0})
        entry['calls'] += 1
        entry['summed_ns'] += b - a
    if not events:
        raise ValueError('no kernel intervals on selected agent within window')
    active = Counter()
    count = busy = overlap = 0
    previous = start
    for timestamp, changes in sorted(events.items()):
        elapsed = timestamp - previous
        if count:
            busy += elapsed
        if count > 1:
            overlap += elapsed
        elif count == 1:
            kernels[next(iter(active))]['exclusive_ns'] += elapsed
        for name, delta in changes.items():
            active[name] += delta
            count += delta
            if not active[name]:
                del active[name]
        previous = timestamp
    return dict(agent=agent, start_ns=start, end_ns=end, window_ns=end-start,
                kernel_busy_ns=busy, kernel_overlap_ns=overlap, uncovered_ns=end-start-busy,
                summed_kernel_ns=sum(k['summed_ns'] for k in kernels.values()), kernels=kernels,
                note='Uncovered time is not proven idle or host stall; copies, other agents and untraced work are excluded. Exclusive time is not a dependency critical path.')


def summarize_file(path, agent, start, end):
    """Hash the exact CSV bytes consumed, without loading the whole file."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        before = os.fstat(stream.fileno())

        def lines():
            for index, raw in enumerate(stream):
                digest.update(raw)
                yield raw.decode('utf-8-sig' if index == 0 else 'utf-8')

        result = summarize(lines(), agent, start, end)
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('trace changed while parsing')
    result['trace_sha256'] = digest.hexdigest()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--agent', required=True)
    parser.add_argument('--start-ns', type=int, required=True)
    parser.add_argument('--end-ns', type=int, required=True)
    args = parser.parse_args(argv)
    try:
        result = summarize_file(args.csv, args.agent, args.start_ns, args.end_ns)
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
