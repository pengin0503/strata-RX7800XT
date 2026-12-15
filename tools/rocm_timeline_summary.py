#!/usr/bin/env python3
"""Measure kernel interval coverage, not dependency critical path, on one ROCm agent."""
import argparse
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
    if not isinstance(agent, str) or not agent.strip():
        raise ValueError('invalid agent')
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    if any(header.count(c) != 1 for c in COLUMNS):
        raise ValueError('expected rocprofv3 dispatch CSV columns: ' + ', '.join(COLUMNS))
    agent_col, name_col, start_col, end_col = map(header.index, COLUMNS)

    # Each boundary needs only two deltas: active dispatch count and
    # the sum of their kernel IDs. When exactly one dispatch is active,
    # that sum identifies its kernel, even after same-name overlaps.
    # Keep one name per kernel instead of a Counter per timestamp.
    events = {}
    kernel_ids, stats = {}, []

    def boundary(timestamp, change, kernel_id):
        count, total = events.get(timestamp, (0, 0))
        events[timestamp] = count + change, total + change * kernel_id

    for row in reader:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError('dispatch CSV row has the wrong column count')
        if row[agent_col] != agent:
            continue
        name = row[name_col]
        start_raw, end_raw = row[start_col].strip(), row[end_col].strip()
        if not name.strip() or not start_raw.isdecimal() or not end_raw.isdecimal():
            raise ValueError('invalid kernel name or timestamp')
        a, b = int(start_raw), int(end_raw)
        if a >= b:
            raise ValueError('invalid kernel interval')
        a, b = max(a, start), min(b, end)
        if a >= b:
            continue
        index = kernel_ids.setdefault(name, len(stats))
        if index == len(stats):
            stats.append({'calls': 0, 'summed_ns': 0, 'exclusive_ns': 0})
        boundary(a, 1, index)
        boundary(b, -1, index)
        entry = stats[index]
        entry['calls'] += 1
        entry['summed_ns'] += b - a
    if not events:
        raise ValueError('no kernel intervals on selected agent within window')
    active_id_sum = count = busy = overlap = 0
    previous = start
    for timestamp in sorted(events):
        elapsed = timestamp - previous
        if count:
            busy += elapsed
        if count > 1:
            overlap += elapsed
        elif count == 1:
            stats[active_id_sum]['exclusive_ns'] += elapsed
        count_delta, id_delta = events[timestamp]
        count += count_delta
        active_id_sum += id_delta
        previous = timestamp
    return dict(agent=agent, start_ns=start, end_ns=end, window_ns=end-start,
                kernel_busy_ns=busy, kernel_overlap_ns=overlap, uncovered_ns=end-start-busy,
                summed_kernel_ns=sum(k['summed_ns'] for k in stats),
                kernels={name: stats[index] for name, index in kernel_ids.items()},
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
