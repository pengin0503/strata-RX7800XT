#!/usr/bin/env python3
"""Measure kernel interval coverage, not dependency critical path, on one ROCm agent."""
import argparse
import csv
import hashlib
import heapq
import io
import os
import json
import sys
from pathlib import Path

COLUMNS = ('Agent_Id', 'Kernel_Name', 'Start_Timestamp', 'End_Timestamp')
RESOURCES = ('VGPR_Count', 'LDS_Block_Size', 'Scratch_Size')


def summarize(stream, agent, start, end, *, resources=False, ordered_start=False):
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError('invalid observation window')
    if not isinstance(agent, str) or not agent.strip():
        raise ValueError('invalid agent')
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    required = COLUMNS + RESOURCES if resources else COLUMNS
    if any(header.count(c) != 1 for c in required):
        raise ValueError('expected rocprofv3 dispatch CSV columns: ' + ', '.join(required))
    agent_col, name_col, start_col, end_col = map(header.index, COLUMNS)
    resource_cols = [(c, header.index(c)) for c in RESOURCES] if resources else []

    # Each boundary needs only two deltas: active dispatch count and
    # the sum of their kernel IDs. When exactly one dispatch is active,
    # that sum identifies its kernel, even after same-name overlaps.
    # Keep one name per kernel instead of a Counter per timestamp.
    events = {}
    events_get = events.get
    kernel_ids, stats = {}, []
    header_len = len(header)

    # For chronological exports retain only currently running interval ends.
    # The general unordered path below keeps endpoint deltas and sorts them.
    # Validate start order rather than guessing it from a sample.
    pending = []
    last_start = -1
    active_id_sum = count = busy = overlap = 0
    previous = start

    def advance(timestamp):
        nonlocal previous,busy,overlap
        elapsed = timestamp - previous
        if count:
            busy += elapsed
            if count > 1:
                overlap += elapsed
            else:
                stats[active_id_sum]['exclusive_ns'] += elapsed
        previous = timestamp

    def expire(through):
        nonlocal count,active_id_sum
        while pending and pending[0][0] <= through:
            stop,index = heapq.heappop(pending)
            advance(stop)
            count -= 1
            active_id_sum -= index

    for row in reader:
        if not row:
            continue
        if len(row) != header_len:
            raise ValueError('dispatch CSV row has the wrong column count')
        if row[agent_col] != agent:
            continue
        name = row[name_col]
        start_raw = row[start_col].strip()
        end_raw = row[end_col].strip()
        if not name.strip() or not start_raw.isdecimal() or not end_raw.isdecimal():
            raise ValueError('invalid kernel name or timestamp')
        a, b = int(start_raw), int(end_raw)
        if a >= b:
            raise ValueError('invalid kernel interval')
        if ordered_start:
            if a < last_start:
                raise ValueError('dispatch CSV is not in start timestamp order; retry without --ordered-start')
            last_start = a
        if a < start:
            a = start
        if b > end:
            b = end
        if a >= b:
            continue
        index = kernel_ids.get(name)
        if index is None:
            index = len(stats)
            kernel_ids[name] = index
            stats.append({'calls': 0, 'summed_ns': 0, 'exclusive_ns': 0})
        if ordered_start:
            expire(a)
            advance(a)
            heapq.heappush(pending, (b,index))
            count += 1
            active_id_sum += index
        else:
            prev_a = events_get(a)
            if prev_a is None:
                events[a] = (1, index)
            else:
                events[a] = (prev_a[0] + 1, prev_a[1] + index)
            prev_b = events_get(b)
            if prev_b is None:
                events[b] = (-1, -index)
            else:
                events[b] = (prev_b[0] - 1, prev_b[1] - index)
        entry = stats[index]
        entry['calls'] += 1
        entry['summed_ns'] += b - a
        if resources:
            peaks = entry.setdefault('resource_max', {})
            for field, col in resource_cols:
                value = row[col].strip()
                if not value.isdecimal():
                    raise ValueError('invalid resource field ' + field)
                peaks[field] = max(peaks.get(field, 0), int(value))
    if not stats:
        raise ValueError('no kernel intervals on selected agent within window')
    if ordered_start:
        expire(end)
    else:
        for timestamp in sorted(events):
            advance(timestamp)
            count_delta, id_delta = events[timestamp]
            count += count_delta
            active_id_sum += id_delta
    return dict(agent=agent, start_ns=start, end_ns=end, window_ns=end-start,
                kernel_busy_ns=busy, kernel_overlap_ns=overlap, uncovered_ns=end-start-busy,
                summed_kernel_ns=sum(k['summed_ns'] for k in stats),
                kernels={name: stats[index] for name, index in kernel_ids.items()},
                note='Uncovered time is not proven idle or host stall; copies, other agents and untraced work are excluded. Exclusive time is not a dependency critical path.')


class _HashingRawStream(io.RawIOBase):
    def __init__(self, raw, digest):
        self._raw = raw
        self._digest = digest

    def readable(self):
        return True

    def readinto(self, b):
        n = self._raw.readinto(b)
        if n:
            self._digest.update(memoryview(b)[:n])
        return n


def summarize_file(path, agent, start, end, *, resources=False, ordered_start=False):
    """Hash the exact CSV bytes consumed, without loading the whole file."""
    digest = hashlib.sha256()
    with Path(path).open('rb', buffering=0) as raw_stream:
        before = os.fstat(raw_stream.fileno())
        buffered = io.BufferedReader(_HashingRawStream(raw_stream, digest), buffer_size=262144)
        text_stream = io.TextIOWrapper(buffered, encoding='utf-8-sig', newline='')
        try:
            result = summarize(text_stream, agent, start, end, resources=resources, ordered_start=ordered_start)
        finally:
            text_stream.detach()
            buffered.detach()
        after = os.fstat(raw_stream.fileno())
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
    parser.add_argument('--resources', action='store_true',
                        help='Include per-kernel maxima for VGPR count, LDS bytes and scratch bytes')
    parser.add_argument('--ordered-start', action='store_true',
                        help='Stream chronological CSV with memory proportional to live dispatches; validate start order')
    args = parser.parse_args(argv)
    try:
        result = summarize_file(args.csv, args.agent, args.start_ns, args.end_ns, resources=args.resources, ordered_start=args.ordered_start)
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
