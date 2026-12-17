"""Bounded Swift SLOG diagnostic, aligned by committed position, not graph row."""
import array
import os
import struct
import sys

if __package__:
    from .swift_spec_depth import validate_counts
else:
    from swift_spec_depth import validate_counts

PREFACE = struct.Struct('<4sIqq')
RECORD = struct.Struct('<4iq')
MAX_ROWS = 8
MAX_POS = 1048576
SWIFT_VOCAB = 248320


def require(ok, message):
    if not ok:
        raise ValueError(message)


def committed_rows(path, pos, count, vocab, totals, start, stop, *, histogram=None):
    """Yield only sampled, emitted rows; the preceding rejected rows are not truth."""
    end = pos + count
    rounds, width, accepted = (totals[k] for k in ('rounds', 'width', 'accepted'))
    offered = totals['drafts'] if 'drafts' in totals else totals['offered']
    validate_counts(rounds, width, accepted, offered, count)
    require(0 <= pos <= start < stop <= end <= MAX_POS and stop - start <= MAX_ROWS and
            1 <= vocab <= SWIFT_VOCAB and width <= MAX_ROWS, 'invalid late quality interval or geometry')

    def header(f, seq):
        raw = f.read(RECORD.size)
        require(len(raw) == RECORD.size, 'incomplete SLOG header')
        magic, t, v, number, p = RECORD.unpack(raw)
        require(magic == 0x53474F4C and 1 <= t <= width and v == vocab and number == seq
                and pos <= p < end and p + t <= MAX_POS and (seq > 0 or (p == pos and t == 1)),
                'invalid SLOG window header')
        return t, p

    with path.open('rb') as f:
        size = os.fstat(f.fileno()).st_size
        framing = PREFACE.size + RECORD.size * rounds
        payload = (stop - start) * vocab * 4
        require(framing + payload <= size <= framing + payload * width,
                'incomplete or excessive bounded SLOG bytes')
        require(f.read(PREFACE.size) == PREFACE.pack(b'SLOG', 1, start, stop),
                'wrong late quality capture range or format')
        t, p = header(f, 0)
        offered_so_far = accepted_so_far = 0
        observed = [0] * width
        cursor = start
        for seq in range(rounds):
            first = max(p, start)
            last = min(p + t, stop)
            body = f.tell()
            next_body = body + max(last - first, 0) * vocab * 4
            require(next_body <= size, 'incomplete SLOG rows')
            f.seek(next_body)
            if seq + 1 < rounds:
                next_t, next_p = header(f, seq + 1)
                final_accepted = next_p - p - 1
                accepted_so_far += final_accepted
            else:
                next_t, next_p = 0, end
                final_accepted = accepted - accepted_so_far
                require(next_body == size and next_p - p - 1 <= final_accepted < t,
                        'SLOG final window disagrees with engine')
            require(0 < next_p - p <= t, 'gap or overlap in SLOG windows')
            observed[final_accepted] += 1
            offered_so_far += t - 1
            next_header_end = f.tell()
            commit_stop = min(last, next_p)
            if commit_stop > first:
                require(cursor == first, 'incomplete committed SLOG range')
                f.seek(body)
                for at in range(first, commit_stop):
                    row = array.array('f')
                    row.fromfile(f, vocab)
                    if sys.byteorder != 'little':
                        row.byteswap()
                    yield at, row
                cursor = commit_stop
            f.seek(next_header_end)
            t, p = next_t, next_p
        require(cursor == stop and offered_so_far == offered, 'incomplete SLOG rows or proposal totals disagree')
        require(histogram is None or observed == histogram, 'SLOG acceptance by depth disagrees with engine')
