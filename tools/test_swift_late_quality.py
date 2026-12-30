from pathlib import Path
import random
import struct
import tempfile
import unittest

if __package__:
    from . import bench_swift_q4lite as bench
else:
    import bench_swift_q4lite as bench

BASE = 110
COUNT = 30
START = BASE + 22
STOP = START + 8
IDS = [i % 4 for i in range(COUNT)]
PLAIN = [(BASE + i, 1) for i in range(COUNT)]
# Different committed widths, dummy rejected tails and an overshoot at max-new.
SPEC = [(BASE, 1)] + [(BASE + i, 5) for i in range(1, COUNT, 4)]


def totals(windows, accepted_final=None):
    accepted = sum(b[0] - a[0] - 1 for a, b in zip(windows, windows[1:]))
    accepted += BASE + COUNT - windows[-1][0] - 1 if accepted_final is None else accepted_final
    return dict(rounds=len(windows), width=5,
                accepted=accepted, drafts=sum(t - 1 for _, t in windows))


def write(path, windows, *, change=None, start=START, stop=STOP, seq_offset=0):
    with path.open('wb') as f:
        f.write(struct.pack('<4sIqq', b'SLOG', 1, start, stop))
        for i, (p, t) in enumerate(windows):
            f.write(struct.pack('<4iq', 0x53474F4C, t, 4, i + seq_offset, p))
            nxt = windows[i+1][0] if i+1 < len(windows) else BASE + COUNT
            for j in range(max(start, p), min(stop, p + t)):
                values = [-4.5] * 4
                values[IDS[j - BASE]] = 6.25
                if j >= nxt:
                    values = [float('nan')] * 4
                elif j == START and change is not None:
                    values = change(values)
                f.write(struct.pack('<4f', *values))


class SwiftLateQuality(unittest.TestCase):
    def test_different_window_cuts_compare_only_llm_committed_rows(self):
        # Final speculative record accepted four proposals but emits one
        # because only one token fits. The native summary supplies the tail.
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a', Path(tmp) / 'b'
            write(a, PLAIN)
            write(b, SPEC)
            got = self.compare(a, b)
            self.assertEqual(got, [0.] * 8)
            self.assertEqual(got, self.compare(a, b, hist=([30, 0, 0, 0, 0], [1, 0, 0, 7, 1])))
            with self.assertRaisesRegex(ValueError, 'acceptance by depth'):
                self.compare(a, b, hist=([30, 0, 0, 0, 0], [1, 0, 1, 5, 2]))

    def compare(self, a, b, *, exact=True, b_totals=None, hist=(None, None)):
        return bench.late_quality_pair_logits((a, b), [bench.input_stamp(p) for p in (a, b)],
            BASE, IDS, 4, (totals(PLAIN), b_totals or totals(SPEC, 4)),
            START, STOP, exact=exact, histograms=hist)

    def test_mixed_acceptance_cuts_across_each_late_sample_boundary(self):
        rng = random.Random(0x5A17)
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for _ in range(512):
                first = BASE + rng.randint(8, COUNT - 8)
                last = first + 8
                windows = [(BASE, 1)]
                p = BASE + 1
                while p < BASE + COUNT:
                    t = rng.randint(1, 5)
                    windows.append((p, t))
                    p += rng.randint(1, t)
                write(a, PLAIN, start=first, stop=last)
                write(b, windows, start=first, stop=last)
                got = bench.late_quality_pair_logits((a, b), [bench.input_stamp(path) for path in (a, b)],
                    BASE, IDS, 4, (totals(PLAIN), totals(windows, p - windows[-1][0] - 1)),
                    first, last, exact=True)
                self.assertEqual(got, [0.] * 8)

    def test_late_difference_and_wrong_greedy_are_not_hidden_by_early_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a', Path(tmp) / 'b'
            write(a, PLAIN)
            write(b, SPEC, change=lambda vals: [x * 0.5 for x in vals])
            self.assertGreater(self.compare(a, b, exact=False)[0], 0.0)
            with self.assertRaisesRegex(ValueError, 'exact-path'):
                self.compare(a, b)
            write(b, SPEC, change=lambda vals: vals[::-1])
            with self.assertRaisesRegex(ValueError, 'greedy'):
                self.compare(a, b, exact=False)
            write(b, SPEC, change=lambda vals: [float('nan')] + vals[1:])
            with self.assertRaisesRegex(ValueError, '[Nn]on-finite'):
                self.compare(a, b, exact=False)

    def test_corrupt_stale_or_incomplete_ranges_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a', Path(tmp) / 'b'
            write(a, PLAIN)
            for label, upset in (
                ('stale range', lambda: write(b, SPEC, start=START-1)),
                ('stale headers', lambda: write(b, SPEC, seq_offset=1)),
                ('truncated', lambda: b.write_bytes(b.read_bytes()[:-4])),
                ('tail', lambda: b.write_bytes(b.read_bytes() + b'tail')),
                ('gap', lambda: write(b, SPEC[:2] + [(BASE+7, 5)] + SPEC[3:])),
            ):
                with self.subTest(label=label):
                    write(b, SPEC)
                    upset()
                    with self.assertRaises((ValueError, EOFError)):
                        self.compare(a, b)
            write(b, SPEC)
            wrong = totals(SPEC, 4)
            wrong['drafts'] -= 1
            with self.assertRaises(ValueError):
                self.compare(a, b, b_totals=wrong)


if __name__ == '__main__':
    unittest.main()
