"""Exercise actual binary readers, distinct from the internal Swift LOGS parser."""
import contextlib
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import verify_kld_gate as kld
else:
    import verify_kld_gate as kld


class FixedBaseline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base, self.cand = (Path(tmp.name) / d for d in ("base", "cand"))
        self.base.mkdir()
        self.cand.mkdir()

    def test_logs_magic_not_a_massive_first_float(self):
        values = [(8., 0.), (0., 8.)]
        self.assertGreater(kld.compute_row_kl(*values), 7.99)
        for path, row in zip((self.base, self.cand), values):
            (path / "ja.bin").write_bytes(struct.pack("<4iq2f", 0x53474F4C, 1, 2, 0, 0, *row))
        for fmt in ("auto", "raw", "headered"):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = kld.main(["--baseline", str(self.base), "--candidate", str(self.cand),
                               "--fail-on-reject", "--quiet", "--format", fmt])
            self.assertEqual(rc, 2)
            self.assertIn("LOGS", err.getvalue())

    def test_cannot_drop_a_case_or_ambiguously_match_repeats(self):
        raw = struct.pack("<2f", 8, 0)
        (self.base / "ja.logits").write_bytes(raw)
        (self.base / "code.logits").write_bytes(raw)
        for run in (1, 2):
            (self.cand / f"ja_r{run}.logits").write_bytes(raw)
        def evaluate():
            return kld.evaluate_arms(self.base, [("b", self.cand)])

        with self.assertRaisesRegex(ValueError, "code"):
            evaluate()
        (self.cand / "code.logits").write_bytes(raw)
        self.assertEqual(len(evaluate()[0].cases), 3)
        (self.base / "ja_r3.logits").write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "ja"):
            evaluate()

    def test_fixed_baseline_calculates_each_rows_normalizer_and_top5_once(self):
        base = self.base / "typed.bin"
        values = [[-1., -2., -1., -3., -4., -1.], [8., 4., 0., -4., -8., -12.]]
        def write(path, rows):
            path.write_bytes(struct.pack("<ii12f", 6, 2, *rows[0], *rows[1]))
        write(base, values)
        candidates = []
        expected = []
        for n in (1, 2, 3):
            p = self.cand / f"arm_{n}.bin"
            write(p, [[x + .0625 * n * (i + 1) for i, x in enumerate(row)] for row in values])
            candidates.append((f"arm-{n}", p))
            expected.append(kld.compare_dumps(f"arm-{n}", p.stem,
                            kld.load_logit_dump(base), kld.load_logit_dump(p)))
        with patch.object(kld, "_log_normalizer", wraps=kld._log_normalizer) as norm, \
             patch.object(kld, "_topk_indices", wraps=kld._topk_indices) as topk:
            actual = kld.evaluate_arms(base, candidates)
        self.assertEqual([arm.cases[0] for arm in actual], expected)
        baseline = {tuple(row) for row in values}
        for check in (norm, topk):
            self.assertEqual(sum(tuple(c.args[0]) in baseline for c in check.call_args_list), 2)
            self.assertEqual(check.call_count, 8)  # two base + six candidate computations

    def test_headered_vocab_is_also_checked(self):
        path = self.base / "ja.logits"
        path.write_bytes(struct.pack("<ii2f", 2, 1, 1., 0.))
        self.assertEqual(kld.load_logit_dump(path, vocab_size=2).fmt, "headered")
        for size in (-1, 3):
            with self.assertRaises(ValueError):
                kld.load_logit_dump(path, vocab_size=size)

    def test_empty_report_not_gold(self):
        with self.assertRaises(ValueError):
            kld.build_report(self.base, [])


if __name__ == "__main__":
    unittest.main()
