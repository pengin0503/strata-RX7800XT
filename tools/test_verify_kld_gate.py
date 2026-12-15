"""Exercise actual binary readers, distinct from the internal Swift LOGS parser."""
import contextlib
import io
from pathlib import Path
import struct
import tempfile
import unittest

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
