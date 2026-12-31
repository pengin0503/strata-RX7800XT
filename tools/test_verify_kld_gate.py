"""Exercise actual binary readers, distinct from the internal Swift LOGS parser."""
import contextlib
import io
import json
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
    def test_mapped_dump_matches_reader_and_validates_header(self):
        import mmap
        path = self.base / "logits"
        path.write_bytes(struct.pack("<ii6f", 3, 2, 1, 2, 3, 4, 5, 6))
        normal = kld.load_logit_dump(path)
        mapped = kld.load_logit_dump(path, "headered", map_readonly=True)
        self.assertTrue(mapped.values.readonly)
        self.assertEqual(mapped.values, normal.values)
        self.assertEqual(mapped.raw_bytes, normal.raw_bytes)
        self.assertIsInstance(mapped.raw_bytes.obj, mmap.mmap)
        del mapped
        for raw in (b"", b"LOGS", struct.pack("<ii", 3, 2)):
            path.write_bytes(raw)
            with self.assertRaises(ValueError):
                kld.load_logit_dump(path, "headered", map_readonly=True)

    def test_exact_float_rows_validate_without_normalization(self):
        import array
        good = memoryview(array.array("f", [1, 2, 3])).toreadonly()
        with patch.object(kld, "_log_normalizer", side_effect=AssertionError("unneeded exp")):
            self.assertEqual(kld.compute_row_kl(good, good), 0.0)
        for bad in (float("inf"), -float("inf"), float("nan")):
            row = memoryview(array.array("f", [0., bad])).toreadonly()
            with self.assertRaises(ValueError):
                kld.compute_row_kl(row, row)
        with self.assertRaises(ValueError):
            kld.compute_row_kl([], [])

    def test_glimmer_file_gate_rejects_truncated_pairs_and_nonfinite(self):
        if __package__:
            from . import rx7800xt_glimmer_i8_quality_gate as gate
        else:
            import rx7800xt_glimmer_i8_quality_gate as gate
        a, b = self.base / "a", self.cand / "b"
        a.write_bytes(struct.pack("<ii2f", 2, 1, 1, 0))
        b.write_bytes(struct.pack("<ii4f", 2, 2, 1, 0, 0, 1))
        with self.assertRaisesRegex(ValueError, "row"):
            gate.compare_logit_files("partial", a, b)
        a.write_bytes(struct.pack("<ii2f", 2, 1, 0, float("nan")))
        with self.assertRaisesRegex(ValueError, "finite"):
            gate.compare_logit_files("invalid", a, a)

    def test_tv_shifted_normalization(self):
        kl, tv, top1, top5, diff = kld.compute_row_kl_tv_top(
            [1e30, 1e30], [1e30, 0.])
        self.assertAlmostEqual(tv, 0.5)
        self.assertEqual(kl, 5e29)
        self.assertEqual((top1, top5, diff), (True, 1.0, 1e30))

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

    def test_mixed_exact_and_changed_rows_skip_exp_and_topk_for_exact(self):
        base=self.base/"base.bin";cand=self.cand/"cand.bin"
        base.write_bytes(struct.pack("<ii9f",3,3,1,2,3,4,5,6,7,8,9))
        cand.write_bytes(struct.pack("<ii9f",3,3,1,2,3,4,5,6.125,7,8,9))
        b=kld.load_logit_dump(base);c=kld.load_logit_dump(cand)
        with patch.object(kld,"_log_normalizer",wraps=kld._log_normalizer) as n,patch.object(kld,"_topk_indices",wraps=kld._topk_indices) as top:
            actual=kld.compare_dumps("a","c",b,c)
            self.assertEqual(n.call_count,2);self.assertEqual(top.call_count,2)
        ref=kld.compute_row_kl_tv_top([4,5,6],[4,5,6.125])
        self.assertAlmostEqual(actual.kl_mean,ref[0]/3)
        self.assertEqual(actual.kl_max,ref[0]);self.assertAlmostEqual(actual.tv_mean,ref[1]/3)
        self.assertFalse(actual.byte_exact)
        base.write_bytes(struct.pack("<ii9f",3,3,float('inf'),2,3,4,5,6,7,8,9))
        cand.write_bytes(struct.pack("<ii9f",3,3,float('inf'),2,3,4,5,6.125,7,8,9))
        with self.assertRaisesRegex(ValueError,"finite"):
            kld.compare_dumps("a","c",kld.load_logit_dump(base),kld.load_logit_dump(cand))

    def test_logit_file_replacement_during_read_is_not_evidence(self):
        p=self.base/"logits";p.write_bytes(struct.pack("<2f",1,2))
        old=p.stat()
        original=kld.stat_identity
        count=0
        def identity(st):
            nonlocal count
            count+=1
            if count==2:
                tmp=p.with_suffix(".new");tmp.write_bytes(struct.pack("<2f",2,1));tmp.replace(p)
            return original(st)
        with patch.object(kld,"stat_identity",side_effect=identity),self.assertRaisesRegex(ValueError,"changed"):
            kld.load_logit_dump(p,fmt="raw")

    def test_headered_vocab_is_also_checked(self):
        path = self.base / "ja.logits"
        path.write_bytes(struct.pack("<ii2f", 2, 1, 1., 0.))
        self.assertEqual(kld.load_logit_dump(path, vocab_size=2).fmt, "headered")
        for size in (-1, 3):
            with self.assertRaises(ValueError):
                kld.load_logit_dump(path, vocab_size=size)

    def test_tail_ranking_and_rejection_inside_silver(self):
        # Both changes have the same worst KL. Only one affects ten positions.
        base = self.base / "ja.bin"
        def dump(path, n):
            path.write_bytes(struct.pack("<ii200f", 2, 100, *([-.06, 0.] * n + [.06, 0.] * (100-n))))
        dump(base, 0)
        args = ["--baseline", str(base), "--format", "headered", "--quiet",
                "--fail-on-reject", "--out-json", str(self.base / "out.json")]
        for n in (10, 1):
            path = self.cand / f"q{n}.bin"
            dump(path, n)
            args += ["--candidate", str(path)]
        def report():
            return json.loads((self.base / "out.json").read_text())
        self.assertEqual(kld.main(args), 0)
        self.assertEqual(report()["summary"]["quality_ranking"], ["q1", "q10"])
        row = report()["arms"][1]["cases"][0]
        self.assertAlmostEqual(row["tv_cvar01"], 0.029991, places=6)
        self.assertAlmostEqual(row["tv_cvar10"], row["tv_cvar01"] / 10)
        self.assertEqual(row["confident_flips"], 0)
        self.assertEqual(kld.main(args + ["--max-tv-cvar-1", ".02"]), 1)
        self.assertEqual(report()["summary"]["quality_ranking"], [])
        self.assertEqual(report()["summary"]["reject_arms"], 2)

    def test_confident_flip_and_fractional_tail(self):
        self.assertAlmostEqual(kld.tail_mean([1.] + [0.] * 149, 1), 2/3)
        a, b = self.base / "ref.bin", self.cand / "q.bin"
        a.write_bytes(struct.pack("<2f", .12, 0))
        b.write_bytes(struct.pack("<2f", 0., .01))
        args = ["--baseline", str(a), "--candidate", str(b), "--format", "raw",
                "--vocab-size", "2", "--fail-on-reject", "--quiet"]
        self.assertEqual(kld.main(args), 0)
        self.assertEqual(kld.main(args + ["--max-confident-flips", "0"]), 1)

    def test_empty_report_not_gold(self):
        with self.assertRaises(ValueError):
            kld.build_report(self.base, [])


if __name__ == "__main__":
    unittest.main()
