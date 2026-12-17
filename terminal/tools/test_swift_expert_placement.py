"""Hardware-free tests for trace-based, held-out Swift cache placement."""
import hashlib
from pathlib import Path
import struct
import tempfile
import unittest

import make_profile
import swift_expert_placement as placement


def trace(path, hot, rounds=1, *, tail=b""):
    with path.open("wb") as out:
        for _ in range(rounds):
            for layer in range(placement.LAYERS):
                out.write(struct.pack("<10i8f", layer, 8, *range(hot, hot + 8), *([0.0] * 8)))
        out.write(tail)
    return path


class SwiftExpertPlacement(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base.bin"
        make_profile.write_profile(self.base, [(l, e) for e in range(256) for l in range(40)],
                                   n_expert=256, n_layer=40)

    def test_equal_domain_training_is_not_dominated_by_longer_trace(self):
        ja = trace(self.root / "ja", 32, 2)
        code = trace(self.root / "code", 96, 15)
        ja_hold = trace(self.root / "ja-hold", 32, 1)
        code_hold = trace(self.root / "code-hold", 96, 1)
        sets = {"ja": {"train": [ja], "holdout": [ja_hold]},
                "code": {"train": [code], "holdout": [code_hold]}}
        report, ranked, _ = placement.analyze(self.base, sets, [8, 16, 256])
        self.assertEqual(report["budgets"]["8"]["holdout"]["ja"]["candidate"]["covered"], 320)
        self.assertEqual(report["budgets"]["8"]["holdout"]["code"]["candidate"]["covered"], 0)
        self.assertEqual(report["budgets"]["16"]["holdout"]["code"]["candidate"]["covered"], 320)
        self.assertEqual(report["budgets"]["256"]["holdout"]["code"]["baseline"]["covered"], 320)
        self.assertEqual(report["training_zero_hit_pairs"], (256 - 16) * 40)
        self.assertEqual(len(set(ranked)), 10240)
        # Holdout contents must not affect the exported ranking.
        trace(code_hold, 160, 1)
        self.assertEqual(placement.analyze(self.base, sets, [8])[1], ranked)

    def test_byte_accounting_and_per_domain_regression(self):
        sets = {
            "ja": {"train": [trace(self.root / "ja", 32, 2)], "holdout": [trace(self.root / "ja-h", 32)]},
            "code": {"train": [trace(self.root / "code", 64, 2)], "holdout": [trace(self.root / "code-h", 0)]},
        }
        sizes = list(range(100, 140))
        report, _, _ = placement.analyze(self.base, sets, [8, 256], sizes)
        low = report["budgets"]["8"]
        self.assertEqual(low["holdout"]["ja"]["baseline"]["logical_miss_weight_bytes"], 8 * sum(sizes))
        self.assertEqual(low["holdout"]["ja"]["candidate"]["logical_miss_weight_bytes"], 0)
        self.assertFalse(low["holdout_no_domain_regression"])
        self.assertEqual(low["worst_domain_delta_pp"], -100)
        self.assertTrue(report["budgets"]["256"]["holdout_no_domain_regression"])
        with self.assertRaisesRegex(ValueError, "byte sizes"):
            placement.analyze(self.base, sets, [8], sizes[:-1])

    def test_receipt_only_read_retains_validation_and_digest(self):
        p = trace(self.root / "trace", 32, 2)
        counts, full = placement.read_trace(p)
        empty, receipt = placement.read_trace(p, count_hits=False)
        self.assertEqual(empty, [])
        self.assertEqual(full, receipt)
        self.assertEqual(sum(counts), 640)
        p.write_bytes(p.read_bytes()[:-72])
        with self.assertRaises(ValueError):
            placement.read_trace(p, count_hits=False)

    def test_t1_order_rejects_same_coverage_different_sequence(self):
        p = trace(self.root / "trace", 32, 2)
        self.assertEqual(placement.read_trace(p, ordered_t1=True)[1]["rows_per_layer"], 2)
        raw = p.read_bytes()
        p.write_bytes(raw[72:144] + raw[:72] + raw[144:])
        self.assertEqual(placement.read_trace(p)[1]["rows_per_layer"], 2)
        with self.assertRaisesRegex(ValueError, "T1 layer order"):
            placement.read_trace(p, ordered_t1=True)

    def test_coverage_budgets_do_not_count_the_same_route_twice(self):
        counts = [1] * placement.PAIRS
        baseline, _ = placement.read_baseline(self.base)
        class Counted(int):
            additions = 0
            def __radd__(self, other):
                Counted.additions += 1
                return int(self) + other
        class Measured(list):
            def __getitem__(self, key):
                v = super().__getitem__(key)
                return v if isinstance(key, slice) else Counted(v)
        budgets = [8, 16, 24, 32]
        rows = placement.coverage_tables({"baseline": baseline}, Measured(counts), budgets)
        self.assertEqual([r["baseline"]["covered"] for r in rows], [320, 640, 960, 1280])
        self.assertLessEqual(Counted.additions, 32 * 40)

    def test_strp_reader_does_not_read_an_entire_unexpected_asset(self):
        from unittest.mock import patch
        with patch.object(Path, "read_bytes", side_effect=AssertionError("unbounded STRP read")):
            pairs, _ = placement.read_baseline(self.base)
            self.assertEqual(len(pairs), 10240)
            wrong = self.root / "wrong.bin"
            with wrong.open("wb") as f:
                f.truncate(16 * 1024 * 1024)
            with self.assertRaisesRegex(ValueError, "full 40×256"):
                placement.read_baseline(wrong)

    def test_corrupt_or_incomplete_traces_fail_closed(self):
        p = self.root / "bad"
        for vals in ([-1, 8, *range(8)], [0, 7, *range(8)],
                     [0, 8, *range(7), 256], [0, 8, *range(7), 0]):
            p.write_bytes(struct.pack("<10i8f", *vals, *([0.0] * 8)))
            with self.assertRaises(ValueError):
                placement.read_trace(p)
        for raw in (b"", trace(p, 32, tail=b"partial").read_bytes(), trace(p, 32).read_bytes()[:-72],
                    trace(p, 32).read_bytes() + trace(p, 40).read_bytes()[:72]):
            p.write_bytes(raw)
            with self.assertRaises(ValueError):
                placement.read_trace(p)

    def test_duplicate_trace_data_is_not_independent(self):
        train = trace(self.root / "train", 8)
        duplicate = self.root / "copy"
        duplicate.write_bytes(train.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            placement.analyze(self.base, {"ja": {"train": [train], "holdout": [duplicate]}}, [8])

    def test_output_is_full_strp_with_receipt_and_cannot_overwrite(self):
        datasets = {"ja": {"train": [trace(self.root / "t", 16, 2)], "holdout": [trace(self.root / "h", 16)]}}
        manifest = self.root / "manifest.json"
        manifest.write_text('{"model_sha256":"' + 'a' * 64 +
                            '","domains":{"ja":{"train":["t"],"holdout":["h"]}}}')
        output = self.root / "candidate"
        args = ["--manifest", str(manifest), "--baseline", str(self.base), "--slots", "8", "--out", str(output)]
        placement.main(args)
        binary = output / "candidate.strp"
        self.assertEqual(len(make_profile.read_profile(binary, n_expert=256, n_layer=40)), 10240)
        import json
        report = json.loads((output / "report.json").read_text())
        self.assertEqual(report["candidate_sha256"], hashlib.sha256(binary.read_bytes()).hexdigest())
        self.assertEqual(report["model_sha256_declared"], "a" * 64)
        import csv
        with (output / "expert_counts.csv").open(newline="") as f:
            row = next(csv.DictReader(f))
        self.assertEqual(row, dict(domain="ja", layer="0", expert="16",
                                   train_hits="2", holdout_hits="1", rank_in_layer="1"))
        with self.assertRaises(SystemExit):
            placement.main(args)
