"""End-to-end synthetic tests for a blinded Swift cache-policy search."""
from contextlib import redirect_stderr
from io import StringIO
import json
import tempfile
import unittest
from pathlib import Path

import make_profile
import swift_expert_search as search
from test_swift_expert_placement import trace


class ExpertSearch(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.base = self.root / "base.bin"
        make_profile.write_profile(self.base, [(l, e) for e in range(256) for l in range(40)],
                                   n_expert=256, n_layer=40)
        domains = {}
        for i, domain in enumerate(("ja", "code", "reasoning")):
            hot = 40 + 8 * i
            files = [trace(self.root / f"{domain}-{n}", hot, n) for n in (1, 2, 3)]
            domains[domain] = {"train": [p.name for p in files[:2]], "holdout": [files[2].name]}
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"model_sha256": "a" * 64, "domains": domains}))

    def run_search(self, out, *, budget=32):
        search.main(["--manifest", str(self.manifest), "--baseline", str(self.base),
                     "--budget", str(budget), "--out", str(out)])
        return json.loads((out / "search.json").read_text())

    def test_grid_is_100_real_comparisons_but_not_100_methods(self):
        out = self.root / "one"
        a = self.run_search(out)
        self.assertEqual(len(a["development"]), 100)
        self.assertEqual(len({(x["policy"], x["slots_per_layer"]) for x in a["development"]}), 100)
        self.assertEqual(len({x["policy"] for x in a["development"]}), 5)
        self.assertLessEqual(a["unique_development_placements"], 100)
        self.assertEqual(a["selection"]["slots_per_layer"], 32)
        self.assertEqual(a["holdout"]["ja"]["gain_visits"], 960)
        self.assertEqual(len(make_profile.read_profile(out / "candidate.strp", n_expert=256, n_layer=40)), 10240)

    def test_deduplicates_identical_replays_and_fits_only_the_winner_again(self):
        from unittest.mock import patch
        _, cases = search.read_manifest(self.manifest)
        prior, _ = search.placement.read_baseline(self.base)
        with patch.object(search, "curves", wraps=search.curves) as replay, \
                patch.object(search, "ranks", wraps=search.ranks) as ranking:
            result, candidate = search.search(prior, cases, 32)
        self.assertEqual(len(result["development"]), 100)
        self.assertLess(result["unique_development_placements"], 100)
        self.assertLess(replay.call_count, 42)  # two full five-policy folds plus finalist holdout
        self.assertEqual(ranking.call_args.kwargs["policies"], (result["selection"]["policy"],))
        self.assertIsNotNone(candidate)

    def test_holdout_can_veto_but_cannot_select_or_change_ranking(self):
        a = self.run_search(self.root / "one")
        trace(self.root / "code-3", 24, 4)
        b = self.run_search(self.root / "two")
        self.assertEqual(a["development"], b["development"])
        self.assertEqual(a["selection"], b["selection"])
        self.assertEqual(b["holdout"]["code"]["gain_visits"], -1280)
        self.assertIsNone(b["candidate_sha256"])
        self.assertFalse((self.root / "two" / "candidate.strp").exists())

    def test_no_movement_at_full_residency_does_not_export(self):
        a = self.run_search(self.root / "one", budget=256)
        self.assertIsNone(a["selection"])
        self.assertIsNone(a["candidate_sha256"])

    def test_capture_digest_rejects_same_size_trace_substitution(self):
        import hashlib
        m = json.loads(self.manifest.read_text())
        trace_path = self.root / m["domains"]["ja"]["train"][0]
        sha = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        entry = dict(path=trace_path.name, trace_sha256=sha, rows_per_layer=1)
        m["domains"]["ja"]["train"][0] = entry
        self.manifest.write_text(json.dumps(m))
        _, domains = search.read_manifest(self.manifest)
        self.assertTrue(any(s.receipt.get("trace_hash_verified") for s in domains["ja"]["train"]))
        trace(trace_path, 128, 1)
        with self.assertRaisesRegex(ValueError, "trace SHA-256 does not match"):
            search.read_manifest(self.manifest)

    def test_folds_complement_counts_and_trace_support(self):
        _, domains = search.read_manifest(self.manifest)
        samples = domains["ja"]["train"]
        folds = list(search.prepare_folds(samples, 2))
        for (_, counts, visits, support, held), expected in zip(folds, (samples[1], samples[0])):
            self.assertEqual(counts, expected.counts)
            self.assertEqual(visits, expected.visits)
            self.assertEqual(support, [int(v > 0) for v in expected.counts])
            self.assertEqual(sum(held), sum(samples[0].counts) + sum(samples[1].counts) - sum(counts))

    def test_normalized_prompt_packs_little_endian_without_spelling_dependence(self):
        import hashlib
        import struct
        path = self.root / "boundary.ids"
        path.write_bytes(b"0,000007\t248319\n")
        ids, digest = search.normalized_prompt(path)
        self.assertEqual(list(ids), [0, 7, 248319])
        self.assertEqual(digest, hashlib.sha256(struct.pack("<III", 0, 7, 248319)).hexdigest())
        for raw in (b"", b"7 -1", b"248320", b"0000007", b"7x", b"+2"):
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "invalid Swift token ID"):
                search.normalized_prompt(path)

    def test_same_prompt_is_rejected_even_when_trace_bytes_differ(self):
        (self.root / "same-a.ids").write_text("12, 34,56\n")
        (self.root / "same-b.ids").write_text("12 34\n56")
        m = json.loads(self.manifest.read_text())
        for split, name in (("train", "same-a.ids"), ("holdout", "same-b.ids")):
            path = m["domains"]["ja"][split][0]
            m["domains"]["ja"][split][0] = {"path": path, "prompt_ids": name}
        self.manifest.write_text(json.dumps(m))
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()) as err:
            self.run_search(self.root / "one")
        self.assertIn("duplicate prompt_ids_sha256", err.getvalue())

    def test_full_layer_truncation_fails_when_expected_row_count_is_supplied(self):
        m = json.loads(self.manifest.read_text())
        path = m["domains"]["ja"]["holdout"][0]
        m["domains"]["ja"]["holdout"][0] = {"path": path, "rows_per_layer": 4}
        self.manifest.write_text(json.dumps(m))
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()) as err:
            self.run_search(self.root / "one")
        self.assertIn("rows_per_layer does not match", err.getvalue())

    def test_distinct_verified_model_file_required_if_requested(self):
        model = self.root / "model.gguf"
        model.write_bytes(b"fake gguf bytes")
        args = ["--manifest", str(self.manifest), "--baseline", str(self.base),
                "--budget", "32", "--out", str(self.root / "one"), "--check-model", str(model)]
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()) as err:
            search.main(args)
        self.assertIn("model digest does not match", err.getvalue())
        import hashlib
        m = json.loads(self.manifest.read_text())
        m["model_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
        self.manifest.write_text(json.dumps(m))
        search.main(args)
        data = json.loads((self.root / "one/search.json").read_text())
        self.assertTrue(data["model_hash_verified"])

    def test_one_training_trace_per_domain_is_insufficient(self):
        m = json.loads(self.manifest.read_text())
        m["domains"]["ja"]["train"].pop()
        self.manifest.write_text(json.dumps(m))
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()) as err:
            self.run_search(self.root / "one")
        self.assertIn("two training traces", err.getvalue())
        self.assertFalse((self.root / "one").exists())
