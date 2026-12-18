"""Differential tests for the non-runtime Swift QSA planning prototypes."""
import random
import unittest
from tools.research import swift_qsa_certificates as qsa


class QsaCertificateModels(unittest.TestCase):
    def test_exact_union(self):
        rng = random.Random(19)
        for _ in range(600):
            rows = [rng.sample(range(80), rng.randrange(20)) for _ in range(rng.randrange(1, 9))]
            slots = rng.randrange(81)
            feasible = [n for n in range(len(rows) + 1)
                        if len(set().union(*rows[:n])) <= slots]
            self.assertEqual(qsa.fitting_prefix(rows, slots), max(feasible))
        for starts, n in [([0, 16, 32], 3), ([0, 256, 511], 3),
                          ([0, 256, 512], 2), ([0, 513, 1026], 1)]:
            self.assertEqual(qsa.fitting_prefix([range(s, s + 513) for s in starts], 1024), n)

    def test_box_topk_matches_all_keys(self):
        rng = random.Random(23)
        for _ in range(80):
            keys = [[rng.randrange(-3, 4) for _ in range(8)] for _ in range(71)]
            q = [[rng.randrange(-5, 6) for _ in range(8)] for _ in range(4)]
            k = rng.randrange(1, len(keys) + 1)
            expected = sorted(range(len(keys)), key=lambda i: (-qsa.score(q, keys[i]), i))[:k]
            got, reads = qsa.certified_topk(q, keys, k, 16)
            self.assertEqual(got, expected)
            self.assertLessEqual(reads, len(keys))

    def test_strict_cutoff_and_clustered_savings(self):
        queries = [[1, 0]] * 4
        keys = [[0, 0]] * 24 + [[100, 0]] * 8
        self.assertEqual(qsa.certified_topk(queries, keys, 5, 8), (list(range(24, 29)), 8))
        self.assertEqual(qsa.certified_topk(queries, [[0, 0]] * 32, 5, 8), (list(range(5)), 32))
