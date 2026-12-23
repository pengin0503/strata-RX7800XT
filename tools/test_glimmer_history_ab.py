import unittest

from glimmer_history_ab import committed_rows, parse_answer, check_kld, arm_env


class HistoryTraceTests(unittest.TestCase):
    def test_swa_axis(self):
        source = {"STRATA_GLIMMER_HISTORY": "1", "STRATA_GLIMMER_SWA_FLASH2": "1"}
        a = arm_env(source, "swa", 0)
        b = arm_env(source, "swa", 1)
        self.assertEqual(a["STRATA_GLIMMER_HISTORY"], "1")
        self.assertEqual(a["STRATA_GLIMMER_SWA_FLASH2"], "0")
        self.assertEqual(a["STRATA_GLIMMER_SWA_PREFILL_SHARE"], "0")
        self.assertEqual(b["STRATA_GLIMMER_SWA_PREFILL_SHARE"], "1")
        self.assertEqual(a.keys(), b.keys())
        self.assertEqual(source["STRATA_GLIMMER_SWA_FLASH2"], "1")

    def test_residency_axis(self):
        env = arm_env({"STRATA_GLIMMER_DF2_PREFILL_OFFLOAD_MIN": "0"}, "residency", 1)
        self.assertNotIn("STRATA_GLIMMER_DF2_PREFILL_OFFLOAD_MIN", env)
        self.assertEqual(env["STRATA_GLIMMER_DF2_KEEP_IF_FITS"], "1")

    def test_preserve_whitespace(self):
        self.assertEqual(parse_answer("  Output :  a \n\n"), " a \n")

    def test_bad_kld(self):
        check_kld([0.0, 0.006])
        for v in (float("nan"), float("inf"), 0.0061):
            with self.assertRaises(RuntimeError):
                check_kld([0.0, v])

    def test_reject_and_stop(self):
        # Each tuple gives absolute position, verify width and committed count.
        self.assertEqual(committed_rows([(100, 8, 2), (102, 16, 7)], 5),
                         [0, 1, 8, 9, 10])

    def test_inconsistent_trace(self):
        for trace in ([(12, 8, 1), (14, 8, 3)], [(0, 16, 17)], [(8, 8, 0)], [(0, 8, 1)]):
            with self.assertRaises(ValueError):
                committed_rows(trace, 4)


if __name__ == "__main__":
    unittest.main()
