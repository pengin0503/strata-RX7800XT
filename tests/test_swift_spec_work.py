from pathlib import Path
import tempfile
import unittest

from tools import bench_swift_q4lite as bench
from tools import bench_swift_long as long


class SwiftSpecWork(unittest.TestCase):
    def test_rejects_and_cap_clipping_are_distinct_per_source_and_bin(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "trace"
            log.write_text("3 0 0 5.000 0 0 0 0\n4 2 1 7.500 0 0 0 0\n3 2 0 6.500 0 0 0 0\n")
            stdout = "speculation  4 rounds of 5, drafts accepted 4 of 7 (0.571)"
            bins = bench.decode_bins(log, stdout, 6, 3, 19.0)
            first, last = bins
            self.assertEqual((first["first_token"], first["last_token"], first["tokens"]), (2, 5, 4))
            self.assertEqual((last["first_token"], last["last_token"], last["tokens"]), (6, 6, 1))
            self.assertEqual(first["verify_work"]["verified_rows"], 7)
            self.assertEqual(first["verify_work"]["rejected_rows"], 3)
            self.assertEqual(first["verify_work"]["clipped_rows"], 0)
            self.assertEqual(last["verify_work"]["verified_rows"], 3)
            self.assertEqual(last["verify_work"]["rejected_rows"], 0)
            self.assertEqual(last["verify_work"]["clipped_rows"], 2)
            groups = first["verify_work"]["by_window"]
            self.assertEqual([(x["width"], x["suffix_tag"], x["round_us"]) for x in groups],
                             [(3, False, 5000), (4, True, 7500)])
            for b in bins:
                w = b["verify_work"]
                self.assertEqual(w["verified_rows"], b["tokens"] + w["rejected_rows"] + w["clipped_rows"])
                self.assertEqual(sum(x["round_us"] for x in w["by_window"]), b["round_us"])

    def test_long_report_preserves_count_denominators_for_each_run(self):
        size = long.BIN
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "trace"
            stdout = f"speculation  {size} rounds of 3, drafts accepted 0 of 0 (0.000)"
            log.write_text("1 0 0 1.000 0 0\n" * (size - 1))
            bins = bench.decode_bins(log, stdout, size, size, size - 1, plain=True)
        runs = [dict(side=s, decode_bins=bins, decode_ms=1000.0, process_seconds=2.0) for s in "ABBAAB"]
        untraced = {field: {**{side: {"median": value} for side in "AB"}, "paired_B_over_A": {"median": 1.0}}
                    for field, value in (("decode_ms", 1000.0), ("process_seconds", 2.0))}
        row = long.trace_summary(runs, size, untraced)["bins"][0]
        for side in "AB":
            self.assertEqual(row[side]["verify_work"][0]["verified_rows"], size - 1)
            self.assertEqual(row[side]["verify_work"][0]["rejected_rows"], 0)

        legacy = [dict(run, decode_bins=[{k: v for k, v in bins[0].items() if k != "verify_work"}])
                  for run in runs]
        self.assertNotIn("verify_work", long.trace_summary(legacy, size, untraced)["bins"][0]["A"])
        with self.assertRaisesRegex(ValueError, "incomplete verifier work"):
            long.trace_summary(runs[:1] + legacy[1:], size, untraced)

    def test_serial_metadata_arm_witnesses_continuations_on_both_sides(self):
        arm = "mtp-serial-meta"
        a, b = bench.arm_env(arm)
        self.assertEqual(a.items() ^ b.items(), {("STRATA_MTP_SERIAL_META", "0"), ("STRATA_MTP_SERIAL_META", "1")})
        self.assertEqual(a["STRATA_MTP_MULTI_COPY"], "1")
        self.assertEqual(a["STRATA_MTP_DIRECT_ROWS"], "1")
        self.assertIn(arm, long.UNTRACED_FIXED_ARMS)
        prefix = "strata mtp: serial metadata "
        totals = {"width": 3, "rounds": 4, "drafts": 6}
        baseline = prefix + "mode=0 rows=1 neural=2 copy_nodes=2\n" + prefix + "mode=0 rows=3 neural=2 copy_nodes=2"
        trial = baseline.replace("mode=0", "mode=1").replace("copy_nodes=2", "copy_nodes=1")
        gpu = "strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)\n"
        pairs = [dict(mtp_serial_meta=bench.mtp_serial_meta_evidence(gpu + d, side, totals),
                      speculation=totals, accepted_per_round=[0, 1, 2], draft_sources={"mtp": {"offered": 6}})
                 for side, d in zip("AB", (baseline, trial))]
        bench.candidate_pair(arm, *pairs)
        for bad in ("", trial.replace("neural=2", "neural=1"), trial.replace("copy_nodes=1", "copy_nodes=2"),
                    trial.replace("rows=3", "rows=1"), trial.replace("mode=1", "mode=0")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.mtp_serial_meta_evidence(gpu + bad, "B", totals)
        with self.assertRaises(ValueError):
            bench.mtp_serial_meta_evidence(gpu + trial, "B", dict(totals, drafts=5))
        with self.assertRaises(ValueError):
            bench.mtp_serial_meta_evidence(trial, "B", totals)
        pairs[1]["mtp_serial_meta"]["front_rows"] = [1]
        with self.assertRaises(ValueError):
            bench.candidate_pair(arm, *pairs)
