"""Run the Linux harness' actual parser and report over logs, without GPU or /proc."""

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

SCRIPT = (pathlib.Path(__file__).resolve().parents[1] / "tools" /
          "BENCH-UNIVERSAL-MODEL-AGNOSTIC-AB-LINUX.sh").read_text(encoding="utf-8")
TIMING = ("prefill 128 tokens in 132.1 ms -> 968.96 tok/s\n"
          "decode 64 tokens in 1300.0 ms -> 49.23 tok/s\n")


def run_block(label, *args):
    code = SCRIPT.split("<<'" + label + "'\n", 1)[1].split("\n" + label + "\n", 1)[0]
    return subprocess.check_output([sys.executable, "-c", code, *args], text=True).strip()


class UniversalEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.records = pathlib.Path(tmp.name) / "records.jsonl"

    def parse(self, text, arm="BaselineOff", rc="0", peak="14200", spill="PASS"):
        path = self.records.with_suffix(".log")
        path.write_text(text, encoding="utf-8")
        status = run_block("PYPARSE", self.records, arm, "baseline", rc, "2", peak, spill, "0", path)
        rec = json.loads(self.records.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(status, rec["screen_status"])
        return rec

    def test_prefill_is_not_ttft(self):
        row = self.parse(TIMING)
        self.assertIsNone(row["ttft_ms"])
        self.assertEqual(row["screen_status"], "UNMEASURED")
        good = self.parse(TIMING + "TTFT: 165.3 ms", arm="candidate")
        self.assertEqual(good["ttft_ms"], 165.3)
        self.assertEqual(good["screen_status"], "SCREENED")
        report = run_block("PYREPORT", self.records, "model", "binary", "stamp", "1", "single")
        self.assertIn("| UNMEASURED |", report)
        self.assertIn("| SCREENED |", report)
        self.assertNotIn("0.00%", report)  # no deltas against an incomplete baseline

    def test_inline_ttft_and_incomplete_runs(self):
        log = TIMING.replace("968.96 tok/s", "968.96 tok/s (time to first token 145.0 ms)")
        self.assertEqual(self.parse(log)["ttft_ms"], 145.0)
        self.assertEqual(self.parse("")["screen_status"], "UNMEASURED")
        self.assertEqual(self.parse(log, peak="null")["screen_status"], "UNMEASURED")
        self.assertEqual(self.parse(log.replace("49.23", "0.0"))["screen_status"], "UNMEASURED")
        self.assertEqual(self.parse(log, rc="7")["screen_status"], "ERR(7)")
        self.assertEqual(self.parse(log, spill="FAIL")["screen_status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
