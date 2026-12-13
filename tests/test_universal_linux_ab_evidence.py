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

    def parse(self, text, arm="BaselineOff", rc="0", peak="14200", spill="PASS",
              before="0 0 0", after="0 0 0", vm="0", pss="0", check_pss="0", rss="null"):
        path = self.records.with_suffix(".log")
        path.write_text(text, encoding="utf-8")
        status = run_block("PYPARSE", self.records, arm, "baseline", rc, "2", peak, spill, "0", path, before, after, vm, pss, check_pss, rss)
        rec = json.loads(self.records.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(status, rec["screen_status"])
        return rec

    def test_no_swap_vmstat_and_file_faults(self):
        log = TIMING + "TTFT: 165.3 ms"
        row = self.parse(log, before="4294967297 20 7", after="4294967297 20 88")
        self.assertEqual(row["screen_status"], "SCREENED")
        self.assertEqual(row["pgmajfault_delta"], 81)
        self.assertEqual(row["pswpin_delta"], 0)
        for bad in ("21 20 7", "20 21 7", "19 20 7", "20 20 6", "20 x 7", "20 20", "UNREADABLE"):
            self.assertNotEqual(self.parse(log, before="20 20 7", after=bad)["screen_status"], "SCREENED")
        self.assertEqual(self.parse(log, vm="1")["screen_status"], "FAIL")
        self.assertEqual(self.parse(log, pss="1", check_pss="1")["screen_status"], "FAIL")
        self.assertEqual(self.parse(log, pss="null")["screen_status"], "SCREENED")
        self.assertEqual(self.parse(log, pss="null", check_pss="1")["screen_status"], "UNMEASURED")
        row = self.parse(log, vm="null")
        self.assertIsNone(row["peak_vmswap_kib"])
        self.assertEqual(row["screen_status"], "UNMEASURED")

    def test_rss_is_diagnostic(self):
        log = TIMING + "TTFT: 165.3 ms"
        for val, expected in [("17800001", 17800001), ("null", None), ("bad", None)]:
            row = self.parse(log, rss=val)
            self.assertEqual(row["peak_process_rss_kib"], expected)
            self.assertEqual(row["screen_status"], "SCREENED")
        report = run_block("PYREPORT", self.records, "model", "binary", "stamp", "1", "single")
        self.assertIn("RSS KiB", report)
        self.assertIn("17800001", report)

    def test_proc_readers(self):
        root = self.records.parent
        functions = SCRIPT[SCRIPT.index("read_vmstat_triple()"):SCRIPT.index("# ---", SCRIPT.index("check_static_zero_ssd_env()"))]
        def run(command):
            return subprocess.check_output(["bash", "-c", functions + "\n" + command, "sh", str(root)], text=True).strip()
        vm = root / "vmstat"
        vm.write_text("pgmajfault 43\npswpin 4294967298\npswpout 9\n")
        self.assertEqual(run('read_vmstat_triple "$1/vmstat"'), "4294967298 9 43")
        for invalid in ("pswpin 0\npgmajfault 22\n", "pswpout invalid\n", "pswpin 1\npswpin 0\npswpout 0\npgmajfault 3\n"):
            vm.write_text(invalid)
            self.assertEqual(run('read_vmstat_triple "$1/vmstat"'), "UNREADABLE")
        (root / "meminfo").write_text("SwapTotal: 0 kB\n")
        self.assertEqual(run('unset STRATA_DRIVE_TEMP; check_static_zero_ssd_env "$1/meminfo"'), "PASS")
        (root / "meminfo").write_text("SwapTotal: 1 kB\n")
        self.assertNotEqual(run('check_static_zero_ssd_env "$1/meminfo"'), "PASS")
        # A zero in timeout's own status is no evidence for its workload.
        for pid, child in ((11, "12 "), (12, "")):
            folder = root / str(pid)
            task = folder / "task" / str(pid)
            task.mkdir(parents=True)
            (task / "children").write_text(child)
            (folder / "exe").write_text("fixture")
            (folder / "status").write_text(f"PPid: 11\nVmSwap: {int(pid == 12)} kB\n")
            (folder / "smaps_rollup").write_text(f"SwapPss: {3 if pid == 12 else 0} kB\n")
        self.assertEqual(run('read_workload_swap 11 "$1" 1 "$1/12/exe"'), "1 3 null")
        (root / "12" / "status").write_text("PPid: 11\nVmSwap: 1 kB\nVmHWM: 28303 kB\nVmRSS: 20100 kB\n")
        self.assertEqual(run('read_workload_swap 11 "$1" 0 "$1/12/exe"'), "1 null 28303")
        (root / "12" / "status").write_text("PPid: 11\nVmSwap: 1 kB\nVmRSS: 28303 kB\n")
        (root / "12" / "smaps_rollup").write_text("")
        self.assertEqual(run('read_workload_swap 11 "$1" 1 "$1/12/exe"'), "1 null 28303")
        self.assertEqual(run('read_workload_swap 11 "$1" 1 "$1/11/exe"'), "null null null")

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
