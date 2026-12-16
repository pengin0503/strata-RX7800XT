"""Native wire and host gates. No GPU, model, or 24-hour claim."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import bench_swift_stability as soak


DONE = "DONE 2 3 10.0 5.0 length 1 2 0 6 8 3 0 0.0 3 0 chunk=8 experts_streamed=9 prefill_expert_bytes=0"
ENGINE = """
import json
import subprocess
import sys
from pathlib import Path
import time
print('READY 40960 stop', flush=True)
for line in sys.stdin:
    if line.strip() == 'QUIT':
        break
    assert line.strip() == 'GEN 2 temperature=0 1,2,3'
    time.sleep(0.02)
    print('T 4\\nT 5\\n' + sys.argv[1], flush=True)
"""


class NativeSoak(unittest.TestCase):
    def test_done_requires_cold_exact_native_completion_without_spill(self):
        got = soak.done_metrics(DONE, 3, 2)
        self.assertEqual(got["decode_ms"], 5)
        self.assertEqual(got["offered"], 2)
        self.assertEqual(got["expert_blobs_copied"], 9)
        for row in (
            DONE.replace("length", "stop"),
            DONE.replace("1 2 0 6", "1 2 1 6"),
            DONE.replace("6 8 3 0", "6 8 3 1"),
            DONE.replace("0.0 3", "0.01 3"),
            DONE.replace("prefill_expert_bytes=0", "prefill_expert_bytes=1"),
            DONE.split(" prefill_expert_bytes=", 1)[0],
            DONE.replace("0.0 3 0", "0.0 2 0"),
            DONE.replace("5.0", "nan"),
            DONE + " chunk=8",
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                soak.done_metrics(row, 3, 2)
        with self.assertRaises(ValueError):
            soak.done_metrics(DONE, 3, 1)

    def test_exact_repeated_wire_and_clean_shutdown(self):
        with soak.Engine([sys.executable, "-u", "-c", ENGINE, DONE], None, 1) as engine:
            engine.ready(40960)
            for _ in range(3):
                self.assertEqual(engine.generate(b"1,2,3", 3, [4, 5])["decode_ms"], 5)
            engine.finish()

    def test_engine_disposes_child_on_partial_start(self):
        engine = soak.Engine([sys.executable, "-c", "import time;time.sleep(1)"], None, 2)
        try:
            with patch.object(soak.os, "set_blocking", side_effect=OSError("pipe")), self.assertRaises(OSError):
                with engine:
                    self.fail("bad child setup")
            self.assertIsNotNone(engine.proc.poll())
            self.assertTrue(engine.proc.stdin.closed and engine.proc.stdout.closed)
        finally:
            if engine.proc.poll() is None:
                engine.__exit__()

    def test_stale_replies_and_proposal_counts_fail_closed(self):
        for text in ("REUSED 1\\n", "REUSED 0\\nREUSED 0\\n", "T\\n"):
            source = ENGINE.replace("T 4", text + "T 4")
            with self.subTest(text=text), self.assertRaises(ValueError):
                with soak.Engine([sys.executable, "-u", "-c", source, DONE], None, 1) as engine:
                    engine.ready(40960)
                    engine.generate(b"1,2,3", 3, [4, 5])
        self.assertEqual(soak.done_metrics(DONE.replace("1 2 0 6", "1 4 0 6"), 3, 2)["offered"], 4)
        with self.assertRaises(ValueError):
            soak.done_metrics(DONE.replace("1 2 0 6", "1 5 0 6"), 3, 2)

    def test_native_output_must_follow_full_prompt_write(self):
        source = ("import time,sys;print('READY 40960 stop\\nT 4\\nT 5\\n'+sys.argv[1],flush=True);"
                  "time.sleep(1)")
        with self.assertRaisesRegex(ValueError, "before full"):
            with soak.Engine([sys.executable, "-u", "-c", source, DONE], None, 1) as engine:
                engine.ready(40960)
                engine.generate(b"1,2,3", 3, [4, 5])

    def test_shutdown_rejects_a_late_native_token(self):
        source = ENGINE.replace(" + sys.argv[1], flush=True)",
                                " + sys.argv[1] + '\\nT 6', flush=True)")
        with self.assertRaisesRegex(ValueError, "late native response"):
            with soak.Engine([sys.executable, "-u", "-c", source, DONE], None, 1) as engine:
                engine.ready(40960)
                engine.generate(b"1,2,3", 3, [4, 5])
                engine.finish()

    def test_bad_id_and_hung_request_terminate_child(self):
        for source, error in ((ENGINE.replace("T 5", "T 8"), "token mismatch"),
                              (ENGINE.replace("0.02", "10"), "deadline")):
            with self.subTest(error=error):
                with self.assertRaisesRegex(ValueError, error):
                    with soak.Engine([sys.executable, "-u", "-c", source, DONE], None, .15) as engine:
                        engine.ready(40960)
                        engine.generate(b"1,2,3", 3, [4, 5])
                self.assertIsNotNone(engine.proc.poll())

    def test_stdin_backpressure_is_bounded_even_before_one_token(self):
        child = "import time;print('READY 40968 stop',flush=True);time.sleep(10)"
        with self.assertRaisesRegex(ValueError, "deadline"):
            with soak.Engine([sys.executable, "-u", "-c", child], None, .15) as engine:
                engine.ready(40968)
                engine.generate(b"1," * 300000 + b"2", 300001, [4, 5])
        self.assertIsNotNone(engine.proc.poll())

    def test_hashed_dry_run_does_not_launch_and_applies_serve_headroom(self):
        from tests import test_bench_swift_long
        f = test_bench_swift_long.SwiftLong()
        f.setUp()
        try:
            p = f.paths
            p["binary"].write_text("#!/usr/bin/env python3\nraise SystemExit(99)\n")
            cases = {}
            for name, (lo, _, count) in soak.CASE_LIMITS.items():
                ip = p["ja"].with_name(f"{name}-prompt.ids")
                ep = p["ja"].with_name(f"{name}-expected.ids")
                ip.write_text(f"{len(cases) + 1} " + "1 " * (lo - 1))
                ep.write_text("17 " * count)
                cases[name] = {"prompt": ip.name, "expected": ep.name}
            manifest = p["ja"].with_name("native-soak.json")
            manifest.write_text(json.dumps(cases))
            args = [word for k in ("binary", "native", "pack", "ple", "mtp", "vocab", "profile", "out")
                    for word in ("--" + k, str(p[k]))]
            args += ["--workload", str(manifest), "--mode", "plain", "--expert-cache-slots", "4000",
                     "--card", "card1", "--max-context", "40968"]
            cmd = [sys.executable, "-B", str(Path(soak.__file__)), *args]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            self.assertEqual(out.returncode, 0, out.stderr)
            plan = json.loads(out.stdout)
            self.assertEqual(plan["status"], "dry-run")
            self.assertEqual(plan["token_counts"]["long"], [32768, 8192])
            self.assertIn("--serve", plan["command"])
            self.assertEqual(plan["command"][plan["command"].index("--ple-io") + 1], "direct")
            self.assertNotIn("STRATA_STRICT_ZERO_SSD", plan["env"])
            self.assertNotIn("--mtp", plan["command"])
            self.assertFalse(plan["hardware_target_certified"])
            self.assertFalse(p["out"].exists())
            bad = cmd.copy()
            bad[-1] = "40960"
            self.assertNotEqual(subprocess.run(bad, capture_output=True, timeout=30).returncode, 0)
            self.assertNotEqual(subprocess.run(cmd + ["--seconds", "86399"], capture_output=True,
                                               timeout=30).returncode, 0)
        finally:
            f.doCleanups()

    def test_bounded_report_keeps_native_loop_and_reports_no_target_certification(self):
        source = r"""
import sys
print('strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)')
print('strata generate: expert cache 4000 slots, 4.00 GiB of VRAM; policy is')
print('strata generate: pre-filled 4000 of 4000 slots from the profile in 1.0 s (4000 MB/s); slot 0 verified')
print('strata generate: resident RAM mode: 6.00 GiB of experts in RAM (page-locked), 4000 in the GPU cache; adaptive swaps off')
print('strata generate: native pack: pack experts (largest blob 1.0 MB)')
print('strata generate: PLE on, table 8 rows of ple')
print('READY 40968 stop', flush=True)
for line in sys.stdin:
    if line.strip() == 'QUIT':
        break
    assert line.strip() == 'GEN 2 temperature=0 1,2,3'
    print('T 4\nT 5\n' + sys.argv[1], flush=True)
"""
        cmd = [sys.executable, "-u", "-c", source, DONE.replace("length 1 2", "length 0 0")]
        cases = {"ja": (b"1,2,3", 3, [4, 5])}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            a = SimpleNamespace(run=True, vram_profile="display", mode="plain", seconds=0,
                                rss_growth_mib=4, vram_growth_mib=4, rate_drop=.05,
                                card="card1", out=out, timeout=2, max_context=40968,
                                expert_cache_slots=4000, pack=Path("pack"), ple=Path("ple"))
            with (patch.object(soak, "prepare", return_value=({}, cases, cmd, {})),
                  patch.object(soak, "physical_device", return_value=(Path("0000:01:00.0"), None, None)),
                  patch.object(soak, "write_bytes", return_value=0),
                  patch.object(soak.bench, "swap", return_value=(0, 0, 0)),
                  patch.object(soak.bench, "swap_used_kib", return_value=0),
                  patch.object(soak, "sample", return_value={"rss_kib": 1000, "vram_b": 1200,
                                                            "temp_milli_c": 30000, "board_power_uw": 10000})):
                result = soak.run(a)
            self.assertEqual(result["status"], "sampled stability passed")
            self.assertFalse(result["hardware_target_certified"])
            self.assertEqual(result["completed_cycles"], 9)
            self.assertEqual(len((out / "cycles.jsonl").read_text().splitlines()), 9)
            self.assertFalse((out / "diagnostics-tail.txt").exists())
            self.assertEqual(json.loads((out / "report.json").read_text()), result)

    def test_fail_closed_steady_state_and_absolute_target_is_separate(self):
        def cycle(rss, vram, decode, offered=2):
            return {"rss_kib": rss, "vram_b": vram,
                    "cases": {"ja": {"decode_ms": decode, "prefill_ms": 5, "offered": offered}}}
        rows = [cycle(100, 1000, 5)] * 4 + [cycle(105, 1010, 5)] * 4
        self.assertEqual(soak.steady(rows, 10, 20, .05), [])
        for last, flag in ((cycle(111, 1000, 5), "rss"),
                           (cycle(100, 1021, 5), "vram"),
                           (cycle(100, 1000, 6), "ja.decode_ms")):
            self.assertIn(flag, soak.steady(rows[:4] + [last] * 4, 10, 20, .05))
        self.assertIsNone(soak.steady(rows[:3], 10, 20, .05))


if __name__ == "__main__":
    unittest.main()
