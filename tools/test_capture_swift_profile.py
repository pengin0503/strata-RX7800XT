"""CPU-only: fake the native serve protocol, not the capture code or profile parser."""
import json
from unittest.mock import patch
import unittest

if __package__:
    from . import capture_swift_profile as capture
    from .test_bench_swift_q4lite import SwiftFiles
else:
    import capture_swift_profile as capture
    from test_bench_swift_q4lite import SwiftFiles

from make_profile import write_profile  # terminal/tools on path via bench_swift_q4lite

SERVE = """#!/usr/bin/env python3
from pathlib import Path
import sys
target = Path(sys.argv[sys.argv.index('--expert-profile-save') + 1])
assert '--serve' in sys.argv and '--tokens-file' not in sys.argv
assert sys.argv[sys.argv.index('--ple-io') + 1] == 'direct'
print('strata mtp: draft head over 4 tokens (1 MiB)', file=sys.stderr)
print('INFO kv=int8 expert_slots=9700 experts=10240')
print('READY 32768 stop hold holdb', flush=True)
for prompt in ['1,2,3', '2,1,3']:
    assert input() == 'GEN 256 ' + prompt
    print('RESUME 0')
    print('PP 2 2 20 100')
    print('REUSED 0')
    for i in range(256):
        print('T 2')
    print('DONE 256 3 10.1 11.1 length 60 80 0 130 150 20 0 0.0 2 0 chunk=2 experts_streamed=10', flush=True)
    print('strata serve: resident RAM: 1.0 GiB of experts in RAM, 10 exchanged with the VRAM tier, 0 blob reads from the file', file=sys.stderr)
    print('strata serve: expert tiers: GPU 130 hits this request; since the start RAM 22 blobs, files 0 blobs 0.0 MB read', file=sys.stderr)
assert input() == 'QUIT'
target.write_bytes(Path(__file__).with_name('learned').read_bytes())
print('strata serve: expert profile saved to ' + str(target) + ' (exit)', file=sys.stderr)
"""


class Capture(SwiftFiles):
    def setUp(self):
        super().setUp()
        p = self.paths
        self.root = p["out"].parent
        p["binary"].write_text(SERVE)
        self.learned = self.root / "learned"
        all_pairs = [divmod(i, 256) for i in range(10240)]
        write_profile(p["profile"], all_pairs, 256, 40)
        write_profile(self.learned, all_pairs[::-1], 256, 40)
        self.code = self.root / "code"
        self.holdout = self.root / "held out"
        self.code.write_text("2 1 3")
        self.holdout.write_text("3 2 1")
        self.args = [arg for k, v in p.items() if k != "tokens" for arg in ("--" + k, str(v))]
        self.args += ["--train-ja", str(p["tokens"]), "--train-code", str(self.code),
                      "--holdout", str(self.holdout)]
        self.out = p["out"]
        self.published = self.out / "swift.bin"

    def start(self, *args, swap=((3, 4, 0), (3, 4, 0))):
        with patch.object(capture.bench, "swap", side_effect=swap):
            return capture.main(self.args + list(args))

    def test_capture_then_held_out_plan_never_sent_to_engine(self):
        prior = self.paths["profile"].read_bytes()
        self.assertEqual(self.start("--dry-run"), 0)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.start(), 0, self.stderr.getvalue())
        self.assertEqual(self.published.read_bytes(), self.learned.read_bytes())
        report = json.loads((self.out / "capture.json").read_text())
        self.assertEqual(len(report["requests"]), 2)
        self.assertEqual(report["requests"][0]["generated"], 256)
        argv = report["comparisons"][0]
        self.assertIn(str(self.holdout), argv)
        self.assertIn(str(self.published), argv)
        self.assertNotIn("--expert-profile-save", argv)
        self.assertNotEqual(self.start(), 0)  # refuse reused output
        self.assertEqual(self.paths["profile"].read_bytes(), prior)

    def test_swap_used_before_capture_counts_even_if_freed(self):
        with patch.object(capture.bench, "swap_used_kib", side_effect=[128, 0]):
            self.assertEqual(self.start(), 0, self.stderr.getvalue())
        report = json.loads((self.out / "capture.json").read_text())
        self.assertFalse(report["zero_ssd_pass"])

    def test_major_faults_are_reported_as_environment_not_expert_spill(self):
        with patch.object(capture.bench, "swap_used_kib", return_value=0):
            self.assertEqual(self.start(swap=((3, 4, 123), (3, 4, 126))), 0, self.stderr.getvalue())
        report = json.loads((self.out / "capture.json").read_text())
        self.assertTrue(report["zero_ssd_pass"])
        self.assertEqual(report["pgmajfault_delta"], 3)

    def test_reject_duplicate_ids_before_creating_dir(self):
        self.holdout.write_text("1,  2\n3")
        self.assertNotEqual(self.start(), 0)
        self.assertFalse(self.out.exists())
        self.holdout.write_text("0 1 4")
        self.assertNotEqual(self.start(), 0)
        self.assertFalse(self.out.exists())

    def test_abort_without_publishing(self):
        for i, (old, new) in enumerate((
                ("READY 32768", "ERR unsupported"), ("T 2", "T 4"),
                ("0 blob reads", "1 blob reads"), ("expert_slots=9700", "expert_slots=10240"),
                ("length 60", "nonfinite 60"), ("256 3 10.1", "256 4 10.1"),
                ("20 0 0.0", "20 1 3.0"), ("files 0", "files 3"),
                ("profile saved", "not saved"), ("target.write_bytes", "# no profile"),
                ("target.write_bytes", "sys.exit(2); target.write_bytes"))):
            with self.subTest(old=old):
                self.paths["binary"].write_text(SERVE.replace(old, new))
                out = self.root / str(i)
                self.assertNotEqual(self.start("--out", str(out)), 0)
                self.assertFalse((out / "swift.bin").exists())
        self.paths["binary"].write_text(SERVE)
        self.assertNotEqual(self.start(swap=((3, 4, 0), (3, 5, 0))), 0)
        self.assertFalse(self.published.exists())

    def test_profile_integrity(self):
        valid = self.learned.read_bytes()
        for i, data in enumerate((self.paths["profile"].read_bytes(), valid[:-2],
                                  valid[:24] + valid[28:32] + valid[28:], valid[:-4] + b"XXXX")):
            with self.subTest(i=i):
                self.learned.write_bytes(data)
                out = self.root / str(i)
                self.assertNotEqual(self.start("--out", str(out)), 0)
                self.assertFalse((out / "swift.bin").exists())


    def test_vram_profile_auto_and_swap_used_guard(self):
        evidence = {"cap_mib": 15872, "reason": "fixture", "pci": "0000:03:00.0"}
        with patch.object(capture.bench, "detect_vram", return_value=evidence):
            self.assertEqual(self.start("--dry-run", "--vram-profile", "auto"), 0)
        plan = json.loads(self.stdout.getvalue())
        self.assertEqual(plan["profile"], "Linux-ROCm10.2-headless")
        self.assertEqual(plan["env"]["STRATA_HIP_SAFE_CAP_MIB"], "15872")
        self.assertIn("--vram-profile", plan["comparisons"][0])

        # Hotplug drop from 15872 -> 15360 before serve must abort without creating output dir.
        with patch.object(capture.bench, "detect_vram", side_effect=[
                {"cap_mib": 15872, "pci": "0000:03:00.0"}, {"cap_mib": 15360}]):
            self.assertNotEqual(self.start("--vram-profile", "auto"), 0)
            self.assertFalse(self.out.exists())

        # SwapUsed growth during capture must abort without publishing swift.bin.
        with patch.object(capture.bench, "swap", return_value=(0, 0, 0)), patch.object(capture.bench, "swap_used_kib", side_effect=[0, 128]):
            out = self.root / "swap-grow"
            self.assertNotEqual(capture.main(self.args + ["--out", str(out)]), 0)
            self.assertFalse((out / "swift.bin").exists())



    def test_rejects_nonfinite_or_negative_done_timings(self):
        for i, replacement in enumerate(("256 3 nan 11.1", "256 3 10.1 -1.0", "20 0 nan")):
            with self.subTest(replacement=replacement):
                old = "256 3 10.1 11.1" if replacement.startswith("256") else "20 0 0.0"
                self.paths["binary"].write_text(SERVE.replace(old, replacement))
                out = self.root / f"bad-timing-{i}"
                self.assertNotEqual(self.start("--out", str(out)), 0)
                self.assertFalse((out / "swift.bin").exists())


if __name__ == "__main__":
    unittest.main()
