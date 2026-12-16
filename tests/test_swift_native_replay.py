"""Native --serve output checks: no weights, tokenizer or board required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import swift_window_report as window, swift_transfer as transfer, swift_effort_ab as effort

INFO = "INFO context=32768 kv=int8 spec=5 mtp_max=3 expert_slots=7400 lookup=0"
READY = "READY 32768 stop hold holdb"
DONE = "DONE 2 3 10.0 5.0 stop 1 2 0 6 8 3 0 0.0 3 0 chunk=8 experts_streamed=9 prefill_expert_bytes=0"
OUT = "\n".join((INFO, READY, "PP 3", "REUSED 0", "T 4", "T 5", DONE, ""))
PAIR = "strata mtp: fixed pair QKV mode=1 leg=0 rows=2\n"


class NativeReplay(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tok = Mock()
        self.tok.decode.return_value = "ok<|im_end|>"
        self.cases = [("math", "ok", True, [1, 2, 3])]
        (self.root / "mwide.err").write_text(PAIR)
        (self.root / "pair").write_text("1\n")

    def evaluate(self, out):
        (self.root / "mwide.out").write_text(out)
        return effort.evaluate(self.root, self.tok, self.cases)

    def test_effort_rejects_invalid_native_evidence(self):
        self.assertTrue(self.evaluate(OUT)[0]["correct"])
        for bad in (OUT.replace(INFO, ""), OUT.replace(INFO, INFO+" spec=5"),
                    OUT.replace("mtp_max=3", "mtp_max=1"), OUT.replace("lookup=0", "lookup=3"),
                    OUT.replace("int8", "int4"), OUT.replace("7400", "7100"),
                    OUT.replace("READY 32768", "READY 33792"), OUT.replace("REUSED 0", "REUSED 0\nREUSED 0"),
                    OUT + "REUSED 0\n", OUT + DONE, OUT.replace("T 5", "T 248320"),
                    OUT.replace("T 5", "T -1"), OUT.replace("T 5", "T 5 6"),
                    OUT.replace("5.0", "NaN"), OUT.replace("10.0", "-1"),
                    OUT.replace("stop", "length"), OUT.replace("stop 1 2", "stop 3 2"),
                    OUT.replace("stop 1 2", "stop 1 800"), OUT.replace("stop 1 2 0", "stop 1 2 1"),
                    OUT.replace("0.0 3 0", "0.0 2 0"), OUT.replace("3 0 0.0", "3 1 0.0"),
                    OUT.replace("0.0 3 0", "0.1 3 0"), OUT.replace("bytes=0", "bytes=16"),
                    OUT.split(" chunk=")[0], OUT + "ERR failed\n"):
            with self.subTest(out=bad), self.assertRaises(ValueError):
                self.evaluate(bad)

    def test_paired_qkv_needs_consistent_dispatch(self):
        for msg in ("", PAIR.replace("mode=1", "mode=0"), PAIR + PAIR.replace("mode=1", "mode=0")):
            (self.root / "mwide.err").write_text(msg)
            with self.subTest(msg=msg), self.assertRaises(ValueError):
                self.evaluate(OUT)

    def test_shared_transfer_checks_full_input_and_plain_route(self):
        p = self.root / "pbase.out"
        needle = OUT.replace("32768", "33792").replace("mtp_max=3", "mtp_max=1").replace(
            "2 3 10.0", "2 32768 10.0").replace("stop 1 2", "stop 0 0").replace("0.0 3 0", "0.0 32768 0")
        (self.root / "in").write_text("GEN 64 temperature=0 1" + ",1" * 32767 + "\nQUIT\n")
        with patch.object(transfer, "CASES", Mock(read_text=lambda: "[]")):
            p.write_text(needle)
            self.assertEqual(transfer.read_arm(self.root, "pbase", self.tok)[1], [4, 5])
            for bad in (needle.replace("stop 0 0", "stop 0 1"), needle.replace("bytes=0", "bytes=100"),
                        needle.replace("0.0 32768", "0.0 32767")):
                p.write_text(bad)
                with self.subTest(row=bad), self.assertRaises(ValueError):
                    transfer.read_arm(self.root, "pbase", self.tok)

    def test_replay_validates_reference_and_exact_request_before_scoring(self):
        data = Path("docs/bench-results")
        replay = json.loads((data / "native-lora-replay-20261216.json").read_text())
        ids = replay["reconstructed_inputs"]["trace2"]
        line = "GEN 384 temperature=0 " + ",".join(map(str, ids))
        p = self.root / "in"
        p.write_text(line + "\nQUIT\n")
        out = OUT.replace("2 3 10.0", f"2 {len(ids)} 10.0").replace("0.0 3 0", f"0.0 {len(ids)} 0")
        (self.root / "mwide.out").write_text(out)
        self.assertEqual(window.report(self.root, "mwide")[0]["case"], "trace2")
        for bad in [line, line.replace("384 ", "12 ") + "\nQUIT", line + "\nGEN 1 temperature=0 1\nQUIT",
                    line.replace("temperature=0", "temperature=1") + "\nQUIT"]:
            p.write_text(bad + "\n")
            with self.subTest(source=bad), self.assertRaises(ValueError):
                window.report(self.root, "mwide")


class WindowLaunch(unittest.TestCase):
    def test_script_rejects_conflicting_arms_before_launch_and_cleans_env(self):
        import os
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tools = root / "tools"
            tools.mkdir()
            for name in ("swift_quality_t1.env", "swift_window_ab.sh"):
                (tools / name).write_bytes((Path("tools") / name).read_bytes())
            (root / "docs").symlink_to(Path("docs").resolve())
            (tools / "swift_window_report.py").write_text("pass\n")
            def stub(path, body):
                path.write_text("#!/bin/bash\n" + body + "\n")
                path.chmod(0o700)
            stub(root / "awk", "echo 0")  # no dependence on host swap
            stub(root / "grep", "echo pswpin 0; echo pswpout 0")
            stub(root / "mktemp", 'echo "$PWD"')
            engine = root / "build-linux-gfx1101-q4lite" / "strata"
            engine.parent.mkdir()
            stub(engine, "echo run >> launched; env > launch-env")
            env = {"PATH": f"{root}:{Path(sys.executable).parent}:/usr/bin:/bin", "HOME": d,
                   "STRATA_LOGITS_DUMP": "old", "STRATA_FOO": "old", "HIP_LAUNCH_BLOCKING": "1"}
            def launch(*arms, **extra):
                return subprocess.run(["bash", "tools/swift_window_ab.sh", *arms], env={**env, **extra},
                                      cwd=root, capture_output=True, text=True, timeout=5)
            for arms, kwargs in [(("m", "m"), {}), (("p", "invalid"), {}),
                                 (("mwide",), {"PAIR_QKV": "2"}), (("mwide",), {"SUITE": "transfer"})]:
                with self.subTest(arms=arms):
                    self.assertEqual(launch(*arms, **kwargs).returncode, 2)
                    self.assertFalse((root / "launched").exists())
            result = launch("p")
            self.assertEqual(result.returncode, 0, result.stderr)
            active = (root / "launch-env").read_text().splitlines()
            self.assertIn("STRATA_HIP_SAFE_CAP_MIB=15360", active)
            self.assertIn(f"STRATA_DUMP_FIRST_LOGITS={root}/p", active)
            for var in ("STRATA_LOGITS_DUMP", "STRATA_FOO", "HIP_LAUNCH_BLOCKING"):
                self.assertFalse(any(line.startswith(var + "=") for line in active))
            stub(root / "awk", "exit 1")
            self.assertNotEqual(launch("p").returncode, 0)
            self.assertEqual((root / "launched").read_text().splitlines(), ["run"])
