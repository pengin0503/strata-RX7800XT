"""Check the no-model board runner launches only the dedicated HIP fixtures."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "tools" / "RUN-NEMOCHONK-BOARD-LINUX.sh"


class NanoBoardRunner(unittest.TestCase):
    def test_rejects_architecture_override_before_launching_anything(self):
        proc = subprocess.run(["bash", RUN], env=dict(os.environ, HSA_OVERRIDE_GFX_VERSION="11.0.1"),
                              text=True, capture_output=True, timeout=15)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("Unset HSA_OVERRIDE_GFX_VERSION", proc.stderr)

    @unittest.skipIf(not Path("/proc/swaps").exists() or
                     len(Path("/proc/swaps").read_text().splitlines()) != 1,
                     "runner intentionally refuses active swap")
    def test_board_check_uses_strict_ctest_and_propagates_failure(self):
        with tempfile.TemporaryDirectory(prefix="nano board ") as name:
            tmp = Path(name)
            calls = tmp / "log.jsonl"
            env = dict(os.environ, PATH=str(tmp) + os.pathsep + os.environ["PATH"], CALLS=str(calls))
            env.pop("HSA_OVERRIDE_GFX_VERSION", None)
            for tool in ("cmake", "ctest"):
                p = tmp / tool
                p.write_text(
                    "#!/usr/bin/env python3\n"
                    "import json,os,sys\n"
                    "with open(os.environ['CALLS'],'a') as f:\n"
                    " print(json.dumps([sys.argv,os.environ.get('STRATA_REQUIRE_RX7800XT')]),file=f)\n"
                    "if sys.argv[0].endswith('ctest'): sys.exit(9)\n"
                )
                p.chmod(0o700)
            build = tmp / "my build"
            proc = subprocess.run(["bash", RUN, build], env=env, text=True, capture_output=True, timeout=15)
            self.assertEqual(proc.returncode, 9, proc.stderr)
            configure, compile_, ctest = map(json.loads, calls.read_text().splitlines())
            self.assertEqual(configure[0][1:5], ["-S", str(ROOT / "engine/src/nemochonk/board_tests"),
                                                 "-B", str(build)])
            self.assertEqual(compile_[0][1:3], ["--build", str(build)])
            self.assertEqual(ctest[1], "1")
            self.assertIn("--no-tests=error", ctest[0])
            self.assertIn("^nemochonk_board_(router|gdp|dsa|prefill|dequant)$", ctest[0])
