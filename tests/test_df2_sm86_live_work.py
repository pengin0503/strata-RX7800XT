"""CPU oracle for the plans called by the RTX 3060 DFlash2 engine."""
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

class Df2Plan(unittest.TestCase):
    def test_model_free_execution_plan(self):
        with tempfile.TemporaryDirectory() as d:
            exe = pathlib.Path(d) / "plan"
            subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                            "-I", str(ROOT / "engine/include"),
                            str(ROOT / "engine/tests/df2_sm86_live_work_test.cpp"),
                            "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)
