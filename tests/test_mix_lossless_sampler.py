import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class TestMixLosslessSamplerCpp(unittest.TestCase):
    def test_compile_and_run_cpp_suite(self) -> None:
        gpp = shutil.which("g++")
        if not gpp:
            self.skipTest("g++ not available on this host")
        test_dir = Path(__file__).resolve().parent
        repo_root = test_dir.parent
        cpp_src = test_dir / "test_mix_lossless_sampler.cpp"
        self.assertTrue(cpp_src.is_file(), f"Missing C++ test source: {cpp_src}")

        with tempfile.TemporaryDirectory() as tmpdir:
            ext = ".exe" if os.name == "nt" else ""
            binary = os.path.join(tmpdir, f"test_mix_lossless_sampler{ext}")
            compile_cmd = [
                gpp,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                f"-I{repo_root}",
                str(cpp_src),
                "-o",
                binary,
            ]
            compile_proc = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                compile_proc.returncode,
                0,
                f"g++ compilation failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
            )
            self.assertEqual(
                compile_proc.stderr.strip(),
                "",
                f"Expected zero compiler warnings, got:\n{compile_proc.stderr}",
            )

            run_proc = subprocess.run(
                [binary],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                run_proc.returncode,
                0,
                f"C++ test binary failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
            )
            self.assertIn("ALL C++ TESTS PASSED", run_proc.stdout)
            print(run_proc.stdout, end="")


if __name__ == "__main__":
    unittest.main()
