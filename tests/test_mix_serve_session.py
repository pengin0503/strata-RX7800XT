import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest


class TestMixServeSession(unittest.TestCase):
    def test_compile_zero_warnings_and_run(self) -> None:
        test_dir = pathlib.Path(__file__).resolve().parent
        repo_root = test_dir.parent
        cpp_source = test_dir / "test_mix_serve_session.cpp"
        header_path = repo_root / "engine" / "src" / "mix" / "mix_serve_session.hpp"

        self.assertTrue(header_path.is_file(), f"Missing header: {header_path}")
        self.assertTrue(cpp_source.is_file(), f"Missing C++ test: {cpp_source}")

        gpp = shutil.which("g++")
        if not gpp:
            self.skipTest("g++ not available on this host")
        with tempfile.TemporaryDirectory() as tmpdir:
            ext = ".exe" if os.name == "nt" else ""
            binary_path = pathlib.Path(tmpdir) / f"test_mix_serve_session{ext}"
            compile_cmd = [
                gpp,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                f"-I{repo_root}",
                str(cpp_source),
                "-o",
                str(binary_path),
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
                f"Compilation failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
            )
            self.assertEqual(
                compile_proc.stderr.strip(),
                "",
                f"Expected zero compiler warnings, got:\n{compile_proc.stderr}",
            )

            run_proc = subprocess.run(
                [str(binary_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                run_proc.returncode,
                0,
                f"Test binary failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
            )
            self.assertIn("ALL_TESTS_PASSED", run_proc.stdout)
            self.assertIn("[PASS] test_strict_resume_prefix_extension", run_proc.stdout)
            self.assertIn("[PASS] test_gdn_checkpoint_rollback_and_session", run_proc.stdout)
            self.assertIn("[PASS] test_gdn_checkpoint_ram_cap_eviction", run_proc.stdout)
            self.assertIn("[PASS] test_startup_slab_coalescer_20480_to_40", run_proc.stdout)


if __name__ == "__main__":
    unittest.main()
