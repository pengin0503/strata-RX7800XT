import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest


class TestMixTrack14RuntimeFacade(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.test_dir = pathlib.Path(__file__).resolve().parent
        cls.repo_root = cls.test_dir.parent
        cls.header_path = (
            cls.repo_root / "engine" / "src" / "mix" / "mix_track1_4_runtime_facade.hpp"
        )
        cls.cpp_path = cls.test_dir / "test_mix_track1_4_runtime_facade.cpp"
        cls.temp_dir = tempfile.TemporaryDirectory()
        ext = ".exe" if os.name == "nt" else ""
        cls.binary_path = (
            pathlib.Path(cls.temp_dir.name) / f"test_mix_track1_4_runtime_facade{ext}"
        )
        cls.gpp = shutil.which("g++")
        cls.compile_proc = None
        if cls.gpp:
            compile_cmd = [
                cls.gpp,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{cls.repo_root}",
                f"-I{cls.repo_root / 'engine' / 'include'}",
                str(cls.cpp_path),
                "-o",
                str(cls.binary_path),
            ]
            cls.compile_proc = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp_dir.cleanup()

    def test_files_exist(self) -> None:
        self.assertTrue(self.header_path.is_file(), f"Missing {self.header_path}")
        self.assertTrue(self.cpp_path.is_file(), f"Missing {self.cpp_path}")

    def test_compiles_cleanly_with_zero_warnings(self) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        self.assertEqual(
            self.compile_proc.returncode,
            0,
            f"g++ compilation failed:\nSTDOUT:\n{self.compile_proc.stdout}\nSTDERR:\n{self.compile_proc.stderr}",
        )
        self.assertEqual(
            self.compile_proc.stderr.strip(),
            "",
            f"Expected zero compiler warnings, got:\n{self.compile_proc.stderr}",
        )

    def test_cpp_e2e_suite_passes(self) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        self.assertEqual(
            self.compile_proc.returncode,
            0,
            "Cannot run binary because compilation failed.",
        )
        run_proc = subprocess.run(
            [str(self.binary_path)],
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
        expected_passes = [
            "[PASS] test_default_off_exact_baseline_mode",
            "[PASS] test_hard_lock_rejections",
            "[PASS] test_lora_auto_lang_gating_ja_vs_en_code",
            "[PASS] test_multiturn_e2e_session_spec_think_json_yarn512k",
            "ALL_TESTS_PASSED (4/4)",
        ]
        for line in expected_passes:
            self.assertIn(line, run_proc.stdout)


if __name__ == "__main__":
    unittest.main()
