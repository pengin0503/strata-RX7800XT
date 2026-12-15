import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


EXPECTED_TESTS = [
    "test_mix_composite_drafter",
    "test_mix_longctx_yarn_leansparse",
    "test_mix_lossless_sampler",
    "test_mix_quality_guards",
    "test_mix_serve_session",
    "test_mix_track1_4_runtime_facade",
    "test_adversarial_cpp_edge_cases",
    "test_adversarial_mix_numerical_safety",
]


class TestCMakeHardwareFreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tests_dir = pathlib.Path(__file__).resolve().parent
        cls.repo_root = cls.tests_dir.parent
        cls.cmakelists_path = cls.repo_root / "engine" / "CMakeLists.txt"
        cls.module_path = cls.repo_root / "engine" / "cmake" / "HardwareFreeTests.cmake"
        cls.cmakelists_text = cls.cmakelists_path.read_text(encoding="utf-8")
        cls.module_text = cls.module_path.read_text(encoding="utf-8")

    def test_files_exist(self) -> None:
        self.assertTrue(self.cmakelists_path.is_file(), f"Missing {self.cmakelists_path}")
        self.assertTrue(self.module_path.is_file(), f"Missing {self.module_path}")
        for name in EXPECTED_TESTS:
            cpp_path = self.tests_dir / f"{name}.cpp"
            self.assertTrue(cpp_path.is_file(), f"Missing C++ test source: {cpp_path}")

    def test_cmakelists_gates_hardware_free_tests_off_by_default(self) -> None:
        self.assertRegex(
            self.cmakelists_text,
            r'option\(\s*STRATA_BUILD_HARDWARE_FREE_TESTS\s+"[^"]*"\s+OFF\s*\)',
        )
        self.assertRegex(
            self.cmakelists_text,
            r"if\(\s*STRATA_BUILD_HARDWARE_FREE_TESTS\s*\)\s*"
            r"include\(\s*\$\{CMAKE_CURRENT_SOURCE_DIR\}/cmake/HardwareFreeTests\.cmake\s*\)\s*"
            r"endif\(\)",
        )

    def test_module_registers_all_seven_cpp17_tests(self) -> None:
        self.assertIn("include_guard(GLOBAL)", self.module_text)
        self.assertIn("if(STRATA_BUILD_HARDWARE_FREE_TESTS)", self.module_text)
        self.assertIn("enable_testing()", self.module_text)
        self.assertIn("cxx_std_17", self.module_text)
        self.assertIn("CXX_EXTENSIONS OFF", self.module_text)
        self.assertIn("add_executable(", self.module_text)
        self.assertIn("add_test(", self.module_text)

        for name in EXPECTED_TESTS:
            self.assertRegex(
                self.module_text,
                rf"(?m)^\s*{re.escape(name)}\s*$",
                f"{name} is not listed in HardwareFreeTests.cmake",
            )

    @unittest.skipUnless(
        sys.platform.startswith("linux") and all(shutil.which(x) for x in ("cmake", "g++", "make")),
        "Linux GNU Make/CMake toolchain required",
    )
    def test_release_host_checks_keep_assertions_active(self) -> None:
        # The standalone tier is often built with -DCMAKE_BUILD_TYPE=Release.
        # Check compile arguments for standard and specially registered tests.
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([
                "cmake", "-S", str(self.repo_root / "engine"), "-B", tmp, "-G", "Unix Makefiles",
                "-DCMAKE_CXX_COMPILER=g++", "-DSTRATA_CHECKS_ONLY=HOST",
                "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            ], capture_output=True, text=True, check=True)
            rows = json.loads((pathlib.Path(tmp) / "compile_commands.json").read_text(encoding="utf-8"))
            test_rows = [row for row in rows if pathlib.Path(row["file"]).name in
                         {"test_mix_composite_drafter.cpp", "gdn_rolling_test.cpp", "swift_nibble_mirror_test.cpp"}]
            self.assertEqual(len(test_rows), 4)
            # The mock loader is used by two C++17 tests and a distinct C++20
            # fixture. Share only builds with the same flags and mock headers.
            weights = [row for row in rows if row["file"].endswith("/core/weights.cpp")]
            readers = [row for row in rows if row["file"].endswith("/ngram/ple_reader.cpp")]
            self.assertEqual(len(weights), 2)
            self.assertEqual(len(readers), 1)
            for row in weights:
                self.assertIn("weight_staging_mock", row["command"])
            test_rows += weights + readers
            for row in test_rows:
                self.assertRegex(row["command"], r"-DNDEBUG\b.* -UNDEBUG\b")

    @unittest.skipUnless(
        sys.platform.startswith("linux") and all(shutil.which(x) for x in ("cmake", "g++", "make")),
        "Linux GNU Make/CMake toolchain required",
    )
    def test_release_lora_test_targets_do_not_omit_fixture_setup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([
                "cmake", "-S", str(self.repo_root / "engine"), "-B", tmp, "-G", "Unix Makefiles",
                "-DCMAKE_CXX_COMPILER=g++", "-DSTRATA_BUILD_TESTS=ON", "-DSTRATA_BUILD_INKLING=OFF",
                "-DSTRATA_NATIVE_EXPERTS=OFF", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            ], capture_output=True, text=True, check=True)
            rows = json.loads((pathlib.Path(tmp) / "compile_commands.json").read_text(encoding="utf-8"))
            tests = {"test_mix_multi_lora.cpp", "test_mix_lora_edge_cases.cpp", "test_mix_lora_q8_inspect.cpp"}
            test_rows = [row for row in rows if pathlib.Path(row["file"]).name in tests]
            self.assertEqual(len(test_rows), 3)
            for row in test_rows:
                self.assertRegex(row["command"], r"-DNDEBUG\b.* -UNDEBUG\b")

    def test_cmake_configure_if_available(self) -> None:
        cmake_bin = shutil.which("cmake")
        if cmake_bin is None:
            self.skipTest("cmake is not installed in this environment")

        with tempfile.TemporaryDirectory() as tmpdir:
            proc = subprocess.run(
                [
                    cmake_bin,
                    "-S",
                    str(self.repo_root / "engine"),
                    "-B",
                    tmpdir,
                    "-DSTRATA_BUILD_TESTS=OFF",
                    "-DSTRATA_BUILD_INKLING=OFF",
                    "-DSTRATA_BUILD_HARDWARE_FREE_TESTS=ON",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"cmake configure failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
