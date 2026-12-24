"""Regression tests for Linux AMD ROCm 10.x engine packaging (#11089)."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


class TestHipLinkOptions(unittest.TestCase):
    def test_engine_cmake_suppresses_clang_rtlib_rpath(self):
        text = (ROOT / "engine/cmake/strata_gpu_engine.cmake").read_text(encoding="utf-8")
        self.assertIn("-fno-rtlib-add-rpath", text)
        self.assertIn('STRATA_ENABLE_HIP AND CMAKE_HIP_COMPILER_ID MATCHES "Clang"', text)

    def test_vision_cmake_suppresses_clang_rtlib_rpath(self):
        text = (ROOT / "terminal/tools/vision/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("-fno-rtlib-add-rpath", text)
        self.assertIn('CMAKE_HIP_COMPILER_ID MATCHES "Clang"', text)

    def test_llvm_openmp_notice_present(self):
        notice = ROOT / "tools/packaging/notices/llvm-openmp.txt"
        self.assertTrue(notice.is_file())
        self.assertIn("Apache License", notice.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
