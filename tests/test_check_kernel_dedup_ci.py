#!/usr/bin/env python3
"""CI wrapper for tools/check_kernel_dedup.py and tools/test_check_kernel_dedup.py.

Lives under `tests/` so Gate 9 (`python_unittests`) of `tools/ci_hardware_free_all.py`
automatically executes both the unit test suite and the live repo duplication check
without altering `EXPECTED_GATE_IDS`.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK_SCRIPT = REPO_ROOT / "tools" / "check_kernel_dedup.py"
UNIT_TEST_SCRIPT = REPO_ROOT / "tools" / "test_check_kernel_dedup.py"
ALLOWLIST_PATH = REPO_ROOT / "tools" / "kernel_dedup_allowlist.json"


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_kernel_dedup_ci_mod", CHECK_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestCheckKernelDedupCI(unittest.TestCase):
    def test_unit_test_suite_passes(self) -> None:
        self.assertTrue(UNIT_TEST_SCRIPT.is_file(), f"Missing {UNIT_TEST_SCRIPT}")
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", str(UNIT_TEST_SCRIPT)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"tools/test_check_kernel_dedup.py failed:\n{proc.stdout}\n{proc.stderr}",
        )

    def test_default_model_dirs_cover_all_six_models(self) -> None:
        mod = _load_checker()
        self.assertIn("engine/src/inkling2", mod.DEFAULT_MODEL_DIRS)
        self.assertIn("engine/src/split", mod.DEFAULT_MODEL_DIRS)
        self.assertEqual(len(mod.DEFAULT_MODEL_DIRS), 6)

    def test_loader_check_skips_test_fixtures_and_guards_production(self) -> None:
        mod = _load_checker()
        sample = 'constexpr uint32_t kMagic = 0x46554747u;\n'
        self.assertEqual(
            mod.check_loader_duplication(
                REPO_ROOT / "engine/src/qwen35/q36_metadata_test.cpp",
                "engine/src/qwen35/q36_metadata_test.cpp",
                sample,
            ),
            [],
        )
        self.assertEqual(
            len(
                mod.check_loader_duplication(
                    REPO_ROOT / "engine/src/split/prod_loader.cpp",
                    "engine/src/split/prod_loader.cpp",
                    sample,
                )
            ),
            1,
        )

    def test_repo_passes_kernel_dedup_guard(self) -> None:
        self.assertTrue(CHECK_SCRIPT.is_file(), f"Missing {CHECK_SCRIPT}")
        self.assertTrue(ALLOWLIST_PATH.is_file(), f"Missing {ALLOWLIST_PATH}")
        proc = subprocess.run(
            [sys.executable, str(CHECK_SCRIPT), "--root", str(REPO_ROOT), "--strict-stale", "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"check_kernel_dedup.py failed:\n{proc.stdout}\n{proc.stderr}",
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "PASS")
        self.assertEqual(payload["violations"], [])
        self.assertEqual(payload["stale_allowlist"], [])


    def test_repo_passes_kernel_dedup_guard_with_env_hygiene(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(CHECK_SCRIPT),
                "--root",
                str(REPO_ROOT),
                "--check-env-hygiene",
                "--strict-stale",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"check_kernel_dedup.py --check-env-hygiene failed:\n{proc.stdout}\n{proc.stderr}",
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "PASS")
        self.assertTrue(payload["env_hygiene_enabled"])
        self.assertGreater(payload["core_hygiene_files_scanned"], 0)
        self.assertEqual(payload["counts"]["DUP_RAW_ATOI_GETENV"], 0)
        self.assertEqual(payload["counts"]["DUP_STATIC_GETENV"], 0)
        self.assertEqual(payload["violations"], [])
        self.assertEqual(payload["stale_allowlist"], [])

    def test_ssot_helper_guard_flags_redefinition_and_allows_forwarding(self) -> None:
        mod = _load_checker()
        self.assertIn("engine/src/mix", mod.DEFAULT_CORE_HYGIENE_DIRS)
        bad_src = "static inline bool is_aligned16(const void* p) { return (((uintptr_t)p) & 15u) == 0; }\n"
        good_src = "static inline bool is_aligned16(const void* p) { return strata::src_common::is_aligned16(p); }\n"
        call_src = "void f(const void* p) { if (is_aligned16(p)) { return; } }\n"
        self.assertEqual(len(mod.check_ssot_helper_duplication("engine/src/q4lite/foo.cu", bad_src)), 1)
        self.assertEqual(mod.check_ssot_helper_duplication("engine/src/q4lite/foo.cu", good_src), [])
        self.assertEqual(mod.check_ssot_helper_duplication("engine/src/q4lite/foo.cu", call_src), [])
        self.assertEqual(mod.check_ssot_helper_duplication("engine/src/common/device_math.cuh", bad_src), [])

if __name__ == "__main__":
    unittest.main()
