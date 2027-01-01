#!/usr/bin/env python3
"""Unit tests for Track 4 YaRN RoPE, LeanSparse, Cold KV codec, and 512K Bilingual Needle suite."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CPP_TEST_SRC = REPO_ROOT / "tests" / "test_mix_longctx_yarn_leansparse.cpp"
TOOLS_DIR = REPO_ROOT / "tools"
NEEDLE_SCRIPT = TOOLS_DIR / "bilingual_needle_512k_suite.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bilingual_needle_512k_suite as needle_suite  # noqa: E402


class TestTrack4CppModule(unittest.TestCase):
    def test_compile_zero_warnings_and_run_cpp_suite(self) -> None:
        gpp = shutil.which("g++")
        if not gpp:
            self.skipTest("g++ not available on this host")
        with tempfile.TemporaryDirectory() as tmpdir:
            ext = ".exe" if os.name == "nt" else ""
            binary_path = Path(tmpdir) / f"test_mix_longctx_yarn_leansparse{ext}"
            compile_cmd = [
                gpp,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                f"-I{REPO_ROOT / 'engine' / 'include'}",
                str(CPP_TEST_SRC),
                "-o",
                str(binary_path),
            ]
            compile_res = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"C++ compilation failed:\nSTDOUT:\n{compile_res.stdout}\nSTDERR:\n{compile_res.stderr}",
            )
            self.assertEqual(
                compile_res.stderr.strip(),
                "",
                f"Expected zero compiler warnings, got:\n{compile_res.stderr}",
            )

            run_res = subprocess.run(
                [str(binary_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                run_res.returncode,
                0,
                f"C++ test binary failed:\nSTDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}",
            )
            self.assertIn("ALL C++ TESTS PASSED", run_res.stdout)


class TestBilingualNeedle512kSuite(unittest.TestCase):
    def test_cli_smoke_mode_passes_verbatim_3_of_3(self) -> None:
        res = subprocess.run(
            [sys.executable, str(NEEDLE_SCRIPT), "--smoke", "--seed", "77"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(
            res.returncode,
            0,
            f"CLI --smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertEqual(res.stderr.strip(), "")
        payload = json.loads(res.stdout)
        self.assertTrue(payload["smoke"])
        self.assertEqual(payload["verification"]["status"], "3/3 PASS")
        self.assertEqual(payload["verification"]["passed"], 3)
        self.assertEqual(payload["verification"]["total"], 3)

    def test_64k_preparation_does_not_count_oracle_as_board_pass(self):
        res=subprocess.run([sys.executable,str(NEEDLE_SCRIPT),"--ctx","65536"],capture_output=True,text=True)
        self.assertEqual(res.returncode,0,res.stderr)
        data=json.loads(res.stdout)
        self.assertEqual(data["ctx_tokens_target"],65536)
        self.assertEqual(data["verification"]["status"],"UNMEASURED")
        self.assertFalse(data["model_execution_verified"])
        self.assertFalse(data["release_gate_eligible"])

    def test_verifier_rejects_echoed_needle_prompt(self):
        with tempfile.TemporaryDirectory() as t:
            answer=Path(t)/"response"
            answer.write_text(needle_suite.build_bilingual_needle_prompt(ctx_tokens=65536).prompt)
            res=subprocess.run([sys.executable,str(NEEDLE_SCRIPT),"--ctx","65536","--verify-file",str(answer)],
                               capture_output=True,text=True)
            self.assertNotEqual(res.returncode,0)
            self.assertIn("prompt echo",res.stderr)

    def test_deterministic_256k_and_512k_prompts_with_qwen4_tokens(self) -> None:
        for ctx in (262144, 524288):
            bundle_a = needle_suite.build_bilingual_needle_prompt(ctx_tokens=ctx, seed=42)
            bundle_b = needle_suite.build_bilingual_needle_prompt(ctx_tokens=ctx, seed=42)

            # Determinism
            self.assertEqual(bundle_a.prompt_sha256, bundle_b.prompt_sha256)
            self.assertEqual(bundle_a.needles, bundle_b.needles)

            # Qwen4 special tokens
            self.assertIn("<|im_start|>system", bundle_a.prompt)
            self.assertIn("<|im_start|>user", bundle_a.prompt)
            self.assertIn("<|im_start|>assistant\n<think>\n", bundle_a.prompt)
            self.assertIn("<|im_end|>", bundle_a.prompt)

            # Token budget near target ctx
            self.assertGreaterEqual(bundle_a.estimated_tokens, ctx)
            self.assertLess(bundle_a.estimated_tokens, ctx + 512)

            # All 3 needles embedded verbatim at early/mid/late depths
            self.assertIn(bundle_a.needles.jp_proper_noun, bundle_a.prompt)
            self.assertIn(bundle_a.needles.en_numeric_passcode, bundle_a.prompt)
            self.assertIn(bundle_a.needles.code_identifier, bundle_a.prompt)
            self.assertLess(
                bundle_a.needle_depths["jp_proper_noun"],
                bundle_a.needle_depths["en_numeric_passcode"],
            )
            self.assertLess(
                bundle_a.needle_depths["en_numeric_passcode"],
                bundle_a.needle_depths["code_identifier"],
            )

            # Oracle verification => 3/3 PASS
            oracle = needle_suite.build_oracle_response(bundle_a.needles)
            ver = needle_suite.verify_response(oracle, bundle_a.needles)
            self.assertTrue(ver.is_pass)
            self.assertEqual(ver.status, "3/3 PASS")

    def test_verification_detects_partial_and_missing_needles(self) -> None:
        needles = needle_suite.generate_needles(seed=123)
        partial_text = f"{needles.jp_proper_noun} and {needles.en_numeric_passcode}"
        partial_ver = needle_suite.verify_response(partial_text, needles)
        self.assertFalse(partial_ver.is_pass)
        self.assertEqual(partial_ver.status, "2/3 FAIL")
        self.assertTrue(partial_ver.matched["jp_proper_noun"])
        self.assertTrue(partial_ver.matched["en_numeric_passcode"])
        self.assertFalse(partial_ver.matched["code_identifier"])

        empty_ver = needle_suite.verify_response("no matches here", needles)
        self.assertFalse(empty_ver.is_pass)
        self.assertEqual(empty_ver.status, "0/3 FAIL")


if __name__ == "__main__":
    unittest.main()
