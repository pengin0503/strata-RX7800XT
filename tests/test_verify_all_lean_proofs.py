#!/usr/bin/env python3
"""Unit tests for tools/verify_all_lean_proofs.py."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import verify_all_lean_proofs as verifier  # noqa: E402


class TestVerifyAllLeanProofs(unittest.TestCase):
    def test_scan_ignores_comments_and_strings(self) -> None:
        source = (
            "-- comment sorry admit axiom theorem fake_line\n"
            "/- outer /- nested sorry theorem fake_nested -/ end -/\n"
            'def s : String := "sorry theorem fake_str"\n'
            "theorem real_one : True := trivial\n"
            "private lemma real_two : 1 = 1 := rfl\n"
            "@[simp] theorem real_three : 2 = 2 := rfl\n"
        )
        decls, forbidden, errors = verifier.scan_lean_source(source)
        self.assertEqual(errors, [])
        self.assertEqual(decls, ["real_one", "real_two", "real_three"])
        self.assertEqual(forbidden, [])

    def test_scan_detects_sorry_and_admit_and_axiom(self) -> None:
        source = (
            "axiom bogus : False\n"
            "theorem t1 : True := by sorry\n"
            "lemma l1 : True := by admit\n"
        )
        decls, forbidden, errors = verifier.scan_lean_source(source)
        self.assertEqual(errors, [])
        self.assertEqual(decls, ["t1", "l1"])
        self.assertEqual(forbidden, ["axiom", "sorry", "admit"])

    def test_scan_reports_unclosed_block_comment_and_string(self) -> None:
        _, _, comment_errors = verifier.scan_lean_source("/- unclosed\ntheorem x : True := trivial\n")
        self.assertTrue(any("Unclosed block comment" in e for e in comment_errors))

        _, _, str_errors = verifier.scan_lean_source('def s := "unclosed\n')
        self.assertTrue(any("Unclosed string literal" in e for e in str_errors))

    def test_discover_lean_files_sorted_and_filtered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "Z.lean").write_text("theorem z : True := trivial\n", encoding="utf-8")
            (root / "A.lean").write_text("theorem a : True := trivial\n", encoding="utf-8")
            (root / "README.md").write_text("ignore\n", encoding="utf-8")
            files = verifier.discover_lean_files(root)
            self.assertEqual([p.name for p in files], ["A.lean", "Z.lean"])

    def test_self_test_flag_passes(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "verify_all_lean_proofs.py"), "--self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("SELF_TEST PASS", proc.stdout)

    def test_repo_discovers_all_20_files_with_zero_sorry(self) -> None:
        files = verifier.discover_lean_files(verifier.DEFAULT_PROOFS_DIR)
        self.assertGreaterEqual(len(files), 20, f"Expected >= 20 .lean files, found {len(files)}")
        total_thms = 0
        for p in files:
            decls, forbidden, errors = verifier.scan_lean_source(p.read_text(encoding="utf-8"))
            self.assertEqual(errors, [], f"Scan errors in {p.name}: {errors}")
            self.assertEqual(forbidden, [], f"Forbidden tokens in {p.name}: {forbidden}")
            total_thms += len(decls)
        self.assertGreaterEqual(total_thms, 450)

    def test_verify_all_quick_mode_with_synthetic_dir(self) -> None:
        lean_bin = verifier.resolve_lean_binary()
        if not lean_bin:
            self.skipTest("lean binary not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "StrataOptProofs.lean").write_text(
                "theorem ok_main : 1 + 1 = 2 := rfl\n", encoding="utf-8"
            )
            (root / "Other.lean").write_text(
                "theorem ok_other : 2 + 2 = 4 := rfl\n", encoding="utf-8"
            )
            all_ok, results, resolved = verifier.verify_all(
                proofs_dir=root, quick=True, lean_bin=lean_bin
            )
            self.assertTrue(all_ok, msg=results)
            self.assertEqual(resolved, lean_bin)
            by_name = {r.name: r for r in results}
            self.assertTrue(by_name["StrataOptProofs.lean"].compiled)
            self.assertEqual(by_name["StrataOptProofs.lean"].status, "PASS")
            self.assertFalse(by_name["Other.lean"].compiled)
            self.assertEqual(by_name["Other.lean"].status, "SCAN_OK")

    def test_verify_all_quick_fails_on_sorry_in_other_file(self) -> None:
        lean_bin = verifier.resolve_lean_binary()
        if not lean_bin:
            self.skipTest("lean binary not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "StrataOptProofs.lean").write_text(
                "theorem ok_main : 1 = 1 := rfl\n", encoding="utf-8"
            )
            (root / "Other.lean").write_text(
                "theorem bad_other : True := by sorry\n", encoding="utf-8"
            )
            all_ok, results, _ = verifier.verify_all(
                proofs_dir=root, quick=True, lean_bin=lean_bin
            )
            self.assertFalse(all_ok)
            by_name = {r.name: r for r in results}
            self.assertEqual(by_name["Other.lean"].sorry_count, 1)
            self.assertEqual(by_name["Other.lean"].status, "FAIL")


if __name__ == "__main__":
    unittest.main()
