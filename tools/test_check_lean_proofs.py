#!/usr/bin/env python3
"""Unit tests for `tools/check_lean_proofs.py` and `proofs/lean/StrataOptProofs.lean`."""

from __future__ import annotations

import io
import json
import pathlib
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import check_lean_proofs as clp  # noqa: E402


class TestStrataLeanProofsSuite(unittest.TestCase):
    def test_repo_proof_file_passes_structural_check_and_lists_all_theorems(self):
        res = clp.verify_lean_file(
            clp.DEFAULT_LEAN_FILE,
            expected_theorems=clp.EXPECTED_THEOREMS,
            auto_detect_lean=False,
        )
        self.assertTrue(res.ok, f"Unexpected errors: {res.errors}")
        self.assertEqual(res.status, "STRUCTURAL_CHECK_OK (lean binary not installed)")
        self.assertEqual(res.errors, [])
        for thm in clp.EXPECTED_THEOREMS:
            self.assertIn(thm, res.theorems)
        # Verify all 9 sections' headline theorems are present
        required_new = [
            "router_renorm_floor_never_triggers",
            "router_denom_cancellation",
            "gu_lds_chunk_bounds",
            "wide_spec_commit_invariant",
            "mmvq_il_wave32_block_coverage",
            "mmvq_il_col_pack_bounds",
            "down_lds_n16_tile_bijection",
            "pcie_fast_link_zero_cpu_barrier",
            "vram_reserve64_residency_gain",
            "prefill_half0_dead_store_equiv",
            "qwen4_cache_replay_prefix_preserved",
        ]
        for thm in required_new:
            self.assertIn(thm, res.theorems)

    def test_detects_sorry_admit_axiom_in_code_but_ignores_comments(self):
        valid_with_comments = """/-
  Header mentioning sorry, admit, and axiom inside a block comment.
  /- Nested comment mentioning sorry too -/
-/
-- Line comment mentioning sorry, admit, axiom
namespace Demo
theorem ok_thm (x : Nat) : x = x := by
  exact rfl
end Demo
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "Valid.lean"
            p.write_text(valid_with_comments, encoding="utf-8")
            res = clp.verify_lean_file(p, auto_detect_lean=False)
            self.assertTrue(res.ok, f"Unexpected errors: {res.errors}")
            self.assertEqual(res.theorems, ["ok_thm"])

        for bad_kw in ("sorry", "admit", "axiom"):
            if bad_kw == "axiom":
                bad_src = "namespace Demo\naxiom bogus : False\nend Demo\n"
            else:
                bad_src = f"namespace Demo\ntheorem bad : True := by\n  {bad_kw}\nend Demo\n"
            with tempfile.TemporaryDirectory() as tmp:
                p = pathlib.Path(tmp) / f"Bad_{bad_kw}.lean"
                p.write_text(bad_src, encoding="utf-8")
                res = clp.verify_lean_file(p, auto_detect_lean=False)
                self.assertFalse(res.ok)
                self.assertEqual(res.status, "STRUCTURAL_CHECK_FAILED")
                self.assertTrue(
                    any(bad_kw in e for e in res.errors),
                    f"Expected '{bad_kw}' in errors, got: {res.errors}",
                )

    def test_detects_unbalanced_delimiters_and_namespaces(self):
        bad_delim = "namespace A\ntheorem t (x : Nat : x = x := rfl\nend A\n"
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "BadDelim.lean"
            p.write_text(bad_delim, encoding="utf-8")
            res = clp.verify_lean_file(p, auto_detect_lean=False)
            self.assertFalse(res.ok)
            self.assertTrue(any("Unclosed delimiter '('" in e for e in res.errors))

        bad_ns = "namespace A\ntheorem t : True := trivial\nend B\n"
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "BadNs.lean"
            p.write_text(bad_ns, encoding="utf-8")
            res = clp.verify_lean_file(p, auto_detect_lean=False)
            self.assertFalse(res.ok)
            self.assertTrue(any("Namespace mismatch" in e for e in res.errors))

        bad_import = "import Mathlib\nnamespace A\ntheorem t : True := trivial\nend A\n"
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "BadImport.lean"
            p.write_text(bad_import, encoding="utf-8")
            res = clp.verify_lean_file(p, auto_detect_lean=False)
            self.assertFalse(res.ok)
            self.assertTrue(any("External import" in e for e in res.errors))

    def test_invokes_lean_binary_when_present_in_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            lean_ok = tmp_path / "fake_lean_ok.sh"
            lean_ok.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            lean_ok.chmod(lean_ok.stat().st_mode | stat.S_IXUSR)

            res_ok = clp.verify_lean_file(
                clp.DEFAULT_LEAN_FILE,
                expected_theorems=clp.EXPECTED_THEOREMS,
                lean_bin=str(lean_ok),
            )
            self.assertTrue(res_ok.ok)
            self.assertEqual(res_ok.status, "LEAN_VERIFIED_OK")

            lean_fail = tmp_path / "fake_lean_fail.sh"
            lean_fail.write_text("#!/bin/sh\necho 'type mismatch' >&2\nexit 1\n", encoding="utf-8")
            lean_fail.chmod(lean_fail.stat().st_mode | stat.S_IXUSR)

            res_fail = clp.verify_lean_file(
                clp.DEFAULT_LEAN_FILE,
                expected_theorems=clp.EXPECTED_THEOREMS,
                lean_bin=str(lean_fail),
            )
            self.assertFalse(res_fail.ok)
            self.assertEqual(res_fail.status, "LEAN_CHECK_FAILED")
            self.assertTrue(any("type mismatch" in e for e in res_fail.errors))

    def test_cli_json_output_without_lean_binary(self):
        buf = io.StringIO()
        with mock.patch("shutil.which", return_value=None):
            with redirect_stdout(buf):
                rc = clp.main(["--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["status"], "STRUCTURAL_CHECK_OK (lean binary not installed)")
        self.assertGreaterEqual(len(payload["theorems"]), 15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
