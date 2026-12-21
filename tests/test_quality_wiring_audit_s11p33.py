#!/usr/bin/env python3
"""Wave s11p33: Cross-Engine Numerical Quality Wiring & Isolation Audit.

Auto-discovered by tools/ci_hardware_free_all.py.
"""

from pathlib import Path
import re
import subprocess
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]


def strip_comments_and_strings(src: str) -> str:
    src = re.sub(r"//.*", "", src)
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r'"(?:\\.|[^"\\])*"', '""', src)
    return src


class TestQualityWiringAuditS11P33(unittest.TestCase):
    def test_s11p33_artifacts_exist(self) -> None:
        required = [
            "engine/src/core/numerical_quality_contract.hpp",
            "engine/src/kernels/hip/gdn_numerical_guard_gfx1101.hpp",
            "proofs/lean/StrataNumericalQualityProofs.lean",
            "tests/test_quality_suite_s11p33.cpp",
        ]
        for rel in required:
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"missing Wave s11p33 file: {rel}")

    def test_forbidden_instructions_absent(self) -> None:
        targets = [
            "engine/src/core/numerical_quality_contract.hpp",
            "engine/src/core/kv_disk_quality.hpp",
            "engine/src/kernels/hip/gdn_numerical_guard_gfx1101.hpp",
            "engine/src/kernels/hip/swift_w11_fused_gdn_dec_inplace_gfx1101.hpp",
            "engine/src/kernels/hip/swift_w11_vec4_moe_combine_gfx1101.hpp",
            "engine/src/kernels/hip/gfx1101_fused_qknorm_rope_kvquant.cuh",
            "engine/src/kernels/hip/gfx1101_kv_k8v4_hadamard.cuh",
        ]
        for rel in targets:
            cleaned = strip_comments_and_strings((REPO_ROOT / rel).read_text(encoding="utf-8"))
            self.assertNotIn("v_dot4_i32_i8", cleaned, f"forbidden v_dot4_i32_i8 in {rel}")
            self.assertNotIn("s_sign_mask[16]", cleaned, f"forbidden s_sign_mask[16] in {rel}")

    def test_lean_quality_proofs_zero_sorry(self) -> None:
        lean_src = (REPO_ROOT / "proofs/lean/StrataNumericalQualityProofs.lean").read_text(encoding="utf-8")
        cleaned = re.sub(r"--.*", "", lean_src)
        self.assertIsNone(re.search(r"\b(sorry|admit|axiom)\b", cleaned))
        theorems = re.findall(r"\b(?:theorem|lemma)\s+[A-Za-z0-9_']+", cleaned)
        self.assertGreaterEqual(len(theorems), 18, f"expected >=18 theorems, got {len(theorems)}")

    def test_git_isolation_invariants(self) -> None:
        # Zero deletions in engine/, zero edits in engine/include/strata/ and engine/src/mix/
        out_del = subprocess.check_output(
            ["git", "status", "--short", "--", "engine/"],
            cwd=REPO_ROOT,
            text=True,
        )
        for line in out_del.splitlines():
            status = line[:2]
            self.assertNotIn("D", status, f"deletion detected in engine/: {line}")
        out_prot = subprocess.check_output(
            ["git", "status", "--short", "--", "engine/include/strata/", "engine/src/mix/"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
        self.assertEqual(out_prot, "", f"protected path modified:\n{out_prot}")


if __name__ == "__main__":
    unittest.main()
