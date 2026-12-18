"""Kernel-check the sparse QSA contracts and audit their foundational dependencies."""
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT / "proofs" / "lean" / "SwiftQsaProofs.lean"
AUDITED = {
    "capacity_iff", "exact_dominates_static", "overflow_sticky",
    "endpoints_name_every_page", "endpoint_second_iff", "endpoint_reads_bound",
    "mem_pageUnionFrom", "nodup_pageUnionFrom", "pageUnionFrom_bounds",
    "at_most_one_internal_start", "full_page_alignment_one_start",
    "strict_bound_cannot_tie",
}


class SwiftQsaLeanProofs(unittest.TestCase):
    def check_kernel_and_axioms(self, proof, namespace, audited, permitted):
        lean = shutil.which("lean")
        if not lean:
            self.skipTest("Pinned Lean installation: tools/install_ci_lean.sh")
        p = subprocess.run([lean, str(proof)], cwd=ROOT, text=True,
                           capture_output=True, check=False, timeout=90)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stderr, "")
        found = set()
        for line in p.stdout.splitlines():
            m = re.fullmatch(
                rf"'{re.escape(namespace)}\.([\w]+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])",
                line,
            )
            self.assertIsNotNone(m, f"unexpected proof diagnostic: {line}")
            name, roots = m.groups()
            self.assertNotIn(name, found)
            self.assertLessEqual(set(roots.split(", ")) if roots else set(), permitted)
            found.add(name)
        self.assertEqual(found, audited)

    def test_qsa_kernel_and_axioms(self):
        self.check_kernel_and_axioms(PROOF, "Strata.Qsa", AUDITED,
                                     {"propext", "Classical.choice", "Quot.sound"})

    def test_dflash2_context_kernel_and_axioms(self):
        self.check_kernel_and_axioms(
            PROOF.with_name("Dflash2ContextProofs.lean"), "Strata.Dflash2",
            {"failed_wait_no_publication", "no_success_after_failure",
             "publication_requires_pending_success"}, {"propext"})
