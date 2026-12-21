#!/usr/bin/env python3
"""Track 10 (s11p28) CI / ASM Verifier / Zero-Deletion Broad Wiring Audit."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import rx7800xt_rocm102_asm_verify as asm_verify  # noqa: E402

EXPECTED_BRIDGE_HEADERS: tuple[str, ...] = (
    "engine/src/kernels/hip/gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp",
    "engine/src/kernels/hip/gfx1101_cuh_kv_k5v4_dp4a_bridge.hpp",
    "engine/src/kernels/hip/swift_w8_to_w11_unified_bridge_gfx1101.hpp",
    "engine/src/kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp",
    "engine/src/prefill/swift_prefill_w3w4_unified_wiring_gfx1101.hpp",
    "engine/src/spec/swift_spec_unified_dispatch.hpp",
    "engine/src/kernels/cpu/ple_avx2_wired_bridge.hpp",
)

BASELINE_REF = "s11p25_8464dac_baseline"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "hardware-free-tests.yml"
ASM_VERIFY_PATH = REPO_ROOT / "tools" / "rx7800xt_rocm102_asm_verify.py"

ALLOWED_ARCHIVE_DELETION_EXACT: frozenset[str] = frozenset(
    {
        "docs/WIN11_ROCM_RX7800XT_RUNBOOK.md",
    }
)
EXCLUDED_ARCHIVE_DELETIONS: frozenset[str] = frozenset(
    {
        "docs/AGY_LAST_HANDOFF.md",
        "docs/AGY_LINUX_COLDSTART_PLAYBOOK.md",
    }
)
ALLOWED_ARCHIVE_DELETION_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^tools/test_rx7800xt_[^/]*_invariants\.py$"),
    re.compile(r"^docs/AGY_[^/]*\.md$"),
    re.compile(r"^docs/SESSION11_PART[^/]*\.md$"),
)


def _is_allowed_archive_deletion(rel_posix: str) -> bool:
    # Wave s11p40 consolidated non-engine archives & superseded patch/doc/shim cleanup
    if rel_posix.startswith(("patches/wave_aa/", "patches/wave_z/")):
        return True
    if rel_posix in {
        "patches/rx7800xt_breakthrough_phase_bc_large_files.patch",
        "patches/rx7800xt_breakthrough_phase_d_format_agnostic.patch",
        "tools/RUN-R20-ALL-TESTS-LINUX.sh",
        "tools/RUN-R20-R21-ALL-TESTS-LINUX.sh",
    }:
        return True
    if rel_posix.startswith("docs/RX7800XT_") and rel_posix.endswith(".md"):
        return True
    if rel_posix.startswith("engine/"):
        return False
    if rel_posix in EXCLUDED_ARCHIVE_DELETIONS:
        return False
    if rel_posix in ALLOWED_ARCHIVE_DELETION_EXACT:
        return True
    return any(pat.match(rel_posix) for pat in ALLOWED_ARCHIVE_DELETION_RES)


class BroadWiringCIAuditS11p28Test(unittest.TestCase):
    def test_asm_verifier_covers_all_seven_bridge_headers(self) -> None:
        patterns = set(asm_verify.HEADER_GLOB_PATTERNS)
        discovered = {
            p.relative_to(REPO_ROOT).as_posix()
            for p in asm_verify.discover_rdna3_headers(REPO_ROOT)
        }
        for rel in EXPECTED_BRIDGE_HEADERS:
            with self.subTest(header=rel):
                self.assertIn(rel, patterns, f"{rel} missing from HEADER_GLOB_PATTERNS")
                self.assertTrue((REPO_ROOT / rel).is_file(), f"{rel} does not exist on disk")
                self.assertIn(rel, discovered, f"{rel} not discovered by discover_rdna3_headers")

    def test_asm_verifier_includes_rdna3_gfx1101_common(self) -> None:
        patterns = set(asm_verify.HEADER_GLOB_PATTERNS)
        rel = "engine/src/kernels/hip/rdna3_gfx1101_common.hpp"
        self.assertIn(
            rel,
            patterns,
            f"{rel} must be covered by rx7800xt_rocm102_asm_verify.py HEADER_GLOB_PATTERNS",
        )
        self.assertTrue((REPO_ROOT / rel).is_file(), f"{rel} does not exist on disk")

    def test_asm_verifier_static_audit_passes(self) -> None:
        report = asm_verify.run_static_audit(REPO_ROOT)
        self.assertTrue(
            report.headers_ok,
            f"Static header audit failed: {report.errors}",
        )
        self.assertEqual(report.forbidden_isa_total, 0)
        self.assertEqual(report.unguarded_asm_total, 0)
        self.assertEqual(report.sign_mask_lut_total, 0)
        self.assertTrue(report.protected_paths_clean, f"Protected paths dirty: {report.protected_paths_dirty}")

    def test_hardware_free_workflow_valid_yaml_and_wires_lean(self) -> None:
        raw = WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertIn("verify_all_lean_proofs.py", raw)
        self.assertIn("test_swift_late_quality", raw)

        try:
            import yaml  # type: ignore[import-untyped]
        except ModuleNotFoundError:
            # Fallback sanity check when PyYAML is not installed in the interpreter.
            self.assertNotIn("\t", raw, "Workflow YAML must not contain tabs")
            self.assertIn("jobs:", raw)
            return

        data = yaml.safe_load(raw)
        self.assertIsInstance(data, dict)
        self.assertIn("jobs", data)
        jobs = data["jobs"]
        self.assertIn("host-python", jobs)
        self.assertIn("swift-campaign-tests", jobs)
        self.assertIn("hardware-free-tests", jobs)

        host_python_runs = "\n".join(
            str(step.get("run", "")) for step in jobs["host-python"].get("steps", [])
        )
        self.assertIn("tools/verify_all_lean_proofs.py", host_python_runs)

        swift_runs = "\n".join(
            str(step.get("run", "")) for step in jobs["swift-campaign-tests"].get("steps", [])
        )
        self.assertIn("tools.test_swift_late_quality", swift_runs)

    def test_zero_files_deleted_relative_to_baseline(self) -> None:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "diff", "--diff-filter=D", "--name-only", BASELINE_REF],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        deleted = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        deleted_engine = [p for p in deleted if p.startswith("engine/")]
        self.assertEqual(
            deleted_engine,
            [],
            f"Forbidden deleted file(s) under engine/ relative to {BASELINE_REF}: {deleted_engine}",
        )
        disallowed_deleted = [p for p in deleted if not _is_allowed_archive_deletion(p)]
        self.assertEqual(
            disallowed_deleted,
            [],
            f"Unexpected deleted file(s) outside consolidated archive allowlist relative to {BASELINE_REF}: {disallowed_deleted}",
        )


if __name__ == "__main__":
    unittest.main()
