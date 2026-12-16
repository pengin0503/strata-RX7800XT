#!/usr/bin/env python3
"""Unit tests for R24 gfx1101 spill=0 ELF/HSACO note checker and safety certificate verifier."""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

# Ensure the lane_04/tools directory is importable regardless of working directory
LANE_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = LANE_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import r24_gfx1101_spill_and_cert_check as checker  # noqa: E402


CLEAN_READELF_NOTES = """\
Displaying notes found in: .note
  Owner                Data size        Description
  AMDGPU               0x00000480       NT_AMDGPU_METADATA (AMDGPU Metadata)
    AMDGPU Metadata:
        ---
        amdhsa.kernels:
          - .args:
              - .address_space:  global
                .offset:         0
                .size:           8
                .value_kind:     global_buffer
              - .offset:         8
                .size:           4
                .value_kind:     by_value
            .group_segment_fixed_size: 65536
            .kernarg_segment_align: 8
            .kernarg_segment_size: 256
            .max_flat_workgroup_size: 256
            .name:           strata_r24_mcu_exec
            .private_segment_fixed_size: 0
            .sgpr_count:     48
            .sgpr_spill_count: 0
            .symbol:         strata_r24_mcu_exec.kd
            .uses_dynamic_stack: false
            .vgpr_count:     64
            .vgpr_spill_count: 0
            .wavefront_size: 32
          - .args:
              - .offset:         0
                .size:           8
                .value_kind:     global_buffer
            .group_segment_fixed_size: 16384
            .name:           strata_r24_mcu_epilogue
            .private_segment_fixed_size: 0
            .sgpr_count:     32
            .sgpr_spill_count: 0
            .symbol:         strata_r24_mcu_epilogue.kd
            .uses_dynamic_stack: false
            .vgpr_count:     40
            .vgpr_spill_count: 0
            .wavefront_size: 32
        amdhsa.target:   amdgcn-amd-amdhsa--gfx1101
        amdhsa.version:
          - 1
          - 2
        ...
"""


def make_valid_track_a_plan() -> dict:
    """Return a valid gfx1101 Track A GPU-MCU execution plan."""
    wgp_mask = 0x3FFFFFFF  # All 30 WGPs
    cu_mask = checker.wgp_mask_to_cu_mask(wgp_mask)  # All 60 paired CUs (0x0FFFFFFFFFFFFFFF)
    return {
        "plan_id": "r24-track-a-decode-v1",
        "track": "A",
        "topology": {
            "wgp_mask": f"0x{wgp_mask:x}",
            "cu_mask": f"0x{cu_mask:x}",
            "exclusive_wgp_mask": "0x0000FFFF",
            "shared_wgp_mask": "0x3FFF0000",
            "partitions": [
                {"name": "mcu_core", "mode": "exclusive", "wgp_mask": "0x00000001", "cu_mask": "0x3"},
                {"name": "attention_excl", "mode": "exclusive", "wgp_mask": "0x0000FFFE"},
                {"name": "mlp_shared_a", "mode": "shared", "wgp_mask": "0x3FFF0000"},
                {"name": "mlp_shared_b", "mode": "shared", "wgp_mask": "0x3FFF0000"},
            ],
        },
        "kernarg": {
            "chaining_enabled": True,
            "slot_stride_bytes": 416,
            "args_bytes": 320,
            "meta_bytes": 64,
        },
        "lds": {
            "cta_lds_bytes": 65536,
            "wgp_shared_lds_bytes": 131072,
            "ctas_per_wgp": 2,
        },
        "entry_pc": 0,
        "nodes": [
            {"pc": 0, "opcode": "kNodeDispatch", "lds_bytes": 32768},
            {"pc": 1, "opcode": "kNodeBarrier"},
            {
                "pc": 2,
                "opcode": "kNodeLoopBack",
                "target_pc": 0,
                "next_pc": 3,
                "loop_continue_flag": "decode_token_remaining",
                "max_iterations": 2048,
            },
            {"pc": 3, "opcode": "kNodeEnd"},
        ],
    }


class TestSpillZeroNotesChecker(unittest.TestCase):
    """Tests for Gate 1: spill=0 ELF/HSACO Note Checker."""

    def test_clean_gfx1101_hsaco_notes_pass(self) -> None:
        report = checker.check_amdhsa_notes_text(
            CLEAN_READELF_NOTES, require_gfx1101_target=True
        )
        self.assertTrue(report.passed, msg=f"Unexpected failures: {report.reasons}")
        self.assertEqual(report.target, "amdgcn-amd-amdhsa--gfx1101")
        self.assertEqual(len(report.kernels), 2)
        self.assertEqual(report.kernels[0].name, "strata_r24_mcu_exec")
        self.assertEqual(report.kernels[0].metrics[".group_segment_fixed_size"], 65536)
        self.assertEqual(report.kernels[0].metrics[".wavefront_size"], 32)

    def test_raw_yaml_without_readelf_wrapper_passes(self) -> None:
        raw_yaml = """\
---
amdhsa.kernels:
  - .name: minimal_mcu_kernel
    .vgpr_spill_count: 0
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 0
    .uses_dynamic_stack: false
    .group_segment_fixed_size: 0
    .wavefront_size: 32
...
"""
        report = checker.check_amdhsa_notes_text(raw_yaml)
        self.assertTrue(report.passed, msg=f"Unexpected failures: {report.reasons}")
        self.assertEqual(len(report.kernels), 1)

    def test_vgpr_spill_rejected(self) -> None:
        bad = CLEAN_READELF_NOTES.replace(".vgpr_spill_count: 0", ".vgpr_spill_count: 4", 1)
        report = checker.check_amdhsa_notes_text(bad)
        self.assertFalse(report.passed)
        self.assertTrue(any(".vgpr_spill_count" in r for r in report.reasons))

    def test_sgpr_spill_rejected(self) -> None:
        bad = CLEAN_READELF_NOTES.replace(".sgpr_spill_count: 0", ".sgpr_spill_count: 2", 1)
        report = checker.check_amdhsa_notes_text(bad)
        self.assertFalse(report.passed)
        self.assertTrue(any(".sgpr_spill_count" in r for r in report.reasons))

    def test_private_segment_fixed_size_rejected(self) -> None:
        bad = CLEAN_READELF_NOTES.replace(
            ".private_segment_fixed_size: 0", ".private_segment_fixed_size: 64", 1
        )
        report = checker.check_amdhsa_notes_text(bad)
        self.assertFalse(report.passed)
        self.assertTrue(any(".private_segment_fixed_size" in r for r in report.reasons))

    def test_dynamic_stack_rejected(self) -> None:
        bad = CLEAN_READELF_NOTES.replace(
            ".uses_dynamic_stack: false", ".uses_dynamic_stack: true", 1
        )
        report = checker.check_amdhsa_notes_text(bad)
        self.assertFalse(report.passed)
        self.assertTrue(any(".uses_dynamic_stack" in r for r in report.reasons))

    def test_lds_over_64kib_rejected(self) -> None:
        bad = CLEAN_READELF_NOTES.replace(
            ".group_segment_fixed_size: 65536", ".group_segment_fixed_size: 65537", 1
        )
        report = checker.check_amdhsa_notes_text(bad)
        self.assertFalse(report.passed)
        self.assertTrue(any(".group_segment_fixed_size" in r for r in report.reasons))

    def test_wave64_rejected(self) -> None:
        bad = CLEAN_READELF_NOTES.replace(".wavefront_size: 32", ".wavefront_size: 64", 1)
        report = checker.check_amdhsa_notes_text(bad)
        self.assertFalse(report.passed)
        self.assertTrue(any(".wavefront_size" in r for r in report.reasons))

    def test_missing_required_field_rejected(self) -> None:
        incomplete = """\
amdhsa.kernels:
  - .name: stripped_kernel
    .vgpr_spill_count: 0
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 0
    .uses_dynamic_stack: false
    .group_segment_fixed_size: 8192
"""
        report = checker.check_amdhsa_notes_text(incomplete)
        self.assertFalse(report.passed)
        self.assertTrue(any("missing required metadata field .wavefront_size" in r for r in report.reasons))

    def test_empty_notes_rejected(self) -> None:
        report = checker.check_amdhsa_notes_text("No AMDGPU notes here\n")
        self.assertFalse(report.passed)
        self.assertTrue(any("no amdhsa.kernels" in r for r in report.reasons))

    def test_inspect_hsaco_file_invokes_llvm_readelf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_hsaco = Path(tmpdir) / "kernel.hsaco"
            fake_hsaco.write_bytes(b"\x7fELF")

            fake_proc = mock.Mock(returncode=0, stdout=CLEAN_READELF_NOTES, stderr="")
            with mock.patch.object(checker, "find_llvm_readelf", return_value="/opt/rocm/llvm/bin/llvm-readelf"):
                with mock.patch("subprocess.run", return_value=fake_proc) as run_mock:
                    report = checker.inspect_hsaco_file(fake_hsaco, require_gfx1101_target=True)
                    self.assertTrue(report.passed)
                    run_mock.assert_called_once()
                    args_passed = run_mock.call_args[0][0]
                    self.assertEqual(args_passed, ["/opt/rocm/llvm/bin/llvm-readelf", "--notes", str(fake_hsaco)])


class TestSafetyCertificateVerifier(unittest.TestCase):
    """Tests for Gate 2: GPU-MCU Safety Certificate Verifier (`verify-plan`)."""

    def test_valid_plan_emits_deterministic_certificate(self) -> None:
        plan = make_valid_track_a_plan()
        cert1 = checker.verify_execution_plan(plan)
        cert2 = checker.verify_execution_plan(copy.deepcopy(plan))

        self.assertEqual(cert1["schema"], "r24.gpu_mcu.cert.v1")
        self.assertEqual(cert1["target"], "gfx1101")
        self.assertEqual(cert1["status"], "PASS")
        self.assertTrue(cert1["passed"])
        self.assertEqual(cert1["reasons"], [])
        self.assertEqual(len(cert1["plan_sha256"]), 64)
        self.assertEqual(
            checker.serialize_certificate(cert1),
            checker.serialize_certificate(cert2),
        )

    def test_wgp_cu_pairing_mismatch_rejected(self) -> None:
        plan = make_valid_track_a_plan()
        # Drop CU 1 (leaves WGP 0 half-paired)
        plan["topology"]["cu_mask"] = hex(checker.GFX1101_CU_FULL_MASK ^ 0b10)
        cert = checker.verify_execution_plan(plan)
        self.assertFalse(cert["passed"])
        self.assertFalse(cert["checks"]["wgp_cu_masks"]["passed"])
        self.assertTrue(any("pairing mismatch" in r for r in cert["reasons"]))

    def test_wgp_mask_exceeding_30_wgps_rejected(self) -> None:
        plan = make_valid_track_a_plan()
        plan["topology"]["wgp_mask"] = hex(1 << 30)  # bit 30 is out of range for 30 WGPs (0..29)
        cert = checker.verify_execution_plan(plan)
        self.assertFalse(cert["passed"])
        self.assertTrue(any("exceeds 30-WGP" in r for r in cert["reasons"]))

    def test_exclusive_shared_wgp_overlap_rejected(self) -> None:
        plan = make_valid_track_a_plan()
        plan["topology"]["exclusive_wgp_mask"] = "0x0001FFFF"  # bit 16 overlaps shared
        plan["topology"]["shared_wgp_mask"] = "0x3FFF0000"
        cert = checker.verify_execution_plan(plan)
        self.assertFalse(cert["passed"])
        self.assertTrue(any("exclusive/shared WGP overlap" in r for r in cert["reasons"]))

    def test_kernarg_stride_too_small_when_chaining_enabled_rejected(self) -> None:
        plan = make_valid_track_a_plan()
        plan["kernarg"]["slot_stride_bytes"] = 400
        cert = checker.verify_execution_plan(plan)
        self.assertFalse(cert["passed"])
        self.assertFalse(cert["checks"]["kernarg_chaining"]["passed"])
        self.assertTrue(any("slot_stride_bytes" in r for r in cert["reasons"]))

    def test_kernarg_args_plus_meta_exceeds_384_rejected(self) -> None:
        plan = make_valid_track_a_plan()
        plan["kernarg"]["args_bytes"] = 336
        plan["kernarg"]["meta_bytes"] = 64  # 400 > 384
        cert = checker.verify_execution_plan(plan)
        self.assertFalse(cert["passed"])
        self.assertFalse(cert["checks"]["kernarg_chaining"]["passed"])
        self.assertTrue(any("args+meta" in r for r in cert["reasons"]))

    def test_lds_cta_and_wgp_caps_enforced(self) -> None:
        plan = make_valid_track_a_plan()
        plan["lds"]["cta_lds_bytes"] = 65537
        cert = checker.verify_execution_plan(plan)
        self.assertFalse(cert["passed"])
        self.assertFalse(cert["checks"]["lds_limits"]["passed"])
        self.assertTrue(any("CTA LDS" in r for r in cert["reasons"]))

        plan2 = make_valid_track_a_plan()
        plan2["lds"]["wgp_shared_lds_bytes"] = 131073
        cert2 = checker.verify_execution_plan(plan2)
        self.assertFalse(cert2["passed"])
        self.assertTrue(any("shared-WGP LDS" in r for r in cert2["reasons"]))

    def test_pc_jump_target_out_of_bounds_rejected(self) -> None:
        plan = make_valid_track_a_plan()
        plan["nodes"][2]["target_pc"] = 99
        cert = checker.verify_execution_plan(plan)
        self.assertFalse(cert["passed"])
        self.assertFalse(cert["checks"]["pc_bounds"]["passed"])
        self.assertTrue(any("out of PC bounds" in r for r in cert["reasons"]))

    def test_knode_end_unreachable_rejected(self) -> None:
        plan = make_valid_track_a_plan()
        plan["nodes"] = [
            {"pc": 0, "opcode": "kNodeJump", "target_pc": 0, "loop_continue_flag": "never_exits"},
            {"pc": 1, "opcode": "kNodeEnd"},
        ]
        cert = checker.verify_execution_plan(plan)
        self.assertFalse(cert["passed"])
        self.assertTrue(any("kNodeEnd is not reachable" in r for r in cert["reasons"]))

    def test_unbounded_infinite_loop_without_loop_continue_flag_rejected(self) -> None:
        plan = make_valid_track_a_plan()
        # Remove loop_continue_flag from the loop latch
        del plan["nodes"][2]["loop_continue_flag"]
        cert = checker.verify_execution_plan(plan)
        self.assertFalse(cert["passed"])
        self.assertFalse(cert["checks"]["pc_bounds"]["passed"])
        self.assertTrue(any("unbounded loop" in r for r in cert["reasons"]))

    def test_track_a_rejects_track_b_opcodes(self) -> None:
        plan = make_valid_track_a_plan()
        plan["nodes"].insert(1, {"pc": 1, "opcode": "kNodeHostCallback"})
        # Re-index PCs cleanly
        for i, node in enumerate(plan["nodes"]):
            node["pc"] = i
        plan["nodes"][3]["next_pc"] = 4

        cert = checker.verify_execution_plan(plan)
        self.assertFalse(cert["passed"])
        self.assertFalse(cert["checks"]["track_isolation"]["passed"])
        self.assertTrue(any("Track B opcode" in r for r in cert["reasons"]))

        # Same plan on Track B must PASS
        plan_b = copy.deepcopy(plan)
        plan_b["track"] = "B"
        cert_b = checker.verify_execution_plan(plan_b)
        self.assertTrue(cert_b["passed"], msg=f"Unexpected Track B failure: {cert_b['reasons']}")

    def test_cli_check_notes_and_verify_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            notes_path = Path(tmpdir) / "notes.txt"
            notes_path.write_text(CLEAN_READELF_NOTES, encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = checker.main(["check-notes", "--notes-file", str(notes_path), "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["status"], "PASS")

            plan_path = Path(tmpdir) / "plan.json"
            out_cert = Path(tmpdir) / "cert.json"
            plan_path.write_text(json.dumps(make_valid_track_a_plan()), encoding="utf-8")

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = checker.main(
                    ["verify-plan", "--plan", str(plan_path), "--out", str(out_cert)]
                )
            self.assertEqual(rc2, 0)
            self.assertTrue(out_cert.is_file())
            cert_from_disk = json.loads(out_cert.read_text(encoding="utf-8"))
            self.assertEqual(cert_from_disk["schema"], "r24.gpu_mcu.cert.v1")
            self.assertEqual(cert_from_disk["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
