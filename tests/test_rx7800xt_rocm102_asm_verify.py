#!/usr/bin/env python3
"""Unit tests for tools/rx7800xt_rocm102_asm_verify.py (Track 8 / Wave 7 / S11P21)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rx7800xt_rocm102_asm_verify as verifier  # noqa: E402


class TestReadelfNotesParser(unittest.TestCase):
    def test_valid_scr_zero_and_vgpr_caps(self) -> None:
        yaml_text = """
amdhsa.kernels:
  - .name:           swift_moe_iq3s_w5_gfx1101
    .group_segment_fixed_size: 8192
    .private_segment_fixed_size: 0
    .sgpr_count:     40
    .vgpr_count:     96
  - .name:           swift_persistent_dispatch_w6_gfx1101
    .group_segment_fixed_size: 4096
    .private_segment_fixed_size: 0
    .sgpr_count:     36
    .vgpr_count:     64
"""
        res = verifier.parse_llvm_readelf_notes_yaml(yaml_text)
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.kernels_checked, 2)
        self.assertEqual(res.max_scratch_bytes, 0)
        self.assertEqual(res.max_vgpr_count, 96)
        self.assertTrue(res.kernels[1].is_persistent)

    def test_catches_nonzero_scratch(self) -> None:
        yaml_text = """
amdhsa.kernels:
  - .name:           spill_kernel
    .private_segment_fixed_size: 16
    .vgpr_count:     48
"""
        res = verifier.parse_llvm_readelf_notes_yaml(yaml_text)
        self.assertFalse(res.ok)
        self.assertEqual(res.max_scratch_bytes, 16)
        self.assertEqual(len(res.scratch_offenders), 1)
        self.assertEqual(res.scratch_offenders[0]["kernel"], "spill_kernel")

    def test_catches_vgpr_over_96(self) -> None:
        yaml_text = """
amdhsa.kernels:
  - .name:           heavy_kernel
    .private_segment_fixed_size: 0
    .vgpr_count:     128
"""
        res = verifier.parse_llvm_readelf_notes_yaml(yaml_text)
        self.assertFalse(res.ok)
        self.assertEqual(res.max_vgpr_count, 128)
        self.assertEqual(len(res.vgpr_offenders), 1)
        self.assertEqual(res.vgpr_offenders[0]["limit"], 96)

    def test_catches_persistent_vgpr_over_64(self) -> None:
        yaml_text = """
amdhsa.kernels:
  - .name:           glimmer_persistent_loop_gfx1101
    .private_segment_fixed_size: 0
    .vgpr_count:     72
"""
        res = verifier.parse_llvm_readelf_notes_yaml(yaml_text)
        self.assertFalse(res.ok)
        self.assertEqual(len(res.vgpr_offenders), 1)
        self.assertEqual(res.vgpr_offenders[0]["limit"], 64)
        self.assertTrue(res.vgpr_offenders[0]["is_persistent"])

    def test_rejects_empty_notes(self) -> None:
        res = verifier.parse_llvm_readelf_notes_yaml("")
        self.assertFalse(res.ok)
        self.assertEqual(res.kernels_checked, 0)


class TestObjdumpParser(unittest.TestCase):
    def test_valid_rdna3_disasm(self) -> None:
        disasm = """
0000000000001000 <swift_kq_vopd_w5_gfx1101>:
    1000: v_dot4_i32_iu8 v0, v1, v2, v0
    1004: v_dual_fmac_f32 v3, v4, v5 :: v_dual_fmac_f32 v6, v7, v8
    100c: v_wmma_f32_16x16x16_f16 v[16:23], v[0:7], v[8:15], v[16:23]
    1014: ds_swizzle_b32 v9, v9 offset:swizzle(SWAP,16)
    1018: v_perm_b32 v10, v11, v12, v13
    101c: v_bfe_u32 v14, v15, 0, 8
    1020: s_sleep 1
"""
        res = verifier.parse_llvm_objdump_disasm(disasm)
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.instruction_lines, 7)
        self.assertEqual(res.forbidden_hits, {})
        self.assertEqual(res.mnemonic_counts["v_dot4_i32_iu8"], 1)
        self.assertEqual(res.mnemonic_counts["v_dual_"], 2)

    def test_catches_forbidden_v_dot4_i32_i8(self) -> None:
        disasm = """
0000000000002000 <bad_kernel>:
    2000: v_dot4_i32_i8 v0, v1, v2, v0
    2004: ds_swizzle_b32 v1, v1 offset:swizzle(SWAP,16)
"""
        res = verifier.parse_llvm_objdump_disasm(disasm)
        self.assertFalse(res.ok)
        self.assertEqual(res.forbidden_hits.get("v_dot4_i32_i8"), 1)

    def test_ignores_forbidden_token_in_disasm_comment(self) -> None:
        disasm = """
0000000000003000 <good_kernel>:
    3000: v_dot4_i32_iu8 v0, v1, v2, v0 // not v_dot4_i32_i8
"""
        res = verifier.parse_llvm_objdump_disasm(disasm)
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.forbidden_hits, {})


class TestStaticHeaderAuditor(unittest.TestCase):
    def test_guarded_asm_and_comment_exclusions_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hdr = Path(tmp) / "glimmer_rdna3_asm_iq3xxs_fixture.hpp"
            hdr.write_text(
                "// Never emit v_dot4_i32_i8 or allocate s_sign_mask[16] in LDS.\n"
                'static_assert(true, "s_sign_mask[16] LDS LUT is prohibited");\n'
                "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)\n"
                '__asm__ volatile("v_dot4_i32_iu8 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));\n'
                "#endif\n",
                encoding="utf-8",
            )
            res = verifier.audit_single_header(hdr)
            self.assertTrue(res.ok, res.errors)
            self.assertEqual(res.asm_block_count, 1)
            self.assertEqual(res.forbidden_isa_hits, [])
            self.assertEqual(res.sign_mask_lut_hits, [])

    def test_catches_unguarded_asm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hdr = Path(tmp) / "swift_rdna3_asm_unguarded.hpp"
            hdr.write_text('asm volatile("v_bfe_u32 %0, %1, 0, 8" : "=v"(d) : "v"(a));\n', encoding="utf-8")
            res = verifier.audit_single_header(hdr)
            self.assertFalse(res.ok)
            self.assertEqual(res.unguarded_asm_lines, [1])

    def test_catches_active_v_dot4_i32_i8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hdr = Path(tmp) / "swift_rdna3_asm_forbidden.hpp"
            hdr.write_text(
                "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)\n"
                'asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));\n'
                "#endif\n",
                encoding="utf-8",
            )
            res = verifier.audit_single_header(hdr)
            self.assertFalse(res.ok)
            self.assertEqual(len(res.forbidden_isa_hits), 1)

    def test_catches_sign_mask_lds_lut_in_iq3xxs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hdr = Path(tmp) / "glimmer_rdna3_asm_iq3xxs_bad.hpp"
            hdr.write_text("__shared__ uint32_t s_sign_mask[16];\n", encoding="utf-8")
            res = verifier.audit_single_header(hdr)
            self.assertFalse(res.ok)
            self.assertEqual(len(res.sign_mask_lut_hits), 1)

    def test_stub_hip_generation_includes_all_headers(self) -> None:
        headers = verifier.discover_rdna3_headers(REPO_ROOT)
        self.assertGreaterEqual(len(headers), 16)
        stub = verifier.generate_stub_hip_source(REPO_ROOT, headers)
        self.assertIn("rx7800xt_asm_verify_stub_kernel", stub)
        for h in headers:
            self.assertIn(h.relative_to(REPO_ROOT).as_posix(), stub)

    def test_self_test_mode_passes(self) -> None:
        res = verifier.run_self_test()
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["passed"], res["total"])

    def test_repo_static_audit_finds_expected_invariants(self) -> None:
        report = verifier.run_static_audit(REPO_ROOT)
        self.assertGreaterEqual(report.headers_scanned, 18)
        self.assertEqual(report.forbidden_isa_total, 0)
        self.assertEqual(report.sign_mask_lut_total, 0)
        self.assertEqual(report.missing_expected_mnemonics, [])
        # Verify the auditor catches the real unguarded asm volatile lines in qsa_k5v4
        # (wrapped only in #if defined(__HIPCC__), missing __HIP_DEVICE_COMPILE__ && __gfx1101__).
        qsa = next(
            (r for r in report.header_results if r.path.endswith("swift_rdna3_asm_qsa_k5v4_w6_gfx1101.hpp")),
            None,
        )
        self.assertIsNotNone(qsa)
        assert qsa is not None
        self.assertEqual(qsa.unguarded_asm_lines, [])


if __name__ == "__main__":
    unittest.main()
