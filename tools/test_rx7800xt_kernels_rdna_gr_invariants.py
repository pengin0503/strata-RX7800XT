#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for RDNA GR and Fused GR kernels.

Covers R59 Stream 4 (single AMD Radeon RX 7800 XT, gfx1101, Wave32):
  - engine/src/kernels/cuda/rdna_gr.cu
  - engine/src/kernels/cuda/fused_gr_base.cuh
  - engine/src/kernels/cuda/fused_gr_split_amd.cuh
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rx7800xt_test_helpers import (
    REPO_ROOT as ROOT,
    assert_env_hygiene,
    extract_function_body,
    read_repo_text,
    strip_cpp_comments,
)

RDNA_GR = ROOT / "engine" / "src" / "kernels" / "cuda" / "rdna_gr.cu"
FUSED_GR_BASE = ROOT / "engine" / "src" / "kernels" / "cuda" / "fused_gr_base.cuh"
FUSED_GR_SPLIT = ROOT / "engine" / "src" / "kernels" / "cuda" / "fused_gr_split_amd.cuh"
TARGET_FILES = (RDNA_GR, FUSED_GR_BASE, FUSED_GR_SPLIT)


class TestRx7800xtKernelsRdnaGrInvariants(unittest.TestCase):
    def setUp(self):
        self.texts = {p: read_repo_text(p) for p in TARGET_FILES}
        self.codes = {p: strip_cpp_comments(txt) for p, txt in self.texts.items()}

    def test_env_hygiene_and_safe_parsing(self):
        assert_env_hygiene(self, self.codes)

        rdna_code = self.codes[RDNA_GR]
        parse_int_body = extract_function_body(rdna_code, r"inline\s+int\s+rdna_gr_parse_int\s*\(")
        self.assertIn("errno = 0;", parse_int_body)
        self.assertIn("ERANGE", parse_int_body)
        self.assertIn("INT_MIN", parse_int_body)
        self.assertIn("INT_MAX", parse_int_body)
        self.assertIn("end == v || *end != '\\0'", parse_int_body)

        env_bool_body = extract_function_body(rdna_code, r"inline\s+bool\s+rdna_gr_env_bool\s*\(")
        self.assertEqual(env_bool_body.count("std::getenv"), 1)
        self.assertIn("rdna_gr_parse_bool(", env_bool_body)

        enabled_body = extract_function_body(rdna_code, r"bool\s+rdna_gr_enabled\s*\(\s*\)\s*\{")
        self.assertIn("rdna_gr_parse_bool(v, false)", enabled_body)
        self.assertEqual(enabled_body.count('"STRATA_GR_RDNA"'), 1)

        base_code = self.codes[FUSED_GR_BASE]
        self.assertNotIn("std::strtol(v, nullptr", base_code)
        fgr_bool_body = extract_function_body(base_code, r"inline\s+int\s+fgr_parse_bool_tri\s*\(")
        self.assertIn("std::strtoll(v, &end, 10)", fgr_bool_body)
        self.assertIn("if (end == v || *end != '\\0') return -1;", fgr_bool_body)

        fgr_int_body = extract_function_body(base_code, r"inline\s+int\s+fgr_env_int\s*\(")
        self.assertIn("std::strtoll(v, &end, 10)", fgr_int_body)
        self.assertIn("INT32_MIN", fgr_int_body)
        self.assertIn("INT32_MAX", fgr_int_body)

        split_code = self.codes[FUSED_GR_SPLIT]
        env_var_body = extract_function_body(split_code, r"int\s+env_variant\s*\(")
        self.assertIn("fgr_parse_bool_tri(e) == 0", env_var_body)
        self.assertEqual(env_var_body.count("STRATA_HC_SPLIT"), 1)

    def test_zero_grid_null_and_bounds_guards(self):
        rdna_code = self.codes[RDNA_GR]
        read_multi_body = extract_function_body(rdna_code, r"void\s+rdna_gr_read_multi\s*\([^;{]*\)\s*\{")
        pos_guard = read_multi_body.find(
            "if (a == nullptr || scratch == nullptr || n_tok <= 0 || n_tok > kFusedGrMaxT) return;"
        )
        pos_first_use = read_multi_body.find("m.a[t] = a[t];")
        self.assertGreater(pos_guard, 0, "rdna_gr_read_multi must guard null pointers and n_tok range")
        self.assertLess(pos_guard, pos_first_use)

        compact_body = extract_function_body(rdna_code, r"int\s+compact_gr_blocks\s*\(")
        self.assertIn("if (dev < 0 || dev >= 64) return -1;", compact_body)

        split_code = self.codes[FUSED_GR_SPLIT]
        launch_multi_body = extract_function_body(split_code, r"void\s+launch_multi\s*\([^)]*\)\s*\{")
        pos_multi_guard = launch_multi_body.find(
            "if (n_tok <= 0 || n_tok > kFusedGrMaxT || m.xn == nullptr) return;"
        )
        pos_multi_use = launch_multi_body.find("m.a[0].s_down")
        self.assertGreater(pos_multi_guard, 0, "launch_multi must guard zero-grid n_tok and null xn")
        self.assertLess(pos_multi_guard, pos_multi_use)

    def test_host_launch_overhead_hoisting_and_sync_hygiene(self):
        dev_sync_re = re.compile(r"\b(?:cuda|hip)DeviceSynchronize\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(
                code,
                dev_sync_re,
                f"{p.name}: must not call cudaDeviceSynchronize/hipDeviceSynchronize",
            )

        rdna_code = self.codes[RDNA_GR]
        launch_body = extract_function_body(rdna_code, r"void\s+launch_gr\s*\(")
        self.assertIn("const bool is_gfx1101 = rdna_gr_is_gfx1101(dev);", launch_body)
        self.assertEqual(
            launch_body.count("rdna_gr_is_gfx1101("),
            1,
            "launch_gr should hoist rdna_gr_is_gfx1101(dev) once per call",
        )
        self.assertIn(
            'if (m.bar != nullptr && sb == nullptr && dev >= 0 && dev < 64 && rdna_gr_env_bool("STRATA_GR_FUSED", false))',
            launch_body,
        )
        self.assertIn(
            "if (m.bar != nullptr && sb == nullptr && dev >= 0 && dev < 64 && rw == 2)",
            launch_body,
        )
        self.assertEqual(
            launch_body.count('"STRATA_GR_BF16_FUSED"'),
            1,
            "launch_gr should evaluate STRATA_GR_BF16_FUSED at most once",
        )

        split_code = self.codes[FUSED_GR_SPLIT]
        norm_fast_body = extract_function_body(split_code, r"bool\s+norm_fast_on\s*\(")
        self.assertIn("cudaDeviceProp p{};", norm_fast_body)
        self.assertIn("cudaGetLastError()", norm_fast_body)

    def test_wave32_lds_64bit_indexing_and_optin_defaults(self):
        for p, code in self.codes.items():
            self.assertIn(
                "static_assert(__AMDGCN_WAVEFRONT_SIZE == 32",
                code,
                f"{p.name}: missing Wave32 compile-time guard",
            )

        rdna_code = self.codes[RDNA_GR]
        self.assertIn(
            "static_assert(sizeof(lo) + sizeof(rs) + sizeof(gw) + sizeof(g) <= kGfx1101MaxLdsBytes",
            rdna_code,
        )
        self.assertIn("input + (size_t) k * D + i", rdna_code)
        self.assertIn("m.part + (size_t) k * 2 * HC * PR", rdna_code)
        self.assertIn("exact_up + (size_t) D * LR", rdna_code)
        self.assertIn("scales + (size_t) i * 4 + q", rdna_code)
        self.assertIn("input->data + (size_t) k * D", rdna_code)

        # Opt-in flags remain default OFF.
        for env_name in (
            "STRATA_RDNA_GR_STREAM",
            "STRATA_RDNA_GR_FINE_UP",
            "STRATA_RDNA_GR_UP_PAIR",
            "STRATA_RDNA_GR_DOWN_PAIR",
            "STRATA_GR_FUSED",
            "STRATA_GR_BF16_FUSED",
            "STRATA_HC_EXACT_Q8_FUSED",
        ):
            self.assertIn(f'rdna_gr_env_bool("{env_name}", false)', rdna_code)

        base_code = self.codes[FUSED_GR_BASE]
        self.assertIn("ssg[((size_t) t * HC + c) * S + h] = sum;", base_code)
        self.assertIn("ssg[(size_t) t * S + h]", base_code)

        split_code = self.codes[FUSED_GR_SPLIT]
        self.assertIn("xn + (size_t) c * N + d", split_code)
        self.assertIn("xn + (size_t) t * 4 + (size_t) (k0 + j) * THREADS * 4", split_code)
        self.assertIn("w4 + (size_t) (h + 1) * (H_TILE / 8) + lane + 32 * q", split_code)
        self.assertIn("(size_t) kFusedGrMaxT * (size_t) tv * sizeof(float)", split_code)

    def test_rdna3_static_audits_zero_findings(self):
        align_script = ROOT / "tools" / "audit_shared_align.py"
        roofline_script = ROOT / "tools" / "audit_rdna3_roofline.py"
        paths = [str(p) for p in TARGET_FILES]

        res_align = subprocess.run(
            [sys.executable, str(align_script), "--fail-on", "P2", *paths],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            res_align.returncode,
            0,
            f"audit_shared_align failed:\nSTDOUT:\n{res_align.stdout}\nSTDERR:\n{res_align.stderr}",
        )
        self.assertIn("P0=0 P1=0 P2=0", res_align.stdout)

        res_roofline = subprocess.run(
            [sys.executable, str(roofline_script), "--fail-on", "P2", "--audit", *paths],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            res_roofline.returncode,
            0,
            f"audit_rdna3_roofline failed:\nSTDOUT:\n{res_roofline.stdout}\nSTDERR:\n{res_roofline.stderr}",
        )
        self.assertIn("P0=0 P1=0 P2=0", res_roofline.stdout)


if __name__ == "__main__":
    unittest.main()
