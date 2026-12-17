#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for Verify and DFlash2 CUDA/HIP kernels.

Covers RX 7800 XT (gfx1101, Wave32, 64 MiB MALL) R59 Stream 5:
  - engine/src/kernels/cuda/verify_kernels.cu
  - engine/src/kernels/cuda/verify_kernels_head.cuh
  - engine/src/kernels/cuda/dflash2.cu
  - engine/src/kernels/cuda/dflash2_kernels.cuh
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

CUDA_DIR = ROOT / "engine" / "src" / "kernels" / "cuda"
VERIFY_CU = CUDA_DIR / "verify_kernels.cu"
VERIFY_HEAD_CUH = CUDA_DIR / "verify_kernels_head.cuh"
DFLASH2_CU = CUDA_DIR / "dflash2.cu"
DFLASH2_KERNELS_CUH = CUDA_DIR / "dflash2_kernels.cuh"
TARGET_FILES = (VERIFY_CU, VERIFY_HEAD_CUH, DFLASH2_CU, DFLASH2_KERNELS_CUH)


class TestVerifyDflash2KernelInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.texts = {p: read_repo_text(p) for p in TARGET_FILES}
        self.codes = {p: strip_cpp_comments(txt) for p, txt in self.texts.items()}

    def test_env_hygiene_no_static_getenv_or_raw_atoi(self) -> None:
        assert_env_hygiene(self, self.codes)

        # Verify strtol + ERANGE env parsing in both verify_kernels.cu and dflash2.cu.
        for p in (VERIFY_CU, DFLASH2_CU):
            code = self.codes[p]
            self.assertIn("std::strtol(", code, f"{p.name}: expected std::strtol env parser")
            self.assertIn("errno == ERANGE", code, f"{p.name}: expected ERANGE overflow check")

        # Verify verify_kernels_head.cuh uses vk_parse_env_int (zero raw atoi).
        argmax_wanted = extract_function_body(self.codes[VERIFY_HEAD_CUH], r"bool\s+argmax_rows_wanted\s*\(")
        self.assertIn('vk_parse_env_int("STRATA_ARGMAX_ROWS_SM70", 0)', argmax_wanted)

        # Verify dflash2.cu env helpers are dynamic (no static std::atomic latching).
        df2_code = self.codes[DFLASH2_CU]
        for fn in (
            r"int\s+df2_env_gemm4\s*\(",
            r"int\s+df2_env_gemm\s*\(",
            r"bool\s+df2_env_attn_tc_ok\s*\(",
            r"bool\s+df2_env_gemm_tc_ok\s*\(",
        ):
            body = extract_function_body(df2_code, fn)
            self.assertNotIn("static std::atomic", body, f"{fn}: must not static-latch env vars")

    def test_wave32_compile_guards_and_no_dpp_bound_ctrl_false(self) -> None:
        dpp_false_re = re.compile(r"__builtin_amdgcn_update_dpp\s*\([^)]*,\s*false\s*\)")
        for p, code in self.codes.items():
            self.assertIn(
                "static_assert(__AMDGCN_WAVEFRONT_SIZE == 32",
                code,
                f"{p.name}: missing Wave32 static_assert",
            )
            self.assertNotRegex(
                code,
                dpp_false_re,
                f"{p.name}: forbidden __builtin_amdgcn_update_dpp(..., false)",
            )

    def test_zero_blocking_host_synchronizations(self) -> None:
        sync_re = re.compile(r"\b(?:cuda|hip)(?:Device|Stream|Event)Synchronize\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(
                code,
                sync_re,
                f"{p.name}: kernel launcher files must not issue blocking host Synchronize calls",
            )

    def test_host_overhead_hoisting_and_sticky_error_cleanup(self) -> None:
        # df2_gemm hoists variant/env/device-props resolution out of ncols > 8 loop (no self-recursion).
        df2_code = self.codes[DFLASH2_CU]
        gemm_body = extract_function_body(df2_code, r"void\s+df2_gemm\s*\(")
        self.assertNotIn("df2_gemm(", gemm_body, "df2_gemm must not recursively re-enter per 8-col chunk")
        self.assertIn("df2_gemm_launch_chunk(", gemm_body)
        self.assertEqual(gemm_body.count("df2_env_gemm4()"), 1)
        self.assertEqual(gemm_body.count("df2_env_gemm()"), 1)

        # verify_kernels_head.cuh avoids duplicate device query on HIP and clears sticky errors.
        vkh_code = self.codes[VERIFY_HEAD_CUH]
        rdna_dev_body = extract_function_body(vkh_code, r"bool\s+is_rdna3_or_gfx12_head_device\s*\(\s*\)\s*\{")
        self.assertGreaterEqual(rdna_dev_body.count("cudaGetLastError()"), 2)

        argmax_wanted = extract_function_body(vkh_code, r"bool\s+argmax_rows_wanted\s*\(")
        self.assertNotIn(
            "is_rdna3_or_gfx12_head_device() && multi_block_head_ops()",
            argmax_wanted,
            "argmax_rows_wanted must not query is_rdna3_or_gfx12_head_device() twice on HIP",
        )
        self.assertGreaterEqual(argmax_wanted.count("cudaGetLastError()"), 2)

    def test_zero_grid_null_and_bounds_guards(self) -> None:
        vk_code = self.codes[VERIFY_CU]
        self.assertIn(
            "if (cap <= 0 || blob_bytes <= 0) return;",
            extract_function_body(vk_code, r"void\s+fetch_blobs\s*\([^)]*dst2\)"),
        )
        self.assertIn(
            "if (n <= 0 || !steps || !ids) return;",
            extract_function_body(vk_code, r"void\s+window_ids\s*\("),
        )
        self.assertIn(
            "if (n <= 0 || !steps || !ids || !floor_cell) return;",
            extract_function_body(vk_code, r"void\s+window_ids_floor\s*\("),
        )
        self.assertIn(
            "if (set.n <= 0 || set.n > L2PrefetchSet::kMax) return;",
            extract_function_body(vk_code, r"void\s+l2_prefetch_ranges\s*\("),
        )
        self.assertIn(
            "if (n <= 0 || k <= 0 || !ids || !acc) return;",
            extract_function_body(vk_code, r"void\s+route_marginal_stats\s*\("),
        )
        self.assertIn(
            "if (tail_rank <= 0 || n_tok <= 0 || k <= 0 || !ids || !weights || !res_layer) return;",
            extract_function_body(vk_code, r"void\s+route_tail_renorm\s*\("),
        )

        vkh_code = self.codes[VERIFY_HEAD_CUH]
        self.assertIn(
            "if (!row_dev || (a_n <= 0 && b_n <= 0 && q_bytes < 4)) return;",
            extract_function_body(vkh_code, r"void\s+copy_mtp_row_to_first\s*\("),
        )
        self.assertIn(
            "if (n_vocab <= 0 || !logits || !id || !dvocab || !scratch || !tok || !out || !out_p) return;",
            extract_function_body(vkh_code, r"void\s+draft_top_prob_publish\s*\("),
        )
        self.assertIn("n_rows > 0 ? (uint64_t) n_rows * sizeof(ArgRow) : 0ull", vkh_code)
        self.assertIn("n_rows > 0 ? (uint64_t) n_rows * sizeof(TopRow) : 0ull", vkh_code)
        self.assertIn("n_rows > 0 ? (uint64_t) n_rows * sizeof(DraftHead2Row) : 0ull", vkh_code)

        df2_code = self.codes[DFLASH2_CU]
        self.assertIn(
            "if (nh <= 0 || n_qgrp <= 0 || nkv <= 0 || ring_slots <= 0 ||",
            extract_function_body(df2_code, r"void\s+df2_attention\s*\("),
        )
        self.assertIn(
            "if (rows <= 0 || H <= 0 || group <= 0 || !x || !dyn || !base || !out) return;",
            extract_function_body(df2_code, r"void\s+df2_conv\s*\("),
        )
        self.assertIn(
            "if (rows <= 0 || heads <= 0 || slots <= 0 ||",
            extract_function_body(df2_code, r"void\s+df2_kv_ring\s*\("),
        )
        self.assertIn(
            "if (count <= 0 || n_in < 32 || !blocks || !qs || !dpl) return;",
            extract_function_body(df2_code, r"void\s+df2_q4_tile\s*\("),
        )
        self.assertIn(
            "if (count <= 0 || n_in < 32 || !blocks || !qs || !dpl) return;",
            extract_function_body(df2_code, r"void\s+df2_q8_tile\s*\("),
        )
        self.assertIn(
            "if (rows <= 0 || !hp || !unary || !tok || !pred_cb || !succ_cb || !anchor_tok || !out_tok || !out_prob) return;",
            extract_function_body(df2_code, r"void\s+df2_select\s*\("),
        )
        chunk_body = extract_function_body(df2_code, r"void\s+df2_gemm_launch_chunk\s*\(")
        self.assertIn("if (rows % 64 == 0)", chunk_body)
        self.assertIn("if (rows % 32 == 0)", chunk_body)

    def test_64bit_overflow_safe_indexing(self) -> None:
        vk_code = self.codes[VERIFY_CU]
        self.assertIn("for (int64_t k = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;", vk_code)
        self.assertIn("R[(size_t) t * (size_t) n * (size_t) hc + (size_t) i]", vk_code)

        df2_code = self.codes[DFLASH2_CU]
        self.assertIn("const size_t col_off = (size_t) col * (size_t) N + (size_t) i;", df2_code)
        self.assertIn("xq[(size_t) col * (size_t) K + (size_t) blk * 32 + (size_t) lane]", df2_code)

        dfk_code = self.codes[DFLASH2_KERNELS_CUH]
        conv_body = extract_function_body(dfk_code, r"void\s+__launch_bounds__\(256\)\s+conv_kernel\s*\(")
        self.assertIn("const int64_t total = (int64_t) rows * (int64_t) H;", conv_body)
        self.assertIn("table[((size_t) r * 2 + 0) * 64 + i]", dfk_code)


class TestVerifyDflash2StaticAudits(unittest.TestCase):
    def test_audit_shared_align_zero_findings(self) -> None:
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "audit_shared_align.py"), "--fail-on", "P2", *(str(p) for p in TARGET_FILES)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"audit_shared_align failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("Scanned 4 files | P0=0 P1=0 P2=0", res.stdout)

    def test_audit_rdna3_roofline_zero_findings(self) -> None:
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "audit_rdna3_roofline.py"), "--fail-on", "P2", "--audit", *(str(p) for p in TARGET_FILES)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"audit_rdna3_roofline failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("Files: 4 | P0=0 P1=0 P2=0", res.stdout)


if __name__ == "__main__":
    unittest.main()
