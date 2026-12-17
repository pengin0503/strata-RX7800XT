#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for QSA Select TopK, Native MMVQ, and VHead Bitplane kernels.

Covers RX 7800 XT (gfx1101, Wave32, 64 MiB MALL) R59 Stream 6:
  - engine/src/kernels/cuda/qsa_select_topk_kernels.cuh
  - engine/src/kernels/cuda/native_mmvq_quant_single.cuh
  - engine/src/kernels/cuda/native_mmvq_packed.cuh
  - engine/src/kernels/cuda/vhead_bitplane.cu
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
QSA_TOPK_CUH = CUDA_DIR / "qsa_select_topk_kernels.cuh"
MMVQ_SINGLE_CUH = CUDA_DIR / "native_mmvq_quant_single.cuh"
MMVQ_PACKED_CUH = CUDA_DIR / "native_mmvq_packed.cuh"
VHEAD_CU = CUDA_DIR / "vhead_bitplane.cu"
TARGET_FILES = (QSA_TOPK_CUH, MMVQ_SINGLE_CUH, MMVQ_PACKED_CUH, VHEAD_CU)


class TestMmvqQsaTopkVheadInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.texts = {p: read_repo_text(p) for p in TARGET_FILES}
        self.codes = {p: strip_cpp_comments(txt) for p, txt in self.texts.items()}

    def test_env_hygiene_no_static_getenv_or_raw_atoi(self) -> None:
        assert_env_hygiene(self, self.codes)

    def test_wave32_compile_guards_and_rdna3_safety(self) -> None:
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
            self.assertNotIn(
                "nontemporal_load",
                self.texts[p],
                f"{p.name}: must not use nontemporal_load (RDNA3 64 MiB MALL regression)",
            )

        # gfx1101 readlane fast path when ROCm 10.2 Clang 24 omits __AMDGCN_WAVEFRONT_SIZE
        readlane_body = extract_function_body(self.codes[QSA_TOPK_CUH], r"int\s+qsa_readlane\s*\(")
        self.assertIn("if (warpSize == 32) return __builtin_amdgcn_readlane(v, src);", readlane_body)

    def test_lds_alignas16_hygiene_including_qsa_topk(self) -> None:
        qsa_code = self.codes[QSA_TOPK_CUH]
        for expected in (
            "__shared__ alignas(16) Bin hist[TK_T / 32][bins];",
            "__shared__ alignas(16) int s_warp[33];",
            "__shared__ alignas(16) int hist[TK_T / 32][256];",
            "__shared__ alignas(16) int s_gt[TK_T / 32];",
            "__shared__ alignas(16) int s_eq[TK_T / 32];",
            "__shared__ alignas(16) int s_warp[8];",
            "__shared__ alignas(16) int h[MT_W][256];",
            "__shared__ alignas(16) int s_w[MT_W];",
            "__shared__ alignas(16) int s_ex[256];",
            "__shared__ alignas(16) unsigned long long s_w[MT_W];",
        ):
            self.assertIn(expected, qsa_code, f"qsa_select_topk_kernels.cuh missing aligned LDS decl: {expected}")
        # Ensure comma-separated unaligned __shared__ array declarations were eliminated
        self.assertNotIn("__shared__ int s_gt[TK_T / 32], s_eq[TK_T / 32], s_warp[8];", qsa_code)
        self.assertNotIn("__shared__ int s_w[MT_W], s_ex[256], s_i;", qsa_code)

    def test_query_before_synchronize_and_zero_device_sync(self) -> None:
        device_sync_re = re.compile(r"\b(?:cuda|hip)DeviceSynchronize\s*\(")
        for p in (MMVQ_PACKED_CUH, VHEAD_CU):
            self.assertNotRegex(
                self.codes[p],
                device_sync_re,
                f"{p.name} must not call cudaDeviceSynchronize/hipDeviceSynchronize",
            )

        packed_code = self.codes[MMVQ_PACKED_CUH]
        stream_sync_body = extract_function_body(packed_code, r"cudaError_t\s+mmvq_stream_sync\s*\(")
        self.assertIn("cudaStreamQuery(s)", stream_sync_body)
        self.assertIn("cudaStreamSynchronize(s)", stream_sync_body)
        self.assertLess(
            stream_sync_body.index("cudaStreamQuery(s)"),
            stream_sync_body.index("cudaStreamSynchronize(s)"),
        )
        event_sync_body = extract_function_body(packed_code, r"cudaError_t\s+mmvq_event_sync\s*\(")
        self.assertIn("cudaEventQuery(e)", event_sync_body)
        self.assertIn("cudaEventSynchronize(e)", event_sync_body)
        self.assertLess(
            event_sync_body.index("cudaEventQuery(e)"),
            event_sync_body.index("cudaEventSynchronize(e)"),
        )
        swift_pack_body = extract_function_body(packed_code, r"SwiftQ6Pack\s+native_swift_q6_pack_rows\s*\(")
        self.assertIn("submitted && (mmvq_stream_sync(stream) == cudaSuccess)", swift_pack_body)

        vhead_code = self.codes[VHEAD_CU]
        vhead_sync_body = extract_function_body(vhead_code, r"cudaError_t\s+vhead_sync_default_stream\s*\(")
        self.assertIn("cudaStreamQuery(nullptr)", vhead_sync_body)
        self.assertIn("cudaStreamSynchronize(nullptr)", vhead_sync_body)
        self.assertLess(
            vhead_sync_body.index("cudaStreamQuery(nullptr)"),
            vhead_sync_body.index("cudaStreamSynchronize(nullptr)"),
        )
        vhead_create_body = extract_function_body(vhead_code, r"BitplaneHeadHandle\*\s+vhead_bitplane_create\s*\(")
        self.assertIn("vhead_sync_default_stream()", vhead_create_body)

    def test_hoisted_env_and_device_caches(self) -> None:
        packed_code = self.codes[MMVQ_PACKED_CUH]
        q8p_grid_body = extract_function_body(packed_code, r"int\s+q8p_persist_grid\s*\(")
        self.assertIn("static std::atomic<int> cached{-1};", q8p_grid_body)
        q8_launch_body = extract_function_body(packed_code, r"void\s+q8_packed_launch\s*\(")
        self.assertNotIn("getenv", q8_launch_body)
        self.assertIn("persist ? (std::min)(w.n_out, q8p_persist_grid()) : w.n_out", q8_launch_body)

        q6p_grid_body = extract_function_body(packed_code, r"int\s+q6p_grid\s*\(")
        self.assertIn("static std::atomic<int> cached{-1};", q6p_grid_body)
        self.assertIn("if (g_q6p_grid_override > 0) return g_q6p_grid_override;", q6p_grid_body)

        swift_dev_body = extract_function_body(packed_code, r"bool\s+swift_q6_is_gfx1101_wave32\s*\(")
        self.assertIn("static std::atomic<int8_t> per_dev[64]", swift_dev_body)
        swift_pack_body = extract_function_body(packed_code, r"SwiftQ6Pack\s+native_swift_q6_pack_rows\s*\(")
        self.assertIn("swift_q6_is_gfx1101_wave32()", swift_pack_body)
        self.assertNotIn("hipGetDeviceProperties", swift_pack_body)

    def test_zero_grid_null_bounds_and_64bit_indexing_guards(self) -> None:
        # 1. qsa_select_topk_kernels.cuh
        qsa_code = self.codes[QSA_TOPK_CUH]
        self.assertIn("if (ONLY_FAILED && (blockIdx.x >= TS_MAXQ || !g_tk_fail[blockIdx.x])) return;", qsa_code)
        self.assertIn("if (m.width <= 0 || m.all) return;", qsa_code)
        self.assertIn("if (m.width <= 0) return;", extract_function_body(qsa_code, r"block_topk_multi_emit_kernel\s*\("))
        self.assertGreaterEqual(qsa_code.count("m.row0 + (int64_t) 32 * (j0 + u) + lane"), 4)
        self.assertIn("const size_t cnt_idx = (size_t) MT_CNT + 2u * ((size_t) blockIdx.x * MT_W + (size_t) warp);", qsa_code)
        self.assertIn(
            "const int eq_prior = (eq_budget <= 0) ? 0 : (eq_before < eq_budget ? eq_before : eq_budget);",
            qsa_code,
        )

        # 2. native_mmvq_quant_single.cuh
        single_code = self.codes[MMVQ_SINGLE_CUH]
        self.assertGreaterEqual(single_code.count("if (row0 >= n_out) return;"), 7)
        swiglu_body = extract_function_body(single_code, r"native_swiglu_quantize_q8_1_vec4_kernel\s*\(")
        self.assertIn("store_q81_vec4(make_float4(x0, x1, x2, x3), y, blk, sub, active);", swiglu_body)

        # 3. native_mmvq_packed.cuh
        packed_code = self.codes[MMVQ_PACKED_CUH]
        self.assertIn(
            "(std::size_t(blockIdx.x) * swift_pack_rows_per_block + std::size_t(group)) * std::size_t(nw)",
            packed_code,
        )
        self.assertIn("if (pack_blocks <= 0)", packed_code)
        self.assertIn(
            "if (!gguf_blocks || !out || n_in <= 0 || n_out <= 0 || (n_in % 32) != 0) return;",
            extract_function_body(packed_code, r"void\s+native_q8_0_pack_host\s*\("),
        )
        self.assertIn("if (!weights) return;", extract_function_body(packed_code, r"void\s+native_q8_0_sm60_release\s*\("))
        self.assertIn("if (!weights) return;", extract_function_body(packed_code, r"void\s+native_q6_k_unpack\s*\("))

        # 4. vhead_bitplane.cu
        vhead_code = self.codes[VHEAD_CU]
        create_body = extract_function_body(vhead_code, r"BitplaneHeadHandle\*\s+vhead_bitplane_create\s*\(")
        self.assertIn("n_out > (INT_MAX - 15)", create_body)
        self.assertIn("if (grid == 0u)", create_body)
        argmax_body = extract_function_body(vhead_code, r"bool\s+vhead_bitplane_argmax\s*\(")
        self.assertIn("h->n_in <= 0 || h->n_out <= 0 || h->n_tiles <= 0", argmax_body)
        self.assertIn("if (grid_s1 == 0u) return;", argmax_body)
        self.assertIn("const unsigned s2_ctas = target_s2_ctas < grid_s1 ? target_s2_ctas : grid_s1;", argmax_body)


class TestMmvqQsaTopkVheadStaticAudits(unittest.TestCase):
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
