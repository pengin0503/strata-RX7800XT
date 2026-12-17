#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for prefill GEMM & hipBLASLt/rocBLAS dispatch.

Covers pengin0503/strata-RX7800XT R59 Stream 1:
  - engine/src/prefill/gemm.cu
  - engine/src/prefill/gemm_hiplt.inl

Verifies:
  1. Dynamic env hygiene: zero static-cached getenv(), zero raw atoi/atol/atoll,
     and strtoll-based ERANGE-clamped parse_i64_safe / parse_int_safe helpers.
  2. Query-before-Synchronize on all host stream syncs (zero bare
     hipStreamSynchronize/cudaStreamSynchronize outside sync_stream_query_first).
  3. Direct-mapped L1 fast dispatch caches in HipLtState and RocBlasState with
     safe invalidation on speculative erase and destruction.
  4. Zero-size and null-pointer guards across all GEMM/hipBLASLt/rocBLAS entry points.
  5. Workspace safety (UINT32_MAX cap, null-workspace normalization, zero-size alloc
     guard) and overflow-safe byte/stride math.
  6. Hoisted per-run env/device queries (single active_run_env lookup in bf16,
     cached_hip_dev_arch reuse in rdna2_sgemm_on, yield in spin-wait).
  7. audit_shared_align.py and audit_rdna3_roofline.py report P0=0 P1=0 P2=0.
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

GEMM_CU = ROOT / "engine" / "src" / "prefill" / "gemm.cu"
GEMM_HIPLT_INL = ROOT / "engine" / "src" / "prefill" / "gemm_hiplt.inl"
TARGET_FILES = (GEMM_CU, GEMM_HIPLT_INL)

_RE_RAW_ATOX = re.compile(r"\b(?:std::)?ato(?:i|l|ll)\s*\(")


class TestRx7800xtPrefillGemmHipltInvariants(unittest.TestCase):
    def setUp(self):
        self.texts = {p: read_repo_text(p) for p in TARGET_FILES}
        self.codes = {p: strip_cpp_comments(txt) for p, txt in self.texts.items()}

    def test_env_hygiene_and_safe_int_parsing(self):
        assert_env_hygiene(self, self.codes, atoi_pattern=_RE_RAW_ATOX)
        cu_code = self.codes[GEMM_CU]
        inl_code = self.codes[GEMM_HIPLT_INL]

        self.assertIn("#include <cerrno>", cu_code)
        self.assertIn("std::strtoll(", inl_code)
        self.assertIn("errno == ERANGE", inl_code)
        self.assertIn("parse_i64_safe(", inl_code)
        self.assertIn("parse_int_safe(", inl_code)
        self.assertIn("parse_int_safe(", cu_code)
        self.assertIn("parse_i64_safe(", cu_code)

    def test_query_before_synchronize_on_all_stream_syncs(self):
        inl_code = self.codes[GEMM_HIPLT_INL]
        cu_code = self.codes[GEMM_CU]

        self.assertIn("sync_stream_query_first(", inl_code)
        self.assertIn("hipStreamQuery(stream)", inl_code)
        self.assertIn("hipErrorNotReady", inl_code)
        self.assertIn("cudaStreamQuery(stream)", inl_code)
        self.assertIn("cudaErrorNotReady", inl_code)

        # Verify sync_stream_query_first holds the only hip/cudaStreamSynchronize calls in gemm_hiplt.inl.
        hip_helper = extract_function_body(inl_code, r"inline\s+bool\s+sync_stream_query_first\s*\(hipStream_t")
        cuda_helper = extract_function_body(inl_code, r"inline\s+bool\s+sync_stream_query_first\s*\(cudaStream_t")
        self.assertIn("hipStreamQuery(stream)", hip_helper)
        self.assertIn("hipStreamSynchronize(stream)", hip_helper)
        self.assertIn("cudaStreamQuery(stream)", cuda_helper)
        self.assertIn("cudaStreamSynchronize(stream)", cuda_helper)

        raw_sync_re = re.compile(r"\b(?:hip|cuda)StreamSynchronize\s*\(")
        self.assertEqual(
            len(raw_sync_re.findall(inl_code)),
            2,
            "gemm_hiplt.inl: raw StreamSynchronize found outside sync_stream_query_first",
        )
        self.assertIsNone(
            raw_sync_re.search(cu_code),
            "gemm.cu: raw StreamSynchronize found; must use sync_stream_query_first",
        )

    def test_hiplt_and_rocblas_fast_dispatch_caches(self):
        inl_code = self.codes[GEMM_HIPLT_INL]

        # HipLtState L1 direct-mapped fast cache
        self.assertIn("kFastCacheSize = 16", inl_code)
        self.assertIn("invalidate_fast_cache()", inl_code)
        resolve_body = extract_function_body(inl_code, r"HipLtCachedAlgo&\s+resolve_hipblaslt_algo\s*\(")
        self.assertIn("state.fast_cache[key_hash & (HipLtState::kFastCacheSize - 1)]", resolve_body)
        self.assertIn("store_and_return", resolve_body)

        # Speculative warm failure must invalidate fast_cache before erase
        warm_body = extract_function_body(inl_code, r"void\s+Gemm::warm_swift_hipblaslt\s*\(")
        inv_pos = warm_body.find("invalidate_fast_cache()")
        erase_pos = warm_body.find("state->cache.erase(key)")
        self.assertGreater(inv_pos, 0, "warm_swift_hipblaslt must invalidate fast_cache on erase")
        self.assertLess(inv_pos, erase_pos, "invalidate_fast_cache must precede cache.erase")

        # RocBlasState L1 direct-mapped fast cache
        rb_body = extract_function_body(inl_code, r"bool\s+try_rocblas_f16o\s*\(")
        self.assertIn("state->fast_cache[key_hash & (RocBlasState::kFastCacheSize - 1)]", rb_body)

    def test_zero_size_and_null_pointer_guards(self):
        cu_code = self.codes[GEMM_CU]
        inl_code = self.codes[GEMM_HIPLT_INL]

        bf16_body = extract_function_body(cu_code, r"void\s+Gemm::bf16\s*\(")
        self.assertIn("if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y) return;", bf16_body)

        f16_body = extract_function_body(cu_code, r"void\s+Gemm::f16\s*\(")
        self.assertIn("if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y) return;", f16_body)

        native_body = extract_function_body(cu_code, r"void\s+Gemm::native\s*\(")
        self.assertIn("if (T <= 0 || N <= 0 || K <= 0 || !X || !W_blocks || !Y) return;", native_body)

        f16_in_body = extract_function_body(cu_code, r"void\s+Gemm::f16_inplace\s*\(")
        self.assertIn("if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y) return;", f16_in_body)

        mmq_body = extract_function_body(cu_code, r"bool\s+Gemm::native_mmq\s*\(")
        self.assertIn("if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y || !scratch_) return false;", mmq_body)

        hcd_body = extract_function_body(cu_code, r"bool\s+Gemm::bf16_hcd_exact\s*\(")
        self.assertIn("!X || !W || !Y", hcd_body)

        fb_body = extract_function_body(cu_code, r"void\s+hip_cublas_gemm_or_fallback\s*\(")
        self.assertIn("if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y) return;", fb_body)
        self.assertIn("dims_fit_i32", fb_body)

        try_lt_body = extract_function_body(inl_code, r"bool\s+try_hipblaslt\s*\(")
        self.assertIn("!state || !x || !w || !y", try_lt_body)
        self.assertIn("ldx < 0", try_lt_body)

        try_rb_body = extract_function_body(inl_code, r"bool\s+try_rocblas_f16o\s*\(")
        self.assertIn("!state || !X || !W || !Y", try_rb_body)
        self.assertIn("ldy < N", try_rb_body)

        range_body = extract_function_body(inl_code, r"bool\s+gemm_f16_range_read\s*\(")
        self.assertIn("if (max_abs == nullptr || over == nullptr) return false;", range_body)

    def test_workspace_safety_and_overflow_safe_math(self):
        cu_code = self.codes[GEMM_CU]
        inl_code = self.codes[GEMM_HIPLT_INL]

        # Workspace normalization and UINT32_MAX cap
        rebind_body = extract_function_body(inl_code, r"void\s+Gemm::rebind\s*\(")
        self.assertIn("workspace_ != nullptr ? ws_bytes : 0", rebind_body)
        self.assertIn("if (handle_) cublasSetWorkspace(", rebind_body)
        self.assertIn("UINT32_MAX", rebind_body)

        init_body = extract_function_body(inl_code, r"bool\s+Gemm::init\s*\(")
        self.assertIn("SIZE_MAX / sizeof(uint16_t)", init_body)

        unpad_body = extract_function_body(inl_code, r"const\s+uint16_t\*\s+Gemm::unpad_x\s*\(")
        self.assertIn("T > INT64_MAX / K", unpad_body)
        self.assertIn("SIZE_MAX / sizeof(uint16_t)", unpad_body)

        # Overflow-safe stride/byte math in Gemm::native and rdna2_sgemm
        native_body = extract_function_body(cu_code, r"void\s+Gemm::native\s*\(")
        self.assertIn("K <= INT64_MAX - 64 && N <= scratch_elems_ / (K + 64)", native_body)
        self.assertIn("N <= (INT64_MAX / 2) / K", native_body)
        self.assertIn("w16_used_ <= w16_budget_ - bytes", native_body)
        self.assertIn("fb - (size_t) w16_reserve_ > (size_t) bytes", native_body)
        self.assertIn("if (N > scratch_elems_ / K)", native_body)

        rdna2_body = extract_function_body(cu_code, r"bool\s+Gemm::rdna2_sgemm\s*\(")
        self.assertIn("N > (INT64_MAX / 2) / K", rdna2_body)
        self.assertIn("tc_w_ != nullptr && tc_w_elems_ < 2 * nk", rdna2_body)

    def test_hoisted_queries_and_arch_cache_reuse(self):
        cu_code = self.codes[GEMM_CU]
        inl_code = self.codes[GEMM_HIPLT_INL]

        # Gemm::bf16 uses single wmma_gemm_flags() call (no redundant active_run_env lookup)
        bf16_body = extract_function_body(cu_code, r"void\s+Gemm::bf16\s*\(")
        self.assertIn("wf.wmma_bf16_on", bf16_body)
        self.assertNotIn("active_run_env()", bf16_body)

        # rdna2_sgemm_on reuses cached_hip_dev_arch instead of raw hipGetDeviceProperties
        rdna2_on_body = extract_function_body(cu_code, r"bool\s+rdna2_sgemm_on\s*\(")
        self.assertIn("cached_hip_dev_arch(", rdna2_on_body)
        self.assertNotIn("hipGetDeviceProperties(", rdna2_on_body)

        # cached_hip_dev_arch spin wait yields cleanly
        self.assertIn("#include <thread>", cu_code)
        arch_body = extract_function_body(inl_code, r"bool\s+cached_hip_dev_arch\s*\(")
        self.assertIn("std::this_thread::yield()", arch_body)

    def test_rdna3_static_audits_zero_findings(self):
        align_script = ROOT / "tools" / "audit_shared_align.py"
        roofline_script = ROOT / "tools" / "audit_rdna3_roofline.py"
        targets = [str(GEMM_CU), str(GEMM_HIPLT_INL)]

        res_align = subprocess.run(
            [sys.executable, str(align_script), "--fail-on", "P2", *targets],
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
            [sys.executable, str(roofline_script), "--fail-on", "P2", "--audit", *targets],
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
