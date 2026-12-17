#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for QSA decode attention, sampler, and RDNA MMVQ kernels.

Covers RX 7800 XT (gfx1101, Wave32, 64 MiB MALL) R58 Stream 8:
  - engine/src/kernels/cuda/qsa_decode_attn.cu
  - engine/src/kernels/cuda/sampler.cu
  - engine/src/kernels/cuda/rdna_mmvq.cu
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
QSA_CU = CUDA_DIR / "qsa_decode_attn.cu"
SAMPLER_CU = CUDA_DIR / "sampler.cu"
MMVQ_CU = CUDA_DIR / "rdna_mmvq.cu"
TARGET_FILES = (QSA_CU, SAMPLER_CU, MMVQ_CU)


class TestQsaSamplerRdnaMmvqInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.texts = {p: read_repo_text(p) for p in TARGET_FILES}
        self.codes = {p: strip_cpp_comments(txt) for p, txt in self.texts.items()}

    def test_env_hygiene_no_static_getenv_or_raw_atoi(self) -> None:
        assert_env_hygiene(self, self.codes)
        qsa_code = self.codes[QSA_CU]
        sampler_code = self.codes[SAMPLER_CU]
        self.assertIn("std::strtol(", qsa_code)
        self.assertIn("std::strtol(", sampler_code)

        mtp_body = extract_function_body(qsa_code, r"bool\s+try_mtp_attn_live_chunks\s*\(")
        self.assertEqual(
            mtp_body.count('std::getenv("STRATA_MTP_ATTN_LIVE_CHUNKS")'),
            1,
            "try_mtp_attn_live_chunks must read STRATA_MTP_ATTN_LIVE_CHUNKS at most once",
        )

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

    def test_sampler_query_before_synchronize_and_zero_device_sync(self) -> None:
        sampler_code = self.codes[SAMPLER_CU]
        self.assertNotRegex(
            sampler_code,
            re.compile(r"\b(?:cuda|hip)DeviceSynchronize\s*\("),
            "sampler.cu must not call cudaDeviceSynchronize/hipDeviceSynchronize",
        )
        sync_body = extract_function_body(sampler_code, r"cudaError_t\s+sync_default_stream\s*\(")
        self.assertIn("cudaStreamQuery(nullptr)", sync_body)
        self.assertIn("cudaStreamSynchronize(nullptr)", sync_body)
        self.assertLess(
            sync_body.index("cudaStreamQuery(nullptr)"),
            sync_body.index("cudaStreamSynchronize(nullptr)"),
            "sync_default_stream must query before synchronizing",
        )
        self.assertIn("sync_default_stream()", extract_function_body(sampler_code, r"void\s+sample_tokens\s*\("))
        self.assertIn("sync_default_stream()", extract_function_body(sampler_code, r"bool\s+sample_tokens_spec_impl\s*\("))

    def test_host_overhead_hoisting_and_lock_free_caches(self) -> None:
        qsa_code = self.codes[QSA_CU]
        self.assertIn("constexpr float kAttnScale = 0.0625f;", qsa_code)
        layout_body = extract_function_body(qsa_code, r"AttnScratchLayout\s+make_scratch_layout\s*\(")
        self.assertNotIn("sqrtf(", layout_body)
        self.assertIn("kAttnScale", layout_body)

        gfx1101_body = extract_function_body(qsa_code, r"bool\s+qsa_attn_gfx1101\s*\(")
        self.assertIn("qsa_hip_dev_caps() & 16u", gfx1101_body)
        self.assertNotIn("hipGetDeviceProperties", gfx1101_body)

        sampler_code = self.codes[SAMPLER_CU]
        gsd_body = extract_function_body(sampler_code, r"bool\s+greedy_split_device\s*\(")
        self.assertIn("std::atomic<int> per_dev[64]", gsd_body)
        tgs_body = extract_function_body(sampler_code, r"bool\s+try_greedy_split\s*\(")
        self.assertIn("std::atomic<bool> reported{false}", tgs_body)

        mmvq_code = self.codes[MMVQ_CU]
        qaf_body = extract_function_body(mmvq_code, r"uint8_t\s+query_arch_flags\s*\(")
        self.assertGreaterEqual(qaf_body.count("cudaGetLastError()"), 2)

        for fn_sig in (
            r"bool\s+rdna_kq_mmvq\s*\(",
            r"bool\s+rdna_q6k_mmvq\s*\(",
            r"bool\s+rdna_q80_wmma_mmvq\s*\(",
            r"bool\s+rdna_q6_head_reduce\s*\(",
        ):
            body = extract_function_body(mmvq_code, fn_sig)
            self.assertEqual(body.count("load_rdna_mmvq_env_bits()"), 1, f"{fn_sig}: expected single env_bits load")
            self.assertEqual(body.count("query_arch_flags()"), 1, f"{fn_sig}: expected single query_arch_flags call")
            self.assertNotIn("rdna_q6k_enabled()", body, f"{fn_sig}: should use hoisted rdna_q6k_enabled_bits")

    def test_zero_grid_launch_guards_and_64bit_indexing(self) -> None:
        qsa_code = self.codes[QSA_CU]
        self.assertIn("s.n_head_kv > 0", extract_function_body(qsa_code, r"bool\s+valid_attn_geom\s*\("))
        self.assertIn("cap <= INT32_MAX", extract_function_body(qsa_code, r"bool\s+valid_attn_geom\s*\("))
        self.assertIn("if (n_head == 0u || n_q == 0u || n_chunks <= 0) return;", extract_function_body(qsa_code, r"void\s+launch_merge\s*\("))
        self.assertIn("const size_t n_ch_heads = (size_t) n_chunks64 * (size_t) s.n_head;", extract_function_body(qsa_code, r"AttnScratchLayout\s+make_scratch_layout\s*\("))

        sampler_code = self.codes[SAMPLER_CU]
        self.assertIn("if (n_tokens <= 0 || n_vocab <= 0 || !logits || !out) return;", extract_function_body(sampler_code, r"void\s+sample_tokens\s*\("))
        self.assertIn("if (n_tokens <= 0 || n_vocab <= 0) return false;", extract_function_body(sampler_code, r"bool\s+launch_split\s*\("))
        self.assertIn("if (!mapped_params || !params || cap < 0) return;", extract_function_body(sampler_code, r"void\s+coupled_draft_stage\s*\("))
        self.assertIn("(((size_t) n_vocab + 31u) / 32u) * sizeof(unsigned)", extract_function_body(sampler_code, r"void\s+sample_tokens\s*\("))

        mmvq_code = self.codes[MMVQ_CU]
        self.assertIn("if (n_out <= 0 || ncols <= 0) return;", extract_function_body(mmvq_code, r"void\s+kq_launch_slice_nt\s*\("))
        self.assertIn("if (blocks == 0u || nc <= 0) return;", extract_function_body(mmvq_code, r"void\s+q6k_launch_slice_nt\s*\("))
        self.assertIn("y[(size_t) c * (size_t) n_out + (size_t) (first + r)] = v;", mmvq_code)
        self.assertIn("scratch + (size_t) 2 * (size_t) job", mmvq_code)
        self.assertIn("scratch + (size_t) 2 * ((size_t) stripe * (size_t) Parts + (size_t) j)", mmvq_code)


class TestQsaSamplerRdnaMmvqStaticAudits(unittest.TestCase):
    def test_audit_shared_align_zero_findings(self) -> None:
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "audit_shared_align.py"), "--fail-on", "P2", *(str(p) for p in TARGET_FILES)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"audit_shared_align failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("Scanned 3 files | P0=0 P1=0 P2=0", res.stdout)

    def test_audit_rdna3_roofline_zero_findings(self) -> None:
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "audit_rdna3_roofline.py"), "--fail-on", "P2", "--audit", *(str(p) for p in TARGET_FILES)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"audit_rdna3_roofline failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("Files: 3 | P0=0 P1=0 P2=0", res.stdout)


if __name__ == "__main__":
    unittest.main()
