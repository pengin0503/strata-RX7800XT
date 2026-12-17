#!/usr/bin/env python3
"""Hardware-free RDNA3 (gfx1101 / RX 7800 XT) invariants for prefill GDN WMMA, MoE/QSA, and host launch kernels.

Covers:
  - engine/src/prefill/kernels.cu
  - engine/src/prefill/kernels_gdn_hip_wmma.cuh
  - engine/src/prefill/kernels_moe_qsa.cuh
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rx7800xt_test_helpers import (  # noqa: E402
    assert_env_hygiene,
    extract_function_body,
    read_repo_text,
    strip_cpp_comments,
)

KERNELS_CU = "engine/src/prefill/kernels.cu"
GDN_WMMA_CUH = "engine/src/prefill/kernels_gdn_hip_wmma.cuh"
MOE_QSA_CUH = "engine/src/prefill/kernels_moe_qsa.cuh"
OWNED_FILES: tuple[str, ...] = (KERNELS_CU, GDN_WMMA_CUH, MOE_QSA_CUH)

_RE_RAW_ATOI_FAMILY = re.compile(r"\b(?:std::)?ato(?:i|l|ll)\s*\(")


def _rdna3_swizzle_tile_id(bx: int, by: int, grid_x: int, grid_y: int, group_size: int = 8) -> tuple[int, int]:
    """Python reference model for rdna3_swizzle_tile_id<GroupSize>."""
    linear = by * grid_x + bx
    blocks_per_group = group_size * grid_x
    group_id = linear // blocks_per_group
    first_m = group_id * group_size
    group_m = min(group_size, grid_y - first_m)
    rem = linear - group_id * blocks_per_group
    return first_m + (rem % group_m), rem // group_m


class TestRx7800XtPrefillKernelsWmmaInvariants(unittest.TestCase):
    def test_env_hygiene_zero_static_getenv_and_zero_raw_atoi_family(self) -> None:
        assert_env_hygiene(self, OWNED_FILES, atoi_pattern=_RE_RAW_ATOI_FAMILY)

    def test_safe_env_parsers_and_optin_default_off(self) -> None:
        wmma = strip_cpp_comments(read_repo_text(GDN_WMMA_CUH))
        main = strip_cpp_comments(read_repo_text(KERNELS_CU))

        self.assertIn("#include <cerrno>", main)
        for fn in ("gdn_parse_env_int", "gdn_parse_env_i64"):
            body = extract_function_body(wmma, rf"inline\s+\w+\s+{fn}\s*\(")
            self.assertIn("errno = 0;", body)
            self.assertIn("ERANGE", body)
            self.assertIn("if (end == v) return def;", body)

        pf_parse = extract_function_body(main, r"inline\s+int\s+pf_parse_env_int\s*\(")
        self.assertIn("errno = 0;", pf_parse)
        self.assertIn("ERANGE", pf_parse)

        # Opt-in GPU features must remain default OFF when env vars are unset.
        mma_body = extract_function_body(wmma, r"inline\s+bool\s+gdn_mma_bf16_on\s*\(")
        self.assertIn("return false;", mma_body)
        swz_body = extract_function_body(wmma, r"inline\s+bool\s+rdna3_wmma_swizzle_enabled\s*\(")
        self.assertIn('gdn_parse_env_int(std::getenv("STRATA_RDNA3_WMMA_SWIZZLE"), 0) > 0', swz_body)
        split_body = extract_function_body(wmma, r"bool\s+gdn_chunked_split_on\s*\(")
        self.assertIn("v[0] == '1'", split_body)

    def test_rdna3_wave32_and_lds_static_audits(self) -> None:
        main = strip_cpp_comments(read_repo_text(KERNELS_CU))
        wmma = strip_cpp_comments(read_repo_text(GDN_WMMA_CUH))
        moe = strip_cpp_comments(read_repo_text(MOE_QSA_CUH))

        # Wave32 static_assert guards across all three files.
        self.assertIn("static_assert(kGfx1101WaveSize == 32", main)
        self.assertIn("static_assert(kGfx1101WaveSize == 32 && GW_CK == 16", wmma)
        self.assertIn("static_assert(S / kGfx1101WaveSize == 4", wmma)
        self.assertIn("static_assert(kGfx1101WaveSize == 32", moe)

        # 64 KiB/CU LDS static_assert guards on all shared-memory-heavy WMMA kernels.
        self.assertIn("gdn_wmma_prep_kernel LDS exceeds gfx1101 64 KiB/CU", wmma)
        self.assertIn("gdn_gram_once_kernel LDS exceeds gfx1101 64 KiB/CU", wmma)
        self.assertIn("gdn_wmma_scan_kernel LDS exceeds gfx1101 64 KiB/CU", wmma)
        self.assertIn("gdn_wmma_scan_split_kernel must fit 2 WG/CU in gfx1101 64 KiB LDS", wmma)
        self.assertIn("gr_upmix_kernel LDS tile alignment and gfx1101 64 KiB/CU bound", moe)

        # WGP-safe LDS barriers and zero CUDA __shfl_xor_sync in HIP WMMA / MoE modules.
        self.assertIn("STRATA_HIP_LDS_BARRIER()", wmma)
        self.assertIn("STRATA_HIP_LDS_BARRIER()", moe)
        self.assertNotIn("__shfl_xor_sync", wmma)
        self.assertNotIn("__shfl_xor_sync", moe)

        # Numerical verification of gfx1101 64 KiB LDS budgets for S=128, HK=16, HV=32.
        s_dim, gw_ck, gw_nw, gw_vpk = 128, 16, 8, 2
        gw_sa_ld, gw_kp, gw_skt_ld = gw_ck + 1, s_dim + 8, gw_ck + 8
        prep_lds = (gw_vpk * gw_ck * gw_sa_ld + 2 * gw_vpk * gw_ck) * 4
        scan_lds = (
            (gw_ck * gw_kp * 2 + s_dim * gw_skt_ld + 2 * gw_ck * gw_ck) * 2
            + (2 * gw_ck * s_dim + gw_ck * gw_nw + 3 * gw_ck) * 4
        )
        split_lds = (
            (gw_ck * gw_kp * 2 + s_dim * gw_skt_ld + 2 * gw_ck * gw_ck) * 2
            + (gw_ck * 80 + 2 * gw_ck) * 4
        )
        self.assertLessEqual(prep_lds, 65536)
        self.assertLessEqual(scan_lds, 65536)
        self.assertLessEqual(2 * split_lds, 65536)

    def test_query_before_synchronize_in_gdn_split_tp_buf(self) -> None:
        wmma = strip_cpp_comments(read_repo_text(GDN_WMMA_CUH))
        body = extract_function_body(wmma, r"void\*\s+gdn_split_tp_buf\s*\(")
        q_pos = body.find("hipStreamQuery(s)")
        s_pos = body.find("hipStreamSynchronize(s)")
        self.assertGreater(q_pos, -1, "gdn_split_tp_buf must query stream before synchronizing")
        self.assertGreater(s_pos, q_pos, "hipStreamQuery(s) must precede hipStreamSynchronize(s)")
        self.assertIn("hipGetLastError()", body[q_pos:s_pos])

    def test_hoisted_env_and_stride_math(self) -> None:
        wmma = strip_cpp_comments(read_repo_text(GDN_WMMA_CUH))
        moe = strip_cpp_comments(read_repo_text(MOE_QSA_CUH))
        main = strip_cpp_comments(read_repo_text(KERNELS_CU))

        # gdn_fused_impl evaluates swizzle/split at most once and forwards to gdn_launch_gfx11_wmma.
        fused = extract_function_body(wmma, r"bool\s+gdn_fused_impl\s*\(")
        self.assertEqual(fused.count("rdna3_wmma_swizzle_enabled()"), 1)
        self.assertEqual(fused.count("gdn_chunked_split_on()"), 1)
        self.assertIn("swizzle ? 1 : 0, split ? 1 : 0", fused)

        # gdn_wmma_scan_kernel and gdn_wmma_scan_split_kernel hoist invariant head/col offsets.
        scan = extract_function_body(wmma, r"gdn_wmma_scan_kernel\s*\(")
        self.assertIn("const int64_t vh_off = (int64_t) vh * S;", scan)
        self.assertIn("const int out_col = gdn_out_col(threadIdx.x);", scan)
        self.assertIn("const int64_t vh_out_col = vh_off + out_col;", scan)

        scan_split = extract_function_body(wmma, r"gdn_wmma_scan_split_kernel\s*\(")
        self.assertIn("const int64_t v_col_off =", scan_split)
        self.assertIn("const size_t vh_col =", scan_split)

        # gr_upmix_kernel hoists w_c[HC] outside the token loop.
        upmix = extract_function_body(moe, r"gr_upmix_kernel\s*\(")
        self.assertIn("float w_c[HC];", upmix)
        self.assertIn("w_c[c] = w[(size_t) c * N + d];", upmix)
        self.assertNotIn("w[c * N + d]", upmix)

        # MoE / QSA / peer kernels hoist loop-invariant bounds and LDS values.
        self.assertIn("const float g = gain;", extract_function_body(moe, r"moe_swift_shared_init_kernel\s*\("))
        self.assertIn("const int32_t j0 = u_off[u], j1 = u_off[u + 1];", extract_function_body(moe, r"moe_scatter_add_kernel\s*\("))
        self.assertIn("const int64_t t_off = t * n4;", extract_function_body(moe, r"moe_combine_reuse_kernel\s*\("))
        self.assertIn("const int64_t in_base = t * in_ts + h * in_hs;", extract_function_body(moe, r"rms_rope_rows_kernel\s*\("))
        self.assertIn("const int i0 = start[b], i1 = start[b + 1];", extract_function_body(main, r"peer_gather_add_kernel\s*\("))

    def test_zero_grid_null_and_64bit_indexing_guards(self) -> None:
        main = strip_cpp_comments(read_repo_text(KERNELS_CU))
        wmma = strip_cpp_comments(read_repo_text(GDN_WMMA_CUH))
        moe = strip_cpp_comments(read_repo_text(MOE_QSA_CUH))

        # Host launch zero-grid / div-by-zero / null guards.
        self.assertIn("if (n <= 0 || cap <= 0) return 0u;", extract_function_body(main, r"blocks_capped\s*\("))
        self.assertIn("if (T <= 0 || page_size <= 0 || !K || !V || !page_table) return;", extract_function_body(main, r"void\s+kv_append\s*\("))
        self.assertIn("if (rows <= 0 || n_ff <= 0 || !gu || !h16) return;", extract_function_body(main, r"void\s+swiglu_split_f16\s*\("))
        self.assertIn("rows * (int64_t) n_ff", extract_function_body(main, r"void\s+swiglu_split_f16\s*\("))
        self.assertIn("if (rows <= 0 || cols <= 0 || !x || !w) return;", extract_function_body(main, r"void\s+rms_rows\s*\("))
        self.assertIn("if (T <= 0 || n_expert <= 0 || !logits || !ids || !weights) return;", extract_function_body(main, r"void\s+route\s*\("))
        self.assertIn("if (!blob || !gu16 || !down16) return;", extract_function_body(main, r"void\s+blob_dequant\s*\("))
        self.assertIn("if (!rec || ne < 0) return;", extract_function_body(main, r"void\s+fewrows_record\s*\("))

        # gr_upmix validates T/pointers before hipGetDevice.
        gr_upmix = extract_function_body(main, r"bool\s+gr_upmix\s*\(")
        guard_pos = gr_upmix.find("if (T <= 0 || !lo16 || !w_up")
        dev_pos = gr_upmix.find("hipGetDevice(&dev)")
        self.assertGreater(guard_pos, -1)
        self.assertGreater(dev_pos, guard_pos)

        # copy_f32_wide guards null and unaligned pointers before float4 cast.
        copy_wide = extract_function_body(main, r"void\s+copy_f32_wide\s*\(")
        self.assertIn("if (n <= 0 || !dst || !src) return;", copy_wide)
        self.assertIn("& 15u) != 0", copy_wide)

        # gdn_launch_gfx11_wmma guards T <= 0 and uses 64-bit size_t for tp_bytes.
        launch = extract_function_body(wmma, r"void\s+gdn_launch_gfx11_wmma\s*\(")
        self.assertIn("if (T <= 0) return;", launch)
        self.assertIn("(size_t) max_tile_ch * (size_t) HV * 2u * GW_CK * GW_CK * sizeof(ElemT)", launch)

        # 64-bit indexing and LDS route cap in MoE/QSA kernels.
        rope_chunk = extract_function_body(moe, r"qsa_rope_chunk_kernel\s*\(")
        self.assertIn("const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;", rope_chunk)
        scatter_dev = extract_function_body(moe, r"moe_scatter_device_weights_kernel\s*\(")
        self.assertIn("const int n_routes = count < 8 ? count : 8;", scatter_dev)
        self.assertIn("weights[(int64_t) t * 8 + (code & 7)]", scatter_dev)

    def test_rdna3_swizzle_tile_id_is_bijection(self) -> None:
        # Verify tile swizzling covers every (m_blk, n_blk) tile exactly once on RX 7800 XT grids.
        for grid_x, grid_y in ((16, 1), (16, 7), (16, 8), (16, 13), (128, 32), (160, 17)):
            seen: set[tuple[int, int]] = set()
            for by in range(grid_y):
                for bx in range(grid_x):
                    m_blk, n_blk = _rdna3_swizzle_tile_id(bx, by, grid_x, grid_y, group_size=8)
                    self.assertTrue(0 <= m_blk < grid_y, f"m_blk OOB: {m_blk} for {(grid_x, grid_y)}")
                    self.assertTrue(0 <= n_blk < grid_x, f"n_blk OOB: {n_blk} for {(grid_x, grid_y)}")
                    seen.add((m_blk, n_blk))
            self.assertEqual(len(seen), grid_x * grid_y)


if __name__ == "__main__":
    unittest.main()
