#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for Q4Lite GPU core & MoE/Attention/Router kernels.

Covers R60 Stream 8 (single AMD Radeon RX 7800 XT, gfx1101, Wave32, 64 MiB MALL):
  - engine/src/q4lite/q4_attn.cu
  - engine/src/q4lite/q4_router.cu
  - engine/src/q4lite/q4_moe.cu
  - engine/src/q4lite/q4_moe_kernels.cuh
  - engine/src/q4lite/q4_elastic.cu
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

Q4_ATTN = ROOT / "engine" / "src" / "q4lite" / "q4_attn.cu"
Q4_ROUTER = ROOT / "engine" / "src" / "q4lite" / "q4_router.cu"
Q4_MOE = ROOT / "engine" / "src" / "q4lite" / "q4_moe.cu"
Q4_MOE_KERNELS = ROOT / "engine" / "src" / "q4lite" / "q4_moe_kernels.cuh"
Q4_ELASTIC = ROOT / "engine" / "src" / "q4lite" / "q4_elastic.cu"

TARGET_FILES = (Q4_ATTN, Q4_ROUTER, Q4_MOE, Q4_MOE_KERNELS, Q4_ELASTIC)


class TestRx7800xtQ4LiteCoreKernelsInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.texts = {p: read_repo_text(p) for p in TARGET_FILES}
        self.codes = {p: strip_cpp_comments(txt) for p, txt in self.texts.items()}

    def test_wave32_and_lds_64k_compile_time_guards(self) -> None:
        for p, code in self.codes.items():
            self.assertIn(
                "static_assert(__AMDGCN_WAVEFRONT_SIZE == 32",
                code,
                f"{p.name}: missing RDNA3 Wave32 static_assert",
            )

        router_code = self.codes[Q4_ROUTER]
        self.assertIn(
            "static_assert(sizeof(s_ids) + sizeof(s_rep) + sizeof(is_last) <= 65536u",
            router_code,
        )

        moe_k_code = self.codes[Q4_MOE_KERNELS]
        self.assertIn(
            "static_assert(sizeof(act_s) + sizeof(s_tab) + sizeof(s_unit) <= 65536u",
            moe_k_code,
        )
        self.assertIn(
            "static_assert(tc_smem_bytes<7>(1, 64, 0) <= 65536u",
            moe_k_code,
        )

    def test_env_hygiene_erange_strtoll_and_hoisted_caches(self) -> None:
        assert_env_hygiene(self, self.codes)

        moe_code = self.codes[Q4_MOE]
        parse_moe = extract_function_body(moe_code, r"inline\s+int\s+moe_parse_env_int\s*\(")
        self.assertIn("std::strtoll", parse_moe)
        self.assertIn("ERANGE", parse_moe)
        self.assertIn("INT_MIN", parse_moe)
        self.assertIn("INT_MAX", parse_moe)
        self.assertNotRegex(moe_code, r"\benv_int\s*\(", "q4_moe.cu must hoist/cache env_int lookups via ERANGE-safe helpers")
        for fn in ("moe_env_fused_blk()", "moe_env_dense_tn()", "moe_env_pf_i8_dir()", "moe_env_tc_tn()"):
            self.assertIn(fn, moe_code)

        elastic_code = self.codes[Q4_ELASTIC]
        parse_el = extract_function_body(elastic_code, r"int64_t\s+elastic_parse_pos_i64_env\s*\(")
        self.assertIn("std::strtoll", parse_el)
        self.assertIn("ERANGE", parse_el)
        self.assertIn("INT64_MAX >> 20", parse_el)
        self.assertNotIn("strtol(", parse_el)

    def test_query_before_synchronize_and_device_sync_hygiene(self) -> None:
        # q4_attn.cu: Query-before-Synchronize via attn_sync_stream
        attn_code = self.codes[Q4_ATTN]
        attn_sync = extract_function_body(attn_code, r"inline\s+cudaError_t\s+attn_sync_stream\s*\(")
        self.assertIn("cudaStreamQuery(st)", attn_sync)
        self.assertIn("cudaErrorNotReady", attn_sync)
        self.assertIn("cudaStreamSynchronize(st)", attn_sync)
        self.assertEqual(len(re.findall(r"\bcudaStreamSynchronize\s*\(", attn_code)), 1)
        self.assertNotRegex(attn_code, r"\b(?:cuda|hip)DeviceSynchronize\s*\(")

        # q4_moe.cu: Query-before-Synchronize via moe_sync_stream, zero cudaDeviceSynchronize
        moe_code = self.codes[Q4_MOE]
        moe_sync = extract_function_body(moe_code, r"inline\s+cudaError_t\s+moe_sync_stream\s*\(")
        self.assertIn("cudaStreamQuery(st)", moe_sync)
        self.assertIn("cudaErrorNotReady", moe_sync)
        self.assertIn("cudaStreamSynchronize(st)", moe_sync)
        self.assertNotRegex(moe_code, r"\b(?:cuda|hip)DeviceSynchronize\s*\(")

        # q4_elastic.cu: all stream and event syncs go through Query-before-Synchronize helpers
        el_code = self.codes[Q4_ELASTIC]
        el_ss = extract_function_body(el_code, r"inline\s+cudaError_t\s+elastic_sync_stream\s*\(")
        self.assertIn("cudaStreamQuery(st)", el_ss)
        self.assertIn("cudaErrorNotReady", el_ss)
        self.assertIn("cudaStreamSynchronize(st)", el_ss)
        self.assertEqual(
            len(re.findall(r"\bcudaStreamSynchronize\s*\(", el_code)),
            1,
            "q4_elastic.cu must route all stream syncs through elastic_sync_stream",
        )

        el_es = extract_function_body(el_code, r"inline\s+cudaError_t\s+elastic_sync_event\s*\(")
        self.assertIn("cudaEventQuery(ev)", el_es)
        self.assertIn("cudaErrorNotReady", el_es)
        self.assertIn("cudaEventSynchronize(ev)", el_es)
        self.assertEqual(
            len(re.findall(r"\bcudaEventSynchronize\s*\(", el_code)),
            1,
            "q4_elastic.cu must route all event syncs through elastic_sync_event",
        )

    def test_zero_grid_null_divzero_and_64bit_guards(self) -> None:
        # q4_attn.cu
        attn_code = self.codes[Q4_ATTN]
        self.assertIn("if (den <= 0) return 0;", extract_function_body(attn_code, r"div_pos_fast\s*\("))
        self.assertIn(
            "if (!pos || rows <= 0 || per <= 0) return;",
            extract_function_body(attn_code, r"launch_fill_pos\s*\("),
        )
        self.assertIn(
            "if (!idx || !qi || !raw || N <= 0 || qw < 0 || kw < 0 || (qw + kw) <= 0) return;",
            extract_function_body(attn_code, r"launch_split_idx\s*\("),
        )
        self.assertIn(
            "if (!kp || !vp || !k || !v || N <= 0 || nkv <= 0 || hd <= 0) return;",
            extract_function_body(attn_code, r"launch_kv_append_batch\s*\("),
        )
        self.assertIn(
            "if (!sc.steps || N <= 0 || s.ixb <= 0) return;",
            extract_function_body(attn_code, r"upload_steps\s*\("),
        )
        self.assertIn(
            "if (!p || pages == 0) return false;",
            extract_function_body(attn_code, r"assign_indexer_state\s*\("),
        )
        self.assertIn(
            "pos0 > st.max_ctx - N",
            extract_function_body(attn_code, r"bool\s+attn_run\s*\("),
        )
        self.assertIn(
            "(void) cudaGetLastError();",
            extract_function_body(attn_code, r"bool\s+attn_global_init\s*\("),
        )

        # q4_router.cu
        router_code = self.codes[Q4_ROUTER]
        rf_body = extract_function_body(router_code, r"void\s+launch_router_fused\s*\(")
        self.assertIn("if (!gate || !x || !sgw || !logits || !sg || !idx || !w || !ctr) return;", rf_body)
        self.assertIn("if (!router_fused_shape_ok(E, D, top_k, N)) return;", rf_body)
        self.assertIn(
            "if (top_k <= 0 || NT <= 0 || !dedup_plan) return;",
            extract_function_body(router_code, r"router_build_dedup_plan\s*\("),
        )
        self.assertIn(
            "out_idx += static_cast<size_t>(tok) * top_k;",
            extract_function_body(router_code, r"k_router\s*\("),
        )
        self.assertIn(
            "if (!W || !x || !out || rows <= 0 || D <= 0 || (D & 3) != 0 || N <= 0) return;",
            extract_function_body(router_code, r"void\s+gemv_bf16\s*\("),
        )

        # q4_moe.cu & q4_moe_kernels.cuh
        moe_code = self.codes[Q4_MOE]
        self.assertIn("I < 128", extract_function_body(moe_code, r"void\s+moe_act\s*\("))
        self.assertIn("I < 128", extract_function_body(moe_code, r"void\s+moe_experts_fused\s*\("))
        self.assertIn("if (max_pairs <= 0 || n_exp <= 0) return false;", extract_function_body(moe_code, r"bool\s+grouped_alloc\s*\("))
        self.assertIn("if (smem > 65536u) return;", extract_function_body(moe_code, r"void\s+grouped_route\s*\("))
        self.assertIn("if (smem > 65536u) return;", extract_function_body(moe_code, r"void\s+grouped_tc_route\s*\("))
        self.assertIn("(void) cudaGetLastError();", extract_function_body(moe_code, r"bool\s+tc_split\s*\("))
        self.assertIn("(void) cudaGetLastError();", extract_function_body(moe_code, r"bool\s+moe_set_e8p_table\s*\("))

        moe_k_code = self.codes[Q4_MOE_KERNELS]
        self.assertIn("static_cast<size_t>(sb) * 256", moe_k_code)
        self.assertIn("if (nw <= 0 || top_k <= 0 || D <= 0 || I <= 0) return;", extract_function_body(moe_k_code, r"k_fused\s*\("))
        self.assertIn("if (tok0 >= N) return;", extract_function_body(moe_k_code, r"k_tc_dense\s*\("))

        # q4_elastic.cu
        el_code = self.codes[Q4_ELASTIC]
        self.assertIn("size_t base", extract_function_body(el_code, r"count_route_kernel\s*\(", include_signature=True))
        self.assertIn("static_cast<size_t>(il) * static_cast<size_t>(n_exp)", extract_function_body(el_code, r"elastic_count_route\s*\("))
        self.assertIn("if (cfg.n_layers <= 0 || cfg.n_exp <= 0)", extract_function_body(el_code, r"ElasticExperts::init\s*\("))
        self.assertIn("if (!p_) return false;", extract_function_body(el_code, r"ElasticExperts::take\s*\("))
        self.assertIn("if (!p_ || chunks.empty()) return;", extract_function_body(el_code, r"ElasticExperts::give\s*\("))
        self.assertIn("if (!p_ || !p_->track_on) return true;", extract_function_body(el_code, r"ElasticExperts::tick\s*\("))
        self.assertIn("I.n_exp <= 0", extract_function_body(el_code, r"ElasticExperts::stage\s*\("))

    def test_optin_defaults_remain_off(self) -> None:
        router_code = self.codes[Q4_ROUTER]
        self.assertIn('q4_router_env_cached(cache, "STRATA_Q4_BF16_ROUTER", false)', router_code)

        el_code = self.codes[Q4_ELASTIC]
        for flag in ("STRATA_Q4_RESCUE_RING", "STRATA_Q4_IMMUTABLE_MIRROR", "STRATA_STRICT_ZERO_SSD"):
            self.assertIn(f'elastic_env_flag_cached(cache, "{flag}")', el_code)

    def test_rdna3_static_audits_zero_findings(self) -> None:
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
