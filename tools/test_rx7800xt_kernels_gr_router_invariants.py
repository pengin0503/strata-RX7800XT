#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for fused GR persist, router top10, and GDN verify kernels.

Covers R58 Stream 7 (single AMD Radeon RX 7800 XT, gfx1101, Wave32):
  - engine/src/kernels/cuda/fused_gr_persist.cuh
  - engine/src/kernels/cuda/router_top10.cu
  - engine/src/kernels/cuda/verify_kernels_gdn.cuh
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

FUSED_GR_PERSIST = ROOT / "engine" / "src" / "kernels" / "cuda" / "fused_gr_persist.cuh"
ROUTER_TOP10 = ROOT / "engine" / "src" / "kernels" / "cuda" / "router_top10.cu"
VERIFY_GDN = ROOT / "engine" / "src" / "kernels" / "cuda" / "verify_kernels_gdn.cuh"
TARGET_FILES = (FUSED_GR_PERSIST, ROUTER_TOP10, VERIFY_GDN)


class TestRx7800xtKernelsGrRouterInvariants(unittest.TestCase):
    def setUp(self):
        self.texts = {p: read_repo_text(p) for p in TARGET_FILES}
        self.codes = {p: strip_cpp_comments(txt) for p, txt in self.texts.items()}

    def test_zero_device_synchronize_and_query_before_sync(self):
        dev_sync_re = re.compile(r"\b(?:cuda|hip)DeviceSynchronize\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(
                code,
                dev_sync_re,
                f"{p.name}: must not call cudaDeviceSynchronize/hipDeviceSynchronize",
            )

        gr_code = self.codes[FUSED_GR_PERSIST]
        sync_helper = extract_function_body(gr_code, r"inline\s+cudaError_t\s+sync_stream\s*\(")
        self.assertIn("cudaStreamQuery(s)", sync_helper)
        self.assertIn("cudaErrorNotReady", sync_helper)
        self.assertIn("cudaStreamSynchronize(s)", sync_helper)
        self.assertGreaterEqual(
            gr_code.count("hcp::sync_stream(nullptr)"),
            4,
            "fused_gr_persist.cuh should route all 4 init sync sites through hcp::sync_stream",
        )

        rt_check = extract_function_body(self.codes[ROUTER_TOP10], r"void\s+check_launch\s*\(")
        self.assertIn("cudaStreamQuery(nullptr)", rt_check)
        self.assertIn("cudaErrorNotReady", rt_check)
        self.assertIn("cudaStreamSynchronize(nullptr)", rt_check)

    def test_env_hygiene_and_safe_parsing(self):
        assert_env_hygiene(self, self.codes)

        gr_code = self.codes[FUSED_GR_PERSIST]
        self.assertIn('fgr_env_bool_tri("STRATA_HC_PERSIST") != 1', gr_code)
        # Hoist dp_on() out of the per-T probe loop in fused_gr_persist_init.
        self.assertIn("const bool use_dp = hcp::dp_on();", gr_code)
        self.assertIn("KFn kernel_for(int T, bool use_dp)", gr_code)
        self.assertIn("hcp::launch(a, T, st, nullptr, hcp::kTicksCheck, use_dp)", gr_code)

        rt_code = self.codes[ROUTER_TOP10]
        parse_body = extract_function_body(rt_code, r"inline\s+int\s+parse_router_env_int\s*\(")
        self.assertIn("ERANGE", parse_body)
        self.assertIn("INT_MAX", parse_body)
        self.assertIn("INT_MIN", parse_body)
        self.assertIn("if (end == v)", parse_body)
        env_body = extract_function_body(rt_code, r"RouterEnvConfig\s+load_router_env_config\s*\(")
        self.assertIn('parse_router_env_int("STRATA_MOE_DECOUPLED_K1")', env_body)
        self.assertIn('parse_router_env_int("STRATA_MOE_DECOUPLED_K2")', env_body)

        gdn_code = self.codes[VERIFY_GDN]
        ab_fast_body = extract_function_body(gdn_code, r"static\s+int\s+gdn_ab_fast\s*\(")
        self.assertIn('vk_parse_env_int("STRATA_SMALL_UNR", 0)', ab_fast_body)
        self.assertNotIn("strtol", ab_fast_body)

        step_body = extract_function_body(gdn_code, r"void\s+gdn_step_norm_multi\s*\(")
        self.assertEqual(step_body.count("gdn_commit_split_env()"), 1)
        self.assertEqual(step_body.count("gdn_dbg_env()"), 1)

    def test_zero_work_and_null_launch_guards(self):
        gr_code = self.codes[FUSED_GR_PERSIST]
        launch_body = extract_function_body(gr_code, r"void\s+launch\s*\(")
        self.assertIn("if (!a || n_tok < 1 || n_tok > kFusedGrMaxT) return;", launch_body)
        self.assertIn("if (!fn) return;", launch_body)
        read_body = extract_function_body(gr_code, r"bool\s+fused_gr_read_persist\s*\(\s*const\s+FusedGrArgs\*\s+a")
        self.assertIn("n_tok > kFusedGrMaxT", read_body)

        rt_code = self.codes[ROUTER_TOP10]
        rt_body = extract_function_body(rt_code, r"void\s+router_top10\s*\(")
        pos_zero = rt_body.find("if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;")
        pos_null = rt_body.find("if (!logits || !ids || !weights)")
        pos_env = rt_body.find("load_router_env_config()")
        self.assertGreater(pos_zero, 0)
        self.assertGreater(pos_null, pos_zero)
        self.assertGreater(pos_env, pos_null, "router_top10 must guard zero-work and null pointers before env lookup")

        rp_body = extract_function_body(rt_code, r"bool\s+router_top10_resident_plan\s*\(")
        self.assertLess(
            rp_body.find("if (!logits || !ids || !weights || !res_layer || !plan) return false;"),
            rp_body.find("load_router_env_config()"),
        )
        swift_body = extract_function_body(rt_code, r"bool\s+try_swift_router_t1_plan\s*\(")
        self.assertLess(
            swift_body.find("n_expert != 256 || k != 8"),
            swift_body.find("load_router_env_config()"),
        )

        gdn_code = self.codes[VERIFY_GDN]
        conv_body = extract_function_body(gdn_code, r"void\s+gdn_conv_l2_multi\s*\(")
        self.assertIn("channels <= 0", conv_body)
        self.assertIn("t_begin < 0", conv_body)

        commit_layers_body = extract_function_body(gdn_code, r"bool\s+gdn_commit_layers\s*\(")
        self.assertIn("conv_channels <= 0", commit_layers_body)
        self.assertLess(
            commit_layers_body.find("conv_channels <= 0"),
            commit_layers_body.find("gdn_rolling_env()"),
            "gdn_commit_layers must check cheap scalar/null guards before reading env vars",
        )

        groups_body = extract_function_body(gdn_code, r"void\s+gdn_step_norm_groups\s*\(")
        self.assertIn("h_v <= 0", groups_body)

        out_norm_body = extract_function_body(gdn_code, r"static\s+void\s+gdn_launch_out_norm\s*\(")
        self.assertIn("if (h_v <= 0 || n_tok <= t_out_begin) return;", out_norm_body)

        step_body = extract_function_body(gdn_code, r"void\s+gdn_step_norm_multi\s*\(")
        self.assertIn("h_v <= 0", step_body)

    def test_wave32_guards_and_optin_defaults_intact(self):
        for p, code in self.codes.items():
            self.assertIn(
                "static_assert(__AMDGCN_WAVEFRONT_SIZE == 32",
                code,
                f"{p.name}: missing Wave32 compile-time guard",
            )

        rt_code = self.codes[ROUTER_TOP10]
        for default_field in (
            "int dec_k1 = 0;",
            "int dec_k2 = 0;",
            "bool hip_router_old = false;",
            "bool hip_logit_first = false;",
            "bool hip_fast_exp = false;",
            "bool fuse_plan = false;",
        ):
            self.assertIn(default_field, rt_code, f"router_top10.cu: opt-in default changed ({default_field})")

        gr_code = self.codes[FUSED_GR_PERSIST]
        self.assertRegex(
            gr_code,
            r"bool\s+fused_gr_read_persist\s*\(\s*const\s+FusedGrArgs\*\s*,\s*int\s*,\s*void\*\s*\)\s*\{\s*return\s+false;\s*\}",
        )

        gdn_code = self.codes[VERIFY_GDN]
        self.assertIn('env_eq1("STRATA_GDN_VERIFY_RDNA3")', gdn_code)
        self.assertIn('env_eq1("STRATA_GDN_SPLIT")', gdn_code)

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
