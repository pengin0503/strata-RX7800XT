#!/usr/bin/env python3
"""Invariants for RX 7800 XT (gfx1101) Prefill HIP MoE & GDN kernel files (R60 Stream 9).

Verifies:
  - engine/src/prefill/moe_fused_iq_hip_h11p.cuh
  - engine/src/prefill/moe_fused_iq_api.cuh
  - engine/src/prefill/moe_p1a.cu
  - engine/src/prefill/gdn_tc.cuh
  - engine/src/prefill/kernels_gdn_base.cuh

Checks:
  1. Wave32 static_assert and 64 KiB LDS budget hygiene across HIP MoE and GDN kernels.
  2. 16-byte+ alignment on all __shared__ declarations.
  3. Env-guard hygiene: zero static ... getenv(...), zero raw atoi(), ERANGE-safe strtoll,
     and hoisted single STRATA_PF_KV_AB_PROBE lookup in moe_fused_iq_api.cuh.
  4. Zero-grid, zero-token, null-pointer, expert-bounds, and 64-bit size_t/int64_t indexing guards.
  5. Zero unguarded StreamSynchronize/EventSynchronize calls and opt-in defaults OFF.
  6. audit_shared_align.py and audit_rdna3_roofline.py --audit report P0=0 P1=0 P2=0.
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rx7800xt_test_helpers import (  # noqa: E402
    REPO_ROOT,
    assert_env_hygiene,
    extract_function_body,
    read_repo_text,
    strip_cpp_comments,
)

TARGET_FILES: tuple[Path, ...] = (
    REPO_ROOT / "engine" / "src" / "prefill" / "moe_fused_iq_hip_h11p.cuh",
    REPO_ROOT / "engine" / "src" / "prefill" / "moe_fused_iq_api.cuh",
    REPO_ROOT / "engine" / "src" / "prefill" / "moe_p1a.cu",
    REPO_ROOT / "engine" / "src" / "prefill" / "gdn_tc.cuh",
    REPO_ROOT / "engine" / "src" / "prefill" / "kernels_gdn_base.cuh",
)
AUDIT_SHARED_ALIGN = REPO_ROOT / "tools" / "audit_shared_align.py"
AUDIT_ROOFLINE = REPO_ROOT / "tools" / "audit_rdna3_roofline.py"

_RE_ALIGN16 = re.compile(
    r"(?:(?:__align__|alignas)\s*\(\s*(?:16|32|64|128|256|512)\s*\)"
    r"|__attribute__\s*\(\(\s*aligned\s*\(\s*(?:16|32|64|128|256|512)\s*\)\s*\)\)"
    r"|\bSTRATA_SHARED_ALIGN16\b)"
)


class TestRx7800xtPrefillHipMoeGdnInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.sources: dict[str, str] = {}
        self.codes: dict[str, str] = {}
        for path in TARGET_FILES:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")
            src = read_repo_text(path)
            self.sources[path.name] = src
            self.codes[path.name] = strip_cpp_comments(src)

    def test_wave32_and_lds_budget_static_asserts(self) -> None:
        h11p = self.codes["moe_fused_iq_hip_h11p.cuh"]
        self.assertIn("static_assert(__AMDGCN_WAVEFRONT_SIZE == 32", h11p)
        self.assertIn("static_assert(NW_THREADS % 32 == 0", h11p)
        self.assertIn("static_assert(sizeof(smem) + sizeof(sgrid) + sizeof(ssign) + sizeof(spp) <= 65536u", h11p)
        self.assertIn("static_assert(NS > 0 && KD % 64 == 0", h11p)
        self.assertIn("static_assert(NFB > 0", h11p)

        p1a = self.codes["moe_p1a.cu"]
        self.assertIn("static_assert(__AMDGCN_WAVEFRONT_SIZE == 32", p1a)
        self.assertIn("static_assert(256 % 32 == 0", p1a)
        self.assertIn('static_assert(kLdsBytes <= 65536, "pair_kernel LDS exceeds gfx1101 64 KiB/CU budget")', p1a)
        self.assertIn('static_assert(kLdsBytes <= 65536, "down_kernel LDS exceeds gfx1101 64 KiB/CU budget")', p1a)

        gdn_tc = self.codes["gdn_tc.cuh"]
        self.assertIn("static_assert(GTC_CW > 0 && (GTC_CW * 32) % 32 == 0", gdn_tc)
        self.assertIn("static_assert(HK > 0 && (HK & (HK - 1)) == 0 && VPK > 0 && HV > 0", gdn_tc)

        gdn_base = self.codes["kernels_gdn_base.cuh"]
        self.assertIn("static_assert(__AMDGCN_WAVEFRONT_SIZE == 32", gdn_base)
        self.assertIn("static_assert(S == 128 && S % 32 == 0", gdn_base)
        self.assertIn("static_assert(CB == 32 && (CB * RG) % 32 == 0 && NCB > 0 && RPG > 0", gdn_base)
        self.assertIn("gdn_rec_kernel LDS exceeds gfx1101 64 KiB/CU budget", gdn_base)
        self.assertIn("gdn_rec_cols_kernel LDS exceeds gfx1101 64 KiB/CU budget", gdn_base)
        self.assertIn("gdn_rec_cols_pipe_kernel LDS exceeds gfx1101 64 KiB/CU budget", gdn_base)

    def test_shared_memory_align16_hygiene(self) -> None:
        shared_stmt_re = re.compile(
            r"(?:(?:extern|static)\s+|alignas\s*\([^)]+\)\s+)*__shared__\b[^;]+;"
        )
        for name in (
            "moe_fused_iq_hip_h11p.cuh",
            "moe_p1a.cu",
            "gdn_tc.cuh",
            "kernels_gdn_base.cuh",
        ):
            matches = list(shared_stmt_re.finditer(self.codes[name]))
            self.assertGreater(len(matches), 0, f"Expected __shared__ declarations in {name}")
            for m in matches:
                decl = " ".join(m.group(0).split())
                self.assertIsNotNone(
                    _RE_ALIGN16.search(decl),
                    f"Unaligned __shared__ declaration in {name}: {decl}",
                )

    def test_env_hygiene_strtoll_and_hoisting(self) -> None:
        assert_env_hygiene(self, self.sources)

        api = self.codes["moe_fused_iq_api.cuh"]
        self.assertIn("pf_iq_parse_env_ll", api)
        self.assertIn("std::strtoll", api)
        self.assertIn("errno == ERANGE", api)
        self.assertIn("pf_iq_env_h11p_b_short", api)
        self.assertIn("pf_iq_env_h11p_iq3_wide", api)
        # STRATA_PF_KV_AB_PROBE must be hoisted to a single guarded lookup in experts_native
        probe_hits = re.findall(r'"STRATA_PF_KV_AB_PROBE"', api)
        self.assertEqual(len(probe_hits), 1, f"Expected 1 hoisted STRATA_PF_KV_AB_PROBE lookup, found {len(probe_hits)}")

        p1a = self.codes["moe_p1a.cu"]
        self.assertIn("p1a_parse_env_ll", p1a)
        self.assertIn("std::strtoll", p1a)
        self.assertIn("errno == ERANGE", p1a)
        self.assertIn("static std::atomic<int> env_override{-2};", p1a)

    def test_zero_grid_zero_token_null_and_64bit_guards(self) -> None:
        h11p = self.codes["moe_fused_iq_hip_h11p.cuh"]
        self.assertIn("if (!act || !tb.ts || !tb.tiles || !tb.off || (GU ? (!src || !out) : !dm)) return;", h11p)
        self.assertIn("if (e < b.e0 || e >= b.e1) continue;", h11p)
        self.assertIn("if (!blob) continue;", h11p)
        self.assertIn("(size_t) (s >> 2) * (size_t) BS", h11p)

        api = self.codes["moe_fused_iq_api.cuh"]
        qa_body = extract_function_body(api, r"void\s+quantize_act_native\s*\(")
        self.assertIn("if (rows <= 0 || cols < 64 || !x || !xa) return;", qa_body)
        self.assertIn("if (grid == 0u) return;", qa_body)

        had_body = extract_function_body(api, r"void\s+hadamard128_rows\s*\(")
        self.assertIn("if (rows <= 0 || cols <= 0 || !x) return;", had_body)
        self.assertIn("if (grid == 0u) return;", had_body)

        self.assertIn(
            "if (b.e1 <= b.e0 || (b.e1 - b.e0) > kMaxBatch || n <= 0 || n_expert <= 0 || !scratch || !src || !ha || !dm) return;",
            api,
        )
        self.assertIn("(size_t) n <= g_p1a_h_bytes / ((size_t) kMoeFF * 2u)", api)
        self.assertIn("if (items <= 0 || d.sms <= 0) return;", api)
        self.assertIn("if (!xa || d.sms <= 0 || g_gu == 0u || g_d == 0u) return;", api)
        self.assertIn("if (b.e1 <= b.e0 || n <= 0 || n_expert <= 0 || !scratch || !xa || !src || !ha || !dm) return;", api)

        p1a = self.codes["moe_p1a.cu"]
        self.assertIn("if (expert < b.e0 || expert >= b.e1 || !b.blob[expert - b.e0]) return;", p1a)
        self.assertIn("if (bucket_rows <= 0 || m <= 0 || num_sb <= 0) return;", p1a)
        self.assertIn("if (bucket_rows <= 0 || m <= 0 || num_kb <= 0) return;", p1a)
        self.assertIn("work_bound <= 0 || work_bound > 65535", p1a)
        self.assertIn("(size_t) kb0 * 32", p1a)

        gdn_tc = self.codes["gdn_tc.cuh"]
        self.assertIn("if (T <= 0 || tb >= T || !h || !gate || !beta || !ti || !te || !sc || !kq || !pi) return;", gdn_tc)
        self.assertIn("if (nch <= 0 || T <= 0 || t0 >= T || !state || !h || !tig_ || !teg || !scg || !kqg || !pig) return;", gdn_tc)
        self.assertIn("(tb + t) * (int64_t) C", gdn_tc)
        self.assertIn("(size_t) (c_t0 + t) * rs", gdn_tc)

        gdn_base = self.codes["kernels_gdn_base.cuh"]
        self.assertIn("if (T <= 0 || !ab || !dt || !ssm_a || !gate || !beta) return;", gdn_base)
        self.assertIn("if (T <= 0 || !hist || !qkv || !w || !h) return;", gdn_base)
        self.assertIn("if (c0 + 3 >= C) return;", gdn_base)
        self.assertIn("if (!h || (int) blockIdx.x >= 2 * HK) return;", gdn_base)
        self.assertIn("if (T <= 0 || !state || !h || !gate || !beta || !z || !gamma || !y || !y16) return;", gdn_base)
        self.assertIn("if (T <= 0 || !state || !h || !gate || !beta || !oc_out) return;", gdn_base)
        self.assertIn("(size_t) t * rs + (size_t) head * S + col", gdn_base)

    def test_zero_unguarded_syncs_and_optin_defaults_off(self) -> None:
        sync_re = re.compile(r"\b(?:cuda|hip)(?:Stream|Event|Device)Synchronize\s*\(")
        for name, code in self.codes.items():
            self.assertIsNone(
                sync_re.search(code),
                f"{name} must not introduce unguarded blocking synchronize calls",
            )
        api = self.codes["moe_fused_iq_api.cuh"]
        self.assertIn('pf_iq_parse_env_ll("STRATA_PF_H11P_B_SHORT", 0, 0, 1)', api)
        self.assertIn('pf_iq_parse_env_ll("STRATA_PF_H11P_IQ3_WIDE", 0, 0, 1)', api)
        self.assertIn('pf_iq_parse_env_ll("STRATA_PF_KV_AB_PROBE", 0, 0, 1)', api)

    def test_audit_shared_align_zero_findings(self) -> None:
        cmd = [sys.executable, str(AUDIT_SHARED_ALIGN), *(str(p) for p in TARGET_FILES)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"audit_shared_align.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", proc.stdout)

    def test_audit_rdna3_roofline_zero_findings(self) -> None:
        cmd = [sys.executable, str(AUDIT_ROOFLINE), "--audit", *(str(p) for p in TARGET_FILES)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"audit_rdna3_roofline.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
