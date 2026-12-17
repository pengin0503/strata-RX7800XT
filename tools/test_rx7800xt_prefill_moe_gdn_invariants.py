#!/usr/bin/env python3
"""Invariants for RX 7800 XT (gfx1101) Prefill MoE Fused, GDN Chunk, and WMMA GEMM.

Verifies:
  - engine/src/prefill/moe_fused_iq_hip_h11p.cuh
  - engine/src/prefill/moe_fused.cu
  - engine/src/prefill/gdn_chunk.cu
  - engine/src/prefill/gdn_wmma12.inc
  - engine/src/prefill/wmma_gemm.cu

Checks:
  1. Zero __builtin_nontemporal_load / __builtin_nontemporal_store (MALL-preserving cached loads).
  2. 16-byte LDS alignment hygiene on all __shared__ declarations (alignas(16) / __align__(16)+).
  3. Zero DPP bound_ctrl=false (__builtin_amdgcn_update_dpp / __builtin_amdgcn_mov_dpp).
  4. Env-guard hygiene: zero static ... getenv() and zero raw atoi(getenv()), plus ERANGE-safe strtol.
  5. Clean zero-token / zero-byte / null-pointer / grid-overflow launch guards.
  6. Query-before-Synchronize on host syncs in gdn_chunk.cu (Ws::ensure and prof_end).
  7. Loop-invariant pointer hoisting and overflow-safe 64-bit indexing across kernels.
  8. Wave32 / gfx1101 static_assert hygiene and default-OFF opt-in flags.
  9. Both audit_shared_align.py and audit_rdna3_roofline.py --audit report P0=0 P1=0 P2=0.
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

PREFILL_FILES: tuple[Path, ...] = (
    REPO_ROOT / "engine" / "src" / "prefill" / "moe_fused_iq_hip_h11p.cuh",
    REPO_ROOT / "engine" / "src" / "prefill" / "moe_fused.cu",
    REPO_ROOT / "engine" / "src" / "prefill" / "gdn_chunk.cu",
    REPO_ROOT / "engine" / "src" / "prefill" / "gdn_wmma12.inc",
    REPO_ROOT / "engine" / "src" / "prefill" / "wmma_gemm.cu",
)
AUDIT_SHARED_ALIGN = REPO_ROOT / "tools" / "audit_shared_align.py"
AUDIT_ROOFLINE = REPO_ROOT / "tools" / "audit_rdna3_roofline.py"

_RE_ALIGN16 = re.compile(
    r"(?:(?:__align__|alignas)\s*\(\s*(?:16|32|64|128|256|512)\s*\)"
    r"|__attribute__\s*\(\(\s*aligned\s*\(\s*(?:16|32|64|128|256|512)\s*\)\s*\)\)"
    r"|\bSTRATA_SHARED_ALIGN16\b)"
)


class TestRx7800xtPrefillMoeGdnInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.sources: dict[str, str] = {}
        self.codes: dict[str, str] = {}
        for path in PREFILL_FILES:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")
            src = read_repo_text(path)
            self.sources[path.name] = src
            self.codes[path.name] = strip_cpp_comments(src)

    def test_zero_nontemporal_loads_and_cached_helpers_present(self) -> None:
        nt_re = re.compile(r"\b__builtin_nontemporal_(?:load|store)\b")
        for name, code in self.codes.items():
            self.assertIsNone(
                nt_re.search(code),
                f"{name} must not use __builtin_nontemporal_load/store on gfx1101",
            )

        h11p = self.codes["moe_fused_iq_hip_h11p.cuh"]
        self.assertIn("nh_cached_ld32", h11p)
        self.assertIn("nh_cached_ld64", h11p)
        self.assertNotIn("nh_nt_ld32", h11p)
        self.assertNotIn("nh_nt_ld64", h11p)

        moe = self.codes["moe_fused.cu"]
        self.assertIn("cached_load_uint4", moe)
        self.assertNotIn("nt_load_uint4", moe)

    def test_shared_memory_align16_hygiene(self) -> None:
        shared_stmt_re = re.compile(
            r"(?:(?:extern|static)\s+|alignas\s*\([^)]+\)\s+)*__shared__\b[^;]+;"
        )
        for name, code in self.codes.items():
            matches = list(shared_stmt_re.finditer(code))
            self.assertGreater(len(matches), 0, f"Expected __shared__ declarations in {name}")
            for m in matches:
                decl = " ".join(m.group(0).split())
                self.assertIsNotNone(
                    _RE_ALIGN16.search(decl),
                    f"Unaligned __shared__ declaration in {name}: {decl}",
                )

        self.assertIn("__shared__ alignas(16) float wave0_total;", self.codes["gdn_chunk.cu"])
        self.assertIn("extern __shared__ __align__(16) unsigned char smem[];", self.codes["gdn_chunk.cu"])
        wmma12 = self.codes["gdn_wmma12.inc"]
        self.assertIn("__shared__ alignas(16) float part[16][4];", wmma12)
        self.assertIn("__shared__ alignas(16) float inv[ConvNormOnce ? 16 : 1];", wmma12)
        self.assertIn("__shared__ alignas(16) float sa[GW_VPK][GW_CK * GW_CK];", wmma12)
        self.assertIn("__shared__ alignas(16) float sg[GW_CK];", wmma12)

    def test_zero_dpp_bound_ctrl_false(self) -> None:
        dpp_false_re = re.compile(
            r"\b__builtin_amdgcn_(?:update_dpp|mov_dpp)\s*\([^;]*,\s*(?:false|0)\s*\)",
            re.IGNORECASE,
        )
        for name, code in self.codes.items():
            self.assertIsNone(
                dpp_false_re.search(code),
                f"{name} contains DPP intrinsic with bound_ctrl=false",
            )
        moe = self.codes["moe_fused.cu"]
        self.assertIn("__builtin_amdgcn_update_dpp(x, x, 0x160 | O, 0xF, 0xF, true)", moe)
        self.assertIn("__builtin_amdgcn_update_dpp(v, v, 0x160 | O, 0xF, 0xF, true)", moe)

    def test_env_hygiene_and_safe_strtol(self) -> None:
        assert_env_hygiene(self, self.sources)
        for name in ("moe_fused.cu", "gdn_chunk.cu", "wmma_gemm.cu"):
            code = self.codes[name]
            self.assertIn("std::strtol", code, f"{name} should use std::strtol for integer env parsing")
            self.assertIn("ERANGE", code, f"{name} should guard std::strtol against ERANGE")

    def test_zero_token_zero_byte_and_launch_guards(self) -> None:
        h11p = self.codes["moe_fused_iq_hip_h11p.cuh"]
        self.assertIn("if (nwork <= (int) blockIdx.x) return;", h11p)
        self.assertIn("if (nrows <= 0) continue;", h11p)
        self.assertLess(
            h11p.index("if (ne <= 0 || ne > kMaxBatch) return;"),
            h11p.index("if constexpr (grid_bytes(WT) > 0)"),
            "native_h11p_kernel should exit on empty expert batch before LDS grid load",
        )

        moe = self.codes["moe_fused.cu"]
        self.assertIn("if (nwork <= (int) blockIdx.x) return;", moe)
        self.assertIn("if (nrows <= 0) continue;", moe)
        self.assertIn("if (rows <= 0 || cols < 64 || !x || !xa) return;", moe)
        self.assertIn("if (b.e1 <= b.e0 || n <= 0 || !scratch || !xa || !src || !ha || !dm) return;", moe)
        self.assertIn("if (g_gu == 0 || g_d == 0) return;", moe)
        self.assertIn("return (n > 0 && per > 0) ?", moe)

        gdn_chunk = self.codes["gdn_chunk.cu"]
        self.assertIn("if ((int) blockIdx.x * CH >= ntok) return;", gdn_chunk)
        self.assertIn("if (T <= 0 || !state || !h || !gate || !beta || !oc) return;", gdn_chunk)
        self.assertIn("chunks > (SIZE_MAX / sizeof(float)) / kChunkMatElems", gdn_chunk)

        wmma12 = self.codes["gdn_wmma12.inc"]
        self.assertIn("if (t0 >= T) return;", wmma12)
        self.assertIn("if (T <= 0) return;", wmma12)

        wmma = self.codes["wmma_gemm.cu"]
        for fn in ("strata_pf_shared_pfg_f16", "strata_pf_hcdown_exact_bf16"):
            body = extract_function_body(wmma, rf"bool\s+{fn}\s*\(")
            self.assertIn("if (grid64 <= 0 || grid64 > 0xFFFFFFFFLL) return false;", body)

    def test_query_before_synchronize_in_gdn_chunk(self) -> None:
        gdn = self.codes["gdn_chunk.cu"]
        ensure_body = extract_function_body(gdn, r"void\s+ensure\s*\(")
        self.assertIn("cudaStreamQuery(cs) == cudaErrorNotReady", ensure_body)
        self.assertLess(
            ensure_body.index("cudaStreamQuery(cs)"),
            ensure_body.index("cudaStreamSynchronize(cs)"),
        )
        rec_body = extract_function_body(gdn, r"void\s+gdn_chunk_recurrence\s*\(")
        self.assertIn("cudaEventQuery(pe1) == cudaErrorNotReady", rec_body)
        self.assertLess(
            rec_body.index("cudaEventQuery(pe1)"),
            rec_body.index("cudaEventSynchronize(pe1)"),
        )

    def test_overflow_safe_indexing_and_loop_hoisting(self) -> None:
        wmma = self.codes["wmma_gemm.cu"]
        swiz_body = extract_function_body(wmma, r"void\s+rdna3_swizzle_tile_id\s*\(")
        self.assertIn("const int64_t linear = (int64_t) by * grid_x + bx;", swiz_body)
        self.assertIn("const int64_t blocks_per_group = (int64_t) GroupSize * grid_x;", swiz_body)

        gsu3_body = extract_function_body(wmma, r"narrow_gsu3\s*\(", include_signature=True)
        self.assertIn("const int64_t out = (int64_t) blockIdx.x * 32 + (threadIdx.x >> 2);", gsu3_body)
        self.assertIn("__launch_bounds__(128, 4) narrow_gsu3", wmma)

        # Loop-invariant row base pointers hoisted out of K-loops in WMMA kernels.
        self.assertIn("const uint16_t* x_row_ptr =", wmma)
        self.assertIn("const uint16_t* w_row_ptr =", wmma)
        self.assertIn("const uint16_t* xa0_ptr =", wmma)
        self.assertIn("const uint16_t* wb3_ptr =", wmma)

        # Short-circuited env dispatch in strata_wmma_gemm_dispatch.
        disp_body = extract_function_body(wmma, r"strata_wmma_gemm_dispatch\s*\(")
        self.assertIn(
            "aligned16 && T >= 32 && N >= 64 && (K % 32 == 0) && wmma_gemm_v2_mode() >= 1",
            disp_body,
        )

        # Loop-invariant chunk base pointers in gdn_chunk_fwd_kernel.
        gdn = self.codes["gdn_chunk.cu"]
        fwd_body = extract_function_body(gdn, r"gdn_chunk_fwd_kernel\s*\(")
        self.assertIn("const float* h_k_ch = h_k_base + base * C;", fwd_body)
        self.assertIn("const float* h_q_ch = h_q_base + base * C;", fwd_body)
        self.assertIn("const float* h_v_ch = h_v_base + base * C;", fwd_body)

        # Overflow-safe 64-bit offsets and clamped int8 quantization in moe_fused.cu.
        moe = self.codes["moe_fused.cu"]
        self.assertIn("offsets[(size_t) blockIdx.x * plan.experts + e]", moe)
        self.assertIn("offsets[(size_t) b * plan.experts + e]", moe)
        self.assertIn("max(-127, min(127, __float2int_rn(hs[r][32 * hh + j] * inv)))", moe)

    def test_wave32_hygiene_and_optin_defaults_off(self) -> None:
        self.assertIn("static_assert(CH % kWarpSize == 0", self.codes["gdn_chunk.cu"])
        self.assertIn("static_assert(kKktThreads % kWarpSize == 0", self.codes["gdn_chunk.cu"])
        wmma = self.codes["wmma_gemm.cu"]
        self.assertIn("static_assert(128 % kGfx1101WaveSize == 0 && 256 % kGfx1101WaveSize == 0", wmma)
        # All opt-in WMMA knobs default OFF (fallback 0).
        self.assertIn('parse_env_int("STRATA_RDNA3_WMMA_SWIZZLE", 0)', wmma)
        self.assertIn('parse_env_int("STRATA_WMMA_GEMM_V2", 0)', wmma)
        self.assertIn('parse_env_int("STRATA_WMMA_SPLITK_HINTS", 0)', wmma)
        self.assertIn('parse_env_int("STRATA_WMMA_UNSLOTH", 0)', wmma)

    def test_audit_shared_align_zero_findings(self) -> None:
        cmd = [sys.executable, str(AUDIT_SHARED_ALIGN), *(str(p) for p in PREFILL_FILES)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"audit_shared_align.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", proc.stdout)

    def test_audit_rdna3_roofline_zero_findings(self) -> None:
        cmd = [sys.executable, str(AUDIT_ROOFLINE), "--audit", *(str(p) for p in PREFILL_FILES)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"audit_rdna3_roofline.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
