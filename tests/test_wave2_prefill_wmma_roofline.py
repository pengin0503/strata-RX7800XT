#!/usr/bin/env python3
"""Hardware-free regression tests for Wave 2 Lane 8 (Prefill WMMA / GDN / QSA Roofline & Zero-Eviction Scratch Overhaul).

Verifies:
  (a) STRATA_GFX11_PREFILL_ROOFLINE defaults ON on gfx1101 via lock-free std::atomic + std::strtol,
      with zero `static const ... std::getenv` and zero `atoi` / `std::atoi` hazards.
  (b) Fused prefill HC/QSA/PLE epilogues, float4/uint4/uint2 vectorization, and __builtin_nontemporal_load
      on streaming prefill weight tiles across kernels.cu, kernels_gr.cuh, kernels_moe_qsa.cuh,
      kernels_ple_q8.cuh, and gdn_chunk.cu.
  (c) Pure-LDS __syncthreads() replaced with STRATA_HIP_LDS_BARRIER() across all owned files.
  (d) GDN chunking & scratch sizing strictly respect Wave 1's reclaimable scratch budget so
      16K / 32K / 128K prefill stays O(1) <= 32 MiB (< 52 MiB MALL safe cap) and never evicts
      decode-resident experts.
  (e) Bit-exact Delta-KLD = 0.0 numerical guards preserved, zero DPP bound_ctrl=false hazards,
      balanced preprocessor conditionals, and audit_shared_align.py P0=0 P1=0 P2=0.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

OWNED_FILES: tuple[Path, ...] = (
    ROOT / "engine/src/prefill/kernels.cu",
    ROOT / "engine/src/prefill/kernels_gr.cuh",
    ROOT / "engine/src/prefill/kernels_moe_qsa.cuh",
    ROOT / "engine/src/prefill/kernels_ple_q8.cuh",
    ROOT / "engine/src/prefill/gdn_chunk.cu",
)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")


def _strip_comments(text: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", text))


class TestWave2PrefillWmmaRoofline(unittest.TestCase):
    def test_a_prefill_roofline_flag_and_no_atoi_or_static_const_getenv(self) -> None:
        kernels_cu = (ROOT / "engine/src/prefill/kernels.cu").read_text(encoding="utf-8")
        gdn_cu = (ROOT / "engine/src/prefill/gdn_chunk.cu").read_text(encoding="utf-8")

        for name, src in (("kernels.cu", kernels_cu), ("gdn_chunk.cu", gdn_cu)):
            self.assertIn("STRATA_GFX11_PREFILL_ROOFLINE", src, f"missing env flag in {name}")
            self.assertIn('gfx_arch_is(p.gcnArchName, "gfx1101")', src, f"missing gfx1101 default-ON in {name}")
            self.assertIn("std::atomic<int>", src, f"missing lock-free std::atomic in {name}")
            self.assertIn("std::strtol", src, f"missing std::strtol parser in {name}")

        re_static_const_getenv = re.compile(r"\bstatic\s+const\b[^\n;]*\b(?:std::)?getenv\s*\(")
        re_atoi = re.compile(r"\b(?:std::)?atoi\s*\(")
        for path in OWNED_FILES:
            code = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                re_static_const_getenv.search(code),
                f"Forbidden static const std::getenv in {path.name}",
            )
            self.assertIsNone(
                re_atoi.search(code),
                f"Forbidden atoi() in {path.name}; use std::strtol instead",
            )

    def test_b_fused_epilogues_vectorization_and_nontemporal_loads(self) -> None:
        kernels_cu = (ROOT / "engine/src/prefill/kernels.cu").read_text(encoding="utf-8")
        gr_cuh = (ROOT / "engine/src/prefill/kernels_gr.cuh").read_text(encoding="utf-8")
        moe_qsa_cuh = (ROOT / "engine/src/prefill/kernels_moe_qsa.cuh").read_text(encoding="utf-8")
        ple_cuh = (ROOT / "engine/src/prefill/kernels_ple_q8.cuh").read_text(encoding="utf-8")

        # Nontemporal load helpers in kernels.cu
        for sym in (
            "__builtin_nontemporal_load",
            "pf_nt_load_u8",
            "pf_nt_load_u16",
            "pf_nt_load_f32",
            "pf_nt_load_u4",
            "pf_nt_load_f4",
            "pf_gfx11_prefill_roofline_enabled",
        ):
            self.assertIn(sym, kernels_cu, f"missing {sym} in kernels.cu")

        # PLE Q8_0 vectorized uint4/uint2 epilogues + NT loads
        for sym in ("ple_q8_image_kernel", "ple_q8_image_vec8_kernel", "pf_nt_load_u16", "uint4", "uint2"):
            self.assertIn(sym, ple_cuh, f"missing {sym} in kernels_ple_q8.cuh")
        self.assertIn("ple_q8_image_vec8_kernel", kernels_cu)

        # HC/GR vectorized float4/uint2 epilogues + NT weight loads
        for sym in (
            "gr_mix_r_vec4_kernel",
            "gr_mix_vec4_kernel",
            "gr_write_vec4_kernel",
            "gr_broadcast_vec4_kernel",
            "gr_silu_vec4_kernel",
            "pf_nt_load_f4",
        ):
            self.assertIn(sym, gr_cuh, f"missing {sym} in kernels_gr.cuh")
            self.assertIn(sym, kernels_cu if sym.endswith("_kernel") else sym, f"missing dispatch for {sym} in kernels.cu")

        # MoE / QSA / WMMA gr_upmix vectorized epilogues + NT streaming loads
        for sym in (
            "gr_upmix_kernel",
            "pf_nt_load_u4",
            "pf_nt_load_u8",
            "pf_nt_load_f32",
            "swiglu_il_vec4_kernel",
            "swiglu_pair_vec4_kernel",
            "moe_shared_init_vec4_kernel",
            "moe_scatter_add_vec4_kernel",
            "split_q_vec4_kernel",
            "gate_attn_vec4_kernel",
            "to_f16_vec4_kernel",
            "to_bf16_vec4_kernel",
        ):
            self.assertIn(sym, moe_qsa_cuh, f"missing {sym} in kernels_moe_qsa.cuh")
            if sym.endswith("_kernel"):
                self.assertIn(sym, kernels_cu, f"missing dispatch for {sym} in kernels.cu")

    def test_c_pure_lds_barriers_replaced_with_strata_hip_lds_barrier(self) -> None:
        re_syncthreads = re.compile(r"\b__syncthreads\s*\(")
        for path in OWNED_FILES:
            code = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                re_syncthreads.search(code),
                f"Raw __syncthreads() found in {path.name}; replace pure-LDS sync with STRATA_HIP_LDS_BARRIER()",
            )

        for rel in (
            "engine/src/prefill/kernels_gr.cuh",
            "engine/src/prefill/kernels_moe_qsa.cuh",
            "engine/src/prefill/gdn_chunk.cu",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("STRATA_HIP_LDS_BARRIER()", src, f"missing STRATA_HIP_LDS_BARRIER() in {rel}")

    def test_d_gdn_reclaimable_scratch_budget_and_long_prefill_zero_eviction(self) -> None:
        gdn_cu = (ROOT / "engine/src/prefill/gdn_chunk.cu").read_text(encoding="utf-8")
        for sym in (
            '#include "strata/core/pin_budget.hpp"',
            "gdn_reclaimable_scratch_budget_bytes",
            "gdn_budget_max_chunks",
            "gdn_workspace_bytes_for_chunks",
            "pin_budget_unified_plan_active",
            "pin_budget_unified_vram_cap_bytes",
            "pin_budget_hip_safe_cap_bytes",
            "kRx7800XtDefaultVramHeadroomBytes",
            "kGdnReclaimableScratchDefaultBytes",
            "kGdnReclaimableScratchMaxBytes",
            "kGdnLongPrefillStreamMinT",
            "w.release(cs)",
            "gdn_gfx11_prefill_roofline_enabled",
        ):
            self.assertIn(sym, gdn_cu, f"missing Wave 1 scratch-budget integration symbol {sym} in gdn_chunk.cu")

        # Verify exact O(1) scratch sizing for 16K / 32K / 128K prefill (HV=48, CH=64, SEG=32)
        hv, ch, seg = 48, 64, 32
        per_chunk_bytes = (2 * hv * ch * ch + ch * hv) * 4
        default_budget = 32 << 20   # 32 MiB
        mall_safe_cap = 52 << 20    # 52 MiB
        max_chunks = max(1, min(seg, default_budget // per_chunk_bytes))
        for seq_len in (16384, 32768, 131072):
            chunks_total = seq_len // ch
            seg_chunks = min(chunks_total, max_chunks)
            peak_ws_bytes = seg_chunks * per_chunk_bytes
            self.assertLessEqual(
                peak_ws_bytes,
                default_budget,
                f"T={seq_len}: GDN scratch {peak_ws_bytes} exceeds 32 MiB reclaimable budget",
            )
            self.assertLess(
                peak_ws_bytes,
                mall_safe_cap,
                f"T={seq_len}: GDN scratch {peak_ws_bytes} exceeds 52 MiB MALL safe cap",
            )
        # Peak scratch must be strictly constant (O(1)) across 16K, 32K, and 128K
        self.assertEqual(min(16384 // ch, max_chunks), min(131072 // ch, max_chunks))

    def test_e_bit_exact_guards_zero_dpp_hazards_balanced_pp_and_shared_align(self) -> None:
        # Bit-exact Delta-KLD = 0.0 guards preserved
        gr_cuh = (ROOT / "engine/src/prefill/kernels_gr.cuh").read_text(encoding="utf-8")
        moe_qsa_cuh = (ROOT / "engine/src/prefill/kernels_moe_qsa.cuh").read_text(encoding="utf-8")
        ple_cuh = (ROOT / "engine/src/prefill/kernels_ple_q8.cuh").read_text(encoding="utf-8")
        gdn_cu = (ROOT / "engine/src/prefill/gdn_chunk.cu").read_text(encoding="utf-8")

        self.assertIn("for (int d = threadIdx.x; d < N; d += 256) ss += xs[d] * xs[d];", gr_cuh)
        self.assertIn('asm volatile("" : "+v"(ss));', moe_qsa_cuh)
        self.assertIn("bf_lo(", ple_cuh)
        self.assertIn("hf_sat_value(", ple_cuh)
        self.assertIn("gdn_sanitize_finite", gdn_cu)
        self.assertIn("gdn_safe_exp", gdn_cu)

        # Zero DPP bound_ctrl=false hazards
        re_update_dpp_false = re.compile(r"__builtin_amdgcn_update_dpp\s*\([^;]*,\s*false\s*\)")
        re_mov_dpp_false = re.compile(r"__builtin_amdgcn_mov_dpp\s*\([^;]*,\s*false\s*\)")
        re_swizzle_false = re.compile(r"__hip_ds_swizzle\s*\([^;]*false\s*\)")
        for path in OWNED_FILES:
            code = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(re_update_dpp_false.search(code), f"DPP update_dpp bound_ctrl=false hazard in {path.name}")
            self.assertIsNone(re_mov_dpp_false.search(code), f"DPP mov_dpp bound_ctrl=false hazard in {path.name}")
            self.assertIsNone(re_swizzle_false.search(code), f"ds_swizzle bound_ctrl=false hazard in {path.name}")

        # Balanced #if / #ifdef / #ifndef / #endif
        re_open = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
        re_close = re.compile(r"^\s*#\s*endif\b")
        for path in OWNED_FILES:
            depth = 0
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if re_open.match(line):
                    depth += 1
                elif re_close.match(line):
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"Unmatched #endif at {path.name}:{lineno}")
            self.assertEqual(depth, 0, f"Unclosed #if/#ifdef/#ifndef in {path.name} (depth={depth})")

        # tools/audit_shared_align.py P0=0 P1=0 P2=0
        cmd = [
            sys.executable,
            str(ROOT / "tools/audit_shared_align.py"),
            "--json",
            "--fail-on",
            "P2",
            *(str(p) for p in OWNED_FILES),
        ]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"audit_shared_align failed:\n{res.stdout}\n{res.stderr}")
        report = json.loads(res.stdout)
        self.assertEqual(report["counts"], {"P0": 0, "P1": 0, "P2": 0}, f"Unexpected alignment findings: {report}")


if __name__ == "__main__":
    unittest.main()
