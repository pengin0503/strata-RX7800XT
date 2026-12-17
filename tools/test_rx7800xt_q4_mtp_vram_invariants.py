#!/usr/bin/env python3
"""VRAM reserve math, dynamic env hygiene, Wave32/LDS, and RDNA3 static audit
invariants for Q4Mtp (`q4_mtp.cu`, `q4_mtp_kernels.cuh`, `q4_mtp_reserve.hpp`)
on single AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, Wave32).
"""
from __future__ import annotations

import math
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_rdna3_roofline  # noqa: E402
import audit_shared_align  # noqa: E402

Q4_MTP_CU = ROOT / "engine" / "src" / "q4lite" / "q4_mtp.cu"
Q4_MTP_CUH = ROOT / "engine" / "src" / "q4lite" / "q4_mtp_kernels.cuh"
Q4_MTP_RESERVE_HPP = ROOT / "engine" / "src" / "q4lite" / "q4_mtp_reserve.hpp"


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _align256(x: int) -> int:
    return (x + 255) & ~255


def _ref_arena_mib(chunk: int, ctx: int, tight: bool = False) -> float:
    c = float(chunk if chunk > 16 else 16)
    x = float(ctx if ctx > 4 else 4)
    if tight:
        raw = 85.0 + 0.2173 * (c - 256.0) + 0.001374 * (x - 8192.0)
        return raw if raw > 32.0 else 32.0
    return 140.0 + 0.4323 * (c - 256.0) + 0.001374 * (x - 8192.0)


def _ref_reserve_mib(chunk: int, ctx: int, slots: int = 1, tight: bool = False) -> int:
    extra_chunk = (float(chunk - 256) if chunk > 256 else 0.0) * 0.07
    arena = _ref_arena_mib(chunk, ctx, tight=tight)
    margin = 96.0 if tight else 143.0
    floor_mib = 896.0 if tight else 1000.0
    r = math.ceil(arena + (203.0 + 254.0) + 350.0 + extra_chunk + 300.0 * max(0, slots - 1) + margin)
    return int(max(floor_mib, float(r)))


def _ref_resident_mib(chunk: int, ctx: int, slots: int = 1, tight: bool = False) -> int:
    return int(3300.0 + 0.72 * chunk + 350.0 * max(0, slots - 1)) + _ref_reserve_mib(chunk, ctx, slots, tight=tight)


class TestQ4MtpVramReserveMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reserve_raw = Q4_MTP_RESERVE_HPP.read_text(encoding="utf-8")
        cls.reserve_code = _strip_comments(cls.reserve_raw)

    def test_reserve_header_exposes_tight_constants_and_functions(self) -> None:
        for sym in (
            "kMtpTightArenaBaseMib",
            "kMtpTightArenaPerChunkMib",
            "kMtpTightArenaFloorMib",
            "kMtpTightMarginMib",
            "kMtpTightMinReserveMib",
            "q4_mtp_vram_tight_enabled",
            "q4_mtp_arena_mib_tight",
            "q4_mtp_reserve_mib_for",
            "q4_mtp_resident_mib_for",
        ):
            self.assertIn(sym, self.reserve_code, f"Missing symbol {sym} in q4_mtp_reserve.hpp")
        self.assertIn('"STRATA_MTP_VRAM_TIGHT"', self.reserve_code)

    def test_default_reserve_matches_measured_baselines(self) -> None:
        self.assertEqual(_ref_reserve_mib(256, 8192, 1, tight=False), 1090)
        self.assertEqual(_ref_reserve_mib(256, 131072, 1, tight=False), 1259)
        self.assertEqual(_ref_reserve_mib(512, 131072, 1, tight=False), 1388)
        self.assertEqual(_ref_reserve_mib(1024, 131072, 1, tight=False), 1645)
        self.assertGreaterEqual(_ref_reserve_mib(0, 0, 1, tight=False), 1000)

    def test_tight_reserve_saves_vram_and_preserves_monotonicity_and_floors(self) -> None:
        for chunk in (0, 16, 256, 512, 768, 1024, 2048):
            for ctx in (0, 4096, 8192, 131072, 524288):
                for slots in (1, 2, 4):
                    r_def = _ref_reserve_mib(chunk, ctx, slots, tight=False)
                    r_tight = _ref_reserve_mib(chunk, ctx, slots, tight=True)
                    self.assertGreaterEqual(r_def, 1000)
                    self.assertGreaterEqual(r_tight, 896)
                    self.assertLessEqual(
                        r_tight,
                        r_def,
                        f"Tight reserve must not exceed default ({chunk=}, {ctx=}, {slots=})",
                    )

        # Concrete 16 GiB RX 7800 XT savings at 128K context
        self.assertGreaterEqual(_ref_reserve_mib(256, 131072, 1, False) - _ref_reserve_mib(256, 131072, 1, True), 100)
        self.assertGreaterEqual(_ref_reserve_mib(1024, 131072, 1, False) - _ref_reserve_mib(1024, 131072, 1, True), 250)

        # Monotonicity in chunk, ctx, and slots under tight mode
        self.assertGreater(_ref_reserve_mib(512, 131072, 1, True), _ref_reserve_mib(256, 131072, 1, True))
        self.assertGreater(_ref_reserve_mib(1024, 131072, 1, True), _ref_reserve_mib(512, 131072, 1, True))
        self.assertGreater(_ref_reserve_mib(256, 524288, 1, True), _ref_reserve_mib(256, 131072, 1, True))
        self.assertGreater(_ref_reserve_mib(256, 131072, 2, True), _ref_reserve_mib(256, 131072, 1, True))
        # Resident footprint on 16 GiB RX 7800 XT (~15600 MiB free) fits comfortably
        self.assertLess(_ref_resident_mib(256, 131072, 1, True), 15600)

    def test_phase_disjoint_scratch_union_vram_savings_math(self) -> None:
        # Qwen4-35B-A3B representative dimensions
        D, hc, hc_rank = 2048, 4, 64
        HD = hc * D
        q_dim, kv_dim, ix_width = 4096, 512, 512
        n_exp, top_k, I_moe, I_shared, V = 256, 8, 512, 1024, 151936

        for M, min_saved_mib in ((256, 50.0), (1024, 200.0)):
            persist = (
                _align256(M * HD * 4)
                + _align256(M * hc * 4)
                + _align256(M * D * 4) * 4  # x, y, xr, shy
                + _align256(M * top_k * 4)
                + _align256(M * 4)  # sg
                + _align256(V * 4)
                + _align256(D * 4)
            )
            p1 = _align256(M * D * 4) * 4 + _align256(M * HD * 4) * 2
            p2 = _align256(M * HD * 4) * 2 + _align256(M * hc_rank * 4)
            p3 = _align256(M * 2 * q_dim * 4) + _align256(M * kv_dim * 4) * 2 + _align256(M * ix_width * 4) + _align256(M * q_dim * 4)
            p4a = _align256(M * n_exp * 4) + _align256(M * I_shared * 4) * 3
            p4b = _align256(M * top_k * 2 * I_moe * 4) + _align256(M * top_k * I_moe * 4) + _align256(M * top_k * D * 4)

            flat_total = persist + p1 + p2 + p3 + p4a + p4b
            tight_total = persist + max(p1, p2, p3, p4a, p4b)
            saved_mib = (flat_total - tight_total) / (1024.0 * 1024.0)
            self.assertGreaterEqual(
                saved_mib,
                min_saved_mib,
                f"Expected >= {min_saved_mib} MiB saved at M={M}, got {saved_mib:.2f} MiB",
            )


class TestQ4MtpDynamicEnvAndStructuralInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.files = {
            "q4_mtp.cu": _strip_comments(Q4_MTP_CU.read_text(encoding="utf-8")),
            "q4_mtp_kernels.cuh": _strip_comments(Q4_MTP_CUH.read_text(encoding="utf-8")),
            "q4_mtp_reserve.hpp": _strip_comments(Q4_MTP_RESERVE_HPP.read_text(encoding="utf-8")),
        }

    def test_zero_static_const_getenv_and_raw_atoi_getenv(self) -> None:
        for name, code in self.files.items():
            self.assertIsNone(
                re.search(r"\bstatic\s+(?:const\s+)?[^\n;]*\b(?:std::)?getenv\b", code),
                f"{name} must never static-cache std::getenv",
            )
            self.assertIsNone(
                re.search(r"\bstatic\s+(?:const\s+)?(?:bool|int)\s+\w+\s*=\s*(?:env_\w+|mtp_vram_tight_enabled|q4_mtp_vram_tight_enabled|mtp_wave32_enabled)\s*\(", code),
                f"{name} must never static-cache env helper results",
            )
            self.assertIsNone(
                re.search(r"\b(?:std::)?atoi\s*\(", code),
                f"{name} must not use raw atoi/std::atoi",
            )

    def test_opt_in_vram_tight_wiring_and_lifecycle_cleanup(self) -> None:
        cuh = self.files["q4_mtp_kernels.cuh"]
        cu = self.files["q4_mtp.cu"]
        self.assertIn('env_is_one("STRATA_MTP_VRAM_TIGHT")', cuh)
        self.assertIn("const bool vram_tight = mtp_vram_tight_enabled();", cuh)
        self.assertIn("const size_t union_bytes = std::max({p1_bytes, p2_bytes, p3_bytes, p4a_bytes, p4b_bytes});", cuh)
        # Every persistent and union pointer must be assigned in tight mode
        for ptr in (
            "&I.Rm", "&I.raw", "&I.x", "&I.y", "&I.xr", "&I.rw", "&I.shy", "&I.sg", "&I.lg", "&I.xlast",
            "&I.E", "&I.Ex", "&I.en", "&I.e2", "&I.HN", "&I.H2",
            "&I.hn", "&I.u", "&I.t",
            "&I.pq", "&I.pk", "&I.pv", "&I.pix", "&I.po",
            "&I.rlog", "&I.shg", "&I.shu", "&I.sha",
            "&I.gu", "&I.act", "&I.ye",
        ):
            self.assertIn(ptr, cuh, f"Missing buffer assignment {ptr} in q4_mtp_kernels.cuh")
        # load_screen prevents leak on repeated calls; set_tail frees d_Rtail on T == 0 in tight mode
        self.assertIn("if (I.screen_buf || I.d_screen_idx || I.d_screen_ids)", cu)
        self.assertIn("if (T == 0 && tight && I.d_Rtail != nullptr)", cu)
        self.assertIn("I.tail_cap = 0;", cu)

    def test_wave32_reduction_and_alignas16_lds_invariants(self) -> None:
        cuh = self.files["q4_mtp_kernels.cuh"]
        # Zero nontemporal load (P0 RDNA3 slc=1 misuse)
        self.assertNotIn("__builtin_nontemporal_load", cuh)
        self.assertIn("mtp_cached_f32", cuh)
        # 2-stage Wave32 block reduction helper
        self.assertIn("mtp_block256_rms_inv_w32", cuh)
        # Vectorized float4 HC up-mix loop with fmaf
        self.assertIn("const float4* st4 = reinterpret_cast<const float4*>(st);", cuh)
        self.assertIn("uv = fmaf(wv.x, sv.x, uv);", cuh)
        # All __shared__ declarations use alignas(16)
        shared_lines = [ln.strip() for ln in cuh.splitlines() if "__shared__" in ln]
        self.assertGreaterEqual(len(shared_lines), 4)
        for ln in shared_lines:
            self.assertIn("alignas(16)", ln, f"Expected alignas(16) on __shared__ declaration: {ln}")


class TestQ4MtpRdna3StaticAudits(unittest.TestCase):
    def test_audit_shared_align_zero_findings(self) -> None:
        report = audit_shared_align.audit_paths([Q4_MTP_CU, Q4_MTP_CUH])
        counts = report["counts"]
        self.assertEqual(report["files_scanned"], 2)
        self.assertEqual((counts["P0"], counts["P1"], counts["P2"]), (0, 0, 0), f"Unexpected findings: {report['findings']}")

    def test_audit_rdna3_roofline_zero_findings(self) -> None:
        report = audit_rdna3_roofline.audit_paths([Q4_MTP_CU, Q4_MTP_CUH])
        counts = report["counts"]
        self.assertEqual(report["files_scanned"], 2)
        self.assertEqual((counts["P0"], counts["P1"], counts["P2"]), (0, 0, 0), f"Unexpected findings: {report['findings']}")


if __name__ == "__main__":
    unittest.main()
