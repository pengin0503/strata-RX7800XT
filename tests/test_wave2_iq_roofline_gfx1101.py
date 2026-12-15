import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OWNED_CUH_FILES = [
    ROOT / "engine/src/kernels/cuda/iq_kernels_vecdot.cuh",
    ROOT / "engine/src/kernels/cuda/iq_kernels_dequant.cuh",
    ROOT / "engine/src/kernels/cuda/iq_kernels_lds_fused.cuh",
    ROOT / "engine/src/kernels/cuda/iq_kernels_split.cuh",
    ROOT / "engine/src/kernels/cuda/iq_kernels_nibble.cuh",
]


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


class TestWave2IqRooflineGfx1101(unittest.TestCase):
    """Wave 2 Lane 3: IQ3_XXS / IQ3_S / IQ4 dequant & vecdot gfx1101 624 GB/s GDDR6 roofline invariants."""

    def test_nontemporal_loads_present_across_iq_kernels(self):
        vecdot = (ROOT / "engine/src/kernels/cuda/iq_kernels_vecdot.cuh").read_text(encoding="utf-8")
        dequant = (ROOT / "engine/src/kernels/cuda/iq_kernels_dequant.cuh").read_text(encoding="utf-8")
        lds = (ROOT / "engine/src/kernels/cuda/iq_kernels_lds_fused.cuh").read_text(encoding="utf-8")
        split = (ROOT / "engine/src/kernels/cuda/iq_kernels_split.cuh").read_text(encoding="utf-8")
        nibble = (ROOT / "engine/src/kernels/cuda/iq_kernels_nibble.cuh").read_text(encoding="utf-8")

        # Core NT helpers (16b/32b/64b/128b) on __HIP_PLATFORM_AMD__
        self.assertIn("__builtin_nontemporal_load", vecdot)
        self.assertIn("get_u64_nt_t", vecdot)
        self.assertIn("get_uint4_nt_t", vecdot)
        self.assertIn("ext_vector_type(4)", vecdot)
        self.assertIn("get_u64_nt_t<true>(bq3->qs + 4 * iqs)", vecdot)

        # Split<18> (IQ3_XXS), Split<21> (IQ3_S), Split<20> (IQ4_NL), Split<23> (IQ4_XS)
        self.assertIn("get_u64_nt_t<NT_LOAD>(bq3->qs + 4 * iqs)", split)
        self.assertIn("get_u64_nt_t<true>(bq3->qs + 4 * iqs)", split)
        self.assertIn("get_u64_nt_t<true>(bq4->qs + 4 * iqs)", split)
        self.assertIn("get_int_b4_nt_t<true>(bq4->qs, iqs + j)", split)

        # Dequant cold payload NT loads
        for sym in ("dq_iq3_xxs", "dq_iq3_s", "dq_iq4_nl", "dq_iq4_xs", "dq_iq1_m", "dq_q4_k", "dq_q5_k", "dq_q6_k"):
            self.assertIn(sym, dequant)
        self.assertIn("get_int_b4_nt_t<true>(q, 0)", dequant)
        self.assertIn("get_u64_nt_t<true>(bq3->qs + 4 * iqs)", dequant)

        # LDS fused default NT coverage for IQ3_XXS (18), IQ3_S (21), IQ4_NL (20), IQ4_XS (23)
        self.assertIn("STRATA_LDS_DEFAULT_NT", lds)
        self.assertRegex(lds, r"STRATA_LDS_DEFAULT_NT\(T\).*\(T\)\s*==\s*18.*\(T\)\s*==\s*21.*\(T\)\s*==\s*20.*\(T\)\s*==\s*23")

        # Nibble 128-bit NT loads for cold 4-bit weight code slots
        self.assertIn("get_uint4_nt_t<true>(crow + t + 32 * i)", nibble)
        self.assertIn("get_uint4_nt_t<true>(crow + t)", nibble)
        self.assertIn("get_uint4_nt_t<true>(reinterpret_cast<const uint4*>(p) + q)", nibble)

    def test_audit_shared_align_zero_issues(self):
        cmd = [
            sys.executable,
            str(ROOT / "tools/audit_shared_align.py"),
            *[str(p) for p in OWNED_CUH_FILES],
        ]
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"audit_shared_align.py failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)

    def test_zero_dpp_bound_ctrl_false_hazards(self):
        for path in OWNED_CUH_FILES:
            code = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                re.search(r"__builtin_amdgcn_update_dpp\s*\([^;]*,\s*false\s*\)", code),
                f"DPP bound_ctrl=false hazard found in {path.name}",
            )
            # Ensure owned files do not call the legacy bound_ctrl=false iq_dpp_* helpers
            self.assertNotIn("iq_dpp_sum_f32", code, f"Legacy iq_dpp_sum_f32 found in {path.name}")
            self.assertNotIn("iq_dpp_max_f32", code, f"Legacy iq_dpp_max_f32 found in {path.name}")
            self.assertNotIn("iq_dpp_sum_u64", code, f"Legacy iq_dpp_sum_u64 found in {path.name}")

        # Verify safe Wave32 DPP reductions are used in dequant, lds_fused, split, nibble
        dequant = _strip_comments((ROOT / "engine/src/kernels/cuda/iq_kernels_dequant.cuh").read_text(encoding="utf-8"))
        lds = _strip_comments((ROOT / "engine/src/kernels/cuda/iq_kernels_lds_fused.cuh").read_text(encoding="utf-8"))
        nibble = _strip_comments((ROOT / "engine/src/kernels/cuda/iq_kernels_nibble.cuh").read_text(encoding="utf-8"))
        self.assertIn("wave32_reduce_max_f32", dequant)
        self.assertIn("wave32_reduce_sum_f32", dequant)
        self.assertIn("wave32_shfl_xor_f32_sum", lds)
        self.assertIn("wave32_shfl_xor_f32_sum", nibble)
        self.assertIn("__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x160 | O, 0xF, 0xF, true)", nibble)

    def test_lds_barriers_and_launch_bounds(self):
        for path in OWNED_CUH_FILES:
            code = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertNotIn("__syncthreads(", code, f"Raw __syncthreads() found in {path.name}")

        split = _strip_comments((ROOT / "engine/src/kernels/cuda/iq_kernels_split.cuh").read_text(encoding="utf-8"))
        lds = _strip_comments((ROOT / "engine/src/kernels/cuda/iq_kernels_lds_fused.cuh").read_text(encoding="utf-8"))
        dequant = _strip_comments((ROOT / "engine/src/kernels/cuda/iq_kernels_dequant.cuh").read_text(encoding="utf-8"))
        nibble = _strip_comments((ROOT / "engine/src/kernels/cuda/iq_kernels_nibble.cuh").read_text(encoding="utf-8"))

        self.assertIn("STRATA_HIP_LDS_BARRIER()", split)
        self.assertIn("STRATA_HIP_LDS_BARRIER()", lds)
        self.assertIn("__launch_bounds__(128, 4)", split)
        self.assertIn("STRATA_IQ_DQ_LAUNCH_BOUNDS", dequant)
        self.assertIn("STRATA_LDS_LAUNCH_BOUNDS_OCC", lds)
        self.assertIn("STRATA_NIB_LB", nibble)

    def test_zero_banned_env_patterns(self):
        for path in OWNED_CUH_FILES:
            code = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                re.search(r"static\s+const\b[^;]*std::getenv", code, flags=re.S),
                f"Banned static const ... std::getenv pattern in {path.name}",
            )
            self.assertIsNone(
                re.search(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv", code),
                f"Banned atoi(getenv(...)) pattern in {path.name}",
            )
            self.assertIsNone(
                re.search(r"\b(?:std::)?atoi\s*\(", code),
                f"Unsafe atoi() call in {path.name}",
            )

    def test_balanced_preprocessor_conditionals(self):
        for path in OWNED_CUH_FILES:
            depth = 0
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                s = line.lstrip()
                if re.match(r"^#\s*(?:if|ifdef|ifndef)\b", s):
                    depth += 1
                elif re.match(r"^#\s*endif\b", s):
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"Unmatched #endif at {path.name}:{lineno}")
            self.assertEqual(depth, 0, f"Unclosed #if/#ifdef/#ifndef in {path.name} (depth={depth})")

    def test_swar_sign_negation_bit_exactness(self):
        """Verify pure-VGPR SWAR bytewise sign negation matches exact two's complement (Delta-KLD = 0.0)."""
        def swar_neg_pos(grid: int, s4: int) -> int:
            t = ((s4 & 0xF) * 0x00204081) & 0x01010101
            mask = ((t << 8) - t) & 0xFFFFFFFF
            return ((grid ^ mask) + t) & 0xFFFFFFFF

        def swar_neg_odd(grid: int, s4: int) -> int:
            t = ((s4 & 0xF) * 0x00204081) & 0x01010101
            mask = ((t << 8) - (t << 1)) & 0xFFFFFFFF
            return (grid ^ mask) & 0xFFFFFFFF

        def swar_neg_any(grid: int, s4: int) -> int:
            t = ((s4 & 0xF) * 0x00204081) & 0x01010101
            mask = ((t << 8) - t) & 0xFFFFFFFF
            x = (grid ^ mask) & 0xFFFFFFFF
            return ((((x & 0x7F7F7F7F) + t) & 0xFFFFFFFF) ^ (x & 0x80808080)) & 0xFFFFFFFF

        def ref_neg(grid: int, s4: int) -> int:
            out = 0
            for b in range(4):
                v = (grid >> (8 * b)) & 0xFF
                if (s4 >> b) & 1:
                    v = (-v) & 0xFF
                out |= v << (8 * b)
            return out

        for s4 in range(16):
            # Strictly positive IQ3_XXS bytes (>= 4)
            g_pos = 0x3E2C1404
            self.assertEqual(swar_neg_pos(g_pos, s4), ref_neg(g_pos, s4))
            # Strictly odd IQ3_S bytes (1, 3, ..., 15)
            g_odd = 0x0F0B0501
            self.assertEqual(swar_neg_odd(g_odd, s4), ref_neg(g_odd, s4))
            # Arbitrary IQ2 bytes including 0x00
            g_any = 0x2B001900
            self.assertEqual(swar_neg_any(g_any, s4), ref_neg(g_any, s4))


if __name__ == "__main__":
    unittest.main()
