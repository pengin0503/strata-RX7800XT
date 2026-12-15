"""Wave 2 Lane 5: Sampler, Shared Expert, PLE & VHead Bitplane Wave32 Roofline Tests."""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent

OWNED_CU_FILES: tuple[str, ...] = (
    "engine/src/kernels/cuda/sampler.cu",
    "engine/src/kernels/cuda/shared_expert.cu",
    "engine/src/kernels/cuda/ple.cu",
    "engine/src/kernels/cuda/native_ple_postops.cu",
    "engine/src/kernels/cuda/vhead_bitplane.cu",
)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


class TestWave2SamplerPleSharedRoofline(unittest.TestCase):
    def test_audit_shared_align_zero_findings(self) -> None:
        cmd = [
            sys.executable,
            str(ROOT / "tools/audit_shared_align.py"),
            "--fail-on",
            "P2",
            *[str(ROOT / rel) for rel in OWNED_CU_FILES],
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)

    def test_zero_dpp_bound_ctrl_false(self) -> None:
        bad_update_dpp = re.compile(r"__builtin_amdgcn_update_dpp\s*\([^;]*,\s*false\s*\)")
        bad_mov_dpp = re.compile(r"__builtin_amdgcn_mov_dpp\s*\([^;]*,\s*false\s*\)")
        for rel in OWNED_CU_FILES:
            cleaned = _strip_comments((ROOT / rel).read_text(encoding="utf-8"))
            self.assertIsNone(bad_update_dpp.search(cleaned), f"DPP update bound_ctrl=false in {rel}")
            self.assertIsNone(bad_mov_dpp.search(cleaned), f"DPP mov bound_ctrl=false in {rel}")

    def test_zero_banned_env_patterns(self) -> None:
        banned_static_getenv = re.compile(r"static\s+const\b[^;]*getenv\s*\(")
        banned_atoi_getenv = re.compile(r"\b(?:std::)?(?:atoi|atol|atoll)\s*\(\s*(?:std::)?getenv\s*\(")
        banned_any_atoi = re.compile(r"\b(?:std::)?atoi\s*\(")
        for rel in OWNED_CU_FILES:
            cleaned = _strip_comments((ROOT / rel).read_text(encoding="utf-8"))
            self.assertIsNone(banned_static_getenv.search(cleaned), f"static const getenv in {rel}")
            self.assertIsNone(banned_atoi_getenv.search(cleaned), f"atoi(getenv) in {rel}")
            self.assertIsNone(banned_any_atoi.search(cleaned), f"std::atoi in {rel}")

    def test_balanced_preprocessor_conditionals(self) -> None:
        if_re = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
        endif_re = re.compile(r"^\s*#\s*endif\b")
        for rel in OWNED_CU_FILES:
            depth = 0
            text = (ROOT / rel).read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if if_re.match(line):
                    depth += 1
                elif endif_re.match(line):
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"Unmatched #endif at {rel}:{lineno}")
            self.assertEqual(depth, 0, f"Unbalanced #if/#endif (final depth={depth}) in {rel}")

    def test_roofline_env_toggle_atomic_strtol_default_on_gfx1101(self) -> None:
        for rel in OWNED_CU_FILES:
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("STRATA_GFX11_SAMPLER_PLE_ROOFLINE", text, f"Missing roofline toggle in {rel}")
            self.assertIn("std::atomic<int>", text, f"Missing lock-free std::atomic in {rel}")
            self.assertIn("std::strtol", text, f"Missing std::strtol parser in {rel}")

    def test_sampler_singlepass_wave32_dpp_and_sync_hygiene(self) -> None:
        smp = (ROOT / "engine/src/kernels/cuda/sampler.cu").read_text(encoding="utf-8")
        self.assertIn("sampler_wave32_singlepass_topk_kernel", smp)
        self.assertIn("insert_sorted_warp_topk", smp)
        self.assertIn("flush_warp_candidates4", smp)
        self.assertIn("sampler_ld_f4", smp)
        self.assertIn("cudaStreamSynchronize(nullptr)", smp)
        self.assertIn("STRATA_SAMPLER_LAUNCH_BOUNDS(kSpThreads, 4)", smp)

    def test_shared_expert_wave32_fusion_60cu_and_nt_loads(self) -> None:
        se = (ROOT / "engine/src/kernels/cuda/shared_expert.cu").read_text(encoding="utf-8")
        self.assertIn("se_fused_gate_up_swiglu_accum_vec4_kernel", se)
        self.assertIn("STRATA_SE_LAUNCH_BOUNDS", se)
        self.assertIn("kSeGfx1101Cus = 60", se)
        self.assertIn("se_ld_u4", se)
        self.assertIn("__builtin_nontemporal_load", se)
        self.assertIn("fused_native_gate_scale_vec4_kernel<true>", se)

    def test_ple_and_postops_q8_0_gather_no_redundant_bf16_cast(self) -> None:
        ple = (ROOT / "engine/src/kernels/cuda/ple.cu").read_text(encoding="utf-8")
        self.assertIn("bf16_gemv_f32_direct_wave32_kernel", ple)
        self.assertIn("ple_q8_0_unique_row_gather_wave32_kernel", ple)
        self.assertIn("ple_iq4nl_dequant_wave32_kernel", ple)

        post = (ROOT / "engine/src/kernels/cuda/native_ple_postops.cu").read_text(encoding="utf-8")
        self.assertIn("conv_residual_vec4_wave32_kernel", post)
        self.assertIn("conv_residual_batch_vec4_wave32_kernel", post)
        self.assertIn("ple_postops_roofline_enabled", post)

    def test_vhead_bitplane_mall_friendly_vectorized_loads(self) -> None:
        vh = (ROOT / "engine/src/kernels/cuda/vhead_bitplane.cu").read_text(encoding="utf-8")
        self.assertIn("vhead_ld_u4", vh)
        self.assertIn("vhead_ld_f4", vh)
        self.assertIn("vhead_sampler_ple_roofline_enabled", vh)
        self.assertIn("#define STRATA_VHEAD_STAGE1_LB __launch_bounds__(128, 4)", vh)
        self.assertIn("60u", vh)

    def test_singlepass_topk_total_order_exact_zero_kld(self) -> None:
        """Verify single-pass thresholded top-K matches exact reference sort (Delta-KLD = 0.0)."""
        logits = [
            float("nan"), -1.0, 2.5, 2.5, float("-inf"), 3.0, 2.5, 0.0,
            3.0, -5.0, 1.25, 1.25, float("nan"), 4.0, 4.0, 0.5,
        ]
        n_vocab = len(logits)
        k = 6

        def better(av: float, ai: int, bv: float, bi: int) -> bool:
            if math.isnan(av):
                return False
            if math.isnan(bv):
                return True
            return (av > bv) or (av == bv and ai < bi)

        # Reference exact top-K
        valid = [(v, i) for i, v in enumerate(logits) if not math.isnan(v) and v > float("-inf")]
        valid.sort(key=lambda pair: (-pair[0], pair[1]))
        ref = valid[:k] + [(float("-inf"), n_vocab)] * max(0, k - len(valid))

        # Simulate 2-warp single-pass LDS top-K + merge
        warp_lists = [[(float("-inf"), n_vocab) for _ in range(k)] for _ in range(2)]
        for idx, val in enumerate(logits):
            w = idx % 2
            lst = warp_lists[w]
            kth_v, kth_i = lst[k - 1]
            if better(val, idx, kth_v, kth_i):
                pos = k - 1
                while pos > 0 and better(val, idx, lst[pos - 1][0], lst[pos - 1][1]):
                    lst[pos] = lst[pos - 1]
                    pos -= 1
                lst[pos] = (val, idx)

        merged: list[tuple[float, int]] = []
        ptrs = [0, 0]
        for _ in range(k):
            bv, bi, src = float("-inf"), n_vocab, -1
            for w in range(2):
                if ptrs[w] < k:
                    cv, ci = warp_lists[w][ptrs[w]]
                    if better(cv, ci, bv, bi):
                        bv, bi, src = cv, ci, w
            merged.append((bv, bi))
            if src >= 0 and bi < n_vocab:
                ptrs[src] += 1

        self.assertEqual(merged, ref)


if __name__ == "__main__":
    unittest.main()
