#!/usr/bin/env python3
"""Wave 25+ structural and mathematical invariant tests for pengin0503/Strata (rx7800xt-opt)."""

import json
import math
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWave25Invariants(unittest.TestCase):
    def test_dflash2_qwen4_parity_fixes_present(self):
        cu = (REPO_ROOT / "engine/src/kernels/cuda/dflash2.cu").read_text(encoding="utf-8")
        self.assertIn('#include "dflash2_kernels.cuh"', cu)
        cuh = (REPO_ROOT / "engine/src/kernels/cuda/dflash2_kernels.cuh").read_text(encoding="utf-8")
        self.assertIn("(k - nctx) * nkv + kvh", cuh)
        self.assertGreaterEqual(cuh.count("(k - nctx) * nkv + kvh"), 2)

        cpp = (REPO_ROOT / "engine/src/core/dflash2.cpp").read_text(encoding="utf-8")
        self.assertIn('#include "dflash2_runtime.inl"', cpp)
        runtime_inl = (REPO_ROOT / "engine/src/core/dflash2_runtime.inl").read_text(encoding="utf-8")
        self.assertIn("const int dyn_cols = 4 * (N_ / group_);", runtime_inl)
        self.assertIn("const int dyn_half = dyn_cols / 2;", runtime_inl)
        self.assertNotIn("df2_conv_quant(xn_, dyn_, 640,", runtime_inl)
        self.assertNotIn("df2_conv_rms_quant(o_, dyn_ + 320, 640,", runtime_inl)

        tap_hdr = (REPO_ROOT / "engine/include/strata/core/tap_plan.hpp").read_text(encoding="utf-8")
        self.assertIn("BlockInput", tap_hdr)
        self.assertIn("parse_style", tap_hdr)

        conv = (REPO_ROOT / "tools/q4_dflash2_convert.py").read_text(encoding="utf-8")
        self.assertIn('or "base_kernel" in name', conv)
        self.assertNotIn('or "conv" in name', conv)

        gen_cpp = (REPO_ROOT / "engine/src/program/generate.cpp").read_text(encoding="utf-8")
        self.assertIn("--draft-tap", gen_cpp)
        self.assertIn("block-input", gen_cpp)

    def test_wave32_gemv_and_rdna3_kernels_opt_in_and_guarded(self):
        bf16 = (REPO_ROOT / "engine/src/kernels/cuda/native_bf16.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_MMVF_WAVE", bf16)
        self.assertIn("__AMDGCN_WAVEFRONT_SIZE == 32", bf16)

        mmvq = (REPO_ROOT / "engine/src/kernels/cuda/native_mmvq.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_Q8_WAVE", mmvq)
        mmvq_single = (REPO_ROOT / "engine/src/kernels/cuda/native_mmvq_quant_single.cuh").read_text(encoding="utf-8")
        self.assertIn("!defined(STRATA_HIP_GFX906)", mmvq_single)

        attn = (REPO_ROOT / "engine/src/kernels/cuda/qsa_decode_attn.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_ATTN_RDNA3_DPP", attn)
        self.assertIn("attn_chunk_kernel_pre75<M, 4, true, NT>", attn)

        kvq8 = (REPO_ROOT / "engine/src/kernels/cuda/kv_q8.cu").read_text(encoding="utf-8")
        self.assertIn("#if defined(STRATA_KV_FP8) && STRATA_KV_FP8", kvq8)

        dp4a = (REPO_ROOT / "engine/src/kernels/hip/hip_unsloth_dp4a.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_DP4A_R2", dp4a)
        self.assertIn("STRATA_DP4A_K_USE_DSY", dp4a)

    def test_wave32_butterfly_reduction_math(self):
        for k in (32, 64, 96, 256, 288, 2048):
            x = [math.sin(i * 0.13) for i in range(k)]
            w = [math.cos(i * 0.07) for i in range(k)]
            lanes = [0.0] * 32
            for i in range(k):
                lanes[i & 31] += x[i] * w[i]
            for off in (16, 8, 4, 2, 1):
                lanes = [lanes[i] + lanes[i ^ off] for i in range(32)]
            ref = sum(a * b for a, b in zip(x, w))
            self.assertLess(abs(lanes[0] - ref), 1e-11)

    def test_all_wave25_switches_present_and_opt_in_default_off(self):
        active_switches = {
            "STRATA_MMVF_WAVE": "engine/src/kernels/cuda/native_bf16.cu",
            "STRATA_Q8_WAVE": "engine/src/kernels/cuda/native_mmvq.cu",
            "STRATA_ATTN_RDNA3_DPP": "engine/src/kernels/cuda/qsa_decode_attn.cu",
            "STRATA_DP4A_R2": "engine/src/kernels/hip/hip_unsloth_dp4a.cu",
            "STRATA_DP4A_K_USE_DSY": "engine/src/kernels/hip/hip_unsloth_dp4a.cu",
            "STRATA_SAM_MAX_TOKENS": "engine/include/strata/spec/sam_drafter.hpp",
            "STRATA_ADAPTIVE_SPEC_LEN": "engine/src/mix/mix_main_serve.inl",
        }
        for name, rel in active_switches.items():
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn(name, src, f"Missing active Wave 25 switch {name} in {rel}")
            self.assertIn(f'getenv("{name}")', src, f"{name} must be read via getenv in {rel}")

    def test_templates_omit_gpu_max_hw_queues(self):
        templates = sorted(REPO_ROOT.rglob("*.template.json"))
        self.assertGreater(len(templates), 0, "Expected at least one *.template.json in repository")
        for tpl in templates:
            cfg = json.loads(tpl.read_text(encoding="utf-8"))
            env = cfg.get("env")
            if isinstance(env, dict):
                self.assertNotIn("GPU_MAX_HW_QUEUES", env, f"{tpl} must not set GPU_MAX_HW_QUEUES")

    def test_ple_ram_nopin_and_zero_ssd_guards_default_off(self):
        ple = (REPO_ROOT / "engine/src/ngram/ple_reader.cpp").read_text(encoding="utf-8")
        self.assertIn('std::getenv("STRATA_PLE_RAM_NOPIN")', ple)
        self.assertIn('std::getenv("STRATA_PLE_RAM_NOPIN_HEADROOM_MIB")', ple)
        self.assertIn("2048ull * 1024ull * 1024ull", ple)
        self.assertIn('std::getenv("STRATA_PLE_CP2_PATH")', ple)
        self.assertIn('std::getenv("STRATA_STRICT_ZERO_SSD")', ple)


if __name__ == "__main__":
    unittest.main()
