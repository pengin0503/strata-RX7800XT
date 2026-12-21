#!/usr/bin/env python3
"""Wave s11p34: Static Speed + Quality & RX 7800 XT Invariant Audit."""

from pathlib import Path
import re
import subprocess
import unittest

REPO = Path(__file__).resolve().parent.parent


class TestSpeedQualityWiringAuditS11P34(unittest.TestCase):
    def test_zero_fp64_in_s11p34_gpu_hot_kernels(self):
        # route_prior.cu must not use double/FP64 in router_renorm_f32
        rp = (REPO / "engine/src/kernels/cuda/route_prior.cu").read_text(encoding="utf-8")
        self.assertNotIn("static_cast<double>", rp)
        self.assertIn("kRouterRenormFloorF32", rp)

        # gdn_chunk.cu gdn_safe_exp uses pure-FP32 Cody-Waite exp2f
        gdn = (REPO / "engine/src/prefill/gdn_chunk.cu").read_text(encoding="utf-8")
        self.assertIn("kLog2eHi", gdn)
        self.assertIn("ldexpf(exp2f(r)", gdn)

        # qsa_decode_attn_kernels.cuh uses branchless safe_expf_fast and readfirstlane
        qsa_k = (REPO / "engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh").read_text(encoding="utf-8")
        self.assertIn("__builtin_amdgcn_readfirstlane", qsa_k)

        # qsa_decode_attn.cu hoists reciprocal in attn_merge_v2_kernel
        qsa_c = (REPO / "engine/src/kernels/cuda/qsa_decode_attn.cu").read_text(encoding="utf-8")
        self.assertIn("inv_l", qsa_c)

    def test_rdna3_ds_swizzle_bit15_encoding_fixed(self):
        hdr = (REPO / "engine/src/kernels/hip/swift_w11_deferred_moe_hc_qsa_gfx1101.hpp").read_text(encoding="utf-8")
        for code in ("0xc01f", "0xa01f", "0x901f", "0x881f", "0x841f"):
            self.assertIn(code, hdr, f"Missing RDNA3 bitmode XOR encoding {code}")

    def test_forbidden_rdna3_instructions_absent(self):
        targets = [
            "engine/src/kernels/hip/swift_w11_deferred_moe_hc_qsa_gfx1101.hpp",
            "engine/src/kernels/hip/rdna3_w10_lazy_exp_base_attn_gfx1101.hpp",
            "engine/src/kernels/hip/swift_w11_vec4_moe_combine_gfx1101.hpp",
            "engine/src/kernels/hip/gdn_numerical_guard_gfx1101.hpp",
            "engine/src/kernels/hip/swift_w11_fused_gdn_dec_inplace_gfx1101.hpp",
            "engine/src/kernels/hip/gfx1101_fused_qknorm_rope_kvquant.cuh",
        ]
        for rel in targets:
            raw = (REPO / rel).read_text(encoding="utf-8")
            # Strip // and /* */ comments before checking for emitted instructions
            code = re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL)
            code = re.sub(r"//.*", "", code)
            self.assertNotIn("v_dot4_i32_i8", code, f"Forbidden v_dot4_i32_i8 in {rel}")
            self.assertNotIn("s_sign_mask[16]", code, f"Forbidden s_sign_mask[16] in {rel}")

    def test_dflash2_hook_layer_alignment(self):
        df = (REPO / "engine/src/glimmer/glimmer_dflash2_speculative.hpp").read_text(encoding="utf-8")
        self.assertIn("DFlash2Config::kTargetLayerIds", df)
        self.assertNotIn("1U, 13U, 26U, 39U, 51U", df)

    def test_lean_speed_quality_proofs_zero_sorry(self):
        lean_raw = (REPO / "proofs/lean/StrataSpeedQualityProofs.lean").read_text(encoding="utf-8")
        lean_src = re.sub(r"/-.*?-/", "", lean_raw, flags=re.DOTALL)
        lean_src = re.sub(r"--.*", "", lean_src)
        self.assertNotRegex(lean_src, r"\bsorry\b")
        self.assertNotRegex(lean_src, r"\baxiom\b")
        theorems = re.findall(r"^\s*theorem\s+", lean_src, flags=re.MULTILINE)
        self.assertGreaterEqual(len(theorems), 18)

    def test_git_isolation_invariants(self):
        out = subprocess.check_output(
            ["git", "diff", "--name-status", "s11p25_8464dac_baseline"],
            cwd=REPO,
            text=True,
        )
        for line in out.splitlines():
            if not line.strip():
                continue
            status, path = line.split("\t", 1)
            if path.startswith("engine/"):
                self.assertNotEqual(status, "D", f"Forbidden engine deletion: {path}")
            self.assertFalse(path.startswith("engine/include/strata/"), f"Forbidden public header edit: {path}")
            self.assertFalse(path.startswith("engine/src/mix/"), f"Forbidden mix edit: {path}")


if __name__ == "__main__":
    unittest.main()
