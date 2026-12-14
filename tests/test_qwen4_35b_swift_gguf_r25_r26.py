import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestQwen435BSwiftGgufR25R26(unittest.TestCase):
    def _read(self, rel: str) -> str:
        return (ROOT / rel).read_text(encoding="utf-8")

    def test_oddr55_raw_pair_iq3s_only(self):
        split = self._read("engine/src/kernels/cuda/iq_kernels_split.cuh")
        rowdot = self._read("engine/src/kernels/cuda/iq_kernels_rowdot.cuh")
        lds = self._read("engine/src/kernels/cuda/iq_kernels_lds_fused.cuh")
        cmake = self._read("engine/cmake/strata_gpu_engine.cmake")
        self.assertIn("STRATA_IQ3S_RAW_PAIR", split)
        self.assertIn("iq3s_odd_xor_mask", rowdot)
        self.assertIn("stage_iq3s_masks", lds)
        self.assertIn("option(STRATA_IQ3S_RAW_PAIR", cmake)

    def test_qsa_foldrelay_and_tiered_per(self):
        topk = self._read("engine/src/kernels/cuda/qsa_select_topk_kernels.cuh")
        sel = self._read("engine/src/kernels/cuda/qsa_select.cu")
        self.assertIn("FoldRelay", topk)
        self.assertIn("gt + (eq << 12)", topk)
        self.assertIn("block_topk_reg_kernel<11>", sel)
        self.assertIn("block_topk_reg_kernel<19>", sel)

    def test_qsa_lanecell_online_butterfly_and_hoisted_scale(self):
        kern = self._read("engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh")
        disp = self._read("engine/src/kernels/cuda/qsa_decode_attn.cu")
        idx = self._read("engine/include/strata/kernels/qsa_indexer_int8_hip.cuh")
        self.assertIn("load8_q8_prescaled", kern)
        self.assertIn("float st[HPT][5];", kern)
        self.assertIn("const bool lane_cell = lane_cell_attn() && !rdna3_dpp_attn();", disp)
        self.assertIn("wave32_shfl_xor_f32<Offset>", idx)

    def test_gdn_and_moe_prefill_h11p_opt(self):
        wmma = self._read("engine/src/prefill/kernels_gdn_hip_wmma.cuh")
        gdn_v = self._read("engine/src/kernels/cuda/verify_kernels_gdn.cuh")
        gdn = self._read("engine/src/kernels/cuda/gdn.cu")
        h11p = self._read("engine/src/prefill/moe_fused_iq_hip_h11p.cuh")
        prep = self._read("engine/src/prefill/prefill_run_moe_i8_prep.inl")
        self.assertIn("::strata::core::hip_lds_wait();", wmma)
        self.assertIn("const float4 w4", gdn_v)
        self.assertIn("if (t > 0) gdn_lds_barrier();", gdn_v)
        self.assertIn("::strata::core::hip_lds_wait();", gdn)
        self.assertIn("if (t == T_IQ3_S || t == T_IQ3_XXS) return 4;", h11p)
        self.assertIn("if (w != (int) blockIdx.x) nw_barrier();", h11p)
        self.assertIn("fused::h11p_takes_pair(mmq_gt, mmq_dt)", prep)

    def test_swift_core_gguf_and_iq_pack(self):
        res = self._read("engine/include/strata/core/swift_resident.hpp")
        nib = self._read("engine/include/strata/core/swift_nibble_mirror.hpp")
        lt = self._read("engine/src/prefill/swift_hipblaslt.hpp")
        gguf = self._read("engine/include/strata/artifact/gguf_reader.hpp")
        pack = self._read("terminal/tools/iq_pack.py")
        ple = self._read("engine/src/core/layer_qsa_block_ple.inl")
        self.assertIn("Single-pass top-2 resident scan", res)
        self.assertIn("kMaxBudgetMib = 15872", nib)
        self.assertIn("codes_for(", nib)
        self.assertIn("kMaxWarmLengths = 8", lt)
        self.assertIn('case 29: return "IQ1_M";', gguf)
        self.assertIn("MADV_HUGEPAGE", gguf)
        self.assertIn("std::unordered_map", gguf)
        self.assertIn("qwen35moe.nextn_predict_layers", pack)
        self.assertIn("memoryview(chunk)", pack)
        self.assertIn("layer == 1 && run0", ple)


if __name__ == "__main__":
    unittest.main()
