import pathlib
import subprocess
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
        math = self._read("engine/src/kernels/cuda/qsa_decode_attn_chunk_math.inl")
        self.assertIn('#include "qsa_decode_attn_chunk_math.inl"', kern)
        self.assertIn("load8_q8_prescaled", kern)
        self.assertIn("float st[HPT][5];", math)
        self.assertIn("load8_q8_prescaled<false, NT_KV>(k_q_row, l * 8, k_sc[(l * 8) / KV_Q8_GROUP], k8);", math)
        # Check the single-step path, not a matching expression in batch/slots.
        step = disp.split("void qsa_decode_attn_step(", 1)[1].split("\n}", 1)[0]
        self.assertEqual(step.count("rdna3_dpp_attn()"), 1)
        self.assertIn("const bool use_rdna3_dpp = rdna3_dpp_attn();", step)
        self.assertIn("const bool lane_cell = !use_rdna3_dpp && kv_mode != kKvModeFp8 && lane_cell_attn();", step)
        self.assertIn("const bool pre = (!lane_cell && !use_rdna3_dpp) ? pre75_attn() : false;", step)
        self.assertRegex(" ".join(step.split()), r"if constexpr \(M != kKvModeFp8\) \{ if \(lane_cell\) \{")
        self.assertIn("STRATA_ATTN_CHUNK_SEL(M, pre, nt_kv, use_rdna3_dpp)", step)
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
        # H11P now calls the shared workgroup barrier directly. Only the first
        # work item can start without waiting for the previous tile's readers.
        work = " ".join(h11p.split("for (int w = blockIdx.x;", 1)[1].split())
        self.assertLess(work.index("if (w != (int) blockIdx.x) STRATA_HIP_LDS_BARRIER();"),
                        work.index("put(raw);"))
        self.assertIn("for (int s = 0; s < NS; ++s) { STRATA_HIP_LDS_BARRIER(); if (on)", work)
        # Both activation schedules need the same workgroup barrier
        # after the current WMMA readers and before either LDS writer.
        self.assertRegex(work, r"nh_wmma\(.*?if \(s \+ 1 < NS\) \{ STRATA_HIP_LDS_BARRIER\(\); "
                              r"if constexpr \(W2_DB\) \{.*?\} else if constexpr \(BSHORT\) \{ if \(b_on\) "
                              r"h11p_copy_b_stage\(bdst, bsrc, s \+ 1\); put\(raw\); "
                              r"if \(s \+ 2 < NS\) nh_load_unit<WT, WIDE_IQ3, IQ3SCALE>\(unit\(s \+ 2\), sub\(s \+ 2\), raw\); "
                              r"\} else \{ put\(raw\); if \(b_on\) \{ bdst\[0\] = b0;")
        wave = self._read("engine/include/strata/core/hip_wave32_primitives.cuh")
        self.assertIn("#define STRATA_HIP_LDS_BARRIER() (::strata::core::hip_lds_barrier())", wave)
        gfx11 = wave.split("void hip_lds_barrier() {", 1)[1].split("#elif", 1)[0]
        self.assertIn('#if STRATA_HIP_DEVICE_GFX11 '
                      '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); '
                      '__builtin_amdgcn_s_waitcnt(kGfx11WaitcntLgkm0); __builtin_amdgcn_s_barrier(); '
                      '__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");', " ".join(gfx11.split()))
        self.assertIn("fused::h11p_takes_pair(mmq_gt, mmq_dt)", prep)

    def test_swift_core_gguf_and_iq_pack(self):
        nib = self._read("engine/include/strata/core/swift_nibble_mirror.hpp")
        lt = self._read("engine/src/prefill/swift_hipblaslt.hpp")
        gguf = self._read("engine/include/strata/artifact/gguf_reader.hpp")
        pack = self._read("terminal/tools/iq_pack.py")
        ple = self._read("engine/src/core/layer_qsa_block_ple.inl")
        self.assertIn("kMaxBudgetMib = 15872", nib)
        self.assertIn("codes_for(", nib)
        self.assertIn("kMaxWarmLengths = 8", lt)
        self.assertIn("return ggml_type_name(type);", gguf)
        # Verify the shared wire contract, not its location or switch formatting.
        subprocess.run(["c++", "-std=c++17", "-fsyntax-only", "-x", "c++", "-",
                        "-I", str(pathlib.Path(__file__).resolve().parents[1] / "engine/include")],
                       input="""#include "strata/artifact/gguf_block_geometry.hpp"
#include <string_view>
static_assert(std::string_view(strata::ggml_type_name(29)) == "IQ1_M");
static_assert([]{ int n=0, b=0; return strata::block_geometry(29,n,b) && n==256 && b==56; }());
""", text=True, check=True)
        self.assertIn("MADV_HUGEPAGE", gguf)
        self.assertIn("std::unordered_map", gguf)
        self.assertIn("qwen35moe.nextn_predict_layers", pack)
        self.assertIn("memoryview(chunk)", pack)
        self.assertIn("layer == 1 && run0", ple)


if __name__ == "__main__":
    unittest.main()
