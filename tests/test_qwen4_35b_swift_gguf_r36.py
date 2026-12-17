import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

R36_FILES = [
    "engine/src/kernels/cuda/verify_kernels_gdn.cuh",
    "engine/src/kernels/cuda/dflash2_kernels.cuh",
    "engine/src/kernels/cuda/iq_kernels_vecdot.cuh",
    "engine/src/kernels/cuda/iq_kernels_dequant.cuh",
    "engine/src/kernels/cuda/iq_kernels_split.cuh",
    "engine/src/kernels/cuda/native_mmvq_quant_single.cuh",
    "engine/src/kernels/cuda/fused_gr_base.cuh",
    "engine/src/kernels/cuda/fused_gr_split_amd.cuh",
    "engine/src/prefill/gdn_rec_parity.cu",
    "engine/src/prefill/gdn_rec_parity_kernels.cuh",
    "engine/src/prefill/gdn_tc.cuh",
    "engine/src/prefill/moe_fused_iq_api.cuh",
    "engine/src/prefill/moe_fused.cu",
    "engine/src/prefill/kernels.cu",
    "engine/src/core/verify_record.inl",
    "engine/src/core/verify_record_qsa.inl",
    "engine/src/core/layer_pr18_gdn_moe.inl",
    "engine/src/core/expert_source_prefetch_direct.inl",
    "engine/src/core/expert_source_read_warm.inl",
    "engine/src/core/expert_source_helpers.inl",
    "engine/src/q4lite/q4_moe_kernels.cuh",
    "engine/src/q4lite/q4_hc_kernels.cuh",
    "engine/src/q4lite/q4_mtp_kernels.cuh",
    "engine/src/q4lite/q4_attn.cu",
    "engine/src/q4lite/q4_router.cu",
    "engine/src/q4lite/q4_engine_spec.inl",
    "engine/src/kernels/cpu/native_expert.cpp",
    "engine/src/kernels/cpu/iq_avx512_iq1_q50.inl",
    "engine/src/kernels/cpu/pool_dispatch.inl",
]


class TestQwen435BSwiftGgufR36(unittest.TestCase):
    def test_lane1_verify_gdn_and_dflash2(self):
        vgdn = (ROOT / "engine/src/kernels/cuda/verify_kernels_gdn.cuh").read_text(encoding="utf-8")
        df2 = (ROOT / "engine/src/kernels/cuda/dflash2_kernels.cuh").read_text(encoding="utf-8")
        self.assertIn("vk_nt_load", vgdn)
        self.assertIn("gdn_verify_rdna3_env", vgdn)
        self.assertIn("df2_nt_load_int4", df2)
        self.assertIn("df2_attn_wmma_enabled", df2)

    def test_lane2_iq_vecdot_dequant_split(self):
        vd = (ROOT / "engine/src/kernels/cuda/iq_kernels_vecdot.cuh").read_text(encoding="utf-8")
        dq = (ROOT / "engine/src/kernels/cuda/iq_kernels_dequant.cuh").read_text(encoding="utf-8")
        sp = (ROOT / "engine/src/kernels/cuda/iq_kernels_split.cuh").read_text(encoding="utf-8")
        self.assertIn("iq_sign_negate_4_odd", vd)
        self.assertIn("iq_sign_negate_4_any", vd)
        self.assertIn("iq_q5_vh_spread", vd)
        self.assertIn("std::strtol", dq)
        self.assertIn("wave32_reduce_sum_f32", sp)

    def test_lane3_native_mmvq_and_fused_gr(self):
        mmvq = (ROOT / "engine/src/kernels/cuda/native_mmvq_quant_single.cuh").read_text(encoding="utf-8")
        grb = (ROOT / "engine/src/kernels/cuda/fused_gr_base.cuh").read_text(encoding="utf-8")
        grs = (ROOT / "engine/src/kernels/cuda/fused_gr_split_amd.cuh").read_text(encoding="utf-8")
        self.assertIn("mmvq_nt_weights_enabled", mmvq)
        self.assertIn("load_u64_b2_nt", mmvq)
        self.assertIn("gr_ldw_nt_u4", grb)
        self.assertIn("gr_stage_lo_vec4", grb)
        self.assertIn("gr_ldw_nt_u4", grs)

    def test_lane4_gdn_prefill_parity_and_tc(self):
        gp = (ROOT / "engine/src/prefill/gdn_rec_parity_kernels.cuh").read_text(encoding="utf-8")
        gtc = (ROOT / "engine/src/prefill/gdn_tc.cuh").read_text(encoding="utf-8")
        self.assertIn("gdn_chunked_env_mode", gp)
        self.assertIn("STRATA_HIP_LDS_BARRIER()", gp)
        self.assertIn("std::atomic<unsigned char*>", gtc)

    def test_lane5_prefill_moe_and_kernels(self):
        api = (ROOT / "engine/src/prefill/moe_fused_iq_api.cuh").read_text(encoding="utf-8")
        mf = (ROOT / "engine/src/prefill/moe_fused.cu").read_text(encoding="utf-8")
        kn = (ROOT / "engine/src/prefill/kernels.cu").read_text(encoding="utf-8")
        self.assertIn("pf_iq_env_fused_tri", api)
        self.assertIn("cached_load_uint4(arow", mf)
        self.assertIn("STRATA_HIP_LDS_BARRIER()", mf)
        self.assertIn("moe_combine_peer_t4_kernel", kn)
        self.assertIn("sums_to_f16_f4_kernel", kn)

    def test_lane6_core_verify_record_and_pr18(self):
        vr = (ROOT / "engine/src/core/verify_record.inl").read_text(encoding="utf-8")
        vrq = (ROOT / "engine/src/core/verify_record_qsa.inl").read_text(encoding="utf-8")
        pr18 = (ROOT / "engine/src/core/layer_pr18_gdn_moe.inl").read_text(encoding="utf-8")
        self.assertIn("vr_parse_long", vr)
        self.assertIn("vr_prefetch_r", vr)
        self.assertIn("vr_prefetch_r", vrq)
        self.assertIn("pr18_env_flag_cached", pr18)
        self.assertIn("prev_active_flat", pr18)

    def test_lane7_expert_source_direct_io(self):
        eh = (ROOT / "engine/src/core/expert_source_helpers.inl").read_text(encoding="utf-8")
        ep = (ROOT / "engine/src/core/expert_source_prefetch_direct.inl").read_text(encoding="utf-8")
        ew = (ROOT / "engine/src/core/expert_source_read_warm.inl").read_text(encoding="utf-8")
        self.assertIn("os_page_size()", eh)
        self.assertIn("parse_meminfo_kb_line", eh)
        self.assertIn("const int mode_env = cold_overlap_env()", ep)
        self.assertIn("madvise_coalesced_willneed", ew)

    def test_lane8_q4lite_moe_hc_mtp_kernels(self):
        qm = (ROOT / "engine/src/q4lite/q4_moe_kernels.cuh").read_text(encoding="utf-8")
        qh = (ROOT / "engine/src/q4lite/q4_hc_kernels.cuh").read_text(encoding="utf-8")
        qmtp = (ROOT / "engine/src/q4lite/q4_mtp_kernels.cuh").read_text(encoding="utf-8")
        self.assertIn("dk::load_w8<C>(blk", qm)
        self.assertIn("q4_hc_ld_u32(a", qh)
        self.assertIn("wave32_reduce_sum_f32", qh)
        self.assertIn("mtp_cached_f32(w_row", qmtp)
        self.assertIn("wave32_reduce_sum_f32", qmtp)

    def test_lane9_q4lite_attn_router_spec(self):
        qa = (ROOT / "engine/src/q4lite/q4_attn.cu").read_text(encoding="utf-8")
        qr = (ROOT / "engine/src/q4lite/q4_router.cu").read_text(encoding="utf-8")
        qs = (ROOT / "engine/src/q4lite/q4_engine_spec.inl").read_text(encoding="utf-8")
        self.assertIn("g_attn_env_bits", qa)
        self.assertIn("div_pos_fast", qa)
        self.assertIn("q4_router_ld_f4(wp +", qr)
        self.assertIn("q4_router_env_cached", qr)
        self.assertIn("SpecEnvCfg", qs)
        self.assertIn("body_verify_commit", qs)

    def test_lane10_zen5_avx512_native_expert_and_pool(self):
        ne = (ROOT / "engine/src/kernels/cpu/native_expert.cpp").read_text(encoding="utf-8")
        iq = (ROOT / "engine/src/kernels/cpu/iq_avx512_iq1_q50.inl").read_text(encoding="utf-8")
        pd = (ROOT / "engine/src/kernels/cpu/pool_dispatch.inl").read_text(encoding="utf-8")
        self.assertIn("native_batch_cfg_ptr", ne)
        self.assertIn("g_native_batch_slots", ne)
        self.assertIn("pack_fold512", iq)
        self.assertIn("pool_dispatch_spin_pause", pd)

    def test_r36_static_invariants_and_shared_align(self):
        for rel in R36_FILES:
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIsNone(
                re.search(r"static\s+const\b.*getenv\s*\(", text),
                f"static const getenv found in {rel}",
            )
            self.assertIsNone(
                re.search(r"\b(?:std::)?(?:atoi|atoll|atol)\s*\(\s*(?:std::)?getenv\s*\(", text),
                f"raw atoi(getenv) found in {rel}",
            )
            self.assertIsNone(
                re.search(r"__builtin_amdgcn_mov_dpp\s*\([^)]*,\s*0\s*,\s*false\s*\)", text),
                f"unsafe DPP bound_ctrl=false in {rel}",
            )
        res = subprocess.run(
            [
                "python3",
                str(ROOT / "tools/audit_shared_align.py"),
                str(ROOT / "engine/src/kernels"),
                str(ROOT / "engine/src/prefill"),
                str(ROOT / "engine/src/q4lite"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)


if __name__ == "__main__":
    unittest.main()
