"""Round 31 Quality Review, Wiring & Safe Slimming regression tests."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent


class TestRound31QualityWiringAndSlimming(unittest.TestCase):
    def test_wave32_dpp_bug_fixes_use_shared_primitives(self):
        """Files that had __builtin_amdgcn_update_dpp(0, ..., false) must delegate to strata::core::wave32_*."""
        targets = [
            "engine/src/kernels/cuda/dflash2_kernels.cuh",
            "engine/src/kernels/cuda/megakernel_gdn.cu",
            "engine/src/kernels/cuda/router_top10.cu",
            "engine/src/kernels/cuda/ple.cu",
            "engine/src/kernels/cuda/shared_expert.cu",
            "engine/src/kernels/cuda/verify_kernels.cu",
            "engine/src/kernels/cuda/native_mmvq_quant_single.cuh",
            "engine/src/kernels/cuda/qsa_pattn.cu",
            "engine/src/kernels/cuda/qsa_prompt_attn.cu",
        ]
        bad_dpp = re.compile(r"__builtin_amdgcn_update_dpp\s*\(\s*0\s*,[^)]*,\s*false\s*\)")
        for rel in targets:
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("strata::core::wave32_", txt, f"{rel} should delegate to strata::core::wave32_*")
            self.assertIsNone(bad_dpp.search(txt), f"{rel} still has broken old=0, bound_ctrl=false DPP")

    def test_dflash2_shared_align16_and_strict_aliasing_fixes(self):
        dflash = (ROOT / "engine/src/kernels/cuda/dflash2_kernels.cuh").read_text(encoding="utf-8")
        # Check the actual score/normalizer buffers in each attention part.
        # WMMA now keeps 32 slots in the reference and 16 in the half-query route.
        for name, slots in (("attn_part_kernel", "32"), ("attn_part_tc_kernel", "32"),
                            ("attn_part_wmma_gfx11_kernel", "q_count")):
            block = dflash.split(name + "(", 1)[1].split("\n}\n", 1)[0]
            self.assertIn(f"__shared__ alignas(16) float m_s[{slots}], l_s[{slots}], corr_s[{slots}]", block)
            if slots == "q_count":
                self.assertIn("constexpr int q_count = HalfQueries ? 16 : 32;", block)
        for rel in [
            "engine/src/kernels/cuda/i8_expert.cuh",
            "engine/src/kernels/cuda/mla_latent_attn_tc.inc",
            "engine/src/kernels/cuda/kv_q8.cu",
            "engine/src/kernels/cuda/i8h_volta.cuh",
        ]:
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("__builtin_memcpy", txt, f"{rel} should use __builtin_memcpy for type punning")

    def test_no_static_const_getenv_in_fixed_files(self):
        moe_fp8 = (ROOT / "engine/src/prefill/moe_fp8_mxf_tc.cu").read_text(encoding="utf-8")
        self.assertNotIn("static const int env = []", moe_fp8)
        q2_avx1 = (ROOT / "engine/src/kernels/cpu/q2_avx1.cpp").read_text(encoding="utf-8")
        self.assertNotIn("const bool kBitplane = []", q2_avx1)
        self.assertIn("inline bool bitplane_env() noexcept", q2_avx1)

    def test_cpu_core_q4lite_bug_fixes(self):
        el = (ROOT / "engine/src/kernels/cpu/expert_layout.cpp").read_text(encoding="utf-8")
        self.assertIn("void native_env_batch_begin() noexcept {}", el)
        self.assertIn("void native_env_batch_end() noexcept {}", el)

        port = (ROOT / "engine/src/kernels/cpu/portable.cpp").read_text(encoding="utf-8")
        self.assertIn("expert_oracle_q8_0_enabled()", port)
        self.assertNotIn("std::atomic<bool> oracle_q8_0", port)

        mtp = (ROOT / "engine/src/core/mtp.cpp").read_text(encoding="utf-8")
        # Tail ownership moved into MtpTailFence; the HOST verify_mapped_test
        # exercises pending/failure/retry behavior. Check that its production
        # adapter synchronizes the actual event and propagates failure.
        wait = mtp.split("bool MtpDrafter::wait_tail(", 1)[1].split("\n}\n", 1)[0]
        self.assertRegex(wait, re.compile(r"tail_fence_\.wait\(.*?cudaEventSynchronize\(ev\)"
                                         r".*?if\s*\([^)]*==\s*cudaSuccess\)\s*return true;"
                                         r".*?return false;", re.S))

        nd = (ROOT / "engine/src/core/native_dense.cpp").read_text(encoding="utf-8")
        release = nd.split("void NativeDense::release_native()", 1)[1].split("uint64_t NativeDense::bytes_in", 1)[0]
        # NativeDense now owns one slab, not four scratch registrations.
        # The safety contract is device ownership, not a particular loop layout.
        self.assertRegex(release, re.compile(
            r"const int d = hc_materialize_device_;.*?OnDevice\s+on\(d\);"
            r".*?std::lock_guard<std::mutex> lock\(g_hc_mu\);"
            r".*?ev_to_destroy\[i\] = g_hc_ev\[d\]\[i\];\s*g_hc_ev\[d\]\[i\] = nullptr;"
            r".*?cudaEventDestroy\(ev_to_destroy\[i\]\).*?cudaFree\(hc_materialize_\)", re.S))

        q4m = (ROOT / "engine/src/q4lite/q4_model.cu").read_text(encoding="utf-8")
        self.assertIn("clear_ro_ssd_stager(this);", q4m)

        q4a = (ROOT / "engine/src/q4lite/q4_attn.cu").read_text(encoding="utf-8")
        self.assertIn("(size_t) (pages + 1) * (size_t) s.ixd * 4", q4a)

        q4s = (ROOT / "engine/src/q4lite/q4_engine_spec.inl").read_text(encoding="utf-8")
        self.assertIn("I.gcomS[wn]", q4s)
        self.assertIn("I.win_stateCS[wn] = 0;", q4s)

        q4moe = (ROOT / "engine/src/q4lite/q4_moe.cu").read_text(encoding="utf-8")
        self.assertIn("std::atomic<const uint32_t*> g_e8p_dev[64]", q4moe)

    def test_dead_files_and_functions_removed(self):
        self.assertFalse((ROOT / "engine/src/q4lite/q4_moe_cpu.cpp").exists())
        self.assertFalse((ROOT / "engine/src/q4lite/q4_moe_cpu.hpp").exists())
        self.assertFalse((ROOT / "app/host/src/components/AutoTune.tsx").exists())
        cmake = (ROOT / "engine/src/q4lite/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertNotIn("q4_moe_cpu.cpp", cmake)
        fgdn = (ROOT / "engine/src/kernels/cuda/fused_gdn.cu").read_text(encoding="utf-8")
        self.assertNotIn("fused_gdn_vgpr_verify_multi", fgdn)
        q36 = (ROOT / "engine/src/qwen35/q36_engine_kernels_attn.cuh").read_text(encoding="utf-8")
        self.assertNotIn("k_gate_rows", q36)
        ple_inl = (ROOT / "engine/src/core/layer_qsa_block_ple.inl").read_text(encoding="utf-8")
        self.assertNotIn("ple_prefetch_mtp_draft_tokens", ple_inl)

    def test_unwired_non_rejected_modules_now_wired(self):
        checks = [
            ("engine/src/core/graph.cpp", "take_pending_cuda_error"),
            ("engine/src/core/verify_capture.inl", "take_pending_cuda_error"),
            ("engine/src/core/verify_batch_capture.inl", "take_pending_cuda_error"),
            ("engine/src/core/arch_defaults.cpp", "apply_rx7800xt_waste_cut_env"),
            ("engine/src/core/expert_cache.cpp", "layer_knapsack_cache_enabled"),
            ("engine/src/core/verify.cpp", "is_mtp_expert_prefetch_enabled"),
            ("engine/src/core/layer_qsa_kv.inl", "kv_elastic_target"),
            ("engine/src/mix/mix_runtime_decode.inl", "pre_env ? *pre_env : DecodeStepEnvSnapshot::capture()"),
            ("terminal/serve/server_parts/core.py", "load_agent_harness_module"),
            ("terminal/serve/server_parts/core.py", "load_entropy_spec_coscheduler_module"),
            ("terminal/serve/server.py", "STRATA_VRAM_LEDGER"),
            ("app/host/src/components/ChatToolbar.tsx", "Rx7800XtHeaderPill"),
            ("app/host/server/rx7800xt/router.mjs", "detectOsRuntimeProfile"),
            ("app/host/server/index.mjs", "mountLocalRlhfMiddleware"),
            ("app/host/src/screens/Settings.tsx", "LocalRlhfSetting"),
            ("app/host/src/screens/ChatParts.tsx", "LocalRlhfCompareCard"),
        ]
        for rel, needle in checks:
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn(needle, txt, f"{rel} missing wired symbol {needle}")

    def test_phase_x_proxy_imports_sys(self):
        txt = (ROOT / "tools/phase_x_thinking_proxy.py").read_text(encoding="utf-8")
        self.assertIn("\nimport sys\n", txt)

    def test_shared_alignment_audit_p0_p1_p2_zero(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "tools/audit_shared_align.py"),
             str(ROOT / "engine/src/kernels"),
             str(ROOT / "engine/src/prefill"),
             str(ROOT / "engine/src/q4lite")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, f"audit_shared_align failed:\n{r.stdout}\n{r.stderr}")
        self.assertIn("P0=0", r.stdout)
        self.assertIn("P1=0", r.stdout)
        self.assertIn("P2=0", r.stdout)


if __name__ == "__main__":
    unittest.main()
