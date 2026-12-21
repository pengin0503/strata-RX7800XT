#!/usr/bin/env python3
"""Consolidated Wave s11p34-s11p39 static wiring, numerical & RX 7800 XT invariant audit.

Fixes silent unittest-discovery skips from standalone main()-only scripts (s11p35..38)
and top-level asserts on import (s11p39), while sharing a single git-isolation check.
"""

from pathlib import Path
import re
import subprocess
import unittest

REPO = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _strip_cpp_comments(raw: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL)
    return re.sub(r"//.*", "", code)


class TestSpeedQualityWiringAuditRegistry(unittest.TestCase):
    def test_s11p34_zero_fp64_and_swizzle(self) -> None:
        rp = _read("engine/src/kernels/cuda/route_prior.cu")
        self.assertNotIn("static_cast<double>", rp)
        self.assertIn("kRouterRenormFloorF32", rp)

        gdn = _read("engine/src/prefill/gdn_chunk.cu")
        self.assertIn("kLog2eHi", gdn)
        self.assertIn("ldexpf(exp2f(r)", gdn)

        qsa_k = _read("engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh")
        self.assertIn("__builtin_amdgcn_readfirstlane", qsa_k)

        qsa_c = _read("engine/src/kernels/cuda/qsa_decode_attn.cu")
        self.assertIn("inv_l", qsa_c)

        hdr = _read("engine/src/kernels/hip/swift_w11_deferred_moe_hc_qsa_gfx1101.hpp")
        for code in ("0xc01f", "0xa01f", "0x901f", "0x881f", "0x841f"):
            self.assertIn(code, hdr, f"Missing RDNA3 bitmode XOR encoding {code}")

        df = _read("engine/src/glimmer/glimmer_dflash2_speculative.hpp")
        self.assertIn("DFlash2Config::kTargetLayerIds", df)
        self.assertNotIn("1U, 13U, 26U, 39U, 51U", df)

        lean_raw = _read("proofs/lean/StrataSpeedQualityProofs.lean")
        lean_src = re.sub(r"/-.*?-/", "", lean_raw, flags=re.DOTALL)
        lean_src = re.sub(r"--.*", "", lean_src)
        self.assertNotRegex(lean_src, r"\bsorry\b")
        self.assertNotRegex(lean_src, r"\baxiom\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*theorem\s+", lean_src, flags=re.MULTILINE)), 18)

    def test_s11p34_forbidden_rdna3_instructions_absent(self) -> None:
        targets = (
            "engine/src/kernels/hip/swift_w11_deferred_moe_hc_qsa_gfx1101.hpp",
            "engine/src/kernels/hip/rdna3_w10_lazy_exp_base_attn_gfx1101.hpp",
            "engine/src/kernels/hip/swift_w11_vec4_moe_combine_gfx1101.hpp",
            "engine/src/kernels/hip/gdn_numerical_guard_gfx1101.hpp",
            "engine/src/kernels/hip/swift_w11_fused_gdn_dec_inplace_gfx1101.hpp",
            "engine/src/kernels/hip/gfx1101_fused_qknorm_rope_kvquant.cuh",
        )
        for rel in targets:
            code = _strip_cpp_comments(_read(rel))
            self.assertNotIn("v_dot4_i32_i8", code, f"Forbidden v_dot4_i32_i8 in {rel}")
            self.assertNotIn("s_sign_mask[16]", code, f"Forbidden s_sign_mask[16] in {rel}")

    def test_s11p35_speed_quality_invariants(self) -> None:
        gdn = _read("engine/src/kernels/cuda/gdn.cu")
        self.assertNotIn("warp_sum_f64", gdn)
        self.assertNotIn("shfl_xor_f64", gdn)
        for tok in ("GdnFp32Dd", "warp_sum_dd_f32", "defined(__gfx1101__)", "gdn_safe_decay_exp", "gdn_safe_rsqrt"):
            self.assertIn(tok, gdn)

        df2 = _read("engine/src/kernels/cuda/dflash2_kernels.cuh")
        for tok in ("df2_rope_write_cos_sin_f32", "kTwoPiHi", "kTwoPiLo"):
            self.assertIn(tok, df2)
        self.assertNotIn("pow((double) theta", df2)

        hs = _read("engine/src/kernels/cuda/head_screen_2bit.cu")
        self.assertIn("screen_xor_i32", hs)
        self.assertIn("__builtin_amdgcn_permlanex16", hs)
        self.assertIn("__builtin_amdgcn_update_dpp(x, x, 0x160 | Delta, 0xF, 0xF, false)", hs)

        ew = _read("engine/src/kernels/cuda/elementwise.cu")
        self.assertIn("defined(__gfx1101__)", ew)
        self.assertNotIn("exp(-d)", ew)
        self.assertIn("defined(__gfx1101__)", _read("engine/src/kernels/cuda/cvec.cu"))
        self.assertIn("defined(__gfx1101__)", _read("engine/src/kernels/cuda/iq_kernels_rowdot.cuh"))

        q4g = _read("engine/src/q4lite/q4_gdn.cu")
        for tok in ("q4_safe_decay_exp", "q4_safe_rsqrt", "q4_safe_silu"):
            self.assertIn(tok, q4g)
        self.assertIn("if (x >= 88.0f) return x;", _read("engine/src/q4lite/q4_gemv.cu"))

        self.assertNotIn("i / n_ff4", _read("engine/src/prefill/moe_helpers.cu"))
        mf = _read("engine/src/prefill/moe_fused.cu")
        for tok in ("0x111", "0x112", "0x114"):
            self.assertIn(tok, mf)

        kvq = _read("engine/src/core/kv_disk_quality.hpp")
        for tok in ("_mm256_maddubs_epi16", "hsum4_avx2", "_mm_unpacklo_epi8"):
            self.assertIn(tok, kvq)
        tq = _read("engine/src/glimmer/glimmer_turboquant_kv.hpp")
        self.assertIn("_mm256_srlv_epi32", tq)
        self.assertIn("qjl_sign_dot_avx2", tq)
        iqc = _read("engine/src/kernels/cpu/iq_avx2.cpp")
        self.assertIn("static const int kCached", iqc)
        self.assertIn("0x7C00u", iqc)
        self.assertNotIn("sorry", _read("proofs/lean/StrataSpeedQualityS11P35Proofs.lean"))

    def test_s11p36_glimmer_and_qwen4_invariants(self) -> None:
        w10 = _read("engine/src/glimmer/hip/glimmer_w10_dual_wmma_x2_rope256_gfx1101.hpp")
        self.assertNotIn("0x8000U | (kXorMask << 10)", w10)
        for off in ("0x401f", "0x201f", "0x101f", "0x081f", "0x041f", "valid_m = (m > 0.0f) && isfinite(m)"):
            self.assertIn(off, w10)

        mckp = _read("engine/src/glimmer/hip/glimmer_mckp_q3k_iq3s_gfx1101.hip")
        for bad in ("double local_sq", "double sq = 0.0;", "double next_sq = 0.0;"):
            self.assertNotIn(bad, mckp)

        attn = _read("engine/src/glimmer/hip/glimmer_attention_gfx1101.hip")
        self.assertIn("kNegLog2ThetaOverHalfD", attn)
        self.assertNotIn("pow(double(ROPE_THETA_LOCAL)", attn)

        df2 = _read("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip")
        self.assertIn("__builtin_amdgcn_permlanex16", df2)
        self.assertIn("(l_sum > 0.0f && isfinite(l_sum))", df2)

        q8_w3 = _read("engine/src/glimmer/hip/glimmer_global_q8_w3_gfx1101.hpp")
        for tok in ("v_add_f32_dpp", "kQ8Log2E", "isfinite(part_m[ml_idx])"):
            self.assertIn(tok, q8_w3)

        p15 = _read("engine/src/glimmer/hip/glimmer_rdna3_p15_pk_f16_kquant_asm_gfx1101.hpp")
        self.assertIn("v_exp_f32", p15)
        self.assertIn("__builtin_isfinite(s)", p15)
        self.assertIn("quad_perm:[1,0,3,2]", _read("engine/src/glimmer/hip/glimmer_rdna3_asm_verify_qkv_w6_gfx1101.hpp"))

        tq = _read("engine/src/glimmer/glimmer_turboquant_kv.hpp")
        self.assertIn("detail_q_avx2", tq)
        self.assertIn("_mm256_permutevar8x32_ps", tq)
        ca = _read("engine/src/glimmer/glimmer_cascade_attention.hpp")
        self.assertIn("load4_finite_pd", ca)
        self.assertIn("_mm256_fmadd_pd", ca)
        cb = _read("engine/src/glimmer/glimmer_cpu_backend.cpp")
        for tok in ("fast_exp_avx2", "struct RopeCache", "struct SamplerScratch"):
            self.assertIn(tok, cb)

        for folder in ("engine/src/kernels/cuda", "engine/src/prefill"):
            for p in sorted((REPO / folder).glob("*")):
                if p.suffix not in (".cu", ".cuh", ".hpp", ".cpp"):
                    continue
                for lineno, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                    if "__AMDGCN_WAVEFRONT_SIZE" in ln and "== 32" in ln and ln.lstrip().startswith(("#if", "#elif")):
                        self.assertIn("defined(__gfx1101__)", ln, f"Wave32 trap at {p.relative_to(REPO)}:{lineno}")

        qsa = _read("engine/src/kernels/cuda/qsa.cu")
        self.assertNotIn("const double sig = 1.0 / (1.0 + exp(-g));", qsa)
        self.assertIn("(ps & (ps - 1u)) == 0u", qsa)
        self.assertNotIn("rint((double)", _read("engine/src/kernels/cuda/quantize_act.cu"))
        self.assertGreaterEqual(_read("engine/src/prefill/kernels_gdn_hip_wmma.cuh").count("gw_safe_exp("), 10)
        q4g = _read("engine/src/q4lite/q4_glue.cu")
        self.assertIn("glue_env_cached", q4g)
        self.assertIn("s_logged.exchange(true", q4g)
        self.assertIn("thread_local std::vector<float> a_prelude;", _read("engine/src/core/alesha_v3_loop.cpp"))
        self.assertIn("(u & 0x7C00u) == 0x7C00u", _read("engine/src/kernels/cpu/kq_avx2.cpp"))

    def test_s11p37_preprocessor_and_wiring(self) -> None:
        marker = "(__AMDGCN_WAVEFRONT_SIZE == 32)))"
        bad_pp = []
        for p in sorted((REPO / "engine/src").rglob("*")):
            if p.suffix not in (".cu", ".cuh", ".hip", ".hpp", ".h", ".cpp", ".inl", ".inc"):
                continue
            for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if marker in line and line.lstrip().startswith("#if"):
                    tail = line.split(marker, 1)[1].strip()
                    if tail and not tail.startswith(("&&", "||", "//", "/*")):
                        bad_pp.append(f"{p.relative_to(REPO)}:{i} -> {tail[:40]}")
        self.assertEqual(bad_pp, [], f"Malformed #if lines found: {bad_pp}")

        checks = (
            ("engine/src/kernels/cpu/kq_avx2.cpp", "q4k_dot_2row_nt1"),
            ("engine/src/kernels/cpu/kq_avx2.cpp", "q6k_dot_2row_nt1"),
            ("engine/src/kernels/cpu/iq_avx2_rows.inl", "if constexpr (NT == 1)"),
            ("engine/src/kernels/cpu/expert.cpp", "std::atomic<int8_t> cached"),
            ("engine/src/core/kv_disk_backing.cpp", "local_crc_checks"),
            ("engine/src/core/session.cpp", "static const bool skip_timing"),
            ("engine/src/prefill/kernels_gdn_base.cuh", "gdn_base_safe_silu"),
            ("engine/src/prefill/kernels.cu", "pf_env_gr_upmix_4s"),
            ("engine/src/q4lite/q4_gdn_wmma.cu", "gw_safe_decay_exp"),
            ("engine/src/q4lite/q4_gdn_wmma_g12.inc", "wave32_reduce_sum_f32"),
            ("engine/src/kernels/cuda/i8_expert_kernels.cuh", "i8_silu_safe"),
            ("engine/src/kernels/cuda/native_flash_attn.cu", "fminf(fmaxf(diff, -103.972077f), 0.0f)"),
            ("engine/src/glimmer/glimmer_batched_lora_sgmv.hpp", "dot_q8_0_avx2"),
            ("engine/src/glimmer/glimmer_batched_lora_sgmv.hpp", "dot_fp32_avx2"),
            ("engine/src/glimmer/glimmer_dflash2_drafter.hpp", "struct ScratchBuffers"),
            ("engine/src/glimmer/glimmer_fused_down_residual.hpp", "thread_local std::vector<float> mid_san"),
            ("engine/src/glimmer/glimmer_flash_prefill_swa.hpp", "struct FlashPrefillScratch"),
            ("engine/src/glimmer/glimmer_gpu_sampler.hpp", "__shfl_up(prefix, offset, 32)"),
            ("engine/src/glimmer/hip/glimmer_w9_dual_head_attn8_gfx1101.hpp", "permlanex16_f32_w9"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "s_sudot4_m16_env"),
        )
        for rel, needle in checks:
            self.assertIn(needle, _read(rel), f"Missing {needle!r} in {rel}")

    def test_s11p38_deep_review_regressions(self) -> None:
        gdn_base = _read("engine/src/prefill/kernels_gdn_base.cuh")
        fn_start = gdn_base.find("float gdn_base_safe_silu(float s)")
        self.assertNotEqual(fn_start, -1)
        fn_body = gdn_base[fn_start : gdn_base.find("}", fn_start) + 1]
        self.assertNotIn("return gdn_base_safe_silu(s);", fn_body)
        self.assertIn("return s / (1.0f + __expf(-s));", fn_body)

        self.assertNotIn('std::getenv("STRATA_COLD_TRACE") != nullptr', _read("engine/src/prefill/prefill_run.inl"))
        pf_kern = _read("engine/src/prefill/kernels.cu")
        idx_qsa = pf_kern.find("pf_env_qsa_pair_reload")
        self.assertNotEqual(idx_qsa, -1)
        self.assertNotIn("static const", pf_kern[idx_qsa : idx_qsa + 220])

        q4_gdn = _read("engine/src/q4lite/q4_gdn_wmma.cu")
        idx_gw = q4_gdn.find("gw_safe_decay_exp")
        self.assertIn("0.0f", q4_gdn[idx_gw : idx_gw + 220])

        common_hip = _read("engine/src/kernels/hip/rdna3_gfx1101_common.hpp")
        self.assertIn('"+v"(dst)', common_hip)
        self.assertIn("__fmaf_rn", common_hip)

        lora_sgmv = _read("engine/src/glimmer/glimmer_batched_lora_sgmv.hpp")
        self.assertTrue("const uint8_t* a_bytes" in lora_sgmv or "std::memcpy" in lora_sgmv)
        self.assertIn("thread_local ScratchBuffers scratch_", _read("engine/src/glimmer/glimmer_dflash2_drafter.hpp"))
        self.assertIn("std::max(p, 0.99f)", _read("engine/src/glimmer/glimmer_dflash2_adaptive_tree.hpp"))
        self.assertIn("q6k_dot_2row_nt1", _read("engine/src/kernels/cpu/kq_avx2.cpp"))
        self.assertIn("ts_wave32_scan_inc_i32", _read("engine/src/kernels/cuda/qsa_select_topk_split_sample.cuh"))
        self.assertIn("rollback_slot_tag", _read("engine/src/core/conversation_snapshot.cpp"))
        self.assertIn("amax_ok", _read("engine/src/kernels/cpu/expert.cpp"))
        self.assertIn("_mm256_fmadd_ps", _read("engine/src/glimmer/glimmer_vocab_shortlist_lmhead.hpp"))
        self.assertIn("StackFrontier", _read("engine/src/glimmer/glimmer_mtp_tree_spec.hpp"))
        self.assertIn("scratch_hidden_", _read("engine/src/glimmer/glimmer_runtime_engine.hpp"))
        self.assertIn("__builtin_amdgcn_permlanex16", _read("engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip"))
        self.assertIn("__builtin_amdgcn_update_dpp", _read("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip"))

    def test_s11p39_ram_offload_and_safety_wiring(self) -> None:
        checks = (
            ("engine/src/glimmer/glimmer_vision_pipeline.hpp", "STRATA_GLIMMER_VISION_DYNAMIC_OFFLOAD"),
            ("engine/src/glimmer/glimmer_vision_pipeline.hpp", "evict_if_idle"),
            ("engine/src/glimmer/glimmer_vision_pipeline.hpp", "ensure_loaded_for_image_turn"),
            ("engine/src/glimmer/glimmer_vision_pipeline.hpp", "pre_mmproj_margin"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "STRATA_GLIMMER_PREFILL_CHUNK"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "select_prefill_chunk_sz"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "offload_df2_weights_for_prefill"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "restore_df2_weights_from_ram"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "rebind_slab_ptrs"),
            ("engine/src/glimmer/glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp", "set_demote_callback"),
            ("engine/src/glimmer/glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp", "used_bytes_ > budget - bytes"),
            ("engine/src/glimmer/glimmer_prefix_radix_cache.hpp", "used_pages_ > cfg_.max_pages - needed_pages"),
            ("engine/src/glimmer/glimmer_hybrid_kv_cache.hpp", "max_probes"),
            ("engine/src/glimmer/glimmer_q8_1_quant_fast.hpp", "std::clamp(std::nearbyint(scaled), -127.0f, 127.0f)"),
            ("engine/src/glimmer/glimmer_q8_1_quant_fast.hpp", "const double denom = mean_sq + static_cast<double>(safe_eps);"),
            ("engine/src/glimmer/glimmer_quant_dequant.hpp", "1.0f / 16777216.0f"),
            ("engine/src/glimmer/glimmer_json_grammar_masker.hpp", "any_in_range"),
            ("engine/src/glimmer/glimmer_http_server.hpp", 'json_extract_bool(body, "stream")'),
            ("engine/src/glimmer/glimmer_serve_sse_utils.hpp", "cp <= 0x10FFFFU"),
            ("engine/src/glimmer/glimmer_chat_template.hpp", "in_invoke_ = false;"),
            ("engine/src/glimmer/hip/glimmer_w8_wmma_mins_32row_gfx1101.hpp", "r += step;"),
            ("engine/src/glimmer/hip/glimmer_w11_dflash2_flat_qsa_gfx1101.hpp", "decision_.stride_bytes = expected_stride_bytes;"),
            ("engine/src/kernels/hip/rdna3_gfx1101_common.hpp", "0x0040u"),
            ("engine/src/core/kv_disk_backing.cpp", "n_blocks > max_blocks_ - start_block"),
            ("engine/src/core/layer_qsa_kv.inl", "sync on both HIP and CUDA before destroying pool"),
            ("engine/src/kernels/cuda/iq_kernels_rowdot.cuh", "__builtin_amdgcn_permlanex16(0, (int) v"),
            ("engine/src/kernels/cuda/router_top10.cu", "__hip_atomic_store(plan_err, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)"),
            ("engine/src/q4lite/q4_kv_elastic.cu", "h.clear();"),
            ("engine/src/q4lite/q4_mtp.cu", "row count overflows int"),
            ("engine/src/spec/controller.cpp", "kStrata0236Mask"),
            ("engine/src/core/expert_cache_lfu_env.inl", "STRATA_EXPERT_CACHE_LFU_GUARD"),
        )
        for rel, needle in checks:
            self.assertIn(needle, _read(rel), f"Missing {needle!r} in {rel}")

    def test_s11p41_glimmer_100tok_and_i8_gate_wiring(self) -> None:
        checks = (
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "kDefaultEnableIq3I8Wmma = false"),
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "resolve_iq3_i8_wmma_policy"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "launch_rmsnorm_batched_f16_i8"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "launch_post_norm_res_next_norm_batched_f16_i8"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "d_bffn_q8_i8_"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "STRATA_GLIMMER_DUMP_LOGITS_PATH"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "[IQ3_I8_WMMA]"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "rmsnorm_batched_f16_i8_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "post_norm_res_next_norm_batched_f16_i8_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "__builtin_amdgcn_readfirstlane"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "d_pos_ptr != nullptr"),
            ("engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp", "const int k0_off = is_hi ? 16 : 0;"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "PASS_DEFAULT_ON_READY"),
            ("proofs/lean/StrataSpeedQualityS11P41Proofs.lean", "theorem wmma_aswap_covers_both_halves"),
        )
        for rel, needle in checks:
            self.assertIn(needle, _read(rel), f"Missing {needle!r} in {rel}")
        # Verify Wave32 DPP bound_ctrl:1 bug is eliminated from max_f32 / min_i32 reductions
        for rel in (
            "engine/src/glimmer/hip/glimmer_rdna3_asm_global_q8_w5_gfx1101.hpp",
            "engine/src/glimmer/hip/glimmer_rdna3_p15_pk_f16_kquant_asm_gfx1101.hpp",
            "engine/src/glimmer/hip/glimmer_rdna3_asm_lmhead_lora_w5_gfx1101.hpp",
            "engine/src/glimmer/hip/glimmer_rdna3_asm_local_attn_w6_gfx1101.hpp",
        ):
            txt = _read(rel)
            self.assertNotIn("v_max_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1", txt, rel)
            self.assertNotIn("v_min_i32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1", txt, rel)

    def test_git_isolation_invariants(self) -> None:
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
                self.assertFalse(status.startswith("D"), f"Forbidden engine deletion: {path}")
            self.assertFalse(path.startswith("engine/include/strata/"), f"Forbidden public header edit: {path}")
            self.assertFalse(path.startswith("engine/src/mix/"), f"Forbidden mix edit: {path}")


if __name__ == "__main__":
    unittest.main()
