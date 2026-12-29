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
REPO_ROOT = REPO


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
        for code in ("0x401f", "0x201f", "0x101f", "0x081f", "0x041f"):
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
        self.assertNotIn("static const int kCached", iqc)
        self.assertIn("const int kCached", iqc)
        self.assertIn('std::getenv("STRATA_IQ_PREFETCH")', iqc)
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
        for tok in ("__shfl_xor", "kQ8Log2E", "isfinite(part_m[ml_idx])"):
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
        self.assertIn("strata::src_common::safe_silu_80_fast(s)", fn_body)
        self.assertIn("return xc / (1.0f + __expf(-xc));", _read("engine/src/common/device_math.cuh"))

        self.assertNotIn('std::getenv("STRATA_COLD_TRACE") != nullptr', _read("engine/src/prefill/prefill_run.inl"))
        pf_kern = _read("engine/src/prefill/kernels.cu")
        idx_qsa = pf_kern.find("pf_env_qsa_pair_reload")
        self.assertNotEqual(idx_qsa, -1)
        self.assertNotIn("static const", pf_kern[idx_qsa : idx_qsa + 220])

        q4_gdn = _read("engine/src/q4lite/q4_gdn_wmma.cu")
        idx_gw = q4_gdn.find("gw_safe_decay_exp")
        self.assertIn("strata::src_common::safe_decay_exp_f32(x)", q4_gdn[idx_gw : idx_gw + 220])
        self.assertIn("safe_exp_f32(g, -80.0f, 0.0f)", _read("engine/src/common/device_math.cuh"))

        common_hip = _read("engine/src/kernels/hip/rdna3_gfx1101_common.hpp")
        self.assertIn("acc0 = __fmaf_rn(a0, b0, acc0);", common_hip)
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
        self.assertIn("__builtin_amdgcn_permlanex16", _read("engine/src/glimmer/hip/glimmer_device_common.cuh"))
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
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "kDefaultEnableIq3I8Wmma = true"),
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

    def test_s11p42_wiring_and_safety_invariants(self) -> None:
        # 1. Core S11P42 kernel & safety fixes must stay wired in live files.
        checks = [
            (
                "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip",
                "__syncthreads();  // S11P42: guard WAR race before warp 0 overwrites s_red[0]",
            ),
            (
                "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip",
                "// S11P42: single-buffered LDS (21,248 B/CTA -> 3 CTAs/CU = 63,744 B <= 65,536 B)",
            ),
            (
                "engine/src/glimmer/hip/glimmer_rdna3_p15_pk_f16_kquant_asm_gfx1101.hpp",
                '"v_permlanex16_b32 %1, %0, -1, -1\\n\\t"',
            ),
            (
                "engine/src/glimmer/glimmer_e2e_runner.cpp",
                "destroy_target_graphs();  // S11P42: avoid dangling graph pointers on scratch growth",
            ),
            (
                "engine/src/glimmer/glimmer_e2e_runner.cpp",
                "// S11P42: fuse layer-51 post_ffw_norm + residual + final output_norm in one launch.",
            ),
            (
                "proofs/lean/StrataSpeedQualityS11P42Proofs.lean",
                "theorem i8_single_lds_3cta_fit",
            ),
            (
                "proofs/lean/StrataSpeedQualityS11P42Proofs.lean",
                "theorem pf64_aswap_bijection",
            ),
            (
                "proofs/lean/StrataSpeedQualityS11P42Proofs.lean",
                "theorem swa_ring_step_eq_mod",
            ),
        ]
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8")
            self.assertIn(needle, txt, f"Missing S11P42 invariant in {rel}: {needle}")

        # S11P42: gate and up weight fragments are serialized by a compiler
        # schedule barrier to keep peak VGPR pressure bounded.
        df2_hip = _read("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip")
        gate_idx = df2_hip.find(
            "const iq3_i8x16_t bg_own = iq3_i8_decode_fragment(qg_half, auxg, is_hi, grid_ptr);"
        )
        self.assertNotEqual(gate_idx, -1)
        barrier_idx = df2_hip.find("__builtin_amdgcn_sched_barrier(0);", gate_idx)
        self.assertNotEqual(barrier_idx, -1)
        up_idx = df2_hip.find(
            "const iq3_i8x16_t bu_own = iq3_i8_decode_fragment(qu_half, auxu, is_hi, grid_ptr);",
            barrier_idx,
        )
        self.assertNotEqual(up_idx, -1)

        # 2. Regression ban on v_permlanex16_b32 0, 0 in p15 ASM header.
        p15_txt = (
            REPO / "engine/src/glimmer/hip/glimmer_rdna3_p15_pk_f16_kquant_asm_gfx1101.hpp"
        ).read_text(encoding="utf-8")
        self.assertNotIn("v_permlanex16_b32 %1, %0, 0, 0", p15_txt)

        # 3. Lean S11P42 proof must have zero sorry/axiom in code.
        lean_raw = (REPO / "proofs/lean/StrataSpeedQualityS11P42Proofs.lean").read_text(encoding="utf-8")
        lean_txt = "\n".join(re.sub(r"--.*$", "", ln) for ln in lean_raw.splitlines())
        self.assertNotIn("sorry", lean_txt)
        self.assertNotIn("axiom ", lean_txt)

    def test_s11p43_s11p44_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "gemm_wmma_q8_0_kv_pair_part_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "gqa_attn_flash2_swa_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "gemm_wmma_q4k_qkv_m16_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "gqa_attn_flash2_q8_verify_splitk_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "store_head128_q8_i8_packed_w32"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "dequant_q4k_16_u4_h2"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_SWA_FLASH2", false)'),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_Q4K_DB_H2", false)'),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "h_block16_pinned_"),
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "inline constexpr bool kDefaultEnableIq3I8Wmma = true;"),
        )
        for rel, needle in checks:
            self.assertIn(needle, _read(rel), f"Missing s11p43/s11p44 invariant in {rel}: {needle}")

    def test_s11p45_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "quantize_store_head128_q4_w32"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "qknorm_kvstore_q4_batched_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "gqa_attn_flash2_q4_prefill_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "gqa_attn_flash2_q4_verify_splitk_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "gqa_attn_q4_splitk_decode_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "tree_kv_compact_accepted_q4_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "rmsnorm_batched_f16_i8_vec4_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "post_norm_res_next_norm_batched_f16_i8_vec4_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "df2_bidir_attn_flash2_gqa4_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "df2_pack_tap_f16_vec4_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_NORM_I8_VEC4", false)'),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_DF2_ATTN_FLASH2", false)'),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hpp", "inline constexpr std::size_t kKvQ4HeadBytes = 72ULL;"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", 'std::getenv("STRATA_GLIMMER_GLOBAL_KV_Q4")'),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "launch_gqa_attn_flash2_q8_prefill("),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "launch_gqa_attn_flash2_q4_prefill("),
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "inline constexpr bool kDefaultEnableIq3I8Wmma = true;"),
            ("proofs/lean/StrataSpeedQualityS11P45Proofs.lean", "theorem largestPaddedBlockScale_sound"),
            ("proofs/lean/StrataSpeedQualityS11P45Proofs.lean", "theorem glimmer_nvfp4_vs_dflash2_fp8_padded_scale"),
            ("proofs/lean/StrataSpeedQualityS11P45Proofs.lean", "theorem glimmer_q4_0_global_kv_bytes"),
        )
        for rel, needle in checks:
            self.assertIn(needle, _read(rel), f"Missing s11p45 invariant in {rel}: {needle}")

    def test_s11p46_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "gqa_attn_q8_splitk_decode_single_launch_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "gqa_attn_q4_splitk_decode_single_launch_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "df2_gemm_wmma_q4k_fused_gu_silu_m16_direct_a_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "df2_topk16_part_vec4_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "df2_inject_kv_5layers_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "neg_log2_theta_div64"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH", false)'),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_DF2_GU_DIRECT_A", false)'),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_DF2_TOPK_VEC4", false)'),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_IQ3_I8_GRID_CONST", false)'),
            ("engine/src/glimmer/glimmer_dflash2_adaptive_width.hpp", 'std::getenv("STRATA_GLIMMER_ADAPTIVE_DRAFT_WIDTH")'),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", 'std::getenv("STRATA_GLIMMER_DF2_CTX_KV_BATCH5")'),
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "inline constexpr bool kDefaultEnableIq3I8Wmma = true;"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p46"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P46"),
        )
        for rel, needle in checks:
            self.assertIn(needle, _read(rel), f"Missing s11p46 invariant in {rel}: {needle}")

    def test_s11p47_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "gqa_attn_flash2_q8_verify_splitk_single_launch_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "gqa_attn_flash2_q4_verify_splitk_single_launch_kernel"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_Q4K_NT_STAGGER", false)'),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH", false)'),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "d_verify_splitk_tickets_"),
            ("engine/src/kernels/cuda/qsa_decode_attn.cu", 'std::getenv("STRATA_ATTN_V3")'),
            ("engine/src/q4lite/q4_elastic.cu", 'elastic_env_flag_cached(slot, "STRATA_Q4_ASYNC_ELASTIC")'),
            ("engine/src/program/generate.cpp", 'std::getenv("STRATA_COALESCE_COLD_DF2")'),
            ("engine/src/core/conversation_copy.hpp", "inline cudaError_t hip_bounce_buffer(void*& out)"),
            ("terminal/serve/server.py", "self.recent_reasoning"),
            ("terminal/serve/server.py", "self.think_eos_ban = False"),
            ("terminal/serve/server.py", "self.reasoning_soft_landing = False"),
            ("terminal/serve/server_parts/http_sampling.py", '"preserve_thinking"'),
            ("terminal/serve/oomd_pacer.py", "def in_user_namespace("),
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "inline constexpr bool kDefaultEnableIq3I8Wmma = true;"),
            ("proofs/lean/StrataSpeedQualityS11P47Proofs.lean", "theorem q4k_phase_bijective"),
            ("proofs/lean/StrataSpeedQualityS11P47Proofs.lean", "theorem splitCounter_self_rearm_resets"),
            ("proofs/lean/StrataSpeedQualityS11P47Proofs.lean", "theorem hostPinCeiling_le_all"),
            ("proofs/lean/StrataSpeedQualityS11P47Proofs.lean", "theorem bounce_chunk_no_cross"),
            ("proofs/lean/StrataSpeedQualityS11P47Proofs.lean", "theorem no_pressure_no_limit_skips_drop"),
            ("tests/test_speed_quality_s11p47.cpp", "void test_s11p47_safety_guards()"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p47"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P47"),
        )
        for rel, needle in checks:
            self.assertIn(needle, _read(rel), f"Missing s11p47 invariant in {rel}: {needle}")

        lean_raw = _read("proofs/lean/StrataSpeedQualityS11P47Proofs.lean")
        lean_no_block = re.sub(r"/-.*?-/", "", lean_raw, flags=re.DOTALL)
        lean_txt = "\n".join(re.sub(r"--.*$", "", ln) for ln in lean_no_block.splitlines())
        self.assertNotRegex(lean_txt, r"\bsorry\b")
        self.assertNotRegex(lean_txt, r"\baxiom\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_txt, flags=re.MULTILINE)), 51)

    def test_s11p48_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_IQ3_NT_STAGGER", false)'),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", 'read_env_bool("STRATA_GLIMMER_Q4K_NT_STAGGER", false)'),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "iq3_ld_u16"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "d_verify_splitk_tickets_"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "draft_graph_exec_m8_"),
            ("engine/src/glimmer/hip/glimmer_attention_gfx1101.hip", "isfinite(l_sum)"),
            ("engine/src/glimmer/hip/glimmer_mckp_q3k_iq3s_gfx1101.hip", "exp2f("),
            ("engine/src/program/generate.cpp", "STRATA_PLE_BONUS_EARLY"),
            ("terminal/serve/server.py", 'elif path in ("/tokenize", "/v1/tokenize"):'),
            ("terminal/serve/server.py", "_jpeg_exif_rotated_fast"),
            ("terminal/serve/responses.py", "def _clone_item("),
            ("terminal/strata_cli/launch/runner.py", 's.vision == "cpu"'),
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "inline constexpr bool kDefaultEnableIq3I8Wmma = true;"),
            ("tests/test_speed_quality_s11p48.cpp", "void test_iq3_q4k_kphase_stagger_bijection_full_coverage()"),
            ("tests/test_speed_quality_s11p48.cpp", "void test_verify_splitk_tickets_bounds_and_zero_aliasing()"),
            ("tests/test_speed_quality_s11p48.cpp", "void test_nt_stagger_flags_default_off()"),
            ("tests/test_speed_quality_s11p48.cpp", "void test_suffix_drafter_multitable_clear_and_attn_v3_empty()"),
            ("tests/test_speed_quality_s11p48.cpp", "void test_v0237_7341_tokenize_detokenize_caps()"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p48"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P48"),
            ("tools/ci_hardware_free_all.py", "S11P48_LEAN_PROOFS_REL_PATH"),
        )
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, txt, f"{rel} missing {needle}")
        lean_txt = (REPO / "proofs/lean/StrataSpeedQualityS11P48Proofs.lean").read_text(encoding="utf-8")
        self.assertNotRegex(lean_txt, r"\bsorry\b")
        self.assertNotRegex(lean_txt, r"\badmit\b")
        self.assertNotRegex(lean_txt, r"\baxiom\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_txt, flags=re.MULTILINE)), 16)

    def test_s11p49_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("terminal/serve/server.py", "def all_cached(self, sources: list, *, strict: bool = False)"),
            ("terminal/serve/server.py", "strict=True"),
            ("terminal/serve/test_vision_elastic.py", "test_an_invalid_picture_never_starts_the_reader"),
            ("terminal/serve/test_vision_tool_image.py", "test_an_invalid_tool_picture_never_starts_the_reader"),
            ("engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip", "s_sum2[8]"),
            ("engine/src/glimmer/hip/glimmer_device_common.cuh", "0xff800000u"),
            ("engine/src/glimmer/hip/glimmer_global_q8_w3_gfx1101.hpp", "isfinite(dot)"),
            ("engine/src/glimmer/hip/glimmer_df2_draft_fused_gfx1101.hpp", "df2_conv_s1_res_rmsnorm_f16_kernel"),
            ("engine/src/glimmer/hip/glimmer_verify_w3_iq3_gfx1101.hpp", "tile_valid"),
            ("engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp", "isfinite"),
            ("engine/src/glimmer/hip/glimmer_pf64_kv_q8_gfx1101.hpp", "safe_n_row"),
            ("engine/src/glimmer/hip/glimmer_pf64_wave2_gfx1101.hpp", "bool nt_stagger = false"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "/*bn=*/0, nt_stagger"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "const bool grp_valid = (grp * 16 < N) && (N > 0);"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "bool sync_after_commit = true"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "kv_part_bytes"),
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "inline constexpr bool kDefaultEnableIq3I8Wmma = true;"),
            ("tests/test_speed_quality_s11p49.cpp", "void test_partial_n_wmma_safe_row_and_alignment()"),
            ("tests/test_speed_quality_s11p49.cpp", "void test_pf64_w2_and_direct_a_nt_stagger_bijection()"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p49"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P49"),
            ("tools/ci_hardware_free_all.py", "S11P49_LEAN_PROOFS_REL_PATH"),
        )
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, txt, f"{rel} missing {needle}")
        q8_txt = (REPO / "engine/src/glimmer/hip/glimmer_global_q8_w3_gfx1101.hpp").read_text(encoding="utf-8")
        self.assertNotIn("asm volatile", q8_txt, "glimmer_global_q8_w3_gfx1101.hpp must not contain raw asm volatile")
        lean_txt = (REPO / "proofs/lean/StrataSpeedQualityS11P49Proofs.lean").read_text(encoding="utf-8")
        self.assertNotRegex(lean_txt, r"\bsorry\b")
        self.assertNotRegex(lean_txt, r"\badmit\b")
        self.assertNotRegex(lean_txt, r"\baxiom\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_txt, flags=re.MULTILINE)), 16)

    def test_s11p50_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "inline constexpr bool kDefaultEnableIq3I8Wmma = true;"),
            ("engine/src/glimmer/hip/glimmer_attention_gfx1101.hip", "constexpr double kNegLog2ThetaOverHalfD = -0.29580575889569022;"),
            ("engine/src/glimmer/glimmer_dflash2_drafter.hpp", "weights_valid()"),
            ("engine/src/glimmer/glimmer_serve_prefix_reuse.hpp", "if (current_lora_epoch < lora_epoch)"),
            ("engine/src/glimmer/glimmer_http_server.hpp", "std::atomic<int> listen_fd_{-1};"),
            ("tests/test_speed_quality_s11p50.cpp", "test_dflash2_drafter_validation_and_vocab_loop"),
            ("terminal/serve/test_s11p50_serve_hardening.py", "TestWaveS11P50ServeHardening"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p50"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P50"),
            ("tools/ci_hardware_free_all.py", "S11P50_LEAN_PROOFS_REL_PATH"),
        )
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, txt, f"{rel} missing {needle}")
        mckp_txt = (REPO / "engine/src/glimmer/hip/glimmer_mckp_q3k_iq3s_gfx1101.hip").read_text(encoding="utf-8")
        self.assertNotIn("asm volatile", mckp_txt, "glimmer_mckp_q3k_iq3s_gfx1101.hip must not contain raw asm volatile")
        lean_txt = (REPO / "proofs/lean/StrataSpeedQualityS11P50Proofs.lean").read_text(encoding="utf-8")
        self.assertNotRegex(lean_txt, r"\bsorry\b")
        self.assertNotRegex(lean_txt, r"\badmit\b")
        self.assertNotRegex(lean_txt, r"\baxiom\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_txt, flags=re.MULTILINE)), 16)

    def test_s11p51_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "inline constexpr bool kDefaultEnableIq3I8Wmma = true;"),
            ("terminal/serve/server.py", "def _rx7800xt_linux_conversation_cache_args("),
            ("terminal/strata_cli/launch/runner.py", "def check_linux_zram_swappiness("),
            ("tools/SERVE-RX7800XT-LINUX.sh", "128k-balanced)"),
            ("tools/TUNE-HIPBLASLT-SAFE-LINUX.sh", "--workspace-mib"),
            ("tools/rx7800xt_hipblaslt_100500_calibrator.py", "HIPBLASLT_ROCM102_VERSION = 100500"),
            ("engine/src/glimmer/glimmer_serve_sse_utils.hpp", "format_sse_keepalive()"),
            ("engine/src/glimmer/glimmer_http_server.hpp", "sse_keepalive_interval_ms"),
            ("engine/src/glimmer/glimmer_serve_prefix_reuse.hpp", "plan_n_minus_1_checkpoint("),
            ("engine/src/glimmer/glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp", "kDefaultMaxPinned"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", 'std::strcmp(reason, "error") == 0'),
            ("tests/test_speed_quality_s11p51.cpp", "test_dual_pin_prompt_cache_retention"),
            ("terminal/serve/test_s11p51_redstrata_linux_opt.py", "TestWaveS11P51RedStrataLinuxOpt"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p51"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P51"),
            ("tools/ci_hardware_free_all.py", "S11P51_LEAN_PROOFS_REL_PATH"),
        )
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, txt, f"{rel} missing {needle}")
        lean_txt = (REPO / "proofs/lean/StrataSpeedQualityS11P51Proofs.lean").read_text(encoding="utf-8")
        lean_code = re.sub(r"/-.*?-/", "", lean_txt, flags=re.S)
        lean_code = re.sub(r"--.*?$", "", lean_code, flags=re.M)
        self.assertNotRegex(lean_code, r"\bsorry\b")
        self.assertNotRegex(lean_code, r"\badmit\b")
        self.assertNotRegex(lean_code, r"\baxiom\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_code, flags=re.M)), 16)

    def test_s11p52_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "inline constexpr bool kDefaultEnableIq3I8Wmma = true;"),
            ("engine/src/glimmer/glimmer_dflash2_specter_cost_model.hpp", "kDefaultEnableSpecterCostModel = false;"),
            ("engine/src/glimmer/glimmer_quest_page_pruner.hpp", "kDefaultEnableQuestPagePrune = false;"),
            ("tests/test_speed_quality_s11p52.cpp", "test_sampler_full_vocab_top_k"),
            ("tests/test_speed_quality_s11p52.cpp", "test_cost_model_k_star_monotonicity"),
            ("tests/test_speed_quality_s11p52.cpp", "test_quest_non_eviction_page_pruner"),
            ("tests/test_speed_quality_s11p52.cpp", "test_bf16_rne_nan_inf_and_softcap_and_q4_silu"),
            ("tests/test_speed_quality_s11p52.cpp", "test_zram_vs_disk_swap_policy_partition"),
            ("terminal/serve/test_s11p52_optimizations.py", "TestWaveS11P52Optimizations"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p52"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P52"),
            ("tools/ci_hardware_free_all.py", "S11P52_LEAN_PROOFS_REL_PATH"),
        )
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, txt, f"{rel} missing {needle}")
        lean_txt = (REPO / "proofs/lean/StrataSpeedQualityS11P52Proofs.lean").read_text(encoding="utf-8")
        lean_code = re.sub(r"/-.*?-/", "", lean_txt, flags=re.S)
        lean_code = re.sub(r"--.*?$", "", lean_code, flags=re.M)
        self.assertNotRegex(lean_code, r"\bsorry\b")
        self.assertNotRegex(lean_code, r"\badmit\b")
        self.assertNotRegex(lean_code, r"\baxiom\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_code, flags=re.M)), 18)

    def test_s11p53_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("engine/src/glimmer/glimmer_rx7800xt_guard.hpp", "inline constexpr bool kDefaultEnableIq3I8Wmma = true;"),
            ("engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp", "kDefaultLmheadW3NtWeights = false;"),
            ("engine/src/glimmer/glimmer_dflash2_drafter.hpp", "kDefaultEnableProposerPenaltyAlign = false;"),
            ("engine/src/glimmer/glimmer_dflash2_adaptive_tree.hpp", "enable_specter_cost_model"),
            ("engine/src/glimmer/glimmer_turboquant_kv.hpp", "-0.241537f"),
            ("tests/test_speed_quality_s11p53.cpp", "test_turboquant4_lloyd_max_codebook"),
            ("tests/test_speed_quality_s11p53.cpp", "test_dflash2_proposer_penalty_alignment"),
            ("tests/test_speed_quality_s11p53.cpp", "test_sse_wait_window_uint64_max_termination"),
            ("terminal/serve/test_s11p53_optimizations.py", "TestWaveS11P53Optimizations"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p53"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P53"),
            ("tools/ci_hardware_free_all.py", "S11P53_LEAN_PROOFS_REL_PATH"),
        )
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, txt, f"{rel} missing {needle}")
        lean_txt = (REPO / "proofs/lean/StrataSpeedQualityS11P53Proofs.lean").read_text(encoding="utf-8")
        lean_code = re.sub(r"/-.*?-/", "", lean_txt, flags=re.S)
        lean_code = re.sub(r"--.*?$", "", lean_code, flags=re.M)
        self.assertNotRegex(lean_code, r"\bsorry\b")
        self.assertNotRegex(lean_code, r"\badmit\b")
        self.assertNotRegex(lean_code, r"\baxiom\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_code, flags=re.M)), 20)

    def test_git_isolation_invariants(self) -> None:
        has_ref = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "s11p25_8464dac_baseline"],
            cwd=REPO,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
        if not has_ref:
            self.skipTest("baseline ref s11p25_8464dac_baseline not present in shallow clone")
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


    def test_s11p54_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("engine/src/glimmer/glimmer_serve.hpp", "detail::json_extract_number(body, \"temperature\")"),
            ("engine/src/glimmer/glimmer_http_server.hpp", "KeepaliveJoinGuard"),
            ("engine/src/glimmer/glimmer_hip_graph_bucket_cache.hpp", "uint32_t kv_bucket = 0u;"),
            ("engine/src/glimmer/glimmer_w8_exclusive_vram_arena_gfx1101.hpp", "sat_mul_u64"),
            ("engine/src/prefill/hipblaslt_tuning.hpp", "(file_version / 100000) == (runtime_version / 100000)"),
            ("tests/test_speed_quality_s11p54.cpp", "test_glimmer_serve_json_extract_number_temperature"),
            ("tests/test_speed_quality_s11p54.cpp", "test_hip_graph_bucket_key_kv_bucket"),
            ("terminal/serve/test_s11p54_optimizations.py", "TestS11P54Optimizations"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p54"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P54"),
            ("tools/ci_hardware_free_all.py", "S11P54_LEAN_PROOFS_REL_PATH"),
        )
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, txt, f"{rel} missing {needle}")
        lean_txt = (REPO / "proofs/lean/StrataSpeedQualityS11P54Proofs.lean").read_text(encoding="utf-8")
        lean_code = re.sub(r"/-.*?-/", "", lean_txt, flags=re.S)
        lean_code = re.sub(r"--.*", "", lean_code)
        self.assertNotRegex(lean_code, r"\b(?:sorry|admit|axiom)\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_code, flags=re.M)), 20)

    def test_s11p55_wiring_and_safety_invariants(self) -> None:
        checks = (
            ("engine/src/glimmer/glimmer_prefix_radix_cache.hpp", "curr_was_in_lru"),
            ("engine/src/glimmer/glimmer_hip_backend.hpp", "has_observed_stack_sig_"),
            ("engine/src/glimmer/glimmer_gpu_sampler.hpp", "clamped_min_p"),
            ("engine/src/glimmer/glimmer_weight_loader.hpp", "staged_tensors"),
            ("engine/src/glimmer/glimmer_json_grammar_masker.hpp", "utf8_rem_"),
            ("engine/src/glimmer/glimmer_hybrid_kv_cache.hpp", "page_bytes <= (cap - pinned_hot_kv_bytes)"),
            ("engine/src/glimmer/glimmer_memory_planner.hpp", "(deficit / per_layer) + ((deficit % per_layer) != 0ULL ? 1ULL : 0ULL)"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "__threadfence()"),
            ("tests/test_speed_quality_s11p55.cpp", "test_radix_cache_no_self_cycle_on_eviction"),
            ("terminal/serve/test_s11p55_optimizations.py", "TestS11P55Optimizations"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p55"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P55"),
            ("tools/ci_hardware_free_all.py", "S11P55_LEAN_PROOFS_REL_PATH"),
        )
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, txt, f"{rel} missing {needle}")
        lean_txt = (REPO / "proofs/lean/StrataSpeedQualityS11P55Proofs.lean").read_text(encoding="utf-8")
        lean_code = re.sub(r"/-.*?-/", "", lean_txt, flags=re.S)
        lean_code = re.sub(r"--.*", "", lean_code)
        self.assertNotRegex(lean_code, r"\b(?:sorry|admit|axiom)\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_code, flags=re.M)), 20)


    def test_s11p56_wiring_and_safety_invariants(self) -> None:
        reuse = _strip_cpp_comments(_read("engine/src/glimmer/glimmer_serve_prefix_reuse.hpp"))
        self.assertRegex(reuse, r"total\s*>\s*max_cached_tokens\s*\)\s*\{\s*cached_tokens\.clear\(\);")
        checks = (
            ("engine/src/glimmer/hip/glimmer_w9_gpu_direct_taps_gfx1101.hpp", "if (!binding.is_valid() || drafter_input == nullptr)"),
            ("engine/src/glimmer/hip/glimmer_df2_draft_fused_gfx1101.hpp", "(g_raw < n_groups) ? g_raw : (n_groups - 1)"),
            ("engine/src/glimmer/hip/glimmer_verify_w2_gfx1101.hpp", "if (isfinite(dot))"),
            ("engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp", "(K & 255)"),
            ("engine/src/glimmer/glimmer_radix_topk_safe_sample.hpp", "kNonFiniteFloor"),
            ("engine/src/glimmer/glimmer_chunked_prefill_scheduler.hpp", "sat_mul_sz"),
            ("engine/src/glimmer/glimmer_layer_offload_prefetch.hpp", "safe_alpha"),
            ("engine/src/glimmer/glimmer_control_vector.hpp", "std::vector<float> staged(kHiddenSize)"),
            ("engine/src/glimmer/glimmer_kv_page_compactor.hpp", "pool_.free(phys)"),
            ("engine/src/glimmer/glimmer_dflash2_speculative.hpp", "!std::isfinite(temperature)"),
            ("engine/src/glimmer/glimmer_continuous_batch_manager.hpp", "required_free_u64"),
            ("terminal/serve/server_parts/http_sampling.py", "for src_dict in sources:"),
            ("terminal/strata_control/tune_knobs.py", "must be a finite number"),
            ("terminal/strata_control/hipblaslt_tuning.py", "UnicodeDecodeError"),
            ("terminal/serve/structured.py", "RecursionError"),
            ("tests/test_speed_quality_s11p56.cpp", "test_w9_unaligned_vec4_load"),
            ("terminal/serve/test_s11p56_optimizations.py", "TestS11P56Optimizations"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p56"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P56"),
            ("tools/ci_hardware_free_all.py", "S11P56_LEAN_PROOFS_REL_PATH"),
        )
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, txt, f"{rel} missing {needle}")
        lean_txt = (REPO / "proofs/lean/StrataSpeedQualityS11P56Proofs.lean").read_text(encoding="utf-8")
        lean_code = re.sub(r"/-.*?-/", "", lean_txt, flags=re.S)
        lean_code = re.sub(r"--.*", "", lean_code)
        self.assertNotRegex(lean_code, r"\b(?:sorry|admit|axiom)\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_code, flags=re.M)), 20)

    def test_s11p57_wiring_and_safety_invariants(self) -> None:
        """Wave s11p57: GSQ-RCO 14-type mixed-precision GGUF support, CPU-resident BF16 token_embd,
        IQ4_XS/IQ3_S/Q3_K LM-Head, opt-in Wave32 HIP header, and 20 pure Core Lean 4 theorems."""
        checks = (
            ("engine/src/glimmer/glimmer_mckp_quant_dispatch.hpp", "kQ2_0 = 42"),
            ("engine/src/glimmer/glimmer_mckp_quant_dispatch.hpp", "is_gsq_rco_14_type"),
            ("engine/src/glimmer/glimmer_mckp_quant_dispatch.hpp", "sizeof(block_q2_0)"),
            ("engine/src/glimmer/glimmer_mckp_quant_dispatch.hpp", "sizeof(block_iq1_m)"),
            ("engine/src/glimmer/glimmer_gguf_schema.hpp", "case 42: qk = 64;  bb = 18;"),
            ("engine/src/glimmer/glimmer_memory_planner.hpp", "kGsqRcoIq3Xxs"),
            ("engine/src/glimmer/glimmer_memory_planner.hpp", "preset_7800xt_gsq_rco_iq3xxs"),
            ("engine/src/glimmer/glimmer_fused_down_residual.hpp", "fused_down_residual_rmsnorm_q8_1_quant"),
            ("engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp", "kDefaultGsqRcoMixedEnabled = false"),
            ("engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp", "STRATA_GLIMMER_GSQ_RCO_MIXED"),
            ("engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp", "enum class LmHeadQuantW3"),
            ("engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp", "sanitize_logit_w3"),
            ("engine/src/glimmer/glimmer_vocab_shortlist_lmhead.hpp", "lmhead_row_bytes_for_ggml_type"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "case 42: blk = 64ULL;  bpb = 18ULL;"),
            ("terminal/strata_control/gguf_preflight.py", "GSQ_RCO_14_TYPES"),
            ("terminal/strata_control/gguf_preflight.py", "estimate_gsq_rco_vram_split"),
            ("tests/test_speed_quality_s11p57.cpp", "test_gsq_rco_14_type_specs_and_alignment"),
            ("terminal/serve/test_s11p57_optimizations.py", "TestS11P57Optimizations"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p57"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P57"),
            ("tools/ci_hardware_free_all.py", "S11P57_LEAN_PROOFS_REL_PATH"),
        )
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, txt, f"{rel} missing {needle}")
        lean_txt = (REPO / "proofs/lean/StrataSpeedQualityS11P57Proofs.lean").read_text(encoding="utf-8")
        lean_code = re.sub(r"/-.*?-/", "", lean_txt, flags=re.S)
        lean_code = re.sub(r"--.*", "", lean_code)
        self.assertNotRegex(lean_code, r"\b(?:sorry|admit|axiom)\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_code, flags=re.M)), 20)

    def test_s11p58_wiring_and_safety_invariants(self) -> None:
        """Wave s11p58: All 8 GSQ-RCO Wave32 HIP GEMV kernels + unified launcher,
        quantized LM-Head host/HIP fused softcap+argmax (Q4_K/IQ4_XS/IQ3_S/Q3_K),
        per-tensor Tile16 repack & sibling fusion guards, CPU-resident token_embd VRAM=0
        wiring, and 20 pure Core Lean 4 theorems."""
        checks = (
            ("engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp", "gsq_rco_mixed_dispatch_spec"),
            ("engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp", "launch_gsq_rco_gemv_wave32"),
            ("engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp", "gsq_rco_gemv_iq4_xs_wave32_kernel"),
            ("engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp", "gsq_rco_gemv_iq1_m_wave32_kernel"),
            ("engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp", "dequant_lmhead_row_dot_f32_host"),
            ("engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp", "lmhead_quant_fused_softcap_argmax_w3_host"),
            ("engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp", "launch_lmhead_quant_fused_softcap_argmax_w3"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "can_fuse_ffn_gu()"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "STRATA_GLIMMER_EMBD_CPU"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "repack_by_qtype"),
            ("engine/src/glimmer/glimmer_gguf_streaming_bridge.hpp", "bool cpu_resident = false;"),
            ("engine/src/glimmer/glimmer_gguf_streaming_bridge.hpp", "total_cpu_ram_bytes"),
            ("engine/src/glimmer/glimmer_memory_planner.hpp", "resolved_token_embd"),
            ("engine/src/glimmer/glimmer_weight_loader.hpp", "plan.resolved_token_embd == mem::Residency::kPinnedHostRam"),
            ("tests/test_speed_quality_s11p58.cpp", "test_lmhead_quant_host_all4"),
            ("terminal/serve/test_s11p58_optimizations.py", "TestS11P58Optimizations"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p58"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P58"),
            ("tools/ci_hardware_free_all.py", "S11P58_LEAN_PROOFS_REL_PATH"),
        )
        for rel, needle in checks:
            txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, txt, f"{rel} missing {needle}")
        lean_txt = (REPO / "proofs/lean/StrataSpeedQualityS11P58Proofs.lean").read_text(encoding="utf-8")
        lean_code = re.sub(r"/-.*?-/", "", lean_txt, flags=re.S)
        lean_code = re.sub(r"--.*", "", lean_code)
        self.assertNotRegex(lean_code, r"\b(?:sorry|admit|axiom)\b")
        self.assertGreaterEqual(len(re.findall(r"^\s*(?:private\s+)?theorem\s+", lean_code, flags=re.M)), 20)

    def test_s11p59_wiring_and_safety_invariants(self) -> None:
        checks = [
            ("engine/src/glimmer/glimmer_cpu_embd_lookup.hpp", "lookup_embd_row"),
            ("engine/src/glimmer/glimmer_cpu_embd_lookup.hpp", "lookup_embd_batch"),
            ("engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp", "gemm_mixed_host_ref"),
            ("engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp", "launch_gsq_rco_gemm_wave32"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hpp", "launch_gsq_rco_gemv_wave32"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hpp", "launch_gsq_rco_gemm_wave32"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hpp", "launch_lmhead_quant_fused_softcap_argmax_w3"),
            ("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip", "launch_gsq_rco_gemm_wave32"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "upload_cpu_embd_row"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "dispatch_gemv_mixed_f32"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "dispatch_proj_batched_by_qtype"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "try_lmhead_quant_argmax_batched"),
            ("terminal/strata_control/gguf_preflight.py", "recommend_gsq_rco_runtime_env"),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", '"s11p59"'),
            ("tools/rx7800xt_glimmer_i8_quality_gate.py", "OPTIONAL_HOST_TEST_S11P59"),
            ("tools/ci_hardware_free_all.py", "S11P59_LEAN_PROOFS_REL_PATH"),
        ]
        for rel, needle in checks:
            text = (REPO / rel).read_text(encoding="utf-8")
            self.assertIn(needle, text, f"missing {needle!r} in {rel}")
        lean_text = (REPO / "proofs/lean/StrataSpeedQualityS11P59Proofs.lean").read_text(encoding="utf-8")
        cleaned = re.sub(r"/-.*?-/", "", lean_text, flags=re.S)
        cleaned = re.sub(r"--.*", "", cleaned)
        self.assertNotRegex(cleaned, r"\b(?:sorry|admit|axiom)\b")
        theorems = re.findall(r"\btheorem\s+[A-Za-z0-9_]+", cleaned)
        self.assertGreaterEqual(len(theorems), 20)


    def test_s11p60_wiring_and_safety_invariants(self) -> None:
        """Wave s11p60: 10-track adversarial perf & correctness wave."""
        checks = [
            ("engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp", "i += WARPS * 32"),
            ("engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp", "kXStride = kStageX ? 256 : 16"),
            ("engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp", "hipGetLastError() == hipSuccess"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "use_df2_draft_graph_"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "df2_lmhead_fused_ == 2 && qtype_lm_head_ == 12U"),
            ("engine/src/glimmer/glimmer_e2e_runner.cpp", "(5 * L <= 320)"),
            ("engine/src/glimmer/hip/glimmer_global_q8_w3_gfx1101.hpp", "if (p > 0.0f)"),
            ("engine/src/glimmer/hip/glimmer_device_common.cuh", "0x108, 0xf, 0xf, false"),
            ("engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip", "rope_theta > 0.0f"),
            ("engine/src/glimmer/glimmer_http_server.hpp", "send_iov_all"),
            ("engine/src/prefill/gdn_chunk.cu", "bool prof = prof_init;"),
            ("engine/src/prefill/qsa_prompt_attn_wave2_gfx1101.hpp", "STRATA_QSA_W2_HD"),
            ("engine/src/q4lite/q4_attn.cu", "std::min(256, max_n)"),
            ("engine/src/q4lite/q4_attn.cu", "if (pos_i < 0) return;"),
            ("engine/src/core/verify_runtime.inl", "std::atomic<bool> g_commit_async{false};"),
            ("engine/src/core/verify.cpp", "SpecQGuard"),
            ("terminal/strata_control/gguf_preflight.py", '"IQ3_S", "Q3_K"'),
        ]
        for rel, needle in checks:
            text = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn(needle, text, f"missing {needle!r} in {rel}")


    def test_s11p61_wiring_and_safety_invariants(self) -> None:
        # 1. Glimmer attention 1-exp2f online softmax + hoisted SWA modulo
        g_e2e = _read("engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip")
        self.assertIn("if (is_swa && slot >= swa_cap)", g_e2e)
        self.assertIn("else if (score > m_loc)", g_e2e)

        # 2. Global Q8 float4 part_o + register-cached pm/pl
        g_q8 = _read("engine/src/glimmer/hip/glimmer_global_q8_w3_gfx1101.hpp")
        self.assertIn("const float4 po = *reinterpret_cast<const float4*>(part_o + po_off);", g_q8)
        self.assertIn("float pm[kSplits];", g_q8)

        # 3. PF64 KV Q8 scale clamp + wave2 K%256 guard
        g_pfkv = _read("engine/src/glimmer/hip/glimmer_pf64_kv_q8_gfx1101.hpp")
        self.assertIn("fminf(fmaxf(d_raw, -511.75f), 511.75f)", g_pfkv)
        g_pfw2 = _read("engine/src/glimmer/hip/glimmer_pf64_wave2_gfx1101.hpp")
        self.assertEqual(g_pfw2.count("|| (K & 255) != 0"), 3)

        # 4. LM-Head W3 wave-shuffle argmax & factored Q4_K dot
        g_lm = _read("engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp")
        self.assertIn("for (int stride = 128; stride >= 32; stride >>= 1)", g_lm)
        self.assertIn("(d0 * sum_qx0 - dm0 * sum_x0) + (d1 * sum_qx1 - dm1 * sum_x1)", g_lm)

        # 5. DFlash-2 vec4 topk16 zero-extra-barrier + selector pred<0 guard
        g_df2 = _read("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip")
        self.assertNotIn("s_win_v", g_df2)
        self.assertIn("pred >= 0 && tid < rank", g_df2)

        # 6. Qwen4 GDN conv-fold unlocked for arbitrary N >= 64 + double-launch fix
        q_gdn = _read("engine/src/q4lite/q4_gdn.cu")
        self.assertIn("if (tc_scan && !no_chunk && N >= w5_chunk.bt && w5_chunk.bt == 64)", q_gdn)
        pf_wmma = _read("engine/src/prefill/kernels_gdn_hip_wmma.cuh")
        self.assertIn("if (route != GdnGramRoute::once)", pf_wmma)
        q_g11 = _read("engine/src/q4lite/q4_gdn_wmma_g11.inc")
        self.assertIn("constexpr int GW_SA_LD = GW_CK + 1;", q_g11)
        self.assertIn("constexpr int GW_SKT_LD = GW_CK;", q_g11)

        # 7. Qwen4 MoE direct VGPR spill fix + HIP volatile L0-bypass q4_ldcg4
        q_dir = _read("engine/src/q4lite/q4_moe_i8_direct.inc")
        self.assertIn("1 q-tile at a time cuts cg 64 -> 16 VGPRs and skips dead q >= ntv", q_dir)
        q_gemv = _read("engine/src/q4lite/q4_gemv.cu")
        self.assertIn("const volatile f32x4*", q_gemv)
        self.assertIn("atomicExch(&g_sw_fwht_ctr[slot], 0u)", q_gemv)

        # 8. Core/Spec: HIP system-scope acquire load + templated topk16 + fast-path verify commit
        s_ov = _read("engine/src/spec/swift_df2_overlap_w3_gfx1101.hpp")
        self.assertIn("__hip_atomic_load", s_ov)
        self.assertIn("template <int NItems>", s_ov)
        v_rt = _read("engine/src/core/verify_runtime.inl")
        self.assertIn('static const bool commit_timing = verify_env_starts_with_one("STRATA_COMMIT_TIMING");', v_rt)
        self.assertIn("if (!commit_timing) {", v_rt)

        # 9. Control plane & Build/CI
        b_sh = _read("tools/BUILD-STRATA-LINUX-ROCM102.sh")
        self.assertIn("-DSTRATA_HOST_ZEN5=ON", b_sh)
        hip_cm = _read("engine/cmake/hip_backend.cmake")
        self.assertIn("DEFINED ENV{HIPFLAGS}", hip_cm)


    def test_s11p62_wiring_and_safety_invariants(self) -> None:
        root = Path(__file__).resolve().parents[1]
        e2e_hpp = (root / "engine/src/glimmer/hip/glimmer_e2e_gfx1101.hpp").read_text(encoding="utf-8")
        e2e_hip = (root / "engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip").read_text(encoding="utf-8")
        df2_hpp = (root / "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hpp").read_text(encoding="utf-8")
        df2_hip = (root / "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip").read_text(encoding="utf-8")
        runner = (root / "engine/src/glimmer/glimmer_e2e_runner.cpp").read_text(encoding="utf-8")
        planner = (root / "engine/src/glimmer/glimmer_memory_planner.hpp").read_text(encoding="utf-8")
        pe = (root / "engine/src/glimmer/glimmer_perception_encoder.hpp").read_text(encoding="utf-8")
        main_cpp = (root / "engine/src/glimmer/glimmer_main.cpp").read_text(encoding="utf-8")
        gsq = (root / "engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp").read_text(encoding="utf-8")

        # 1. GPU BF16 token_embd kernels & runner dispatch + HIP-Graph unlock
        self.assertIn("launch_embd_bf16(", e2e_hpp)
        self.assertIn("launch_embd_bf16_indirect(", e2e_hpp)
        self.assertIn("embd_bf16_kernel(", e2e_hip)
        self.assertIn("embd_bf16_indirect_kernel(", e2e_hip)
        self.assertIn("launch_embd_bf16_batched(", df2_hpp)
        self.assertIn("embd_bf16_batched_kernel(", df2_hip)
        self.assertIn("qtype_tok_embd_ == 8U || qtype_tok_embd_ == 12U ||", runner)
        self.assertIn("launch_embd_bf16_indirect(", runner)
        self.assertIn("launch_embd_bf16_batched(", runner)
        self.assertIn("Hoist dynamic global KV grow BEFORE HIP-Graph capture/launch", runner)

        # 2. Full-GPU GSQ-RCO planner + CLI + realistic mmproj VRAM floor
        self.assertIn("preset_7800xt_gsq_rco_iq3xxs_full_gpu", planner)
        self.assertIn("preset_7800xt_gsq_rco_iq2s_full_gpu", planner)
        self.assertIn("kOfficialMmprojQ4Bytes + 512ULL * 1024ULL * 1024ULL", pe)
        self.assertIn("--embd-gpu", main_cpp)
        self.assertIn("--embd-cpu", main_cpp)
        self.assertIn("--embd-auto", main_cpp)

        # 3. GSQ-RCO mixed 10-type MTILE=2 staging + IQ1 __hfma2 + gridY chunking
        self.assertIn("constexpr bool kStageX = (MTILE == 1 || MTILE == 2);", gsq)
        self.assertIn("if (kb + 1 < nb) __syncthreads();", gsq)
        self.assertIn("__hfma2(gsq_h2_nib2(", gsq)
        self.assertIn("kMaxChunkM = 65535 * 64", gsq)

        # 4. Budget-aware preflight recommendation
        import sys
        term_dir = str(Path(__file__).resolve().parents[1] / 'terminal')
        if term_dir not in sys.path:
            sys.path.insert(0, term_dir)
        from strata_control.gguf_preflight import recommend_gsq_rco_runtime_env
        fit_res = recommend_gsq_rco_runtime_env(
            ["IQ3_XXS", "IQ2_S", "Q4_K"],
            "BF16",
            16.0,
            opt_in=True,
            model_gpu_bytes=9_940_000_000,
            token_embd_bytes=2_689_662_976,
            dflash2_bytes=0,
            mmproj_bytes=1_664_299_827,
            kv_act_bytes=700_000_000,
            reserve_mib=768,
        )
        self.assertEqual(fit_res["recommended_env"]["STRATA_GLIMMER_EMBD_CPU"], "0")
        overflow_res = recommend_gsq_rco_runtime_env(
            ["IQ3_XXS", "IQ2_S", "Q4_K"],
            "BF16",
            16.0,
            opt_in=True,
            model_gpu_bytes=9_940_000_000,
            token_embd_bytes=2_689_662_976,
            dflash2_bytes=1_589_137_900,
            mmproj_bytes=1_664_299_827,
            kv_act_bytes=700_000_000,
            reserve_mib=768,
        )
        self.assertEqual(overflow_res["recommended_env"]["STRATA_GLIMMER_EMBD_CPU"], "1")

    def test_s11p63_compact_quality_invariants(self) -> None:
        root = Path(__file__).resolve().parents[1]
        e2e_hpp = (root / "engine/src/glimmer/hip/glimmer_e2e_gfx1101.hpp").read_text(encoding="utf-8")
        e2e_hip = (root / "engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip").read_text(encoding="utf-8")
        df2_hpp = (root / "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hpp").read_text(encoding="utf-8")
        df2_hip = (root / "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip").read_text(encoding="utf-8")
        cpu_emb = (root / "engine/src/glimmer/glimmer_cpu_embd_lookup.hpp").read_text(encoding="utf-8")
        runner = (root / "engine/src/glimmer/glimmer_e2e_runner.cpp").read_text(encoding="utf-8")
        planner = (root / "engine/src/glimmer/glimmer_memory_planner.hpp").read_text(encoding="utf-8")
        main_cpp = (root / "engine/src/glimmer/glimmer_main.cpp").read_text(encoding="utf-8")
        preflight = (root / "terminal/strata_control/gguf_preflight.py").read_text(encoding="utf-8")

        # 1. Q6_K & Q8_0 GPU token_embd single, indirect, and batched kernels
        for fn in (
            "launch_embd_q6k(",
            "launch_embd_q6k_indirect(",
            "launch_embd_q8_0(",
            "launch_embd_q8_0_indirect(",
        ):
            self.assertIn(fn, e2e_hpp)
            self.assertIn(fn, e2e_hip)
        for fn in ("launch_embd_q6k_batched(", "launch_embd_q8_0_batched("):
            self.assertIn(fn, df2_hpp)
            self.assertIn(fn, df2_hip)

        # 2. CPU fallback Q8_0 parity
        self.assertIn("kQ8_0   = 8U", cpu_emb)
        self.assertIn("dequant_row_q8_0(", cpu_emb)

        # 3. Runner 4-format GPU dispatch + zero-loss VRAM reductions
        for tok in (
            "dispatch_embd_gpu(",
            "dispatch_embd_gpu_indirect(",
            "dispatch_embd_gpu_batched(",
            "use_q8_global_kv_ = (max_ctx_ > 8192U)",
            ": 65536U",
            "M_logits",
            "df2_.loaded",
        ):
            self.assertIn(tok, runner)

        # 4. Planner EmbdQuant + all-4-on-GPU presets + CLI --embd-quant
        for tok in (
            "kEmbedQ8_0Bytes",
            "kEmbedQ6KBytes",
            "kEmbedQ4KBytes",
            "enum class EmbdQuant",
            "preset_7800xt_gsq_rco_iq3xxs_q6k_embd_all4",
            "preset_7800xt_gsq_rco_iq3xxs_q8_embd_all4",
            "preset_7800xt_gsq_rco_iq3xxs_q4k_embd_all4",
            "preset_7800xt_gsq_rco_iq3s_q6k_embd_all4",
        ):
            self.assertIn(tok, planner)
        self.assertIn("--embd-quant", main_cpp)
        self.assertIn("_EMBD_QUANT_TYPES", preflight)
        self.assertTrue((root / "tools/requant_glimmer_embd_gguf.py").is_file())



    def test_s11p69_v0238_port_invariants(self):
        # Wave s11p69: Upstream v0.2.38 RX 7800 XT port invariants
        self.assertIn(
            "row < reach && row < hi_nbid && row < max_blocks",
            (REPO_ROOT / "engine/src/kernels/cuda/qsa_select_scores_gemm.cuh").read_text(),
        )
        self.assertIn(
            "is_bf16_selector_tensor",
            (REPO_ROOT / "engine/src/glimmer/glimmer_e2e_runner.cpp").read_text(),
        )
        self.assertIn(
            "strata_glimmer_hip_free_host",
            (REPO_ROOT / "engine/src/glimmer/glimmer_e2e_runner.cpp").read_text(),
        )
        self.assertIn(
            "dims.back() == 1ULL",
            (REPO_ROOT / "engine/src/glimmer/glimmer_gguf_schema.hpp").read_text(),
        )
        self.assertIn(
            "float m_max = -INFINITY;",
            (REPO_ROOT / "engine/src/glimmer/hip/glimmer_attention_gfx1101.hip").read_text(),
        )
        self.assertTrue((REPO_ROOT / "engine/src/glimmer/glimmer_suffix.hpp").exists())
        self.assertTrue((REPO_ROOT / "engine/src/glimmer/hip/glimmer_iq_repack_gfx1101.hpp").exists())
        self.assertTrue((REPO_ROOT / "engine/include/strata/core/mtp_slim.hpp").exists())
        self.assertTrue((REPO_ROOT / "engine/include/strata/core/ckpt_cow.hpp").exists())
        self.assertTrue((REPO_ROOT / "engine/include/strata/program/kv_auto_spill.hpp").exists())
        self.assertIn(
            "STRATA_HIP_LTO_PARTITIONS",
            (REPO_ROOT / "engine/cmake/hip_backend.cmake").read_text(),
        )
        self.assertIn(
            "nemochonk_ttm_pinned_cap_bytes",
            (REPO_ROOT / "engine/src/nemochonk/hip/nemochonk_hip_backend.hpp").read_text(),
        )
        self.assertIn(
            "def feed_token(",
            (REPO_ROOT / "terminal/serve/frontend.py").read_text(),
        )
        self.assertIn(
            "def live_local_servers(",
            (REPO_ROOT / "terminal/setup.py").read_text(),
        )
        self.assertTrue((REPO_ROOT / "terminal/data/glimmer-sources.json").exists())
        self.assertIn(
            '"linux-x86_64": {"cuda": True, "hip": True',
            (REPO_ROOT / "terminal/strata_control/glimmer_family.py").read_text(),
        )


if __name__ == "__main__":
    unittest.main()

def test_s11p64_512k_ram_tier_invariants() -> None:
    """Wave s11p64: verify 512K cap, DDR5 RAM tiering, Vision RAM loan, and scratch estimator fix."""
    REPO_ROOT = Path(__file__).resolve().parent.parent
    cfg = (REPO_ROOT / "engine/src/glimmer/glimmer_config.hpp").read_text(encoding="utf-8")
    assert "kMaxContext = 524288" in cfg

    planner = (REPO_ROOT / "engine/src/glimmer/glimmer_memory_planner.hpp").read_text(encoding="utf-8")
    for token in (
        "kRx7800XtDisplay",
        "global_kv",
        "max_ram_kv_bytes",
        "vision_ram_loan",
        "resolved_global_kv",
        "kv_glob_ram_bytes",
        "preset_7800xt_gsq_rco_iq3xxs_q6k_embd_512k_visloan",
        "preset_7800xt_gsq_rco_iq3xxs_q4k_embd_512k_all4_headless",
        "preset_7800xt_gsq_rco_iq3s_q8_embd_512k_ddr5_kv",
    ):
        assert token in planner, f"missing {token} in glimmer_memory_planner.hpp"

    main_cpp = (REPO_ROOT / "engine/src/glimmer/glimmer_main.cpp").read_text(encoding="utf-8")
    for flag in ("--vision-ram-loan", "--global-kv-tier", "--max-ram-kv-gib", "rx7800xt-display", "1..524288"):
        assert flag in main_cpp, f"missing {flag} in glimmer_main.cpp"

    hkv = (REPO_ROOT / "engine/src/glimmer/glimmer_hybrid_kv_cache.hpp").read_text(encoding="utf-8")
    assert "max_host_blocks = 8192" in hkv
    assert "EvictionMode" in hkv
    assert "kDemoteToHost" in hkv
    assert "uint64_t lora_epoch = 0ULL" in hkv

    radix = (REPO_ROOT / "engine/src/glimmer/glimmer_prefix_radix_cache.hpp").read_text(encoding="utf-8")
    assert "max_pages = 8192U" in radix
    assert "uint64_t lora_epoch = 0ULL" in radix

    wload = (REPO_ROOT / "engine/src/glimmer/glimmer_weight_loader.hpp").read_text(encoding="utf-8")
    assert "mlock_weights" in wload
    assert "POSIX_MADV_WILLNEED" in wload
    assert "::mlock(" in wload
    assert "::munlock(" in wload

    prefetch = (REPO_ROOT / "engine/src/glimmer/glimmer_layer_offload_prefetch.hpp").read_text(encoding="utf-8")
    assert "uint32_t k_dma = k_hidden_dma;" in prefetch

    w9 = (REPO_ROOT / "engine/src/glimmer/glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp").read_text(encoding="utf-8")
    assert "STRATA_GLIMMER_PCACHE_BUDGET_MIB" in w9
    assert "env_pcache_budget_bytes" in w9

    vis = (REPO_ROOT / "engine/src/glimmer/glimmer_vision_pipeline.hpp").read_text(encoding="utf-8")
    assert "w10_vram_reserve_bytes" in vis
    assert "evict_if_idle_or_low_vram" in vis

    reuse = (REPO_ROOT / "engine/src/glimmer/glimmer_serve_prefix_reuse.hpp").read_text(encoding="utf-8")
    assert "max_cached_tokens = 524288U" in reuse

    guard = (REPO_ROOT / "engine/src/glimmer/glimmer_rx7800xt_guard.hpp").read_text(encoding="utf-8")
    assert "/*allow_k8v4_kv=*/true" in guard

    runner = (REPO_ROOT / "engine/src/glimmer/glimmer_e2e_runner.cpp").read_text(encoding="utf-8")
    assert "std::clamp<uint32_t>(max_ctx, cfg_.swa_window, GlimmerConfig::kMaxContext)" in runner
    assert "df2_.loaded ? (5ULL * H * sizeof(uint16_t)) : 0ULL" in runner


def test_s11p65_32gib_ram_vram_invariants() -> None:
    """Wave s11p65: Verify 32 GiB DDR5 RAM budgets, LM-Head Q8_0/Q6_K W3, scratch aliasing, and W10 RAM loan."""
    REPO_ROOT = REPO
    mp = (REPO_ROOT / "engine/src/glimmer/glimmer_memory_planner.hpp").read_text(encoding="utf-8")
    assert "32ULL * kGiB" in mp
    assert "kHostOsReserveBytes" in mp
    assert "kUsablePinnedRam32G" in mp

    main_cpp = (REPO_ROOT / "engine/src/glimmer/glimmer_main.cpp").read_text(encoding="utf-8")
    assert "20.0" in main_cpp
    assert 'if (name == "rx7800xt-display")' in main_cpp

    w9 = (REPO_ROOT / "engine/src/glimmer/glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp").read_text(encoding="utf-8")
    assert "kMaxPcacheBudgetBytes = 8ULL * kGiB" in w9

    wl = (REPO_ROOT / "engine/src/glimmer/glimmer_weight_loader.hpp").read_text(encoding="utf-8")
    assert "kDefaultMlockMaxBytes" in wl
    assert "RLIMIT_MEMLOCK" in wl

    hkv = (REPO_ROOT / "engine/src/glimmer/glimmer_hybrid_kv_cache.hpp").read_text(encoding="utf-8")
    assert "struct PinnedHostGlobalKvTier" in hkv
    assert "clamped_slab_bytes" in hkv

    lmw3 = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp").read_text(encoding="utf-8")
    assert "kQ8_0  = 8U" in lmw3
    assert "kQ6K   = 14U" in lmw3
    assert "return 272U;" in lmw3
    assert "return 210U;" in lmw3

    df2_hip = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip").read_text(encoding="utf-8")
    assert "LmHeadQuantW3::kQ8_0" in df2_hip
    assert "LmHeadQuantW3::kQ6K" in df2_hip

    runner = (REPO_ROOT / "engine/src/glimmer/glimmer_e2e_runner.cpp").read_text(encoding="utf-8")
    for needle in (
        "qtype_lm_head_ == 8U || qtype_lm_head_ == 14U",
        "bool logits_aliased = false;",
        "d_battn_pool_",
        "battn_f16_aliased_",
        "per_tok_k_bytes",
        "per_tok_v_bytes",
        "attach_vision_pipeline",
        "compute_vram_reserve_mib_w10_via_w7",
    ):
        assert needle in runner, f"missing {needle!r} in glimmer_e2e_runner.cpp"

    pf = (REPO_ROOT / "terminal/strata_control/gguf_preflight.py").read_text(encoding="utf-8")
    assert "ram_gib: float = 32.0" in pf
    assert "DEFAULT_OS_RESERVE_MIB: int = 4096" in (REPO_ROOT / "terminal/strata_control/rx7800xt_budget.py").read_text(encoding="utf-8")

    vl = (REPO_ROOT / "terminal/serve/vram_ledger.py").read_text(encoding="utf-8")
    assert "total_ram_mib: int = DEFAULT_TOTAL_RAM_MIB" in vl
    assert "os_reserve_mib: int = DEFAULT_OS_RESERVE_MIB" in vl


def test_s11p66_wide_opt_invariants() -> None:
    """Wave s11p66: wide-ranging correctness, numerical safety, and perf invariants."""
    runner = (REPO_ROOT / "engine/src/glimmer/glimmer_e2e_runner.cpp").read_text(encoding="utf-8")
    assert "#include <cerrno>" in runner
    assert "dump_logits_active, tokens);" in runner
    assert "estimate_batched_scratch_bytes(64)" in runner
    assert "SO_SNDTIMEO" in runner
    assert "errno == EINTR" in runner
    assert "chunk_sz = select_prefill_chunk_sz(total_p - off);" in runner

    tok = (REPO_ROOT / "engine/src/glimmer/glimmer_tokenizer.hpp").read_text(encoding="utf-8")
    assert "clim.max_string_bytes = 4ULL * 1024ULL * 1024ULL;" in tok

    embd = (REPO_ROOT / "engine/src/glimmer/glimmer_cpu_embd_lookup.hpp").read_text(encoding="utf-8")
    assert "const float dl0 = d * static_cast<float>(static_cast<int8_t>(sc_p[is + 0U]));" in embd

    e2e_hip = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip").read_text(encoding="utf-8")
    assert "fminf(d_raw, 65504.0f)" in e2e_hip
    assert "if (out_q8 != nullptr) wave32_quantize_q8_1_store" in e2e_hip
    assert "if (K <= 0 || !d_in || !d_out_q8_1) return;" in e2e_hip

    df2_hip = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip").read_text(encoding="utf-8")
    assert "if (prefix_len < 0 || kv_cap <= 0) prefix_len = 0;" in df2_hip
    assert "kv_cap > 0 && kp < ctx_len" in df2_hip
    assert "kv_cap > 0 && kb < ctx_len" in df2_hip
    assert "if (ia < 0 || isnan(va)) return false;" in df2_hip

    snap = (REPO_ROOT / "engine/src/core/conversation_snapshot.cpp").read_text(encoding="utf-8")
    assert "hipPointerGetAttributes(&at, p)" in snap
    assert "for (int p_idx = 0; p_idx < 5; ++p_idx)" in snap

    gdn = (REPO_ROOT / "engine/src/kernels/cuda/fused_gdn.cu").read_text(encoding="utf-8")
    assert gdn.count("float4 s_reg[RPG];") == 2
    assert "fminf(fmaxf(z[idx], -80.0f), 80.0f)" in gdn
    assert 'static const bool step_split = env_eq1("STRATA_GDN_STEP_SPLIT");' in gdn

    pf_cu = (REPO_ROOT / "engine/src/prefill/kernels.cu").read_text(encoding="utf-8")
    assert 'static strata::src_common::CachedEnvInt c; return c.get("STRATA_PF_QSA_PAIR_RELOAD", 0) == 1;' in pf_cu
    assert "qsa_w2_on" not in pf_cu

    pf_gdn = (REPO_ROOT / "engine/src/prefill/kernels_gdn_base.cuh").read_text(encoding="utf-8")
    assert "gdn_base_safe_rsqrt(ss * (1.0f / (float) S), eps)" in pf_gdn
    assert pf_gdn.count("const float g = gdn_base_safe_exp(cg);") == 2

    q4_hc = (REPO_ROOT / "engine/src/q4lite/q4_hc_kernels.cuh").read_text(encoding="utf-8")
    assert "strata::src_common::safe_sigmoid_88" in q4_hc

    q4_mtp = (REPO_ROOT / "engine/src/q4lite/q4_mtp_kernels.cuh").read_text(encoding="utf-8")
    assert "mtp_safe_silu" in q4_mtp
    assert "mtp_safe_sigmoid" in q4_mtp

    vl = (REPO_ROOT / "terminal/serve/vram_ledger.py").read_text(encoding="utf-8")
    assert "with self._locked(write_on_clean=False) as state:" in vl

    pf = (REPO_ROOT / "terminal/strata_control/gguf_preflight.py").read_text(encoding="utf-8")
    assert "compute_glimmer_ddr5_ram_budget(" in pf

    srv = (REPO_ROOT / "terminal/serve/server.py").read_text(encoding="utf-8")
    assert "_COMPACT_ASCII_SAFE_JSON_ENCODE" in srv


def test_s11p67_dedup_ssot_invariants() -> None:
    """Wave s11p67: verify codebase-wide SSOT headers/modules, caller delegations, and mandatory docs policy."""
    # 1. All 5 new SSOT files exist
    ssot_paths = [
        "engine/src/common/device_math.cuh",
        "engine/src/common/env_util.hpp",
        "engine/src/glimmer/hip/glimmer_device_common.cuh",
        "terminal/strata_control/json_helpers.py",
        "terminal/strata_control/rx7800xt_budget.py",
    ]
    for rel in ssot_paths:
        assert (REPO_ROOT / rel).is_file(), f"Missing SSOT file: {rel}"

    # 2. Engine C++/CUDA/HIP callers delegate to common/device_math.cuh & common/env_util.hpp
    for rel in [
        "engine/src/q4lite/q4_hc_kernels.cuh",
        "engine/src/q4lite/q4_mtp_kernels.cuh",
        "engine/src/q4lite/q4_gdn.cu",
        "engine/src/q4lite/q4_gdn_wmma.cu",
        "engine/src/prefill/kernels.cu",
    ]:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "../common/device_math.cuh" in txt, f"{rel} must include ../common/device_math.cuh"

    fused_gdn = (REPO_ROOT / "engine/src/kernels/cuda/fused_gdn.cu").read_text(encoding="utf-8")
    assert "../../common/device_math.cuh" in fused_gdn
    assert "../../common/env_util.hpp" in fused_gdn
    assert "strata::core::wave32_reduce_sum_f32(v)" in fused_gdn

    verify_cpp = (REPO_ROOT / "engine/src/core/verify.cpp").read_text(encoding="utf-8")
    assert 'static const char* const logits_path = std::getenv("STRATA_LOGITS_DUMP")' not in verify_cpp

    # 3. Glimmer HIP & host callers delegate to glimmer_device_common.cuh / glimmer_quant_dequant.hpp / serve_sse
    for rel in [
        "engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip",
        "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip",
    ]:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '#include "glimmer_device_common.cuh"' in txt
        assert "strata::glimmer::hip_common::" in txt

    for rel in [
        "engine/src/glimmer/glimmer_cpu_embd_lookup.hpp",
        "engine/src/glimmer/hip/glimmer_global_q8_w3_gfx1101.hpp",
        "engine/src/glimmer/hip/glimmer_pf64_kv_q8_gfx1101.hpp",
    ]:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "glimmer_quant_dequant.hpp" in txt
        assert "strata::glimmer::quant::" in txt

    runner = (REPO_ROOT / "engine/src/glimmer/glimmer_e2e_runner.cpp").read_text(encoding="utf-8")
    assert "serve_json_escape(" not in runner
    assert "strata::glimmer::serve_sse::send_all(" in runner
    assert runner.count("run_prefill_chunks(") >= 3

    # 4. Python callers delegate to json_helpers & rx7800xt_budget
    for rel in [
        "terminal/serve/frontend.py",
        "terminal/serve/responses.py",
        "terminal/serve/server_parts/http_api.py",
        "terminal/serve/structured.py",
        "terminal/serve/agent_harness.py",
        "terminal/serve/server.py",
        "terminal/strata_cli/cli.py",
        "terminal/strata_control/drafting.py",
        "terminal/strata_control/updater.py",
        "terminal/strata_control/management.py",
    ]:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "json_helpers" in txt, f"{rel} must import from json_helpers"

    for rel in [
        "terminal/strata_control/gguf_preflight.py",
        "terminal/serve/vram_ledger.py",
        "terminal/serve/server_parts/engines_mix.py",
        "terminal/serve/server_parts/http_sampling.py",
        "terminal/strata_cli/cli.py",
        "terminal/strata_control/updater.py",
    ]:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "rx7800xt_budget" in txt, f"{rel} must import from rx7800xt_budget"

    # 5. Mandatory ongoing deduplication policy recorded in docs
    dedup_doc = (REPO_ROOT / "docs/MODEL_DEDUP_ARCHITECTURE.md").read_text(encoding="utf-8")
    assert "Mandatory Ongoing Deduplication Policy" in dedup_doc
    assert "Wave s11p67" in dedup_doc
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "MODEL_DEDUP_ARCHITECTURE.md" in agents_md
    ai_ref = (REPO_ROOT / "docs/AI_REFERENCE.md").read_text(encoding="utf-8")
    assert "MODEL_DEDUP_ARCHITECTURE.md" in ai_ref

def test_s11p68_full_dedup_and_ci_guard_invariants() -> None:
    """Wave s11p68: full-repo SSOT deduplication (incl. strata/, mix/, split/, inkling2/) & CI guard."""
    # 1. Canonical BF16 RNE & SOTA common primitives
    fp16_hdr = (REPO_ROOT / "engine/include/strata/quant/fp16.hpp").read_text(encoding="utf-8")
    assert "fp32_to_bf16_rne" in fp16_hdr and "bf16_to_fp32" in fp16_hdr
    mix_mtp = (REPO_ROOT / "engine/src/mix/mix_mtp_drafter.hpp").read_text(encoding="utf-8")
    assert "strata::quant::fp32_to_bf16_rne" in mix_mtp
    wave_hdr = (REPO_ROOT / "engine/include/strata/common/rdna3_wave32_primitives.hpp").read_text(encoding="utf-8")
    assert "ascii_iequals" in wave_hdr

    # 2. Safe device math & alignment SSOT across split/, inkling2/, q4lite/, kernels/
    for rel in [
        "engine/src/split/src/moe_mma.cu",
        "engine/src/inkling2/ep_dual_gpu.cu",
        "engine/src/inkling2/hip/ink_hip_common.hip.h",
        "engine/src/glimmer/glimmer_cpu_backend.cpp",
        "engine/src/q4lite/q4_attn.cu",
        "engine/src/kernels/cuda/qsa_pattn.cu",
    ]:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "strata::src_common::" in txt, f"{rel} must delegate to strata::src_common"

    # 3. Python atomic/json/rx7800xt_budget SSOT + allow_nan=False fixes
    http_api = (REPO_ROOT / "terminal/serve/server_parts/http_api.py").read_text(encoding="utf-8")
    assert '_SSE_JSON_ENCODER = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False)' in http_api
    tune_cmd = (REPO_ROOT / "terminal/strata_cli/tune_commands.py").read_text(encoding="utf-8")
    assert "_atomic_mod.write_json(" in tune_cmd
    engines_mix = (REPO_ROOT / "terminal/serve/server_parts/engines_mix.py").read_text(encoding="utf-8")
    assert "validate_yarn_target_ctx" in engines_mix
    assert 'out.get("ROCM_PATH")' not in engines_mix  # dead unreachable code removed

    # 4. Permanent CI guard & docs
    checker = (REPO_ROOT / "tools/check_kernel_dedup.py").read_text(encoding="utf-8")
    assert "DUP_SSOT_HELPER" in checker
    assert '"engine/src/mix"' in checker
    dedup_doc = (REPO_ROOT / "docs/MODEL_DEDUP_ARCHITECTURE.md").read_text(encoding="utf-8")
    assert "Wave s11p68" in dedup_doc
