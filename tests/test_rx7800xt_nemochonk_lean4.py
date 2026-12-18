import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROOFS_FILE = REPO_ROOT / "proofs" / "lean" / "NemoChonkProofs.lean"

REQUIRED_NEMOCHONK_THEOREMS = [
    # Phase 1 (17 theorems)
    "nemochonk_sublayer_partition_exact",
    "dsa_kv_bytes_per_layer_per_token_exact",
    "dsa_kv_bytes_per_token_exact",
    "dsa_kv_32k_128k_512k_1m_exact",
    "dsa_kv_u64_no_overflow_1m",
    "gdp_total_state_bytes_exact",
    "quant_packed_bytes_monotone",
    "checked_mul_guard_iff",
    "quant_packed_bytes_u64_no_overflow",
    "zero_ssd_dual_pool_conservation",
    "moe_512_top10_active_bound",
    "mtp_rollback_position_exact",
    "sparse_topk_2048_gather_bound",
    "qscale_rescaling_corrupts_scale",
    "wave32_butterfly_xor_involution",
    "evictLru_fits_when_evictable_sufficient",
    "prefix_cache_eviction_bounded",
    # Phase 2 (8 theorems)
    "speculative_rejection_marginal_exact",
    "gguf_tensor_aligned_bounds_safe",
    "prefix_cache_hit_reduces_prefill",
    "wide_residual_3stream_in_bounds",
    "tekken_v15_vocab_18bit_exact",
    "moe_28_sublayers_span_past_block_27",
    "chunked_prefill_token_conservation",
    "http_payload_cap_enforced",
    # Phase 3 (15 theorems: 95B-exclusive invariants)
    "wide_residual_retention_monotone",
    "wide_residual_3stream_iterated_bounded",
    "ryzen9700x_8core_partition_complete",
    "ryzen9700x_8core_partition_disjoint",
    "ryzen9700x_8core_partition_balanced",
    "pcie_pingpong_slot_alternation",
    "pcie_pingpong_vram_promotion_budget_safe",
    "pcie_double_buffer_staging_bound",
    "gguf_72_sublayer_partition_bijection",
    "late_moe_sublayer_exists_past_28",
    "mistral5_reasoning_effort_max_tokens_guard",
    "http_payload_cap_chunk_and_header_bound",
    "nemochonk_95b_128k_zero_ssd_headroom",
    "nemochonk_95b_512k_zero_ssd_headroom",
    "nemochonk_95b_vram_ram_total_48gib_conservation",
    # Phase 4 (15 theorems: upstream llama.cpp PR #35028/#35052/#35025 invariants)
    "sublayer_72_folds_into_40_trunk_blocks",
    "trunk_40_block_classification_bijection",
    "trunk_block_index_bounds_0_to_39",
    "mtp_builtin_block_40_disjoint_from_trunk",
    "mtp_total_layer_count_41_with_builtin_head",
    "gdp_householder3_pending_slots_exact",
    "gdp_householder3_replay_updates_bounded",
    "gdp_householder3_zero_checkpoint_restores",
    "relu_clamp16_sq_bounds_and_nonneg",
    "relu_clamp16_sq_monotone",
    "dsa_lightning_indexer_bypass_vs_sparse_dichotomy",
    "dsa_lightning_indexer_gather_bytes_dichotomy",
    "wide_residual_3stream_diag_retention_positive",
    "model_settings_effort_domain_finite_3",
    "model_settings_effort_to_code_bijection",
    # Phase 5 (15 theorems: Qwen4 reuse & upstream PR invariants)
    "basalt_ada71_staging_ring_32slot_bounds",
    "basalt_ada71_bank_flip_parity",
    "basalt_ada71_all_pinned_zero_alloc",
    "llamacpp_31802_inline_kv_dequant_zero_scratch",
    "llamacpp_31802_f16_kv_zero_byte_delta",
    "llamacpp_34808_non_overlap_alias_safe",
    "llamacpp_34808_partial_overlap_rejected",
    "llamacpp_34787_gdp_rollback_state_f32_preserved",
    "llamacpp_34787_gdp_conv_window_bf16_halved",
    "mlx_serve_1853_indexer_q_tile_512_causal_skip",
    "mlx_serve_1853_prompt_last_row_lm_head_reduction",
    "mlx_serve_1853_mtp_blk40_preserves_full_hidden_states",
    "qwen4_reuse_sam_frspec_fits_rx7800xt_64mib_mall",
    "qwen4_reuse_mall_headroom_exact",
    "tekken_v15_vocab_base_plus_special_exact",
    # Phase 6 (16 theorems: vLLM PR ports, HiSparse, Snapshot Cache, MALL & O_DIRECT)
    "vllm_75400_int32_overflow_vs_int64_safe",
    "vllm_75400_non_donating_residual_norm_preserved",
    "vllm_69176_unsplit_strided_topk_index_bound",
    "vllm_59628_gfx11_splitk_head_576_divisibility",
    "vllm_59628_gfx11_splitk_coverage_past_512",
    "vllm_75369_hisparse_64tok_page_divides_block",
    "vllm_75372_nano95b_fp8_kv_vram_reduction_16gib",
    "vllm_74749_snapshot_block_reclamation_invariant",
    "vllm_74749_shared_kv_preserved_on_gdp_evict",
    "vllm_74749_decode_snapshot_reuse_37_vs_5",
    "vllm_75378_quant_draft_lm_head_vram_ordering",
    "vllm_75378_exact_fp32_target_verify_zero_kld",
    "rx7800xt_mall_64mib_partition_budget_invariant",
    "rx7800xt_mall_256byte_alignment_invariant",
    "direct_file_odirect_4096_alignment_invariant",
    "direct_file_zero_page_cache_ram_cap_invariant",
    # Phase 7 (18 theorems: Mistral5#21/#15/#13 & vLLM#68201/#69480 invariants)
    "mistral5_21_fused_gdp_gates_launch_reduction",
    "mistral5_21_softplus_linear_crossover_gt_20",
    "mistral5_21_decay_lower_bound_clamp_preservation",
    "mistral5_21_decay_lower_bound_clamp_monotone",
    "mistral5_15_fused_recurrent_gdp_decode_launch_reduction",
    "mistral5_15_householder_nh3_register_residency",
    "mistral5_15_null_block_and_pad_slot_noop_identity",
    "mistral5_15_mtp_snapshot_rollback_exact",
    "mistral5_15_mtp_multi_token_snapshot_rollback_exact",
    "mistral5_13_zero_bf16_hbm_materialization_vram_savings",
    "mistral5_13_clamped_relu2_no_mul_bounds_and_nonneg",
    "mistral5_13_mtp_shortcut_before_inplace_norm_exact",
    "mistral5_13_sparse_indexer_max_logits_256mb_cap_safe",
    "vllm_68201_rdna3_wmma_moe_crossover_partition_complete",
    "vllm_68201_rdna3_wmma_moe_crossover_mutually_exclusive",
    "vllm_68201_wmma_16x16x16_tile_divisibility_64x64_64x128",
    "vllm_69480_startup_tile_warmup_eliminates_250ms_stall",
    "phase7_combined_step_launch_and_vram_safety",
    # Phase 8 (10 theorems: RDNA3 Inline ISA dlc=1/s_waitcnt/DPP & Zen 5 AVX-512 VBMI/NTA)
    "rdna3_global_load_b128_dlc_mall_bypass_zero_eviction",
    "rdna3_global_load_b128_wave32_coalesced_512b_exact",
    "rdna3_swaitcnt_vmcnt1_double_buffer_inflight_bound",
    "rdna3_double_buffer_slot_disjoint_no_data_race",
    "rdna3_wave32_dpp_permlanex16_zero_lds_zero_barrier",
    "rdna3_wave32_dpp_reduction_preserves_lds_occupancy_budget",
    "zen5_avx512_vbmi_64weight_mxfp4_unpack_exact",
    "zen5_prefetch_nta_l3_32mib_non_eviction",
    "zen5_8core_vbmi_64weight_chunk_alignment",
    "phase8_dual_tier_cache_preservation_combined",
    # Phase 9 (12 theorems: io_uring O_DIRECT, AVX-512 SIMD Lexer, Triton gfx1101, Wave32 Radix-Select Sampler, eBPF vmscan)
    "io_uring_odirect_4096_alignment_zero_page_cache",
    "io_uring_batch_sqe_inflight_bounded_by_registered_buffers",
    "simd_lexer_avx512_64byte_chunk_cover_exact",
    "simd_lexer_http_payload_4mib_cap_enforced",
    "simd_lexer_nul_byte_rejection_safe",
    "triton_gfx1101_lds_budget_32kib_invariant",
    "triton_gfx1101_wave32_threadblock_divisibility",
    "wave32_radix_select_pcie_4byte_vs_full_vocab_reduction",
    "wave32_radix_select_min_p_threshold_monotone",
    "ebpf_vmscan_zero_ssd_ok_invariant",
    "ebpf_vmscan_pre_swap_reclaim_throttle_trigger",
    "phase9_low_level_subsystems_combined_safety",
    # Phase 10 (12 theorems: HSA AQL/HIP Graph, Zen 5 IQ3/IQ2 VBMI+VNNI & Cache Isolation, Wave32 Zero-LDS Router, RDNA3 Transcendental & dlc=1)
    "hsa_aql_packet_exact_cache_line_layout",
    "hsa_aql_group_segment_lds_guard_occupancy",
    "hip_graph_40layer_launch_collapse_savings",
    "zen5_iq3_iq2_vbmi_64byte_lut_cover_exact",
    "zen5_9700x_8core_alignas64_zero_false_sharing",
    "zen5_vnni_iq_dot_int32_accumulator_no_overflow",
    "wave32_zero_lds_router_512_experts_partition_exact",
    "wave32_zero_lds_router_zero_lds_and_barrier_free",
    "rdna3_dsa_fp8_kv_dlc1_zero_mall_eviction",
    "rdna3_transcendental_single_isa_vs_libcall_reduction",
    "rdna3_dsa_softmax_exp_rsq_fused_op_bound",
    "phase10_isa_graph_vbmi_router_combined_safety",
]


def _find_lean_binary() -> str | None:
    env_bin = os.environ.get("LEAN_BIN", "").strip()
    if env_bin and Path(env_bin).is_file() and os.access(env_bin, os.X_OK):
        return env_bin
    found = shutil.which("lean")
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "lean4" / "bin" / "lean",
        Path.home() / ".elan" / "bin" / "lean",
        Path("/home/spark/.local/lean4/bin/lean"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _strip_lean_comments(text: str) -> str:
    out = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    out = re.sub(r"--[^\n]*", "", out)
    return out


class TestRx7800XtNemoChonkLean4Proofs(unittest.TestCase):
    def test_zero_sorry_zero_axiom_zero_imports(self) -> None:
        self.assertTrue(PROOFS_FILE.is_file(), f"Missing {PROOFS_FILE}")
        code = _strip_lean_comments(PROOFS_FILE.read_text(encoding="utf-8"))
        for forbidden in (r"\bsorry\b", r"\baxiom\b", r"\badmit\b", r"^\s*import\b"):
            self.assertIsNone(
                re.search(forbidden, code, flags=re.MULTILINE),
                f"Forbidden Lean 4 construct {forbidden!r} found in {PROOFS_FILE}",
            )

    def test_all_136_plus_nemochonk_theorems_present(self) -> None:
        self.assertGreaterEqual(len(REQUIRED_NEMOCHONK_THEOREMS), 136)
        code = _strip_lean_comments(PROOFS_FILE.read_text(encoding="utf-8"))
        declared = re.findall(r"\btheorem\s+([A-Za-z0-9_']+)", code)
        self.assertGreaterEqual(
            len(declared),
            136,
            f"Expected at least 136 theorems, found {len(declared)}",
        )
        for name in REQUIRED_NEMOCHONK_THEOREMS:
            self.assertRegex(
                code,
                rf"\btheorem\s+{re.escape(name)}\b",
                f"Missing Lean 4 theorem {name}",
            )

    def test_lean4_typecheck_zero_errors_zero_warnings(self) -> None:
        lean_bin = _find_lean_binary()
        self.assertIsNotNone(
            lean_bin,
            "Lean 4 binary not found (set LEAN_BIN or add lean to PATH)",
        )
        proc = subprocess.run(
            [lean_bin, str(PROOFS_FILE)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Lean 4 typecheck failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertEqual(
            proc.stdout,
            "",
            f"Lean 4 typecheck emitted unexpected stdout/warnings:\n{proc.stdout}",
        )
        self.assertEqual(
            proc.stderr,
            "",
            f"Lean 4 typecheck emitted unexpected stderr:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
