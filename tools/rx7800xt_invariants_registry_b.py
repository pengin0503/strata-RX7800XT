#!/usr/bin/env python3
"""Consolidated metadata registry (Batch B) for unreferenced RX 7800 XT invariant scripts.

Track 7 of s11p30: Summarizes 43 unreferenced tools/test_rx7800xt_*_invariants.py
scripts (alphabetically ling32_core_p0 through weights_layout, skipping 3 files
referenced by tests/test_adversarial_invariants_deep.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

SKIPPED_REFERENCED: tuple[str, ...] = (
    "test_rx7800xt_serve_adapter_invariants.py",
    "test_rx7800xt_serve_vision_images_invariants.py",
    "test_rx7800xt_serve_vram_pacer_invariants.py",
)

TOTAL_REMOVED_LINES: int = 11326

# Each entry: (original_filename, line_count, check_count, target_paths, key_checks)
REGISTRY_B: list[tuple[str, int, int, tuple[str, ...], tuple[str, ...]]] = [
    ("test_rx7800xt_ling32_core_p0_invariants.py", 143, 7, ("engine/src/ling32/ling32_layers_part1.c", "engine/src/ling32/ling32_layers_part2.c", "engine/src/ling32/ling32_layers.c", "engine/src/ling32/ling32_vision_gpu.c", "engine/src/ling32/ling32_kernels.c", "engine/src/core/remote_expert_opt.c"), ("test_all_target_files_exist", "test_zero_nontemporal_loads_or_stores", "test_shared_array_align16_hygiene", "test_dpp_bound_ctrl_hygiene", "test_env_hygiene_no_static_const_getenv_or_raw_atoi")),
    ("test_rx7800xt_mix_main_facade_invariants.py", 460, 7, ("engine/src/mix/mix_main.cpp", "engine/src/mix/mix_gguf_lora.hpp", "engine/src/mix/mix_longctx_yarn_leansparse.hpp", "engine/src/mix/mix_track1_4_runtime_facade.hpp"), ("test_owned_files_exist", "test_env_hygiene_no_raw_atoi_or_static_latched_getenv", "test_mix_main_optimization_and_optin_invariants", "test_mix_gguf_lora_optimization_invariants", "test_mix_longctx_yarn_leansparse_optimization_invariants")),
    ("test_rx7800xt_mix_prefill_init_invariants.py", 234, 4, ("engine/src/mix/mix_prefill_workspace.hpp", "engine/src/mix/mix_runtime_prefill.inl", "engine/src/mix/mix_runtime_init.inl"), ("test_workspace_header_reuse_policy_and_cpp20_contract", "test_prefill_workspace_reuse_zero_fill_and_host_alloc_hygiene", "test_init_stream_event_gdn_kv_ple_and_lora_hygiene", "test_env_and_device_sync_hygiene_all_files")),
    ("test_rx7800xt_mix_runtime_core_invariants.py", 314, 4, ("engine/src/mix/mix_runtime_init.inl", "engine/src/mix/mix_runtime_prefill.inl", "engine/src/mix/mix_runtime_decode.inl", "engine/src/mix/mix_serve_session.hpp", "engine/src/mix/mix_lossless_sampler.hpp"), ("test_env_hygiene_and_optin_defaults_across_all_owned_files", "test_query_before_synchronize_and_sticky_error_clearing", "test_null_zero_len_and_overflow_guards", "test_cpp20_session_and_sampler_reuse_hygiene_and_zero_kld")),
    ("test_rx7800xt_mtp_core_invariants.py", 162, 8, ("mtp.cpp", "mtp_load_bind.inl", "mtp_bind_record.inl", "mtp_prefill_draft.inl", "mtp_batch_slots.inl"), ("test_zero_static_getenv_across_all_five_files", "test_zero_raw_atoi_across_all_five_files", "test_safe_bounded_env_helpers_defined", "test_prefill_hoists_eager_mode_out_of_chunk_loops", "test_draft_hoists_repeated_env_checks")),
    ("test_rx7800xt_mtp_drafter_invariants.py", 175, 10, ("engine/src/mix/mix_mtp_drafter.hpp",), ("test_opt_in_guard_present_and_dynamic", "test_zero_static_const_getenv", "test_zero_raw_atoi_or_atoi_getenv", "test_dynamic_mode_toggle_invalidates_graphs", "test_ring_buffered_pinned_staging_and_query_fast_path")),
    ("test_rx7800xt_mtp_pinned_invariants.py", 215, 5, ("mtp_load_bind.inl", "mtp_prefill_draft.inl", "pinned_impl.inl"), ("test_env_hygiene_across_all_three_files", "test_query_before_synchronize_helpers_and_exclusivity", "test_mtp_load_bind_overflow_zero_byte_and_rollback", "test_mtp_prefill_draft_direct_pinned_staging_and_hot_env_hoist", "test_pinned_impl_overflow_guards_and_negative_pin_gib_clamp")),
    ("test_rx7800xt_native_mmvq_invariants.py", 169, 7, ("engine/src/kernels/cuda/native_mmvq_quant_single.c", "engine/src/kernels/cuda/native_mmvq_packed.c", "engine/src/kernels/cuda/native_bf16.c", "tools/audit_shared_align.py", "tools/audit_rdna3_roofline.py"), ("test_zero_nontemporal_loads", "test_shared_arrays_use_alignas_16", "test_wave32_five_step_reductions_and_zero_dpp_bound_ctrl_false", "test_env_hygiene", "test_zero_work_launch_guards_and_hoisted_loop_invariants")),
    ("test_rx7800xt_ngram_ple_zen5_invariants.py", 284, 11, ("ple_reader.cpp", "zen5_avx512_table_lookup.hpp", "hy4_engram_reader.cpp"), ("test_no_raw_atoi_or_atoll", "test_no_static_latched_getenv", "test_strict_env_flag_and_erange_parsing", "test_pread_and_madvise_overflow_guards", "test_close_and_oom_cleanup_release_memory")),
    ("test_rx7800xt_peer_remote_vmm_invariants.py", 196, 7, ("engine/src/core/peer_experts.cpp", "engine/src/core/remote_experts.cpp", "engine/src/core/expert_cache_vmm_profile.inl"), ("test_target_files_exist", "test_env_hygiene_zero_static_getenv_and_zero_raw_atoi", "test_zero_hot_loop_getenv", "test_peer_experts_invariants", "test_remote_experts_invariants")),
    ("test_rx7800xt_pinned_h2d_invariants.py", 331, 8, ("engine/src/core/pinned.c",), ("test_zero_static_const_getenv_and_raw_atoi", "test_dynamic_env_readers_have_no_static_cache", "test_universal_h2d_guards_and_caps", "test_pinned_cu_guards_coalescing_and_sync_elision", "test_pinned_impl_zero_byte_guards")),
    ("test_rx7800xt_platform_artifact_io_invariants.py", 259, 8, ("engine/src/platform/direct_file.cpp", "engine/src/platform/memory.cpp", "engine/src/platform/io_priority.cpp", "engine/src/artifact/strata_reader.cpp", "engine/src/artifact/gguf_reader.cpp"), ("test_target_files_exist", "test_env_hygiene_across_all_owned_files", "test_io_priority_env_and_syscall_hardening", "test_memory_env_overflow_mlock_and_proc_io_hardening", "test_direct_file_overflow_env_and_oom_cleanup_hardening")),
    ("test_rx7800xt_prefill_gemm_hiplt_invariants.py", 232, 7, ("engine/src/prefill/gemm.c", "engine/src/prefill/gemm_hiplt.inl"), ("test_env_hygiene_and_safe_int_parsing", "test_query_before_synchronize_on_all_stream_syncs", "test_hiplt_and_rocblas_fast_dispatch_caches", "test_zero_size_and_null_pointer_guards", "test_workspace_safety_and_overflow_safe_math")),
    ("test_rx7800xt_prefill_hip_moe_gdn_invariants.py", 201, 7, ("engine/src/prefill/moe_fused_iq_hip_h11p.c", "engine/src/prefill/moe_fused_iq_api.c", "engine/src/prefill/moe_p1a.c", "engine/src/prefill/gdn_tc.c", "engine/src/prefill/kernels_gdn_base.c"), ("test_wave32_and_lds_budget_static_asserts", "test_shared_memory_align16_hygiene", "test_env_hygiene_strtoll_and_hoisting", "test_zero_grid_zero_token_null_and_64bit_guards", "test_zero_unguarded_syncs_and_optin_defaults_off")),
    ("test_rx7800xt_prefill_init_staging_invariants.py", 181, 7, ("engine/src/prefill/prefill_init.inl", "engine/src/prefill/prefill_plan.inl", "engine/src/prefill/prefill_staging.inl"), ("test_env_hygiene_across_owned_files", "test_query_before_synchronize_in_staging", "test_relayout_and_idle_sync_all_prefill_streams", "test_hoisted_env_and_plan_lookups", "test_zero_byte_alloc_and_transfer_guards")),
    ("test_rx7800xt_prefill_kernels_wmma_invariants.py", 206, 7, ("engine/src/prefill/kernels.c", "engine/src/prefill/kernels_gdn_hip_wmma.c", "engine/src/prefill/kernels_moe_qsa.c"), ("test_env_hygiene_zero_static_getenv_and_zero_raw_atoi_family", "test_safe_env_parsers_and_optin_default_off", "test_rdna3_wave32_and_lds_static_audits", "test_query_before_synchronize_in_gdn_split_tp_buf", "test_hoisted_env_and_stride_math")),
    ("test_rx7800xt_prefill_moe_gdn_invariants.py", 235, 10, ("engine/src/prefill/moe_fused_iq_hip_h11p.c", "engine/src/prefill/moe_fused.c", "engine/src/prefill/gdn_chunk.c", "engine/src/prefill/wmma_gemm.c"), ("test_zero_nontemporal_loads_and_cached_helpers_present", "test_shared_memory_align16_hygiene", "test_zero_dpp_bound_ctrl_false", "test_env_hygiene_and_safe_strtol", "test_zero_token_zero_byte_and_launch_guards")),
    ("test_rx7800xt_prefill_pipeline_invariants.py", 547, 24, ("engine/src/mix/mix_runtime_prefill.inl", "engine/src/prefill/prefill.cpp"), ("test_single_final_stream_sync_only", "test_host_router_uses_disable_timing_event_sync", "test_double_buffer_async_ple_default_on_for_multichunk_and_worker_event_wait", "test_ple_norm_query_stream2_overlap_and_join_before_gate", "test_env_guard_hygiene_and_zero_ssd_vram_invariants")),
    ("test_rx7800xt_prefill_plan_init_invariants.py", 235, 15, ("engine/src/prefill/prefill_plan.inl", "engine/src/prefill/prefill_init.inl", "engine/src/prefill/prefill_helpers.inl", "engine/src/prefill/prefill_lm_run.inl"), ("test_zero_static_latched_pf_env_cached", "test_zero_static_const_getenv_latches", "test_zero_raw_atoi_on_getenv", "test_cold_trace_uses_run_env_snapshot", "test_shared_gate_up_gates_probe_behind_shape_check")),
    ("test_rx7800xt_prefill_run_invariants.py", 214, 8, ("engine/src/prefill/prefill_helpers.inl", "engine/src/prefill/prefill_run.inl", "engine/src/prefill/prefill_lm_run.inl"), ("test_env_hygiene_across_owned_files", "test_gdn_run_env_hoisted_out_of_per_layer_mixer", "test_lm_run_passes_hoisted_kv_ab_probe_to_shared_gate_up", "test_no_unconditional_device_synchronize", "test_no_unconditional_stream_synchronize")),
    ("test_rx7800xt_q36_kernels_invariants.py", 159, 8, ("engine/src/qwen35/q36_engine_kernels_seq.c", "engine/src/qwen35/q36_engine_kernels_attn.c", "engine/src/qwen35/q36_kernels.c", "engine/src/qwen35/q36ref.c"), ("test_target_files_exist", "test_zero_nontemporal_loads", "test_shared_memory_alignas16_hygiene", "test_zero_dpp_bound_ctrl_false", "test_all_global_kernels_have_two_arg_launch_bounds")),
    ("test_rx7800xt_q4_mtp_vram_invariants.py", 223, 9, ("q4_mtp.cu", "q4_mtp_kernels.cuh", "q4_mtp_reserve.hpp"), ("test_reserve_header_exposes_tight_constants_and_functions", "test_default_reserve_matches_measured_baselines", "test_tight_reserve_saves_vram_and_preserves_monotonicity_and_floors", "test_phase_disjoint_scratch_union_vram_savings_math", "test_zero_static_const_getenv_and_raw_atoi_getenv")),
    ("test_rx7800xt_q4_tier_vram_invariants.py", 475, 7, ("engine/src/q4lite/q4_tier.c",), ("test_tier_budget_and_planner_apis_declared_and_wired", "test_16gib_vram_budget_invariants_property", "test_tail_packing_conservation_and_slack_bound", "test_native_cpp_budget_and_planner_execution", "test_redundant_transfer_and_migration_guards_present")),
    ("test_rx7800xt_q4lite_core_kernels_invariants.py", 243, 6, ("engine/src/q4lite/q4_attn.c", "engine/src/q4lite/q4_router.c", "engine/src/q4lite/q4_moe.c", "engine/src/q4lite/q4_moe_kernels.c", "engine/src/q4lite/q4_elastic.c"), ("test_wave32_and_lds_64k_compile_time_guards", "test_env_hygiene_erange_strtoll_and_hoisted_caches", "test_query_before_synchronize_and_device_sync_hygiene", "test_zero_grid_null_divzero_and_64bit_guards", "test_optin_defaults_remain_off")),
    ("test_rx7800xt_qsa_kv_grow_invariants.py", 311, 5, ("engine/src/core/layer_qsa_kv_grow.inl", "engine/src/core/layer_qsa_kv.inl"), ("test_dynamic_env_gate_hygiene_and_default_off", "test_tight_growth_math_vram_savings_on_16gib_rx7800xt", "test_5000_random_tight_growth_tuples_bounds_and_monotonicity", "test_pool_need_and_pool_grow_share_pool_target_slots_and_preserve_active_range", "test_active_copy_bytes_and_layer_qsa_kv_wiring")),
    ("test_rx7800xt_quant_zen5_avx512_invariants.py", 187, 10, ("dot_avx512.cpp", "act_avx512.cpp", "dispatch.cpp", "dequant.cpp", "sk_codecs.cpp"), ("test_no_raw_atoi_or_static_getenv", "test_dispatch_strict_env_flag_and_short_circuit", "test_dispatch_hoisted_isa_and_unsigned_lut_checks", "test_dequant_o1_lut_guards_prefetch_and_q6k_hoist", "test_act_avx512_guards_single_div_and_tail_branch")),
    ("test_rx7800xt_rdna_gr_mad1_invariants.py", 175, 7, ("engine/src/kernels/cuda/rdna_gr.c", "engine/src/kernels/cuda/mix_mad1_gfx1101.c", "engine/src/kernels/cuda/vhead_bitplane.c"), ("test_zero_nontemporal_load_and_mall_preserving_ldg", "test_shared_arrays_use_alignas_16", "test_wave32_assertions_5step_reductions_and_zero_dpp_bound_ctrl_false", "test_env_hygiene_no_static_const_getenv_or_raw_atoi", "test_bit_exact_address_hoisting_invariants")),
    ("test_rx7800xt_serve_agent_docs_invariants.py", 387, 19, ("serve/agent_harness.py", "serve/documents.py", "serve/disk_watch.py", "serve/lifeline.py"), ("test_py_compile_all_owned_files", "test_agent_harness_r59_invariants", "test_documents_r59_invariants", "test_disk_watch_r59_invariants", "test_lifeline_r59_invariants")),
    ("test_rx7800xt_serve_core_engines_invariants.py", 387, 20, ("serve/server_parts/base.py", "serve/server_parts/core.py", "serve/server_parts/engines.py", "serve/lifeline.py"), ("test_py_compile_all_owned_files", "test_base_hot_path_invariants", "test_core_hot_path_invariants", "test_engines_hot_path_invariants", "test_lifeline_hot_path_invariants")),
    ("test_rx7800xt_serve_frontend_telemetry_invariants.py", 394, 15, (), ("test_py_compile_all_owned_and_self", "test_prometheus_static_invariants", "test_runconfig_static_invariants", "test_telemetry_static_invariants", "test_frontend_static_invariants")),
    ("test_rx7800xt_serve_http_api_invariants.py", 372, 15, ("serve/server_parts/chat_api.py", "serve/server_parts/http_api.py", "serve/server_parts/http_sampling.py", "serve/responses.py"), ("test_py_compile_all_owned_files", "test_http_api_hot_path_invariants", "test_responses_hot_path_invariants", "test_http_sampling_and_chat_api_invariants", "test_format_sse_frame_wire_parity")),
    ("test_rx7800xt_serve_mcp_telemetry_invariants.py", 381, 18, ("serve/mcp.py", "serve/telemetry.py", "serve/responses.py", "serve/thinking_budget_v2.py"), ("test_mcp_hoisted_encoders_and_slots", "test_telemetry_hoisted_constants", "test_responses_hoisted_decoder_and_slots", "test_thinking_budget_v2_slotted_dataclasses", "test_slot_has_no_instance_dict")),
    ("test_rx7800xt_serve_replicas_dialect_invariants.py", 136, 4, ("serve/replicas.py",), ("test_replicas_hoisted_constants_and_router", "test_split_hoisted_constants_and_checks", "test_inkling_dialect_hoisted_matchers_and_streaming_parity", "test_inkling_kind_hoisted_tables_and_helpers")),
    ("test_rx7800xt_serve_server_main_invariants.py", 333, 13, ("serve/server.py", "serve/frontend.py"), ("test_py_compile_server_main", "test_precompiled_regexes_and_hoisted_constants", "test_hot_path_elimination_invariants", "test_sse_frame_formatters_wire_parity", "test_sse_and_json_dumps_safe_sanitize_nonfinite")),
    ("test_rx7800xt_serve_tool_harness_invariants.py", 394, 20, ("serve/tool_parallel.py", "serve/agent_harness.py", "serve/documents.py", "serve/thinking_budget_v2.py"), ("test_py_compile_all_owned_modules", "test_tool_parallel_static_invariants", "test_agent_harness_static_invariants", "test_documents_static_invariants", "test_thinking_budget_v2_static_invariants")),
    ("test_rx7800xt_session_dispatch_invariants.py", 203, 8, ("include/strata/core/session.hpp", "engine/src/core/session.cpp"), ("test_session_dispatch_cache_defined_and_populated", "test_scratch_buffer_reuse_and_ensure_method", "test_event_guard_reuses_thread_local_vector", "test_zero_per_token_string_and_vector_churn_in_hot_paths", "test_stage_token_and_gdn_point_at_use_dispatch_cache")),
    ("test_rx7800xt_session_verify_graph_invariants.py", 288, 15, ("engine/src/core/session_token_graph.inl", "engine/src/core/verify_batch_capture.inl", "engine/src/core/verify_helpers.inl", "engine/src/core/verify_init.inl"), ("test_zero_static_const_getenv_caching", "test_zero_raw_atoi_atoll_atof_and_safe_strto_helpers", "test_zero_per_step_env_lookups_in_token_graph_and_verify_hot_paths", "test_lm_head_lora_high_water_mark_vector_reuse", "test_session_token_graph_zero_to_string_allocs")),
    ("test_rx7800xt_spec_drafter_controller_invariants.py", 194, 8, ("engine/src/spec/draft_policy.cpp", "engine/src/spec/suffix_drafter.cpp", "engine/src/spec/controller.cpp", "engine/src/spec/draft_source.cpp"), ("test_env_hygiene_across_all_spec_files", "test_draft_policy_erange_safe_fixed_env_and_deferred_hybrid_getenv", "test_draft_policy_reserve_overflow_and_hoisted_math", "test_suffix_drafter_zero_alloc_numeric_and_modulo_elimination", "test_suffix_drafter_bounds_null_and_env_short_circuit")),
    ("test_rx7800xt_tool_structured_invariants.py", 289, 12, (), ("test_py_compile_all_owned_modules", "test_repair_latex_escapes_edge_cases", "test_extract_json_edge_cases", "test_prepare_format_caches_schema_and_json_object_fast_path", "test_need_table_cache_and_detector_boundaries")),
    ("test_rx7800xt_verify_batch_capture_invariants.py", 174, 5, ("engine/src/core/verify_batch_run.inl", "engine/src/core/verify_record_post.inl", "engine/src/core/verify_capture.inl"), ("test_zero_static_getenv_and_zero_raw_atoi", "test_env_helpers_and_hot_loop_hoisting", "test_stream_sync_and_post_launch_query_hygiene", "test_zero_churn_allocations_zero_byte_guards_and_dedup", "test_nan_inject_dynamic_parser_model")),
    ("test_rx7800xt_verify_loop_invariants.py", 257, 12, ("engine/src/core/verify.cpp",), ("test_zero_static_getenv_caching", "test_zero_raw_atoi_and_safe_strtol_helpers", "test_high_water_mark_scratch_logits_buffer", "test_pipelined_ple_rows_no_assign_realloc", "test_d2h_transfers_slice_active_rows_only")),
    ("test_rx7800xt_verify_record_native_invariants.py", 214, 6, ("engine/src/core/verify_record.inl", "engine/src/core/verify_record_qsa.inl", "engine/src/core/native_dense.cpp", "engine/src/core/native_head.cpp"), ("test_zero_raw_atoi_and_safe_strtol_parsing", "test_zero_static_latched_getenv", "test_zero_env_lookups_inside_hot_loops", "test_stream_and_event_sync_hygiene", "test_zero_byte_transfer_and_clear_guards")),
    ("test_rx7800xt_weights_layout_invariants.py", 157, 7, ("engine/src/core/weights.cpp", "engine/src/core/layout.cpp"), ("test_target_files_exist", "test_align_up_u64_math_and_overflow_semantics", "test_weights_alignment_and_stride_overflow_guards", "test_weights_coalescing_and_zero_byte_guards", "test_weights_no_redundant_lookups_or_slow_parsing")),
]


def as_dicts() -> list[dict[str, Any]]:
    """Return registry entries as JSON-serializable dictionaries."""
    return [
        {
            "file": name,
            "lines": line_count,
            "check_count": check_count,
            "targets": list(targets),
            "key_checks": list(checks),
        }
        for name, line_count, check_count, targets, checks in REGISTRY_B
    ]


def self_test() -> int:
    """Validate structural integrity of the consolidated registry."""
    if not REGISTRY_B:
        print("FAIL: REGISTRY_B is empty", file=sys.stderr)
        return 1
    names = [entry[0] for entry in REGISTRY_B]
    if len(names) != len(set(names)):
        print("FAIL: duplicate filenames in REGISTRY_B", file=sys.stderr)
        return 1
    if names != sorted(names):
        print("FAIL: REGISTRY_B is not sorted alphabetically", file=sys.stderr)
        return 1
    overlap = set(names) & set(SKIPPED_REFERENCED)
    if overlap:
        print(f"FAIL: skipped referenced files present: {sorted(overlap)}", file=sys.stderr)
        return 1
    line_sum = 0
    for name, line_count, check_count, targets, checks in REGISTRY_B:
        if not name.startswith("test_rx7800xt_") or not name.endswith("_invariants.py"):
            print(f"FAIL: unexpected filename {name}", file=sys.stderr)
            return 1
        if line_count <= 0 or check_count < len(checks):
            print(f"FAIL: invalid counts for {name}", file=sys.stderr)
            return 1
        if not isinstance(targets, tuple) or not isinstance(checks, tuple):
            print(f"FAIL: invalid tuple types for {name}", file=sys.stderr)
            return 1
        line_sum += line_count
    if line_sum != TOTAL_REMOVED_LINES:
        print(f"FAIL: line sum mismatch {line_sum} != {TOTAL_REMOVED_LINES}", file=sys.stderr)
        return 1
    print(f"PASS: rx7800xt_invariants_registry_b ({len(REGISTRY_B)} entries, {line_sum} original lines)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List consolidated invariant entries")
    parser.add_argument("--json", action="store_true", help="Emit registry entries as JSON")
    parser.add_argument("--self-test", action="store_true", help="Run registry integrity checks")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.json:
        print(json.dumps(as_dicts(), indent=2))
        return 0
    if args.list or len(sys.argv) == 1:
        for name, line_count, check_count, targets, _ in REGISTRY_B:
            tgt = ", ".join(targets[:3]) if targets else "(none detected)"
            print(f"{name:55s}  {line_count:4d}L  {check_count:2d} checks  targets: {tgt}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
