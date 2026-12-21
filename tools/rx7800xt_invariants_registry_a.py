#!/usr/bin/env python3
"""Consolidated metadata registry A for RX 7800 XT invariant scripts (s11p30 Track 6).

Summarizes the first alphabetical half of unreferenced
tools/test_rx7800xt_*_invariants.py scripts (agent_bridge through layer_qsa).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent


class InvariantEntry(NamedTuple):
    filename: str
    orig_lines: int
    targets: tuple[str, ...]
    checks: tuple[str, ...]


REGISTRY: tuple[InvariantEntry, ...] = (
    InvariantEntry(
        'test_rx7800xt_agent_bridge_invariants.py', 605,
        ('app/host/server/agent/agent-bridge-controls.mjs', 'app/host/server/agent/agent-bridge-turn-events.mjs', 'app/host/server/agent/agent-bridge.mjs', 'app/host/server/agent/events.mjs'),
        ('test_node_syntax_check_all_owned_modules', 'test_static_optimization_invariants', 'test_esm_runtime_parity_and_behavior'),
    ),
    InvariantEntry(
        'test_rx7800xt_arch_mix_drafter_invariants.py', 153,
        ('engine/src/core/alesha_v3_loop.cpp', 'engine/src/core/arch_defaults.cpp', 'engine/src/core/graph.cpp', 'engine/src/mix/mix_composite_drafter.hpp', 'engine/src/mix/mix_mtp_drafter.hpp', 'engine/src/mix/mix_quality_guards.hpp', 'engine/src/mix/mix_spec_prob.hpp'),
        ('test_zero_static_getenv_all_files', 'test_zero_raw_atoi_all_files', 'test_opt_in_default_off_guards', 'test_arch_defaults_never_sets_gpu_max_hw_queues', 'test_arch_defaults_constexpr_zero_alloc_tables', 'test_graph_cpp_replay_and_capture_fast_paths', 'test_alesha_v3_loop_hot_loop_optimizations', 'test_mix_mtp_drafter_optimizations', 'test_mix_quality_guards_optimizations', 'test_mix_composite_drafter_optimizations', 'test_mix_spec_prob_l1_candidates_and_no_redundant_sort'),
    ),
    InvariantEntry(
        'test_rx7800xt_cache_native_invariants.py', 207,
        ('engine/src/core/expert_cache.cpp', 'engine/src/core/native_dense.cpp', 'engine/src/core/native_head.cpp'),
        ('test_env_hygiene_and_safe_parsing', 'test_query_before_synchronize_and_stream_event_flags', 'test_zero_byte_transfer_and_clear_guards', 'test_overflow_and_underflow_safe_size_calculations', 'test_eviction_reset_and_container_hygiene', 'test_stale_slot_owner_eviction_model'),
    ),
    InvariantEntry(
        'test_rx7800xt_conv_session_invariants.py', 232,
        ('engine/src/core/conversation_disk.cpp', 'engine/src/core/conversation_snapshot.cpp', 'engine/src/core/session.cpp'),
        ('test_zero_static_getenv_and_raw_atoi_across_owned_files', 'test_stream_writer_and_reader_overflow_and_null_guards', 'test_prefix_frame_and_codec_overflow_and_null_guards', 'test_dangling_ref_fix_in_place_lru_rotate_and_shrink_to_fit', 'test_restore_kv_parts_overlaps_pooled_h2d_and_guards_null_dst', 'test_layout_vram_take_parallel_memcpy_and_residency_overflow_guards', 'test_overflow_safe_parts_bytes_and_gdn_geometry_guards', 'test_zero_byte_copy_guards_capture_guard_and_scratch_shrink', 'test_overflow_free_ceil_div_and_lru_rotate_equivalence'),
    ),
    InvariantEntry(
        'test_rx7800xt_conv_swap_foresight_invariants.py', 330,
        ('engine/src/core/conversation_snapshot_swap_async.inl', 'engine/src/core/conversation_state_snapshot.inl', 'engine/src/core/expert_source_arena_helpers.inl', 'engine/src/core/expert_source_foresight.inl', 'engine/src/core/router_lookahead.inl'),
        ('test_zero_static_getenv_and_zero_raw_atoi', 'test_foresight_no_per_step_getenv_and_safe_env_parser', 'test_state_snapshot_guards_and_hoisting', 'test_swap_async_onlogn_sync_zerobyte_and_compaction', 'test_arena_helpers_scratch_reuse_and_o1_dedup', 'test_foresight_sync_zero_byte_and_fastpaths', 'test_router_lookahead_cv_bitset_and_minheap_topk', 'test_dual_space_swap_range_overlap_equivalence', 'test_minheap_topk_equivalence', 'test_vram_slot_compaction_and_pcie_bitset_equivalence'),
    ),
    InvariantEntry(
        'test_rx7800xt_conversation_disk_invariants.py', 214,
        ('engine/src/core/conversation_disk.cpp', 'engine/src/core/conversation_file.cpp', 'engine/src/core/conversation_file_io.inl'),
        ('test_zero_static_const_getenv', 'test_zero_raw_atoi_or_atoll', 'test_dynamic_env_checks_preserved', 'test_in_buffer_uses_resize_for_overwrite_and_zero_guard', 'test_in_raw_and_vec_zero_byte_guards', 'test_out_buffer_and_source_zero_guard_and_o1_sizing', 'test_coalesced_fixed_width_framing_and_prereserve', 'test_zero_byte_guards_and_finish_padding_guard', 'test_linux_io_hints_and_atomic_publish_preserved', 'test_stream_buffer_coalescing_and_no_zero_fill_buffers', 'test_file_reader_uses_resize_for_overwrite_and_coalesced_headers', 'test_zero_byte_guards_and_zero_ssd_opt_in_preserved', 'test_coalesced_kv_and_part_headers_match_scalar_encoding'),
    ),
    InvariantEntry(
        'test_rx7800xt_conversation_snapshot_invariants.py', 323,
        ('engine/src/core/conversation_memory.cpp', 'engine/src/core/conversation_snapshot.cpp', 'engine/src/core/conversation_state.cpp'),
        ('test_zero_static_const_getenv', 'test_zero_raw_atoi_or_atoll', 'test_safe_strtol_env_parsers_present', 'test_park_trace_env_consistent', 'test_group_dirs_no_temporary_vector', 'test_sample_host_memory_reuses_single_scratch', 'test_read_proc_file_preserves_capacity', 'test_scan_levels_and_cgroups_prereserve', 'test_transfer_zero_byte_and_self_copy_guards', 'test_vram_kv_o1_hash_lookup_and_cleanup', 'test_parallel_host_memcpy_exact_reserve_and_guards', 'test_kv_save_delta_skip_and_no_zero_fill_resize', 'test_kv_restore_skips_zero_byte_parts', 'test_kv_copy_and_residency_self_skip_and_batched_sync', 'test_copy_zero_byte_and_self_copy_guards', 'test_checkpoint_save_clears_stale_dev_tag_and_skips_zero_smalls', 'test_checkpoint_restore_skips_idle_stream_sync', 'test_checkpoint_copy_self_skip_and_single_batched_sync', 'test_vram_slot_for_guards_and_reserve', 'test_prefix_reuse_across_all_quant_formats', 'test_draft_layer_and_zero_token_edges'),
    ),
    InvariantEntry(
        'test_rx7800xt_core_verify_pipeline_invariants.py', 269,
        ('engine/src/core/verify.cpp', 'engine/src/core/verify_helpers.inl', 'engine/src/core/verify_init.inl', 'engine/src/core/verify_record.inl'),
        ('test_zero_static_getenv_and_zero_raw_atoi_family', 'test_erange_safe_parsers_across_owned_files', 'test_dense_qsa_short_circuits_before_env_probe', 'test_query_before_sync_helpers_clear_sticky_errors', 'test_helpers_and_verify_cpp_replace_raw_stream_syncs', 'test_bump_allocators_and_init_guard_overflow', 'test_null_zero_and_overflow_guards_on_pipeline_paths', 'test_teardown_and_release_cleanup_vram_and_shrink_host_vectors', 'test_bump_alignment_and_overflow_model', 'test_dense_qsa_short_circuit_equivalence', 'test_erange_finite_float_model'),
    ),
    InvariantEntry(
        'test_rx7800xt_core_weights_pinned_conv_invariants.py', 246,
        ('engine/src/core/conversation_file.cpp', 'engine/src/core/pinned.cu', 'engine/src/core/weights.cpp', 'tools/audit_rdna3_roofline.py', 'tools/audit_shared_align.py'),
        ('test_env_hygiene_zero_static_getenv_and_raw_atoi', 'test_weights_env_hoisted_and_safe_parsed', 'test_pinned_query_before_sync_and_sticky_error_clearing', 'test_pinned_overflow_guards_nothrow_and_teardown', 'test_pinned_rdna3_static_audits_zero_findings', 'test_weights_query_before_sync_and_guards', 'test_conversation_file_guards_and_cleanup', 'test_query_before_sync_model_proof', 'test_load_experts_overflow_model_proof'),
    ),
    InvariantEntry(
        'test_rx7800xt_cpu_codecs_ple_invariants.py', 231,
        ('engine/src/artifact/dequant.cpp', 'engine/src/ngram/ple_reader.cpp', 'engine/src/ngram/zen5_avx512_table_lookup.hpp', 'engine/src/quant/dot_generic.cpp', 'engine/src/quant/sk_codecs.cpp', 'engine/src/quant/x86/dot_avx512.cpp'),
        ('test_no_raw_atoi_in_owned_files', 'test_no_static_latched_getenv_in_owned_files', 'test_strict_flag_and_errno_parsing', 'test_dequant_avx512_optimizations', 'test_zen5_table_null_zero_guards_and_hoisted_prefetch', 'test_sk_codecs_vector_fp8_hoisting_and_prefetch', 'test_dot_generic_zero_block_guards_prefetch_and_fused_accum', 'test_dot_avx512_guards_prefetches_and_tail_hoist', 'test_ple_reader_simd_cache_and_unlocked_prefetch', 'test_fp8_e4m3_x16_bit_exact_all_256', 'test_q5_0_single_masked_sub_bit_exact_all_32', 'test_q2_0_lut_broadcast_bit_exact', 'test_accum_q8_a_8_int16_exact_range'),
    ),
    InvariantEntry(
        'test_rx7800xt_cpu_zen5_pool_invariants.py', 241,
        ('engine/src/kernels/cpu/iq_avx512.cpp', 'engine/src/kernels/cpu/kq_avx512.cpp', 'engine/src/kernels/cpu/native_expert.cpp', 'engine/src/kernels/cpu/pool.cpp'),
        ('test_zero_static_getenv_and_zero_raw_atoi', 'test_opt_in_defaults_remain_off_or_unchanged', 'test_strict_env_parsing_and_dep_on', 'test_teardown_resets_env_cache_after_thread_join', 'test_pack_head_bitmask_and_numa_plan_clamp', 'test_wait_parked_division_free_and_worker_single_epoch_load', 'test_null_guards_on_diag_and_numa_helpers', 'test_strict_errno_and_int_range_parsing', 'test_native_fmt_overflow_checks_and_tail_off_reset', 'test_batch_end_underflow_guard_and_quant_vec_stack_split', 'test_row_entry_guards_and_overflow_safe_pf_rows', 'test_strict_env_parsing_without_atoi', 'test_aligned_scratch512_noncopyable_overflow_safe', 'test_all_public_entrypoints_clamp_negative_r0_and_guard_nulls', 'test_seqlock_acq_rel_ordering_in_batch_begin', 'test_single_shared_tls_scratch_and_overflow_safe_growth', 'test_entry_guards_and_overflow_safe_row_bounds'),
    ),
    InvariantEntry(
        'test_rx7800xt_device_sync_invariants.py', 161,
        ('engine/include/strata/core/device.hpp', 'engine/src/core/device.cu'),
        ('test_sync_events_use_disable_timing_flag', 'test_non_blocking_streams_and_zero_device_sync', 'test_lock_free_device_caches_and_ensure_device', 'test_env_hygiene_no_static_const_getenv_or_raw_atoi', 'test_rdna3_static_audits_zero_findings'),
    ),
    InvariantEntry(
        'test_rx7800xt_dflash2_invariants.py', 94,
        ('engine/src/core/dflash2.cpp', 'engine/src/core/dflash2_runtime.inl'),
        ('test_zero_static_getenv_and_raw_atoi_getenv', 'test_query_before_synchronize_and_zero_device_sync', 'test_zero_byte_copy_and_memset_guards', 'test_deduplicated_env_and_slimming_helpers'),
    ),
    InvariantEntry(
        'test_rx7800xt_expert_adapter_stage_invariants.py', 302,
        ('engine/src/core/expert_source_adapter.inl', 'engine/src/core/expert_source_gguf_stage.inl', 'engine/src/core/expert_source_pin_complement.inl'),
        ('test_env_hygiene_no_static_const_getenv_or_raw_atoi', 'test_no_static_latched_env_caches', 'test_adapter_dead_array_and_oor_n2_removed', 'test_adapter_sparse_job_of_and_zero_byte_guards', 'test_gguf_stage_zero_byte_hoist_and_cgroup_stack_buf', 'test_pin_complement_zero_ssd_and_optimizations', 'test_behavioral_oor_grouping_equivalence', 'test_behavioral_top4_prefetch_equivalence', 'test_behavioral_trim_boundary_equivalence'),
    ),
    InvariantEntry(
        'test_rx7800xt_expert_arena_warm_invariants.py', 258,
        ('engine/src/core/expert_source_arena.inl', 'engine/src/core/expert_source_helpers.inl', 'engine/src/core/expert_source_read_warm.inl'),
        ('test_zero_static_getenv_and_zero_raw_atoi', 'test_erange_and_finite_checks_in_parsers', 'test_overflow_safe_geometry_and_arena_size_checks', 'test_close_resets_state_and_shrinks_buffers', 'test_arena_hot_methods_zero_byte_and_overflow_guards', 'test_wait_for_ram_and_overflow_safe_helpers', 'test_read_direct_null_bounds_fd_and_offset_guards', 'test_warm_cached_share_copy_and_release_guards', 'test_numa_slice_ranges_no_wrap_and_exact_partition', 'test_wait_for_ram_termination_on_invalid_steps'),
    ),
    InvariantEntry(
        'test_rx7800xt_expert_cache_arena_invariants.py', 264,
        ('engine/src/core/expert_cache.cpp', 'engine/src/core/expert_source_arena.inl', 'engine/src/core/expert_source_helpers.inl', 'engine/src/core/expert_source_read_warm.inl'),
        ('test_target_files_exist', 'test_env_hygiene_zero_static_const_getenv_and_zero_raw_atoi', 'test_expert_cache_invariants', 'test_arena_invariants_and_zero_ssd_safety', 'test_helpers_invariants', 'test_read_warm_invariants', 'test_coalesce_parts_model_bit_exact', 'test_layer_pcie_fast_matches_bruteforce'),
    ),
    InvariantEntry(
        'test_rx7800xt_expert_cache_invariants.py', 435,
        ('engine/src/core/expert_cache.cpp', 'engine/src/core/expert_cache_vmm_profile.inl'),
        ('test_zero_static_const_getenv_and_raw_atoi_getenv', 'test_lfu_guard_env_is_dynamic_and_default_off', 'test_hot_lookup_and_bounded_eviction_structure', 'test_vmm_profile_o1_segments_and_contiguous_profile_sort', 'test_o1_mapped_bytes_and_shrink_match_linear_reference', 'test_hot_expert_pin_guard_blocks_cold_eviction', 'test_active_token_recency_protection_prevents_intra_token_eviction', 'test_periodic_halving_decay_allows_phase_adaptation', 'test_rank_learned_profile_off_vs_on_guard', 'test_lfu_guard_reduces_evictions_and_pcie_h2d_transfers_under_zipfian_moe'),
    ),
    InvariantEntry(
        'test_rx7800xt_expert_source_invariants.py', 374,
        ('engine/src/core/expert_source.cpp', 'engine/src/core/expert_source_file_io.inl', 'engine/src/core/expert_source_prefetch_direct.inl', 'engine/src/core/expert_source_resident.inl'),
        ('test_zero_static_const_getenv_and_zero_raw_atoi', 'test_shared_env_helpers_use_parse_env_long', 'test_prefetch_direct_env_readers_are_dynamic', 'test_ram_stage_parses_env_outside_lock', 'test_file_io_zero_byte_and_null_guards', 'test_prefetch_direct_zero_byte_and_null_guards', 'test_resident_zero_byte_and_empty_staged_guards', 'test_zc_roles_uses_binary_search_and_range_guard', 'test_wait_landed_skips_mutex_when_no_pending', 'test_fetch_worker_pool_recycles_batches_and_swap_pops', 'test_warm_scored_uses_o1_dedup_and_clean_teardown', 'test_ram_queue_lockfree_fastpath_o1_lookup_and_compaction', 'test_device_alias_and_blob_stable_single_pass', 'test_zc_keys_binary_search_equivalence', 'test_ram_install_compaction_equivalence', 'test_warm_scored_prefilter_and_o1_dedup_equivalence', 'test_wait_async_swap_and_pop_equivalence'),
    ),
    InvariantEntry(
        'test_rx7800xt_expert_source_io_invariants.py', 246,
        ('engine/src/core/expert_source_file_io.inl', 'engine/src/core/expert_source_gguf_stage.inl', 'engine/src/core/expert_source_prefetch_direct.inl'),
        ('test_zero_static_getenv_and_zero_raw_atoi', 'test_advise_mapped_experts_zero_byte_and_null_guard', 'test_resident_in_uses_stack_fastpath', 'test_spans_has_null_and_bounds_guards', 'test_warm_scored_hoists_invariants_and_overflow_safe_budget', 'test_set_io_prefetch_guards_geometry_and_gate_order', 'test_io_worker_hoists_dedup_and_guards_clock', 'test_io_stop_and_close_release_temporary_buffers', 'test_open_gguf_cleans_up_when_maps_empty', 'test_copy_from_files_zero_byte_guard_and_batched_atomics', 'test_claim_stage_fallback_madvise_size_and_conditional_error_clear', 'test_gate_cache_room_reuses_read_small_file', 'test_note_async_read_and_stage_free_events', 'test_fetch_worker_pool_submit_single_lock_fastpath', 'test_prefetch_claim_todo_zc_roles_and_pairs_guards', 'test_advise_pairs_and_fill_many_role_guards', 'test_strict_zero_ssd_guards_on_direct_fallbacks', 'test_release_startup_stage_query_sync_and_shrink_to_fit', 'test_warm_scored_hoisted_math_and_overflow_guard_equivalence', 'test_batched_span_residency_accounting_equivalence'),
    ),
    InvariantEntry(
        'test_rx7800xt_gdn_moe_defaults_invariants.py', 101,
        ('engine/src/core/layer_pr18_gdn_moe.inl', 'engine/src/core/nv_defaults.cpp'),
        ('test_zero_static_getenv_and_zero_raw_atoi', 'test_gdn_moe_no_hot_loop_getenv', 'test_gdn_moe_unified_buffers_and_guards', 'test_nv_defaults_constexpr_tables_and_hygiene'),
    ),
    InvariantEntry(
        'test_rx7800xt_generate_driver_invariants.py', 258,
        ('engine/src/program/generate.cpp', 'engine/src/program/generate_adapt.hpp', 'engine/src/program/generate_env_config.hpp', 'engine/src/program/generate_slot.hpp'),
        ('test_zero_static_getenv_or_snapshot_caching', 'test_zero_raw_atoi_calls', 'test_safe_parsers_and_dynamic_snapshot_in_env_config', 'test_decode_loops_use_captured_env_snapshot', 'test_hoisted_mixed_split_timing_and_refill_blocking', 'test_hoisted_scratch_buffers_zero_per_step_allocs', 'test_adapt_ranking_and_slot_fast_paths', 'test_ranking_early_exit_partial_sort_and_sort_top_equivalence', 'test_slot_emitted_batch_equivalence'),
    ),
    InvariantEntry(
        'test_rx7800xt_gguf_reader_invariants.py', 137,
        ('engine/include/strata/artifact/gguf_reader.hpp', 'engine/src/artifact/gguf_reader.cpp'),
        ('test_target_files_exist', 'test_cli_uses_on_payload_mapping_and_main_guard', 'test_sorted_fast_path_and_compact_unsorted_fallback', 'test_single_geometry_lookup_pot_align_and_overflow_guards', 'test_header_o1_indices_prereservation_and_bounds_safety', 'test_alignment_and_payload_bytes_reference_model', 'test_env_hygiene_no_static_const_getenv_or_raw_atoi'),
    ),
    InvariantEntry(
        'test_rx7800xt_gpu_autonomous_invariants.py', 157,
        ('engine/src/mix/mix_runtime_decode.inl', 'engine/src/q4lite/q4_attn.cu', 'engine/src/q4lite/q4_attn.hpp', 'tools/audit_rdna3_roofline.py', 'tools/audit_shared_align.py'),
        ('test_attn_decode_inc_pos_declared_and_defined', 'test_decode_pos_inc_arithmetic_equivalence', 'test_step_logits_uses_bucketed_graph_with_eager_fallback', 'test_gpu_autonomous_decode_optin_and_dynamic_env_invariants', 'test_rdna3_static_audits_zero_findings_on_q4_attn'),
    ),
    InvariantEntry(
        'test_rx7800xt_hip_graph_invariants.py', 246,
        ('engine/include/strata/core/batch_graph_key.hpp', 'engine/include/strata/hip_compat/cuda_runtime.h', 'engine/include/strata/platform/hip_compat/strata_hip.h', 'engine/src/core/graph.cpp', 'engine/src/core/session_token_graph.inl'),
        ('test_hip_compat_maps_cuda_graph_upload_to_hip_graph_upload', 'test_graph_cpp_calls_cuda_graph_upload_after_instantiate', 'test_session_token_graph_calls_cuda_graph_upload_after_instantiate', 'test_dynamic_strata_hip_graph_guard_and_zero_static_const_getenv', 'test_pointer_fingerprint_invalidation_safety', 'test_hot_path_zero_temp_string_allocs_and_lightweight_counters'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_agent_invariants.py', 435,
        ('app/host/server/agent/context-budget.mjs', 'app/host/server/agent/context-optimizer.mjs', 'app/host/server/agent/tool-fix.mjs', 'app/host/server/agent/turn-guard.mjs'),
        ('test_node_syntax_check_all_owned_modules', 'test_static_optimization_invariants', 'test_esm_runtime_parity_and_behavior'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_browser_sse_canonical_invariants.py', 471,
        ('app/host/server/rx7800xt/radix-prefix-canonical.mjs', 'app/host/server/rx7800xt/sse-guard.mjs', 'app/host/server/rx7800xt/thermal-roofline-shifter.mjs', 'app/host/server/visual-browser.mjs'),
        ('test_all_owned_mjs_modules_parse_cleanly', 'test_static_optimization_invariants', 'test_visual_browser_runtime_parity', 'test_sse_guard_runtime_parity', 'test_thermal_roofline_shifter_runtime_parity', 'test_radix_prefix_canonical_runtime_parity'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_browser_timeskip_invariants.py', 682,
        ('app/host/server/timeskip-fork.mjs', 'app/host/server/timeskip.mjs', 'app/host/server/visual-browser-snapshot.mjs', 'app/host/server/visual-browser.mjs'),
        ('test_node_syntax_check_all_owned_modules', 'test_static_optimization_invariants', 'test_esm_runtime_parity_and_behavior'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_inference_workspace_invariants.py', 550,
        ('app/host/server/cognitive-memory.mjs', 'app/host/server/index-turns.mjs', 'app/host/server/inference.mjs', 'app/host/server/workspace-index.mjs'),
        ('test_node_syntax_check_all_owned_modules', 'test_static_optimization_invariants', 'test_esm_runtime_parity_and_behavior'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_native_control_invariants.py', 629,
        ('app/host/server/native-control-health.mjs', 'app/host/server/native-control-models.mjs', 'app/host/server/native-control-spawn.mjs', 'app/host/server/native-control.mjs'),
        ('test_node_syntax_check_all_owned_modules', 'test_static_optimization_invariants', 'test_esm_runtime_parity_and_behavior'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_prefix_sse_invariants.py', 555,
        ('app/host/server/rx7800xt/prefix-kv-cascade.mjs', 'app/host/server/rx7800xt/radix-prefix-cache.mjs', 'app/host/server/rx7800xt/radix-prefix-canonical.mjs', 'app/host/server/rx7800xt/sse-guard.mjs'),
        ('test_node_syntax_check_all_four_modules', 'test_static_optimization_and_safety_invariants', 'test_canonicalization_and_compactor_parity', 'test_radix_tree_heap_eviction_snap_and_splice_parity', 'test_prefix_kv_cascade_invariants_and_metrics_parity', 'test_sse_guard_throughput_backpressure_and_hub_parity'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_profile_rlhf_invariants.py', 347,
        ('app/host/server/agent/profile.mjs', 'app/host/server/local-rlhf-orchestrator.mjs', 'app/host/server/local-rlhf.mjs', 'app/host/server/wddm-vram-supervisor.mjs'),
        ('test_profile_invariants', 'test_orchestrator_invariants', 'test_local_rlhf_store_and_handler_invariants', 'test_wddm_vram_supervisor_invariants'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_rocm_control_bridge_invariants.py', 352,
        ('app/host/server/agent/agent-bridge.mjs', 'app/host/server/index-turns.mjs', 'app/host/server/native-control-health.mjs', 'app/host/server/native-control-models.mjs', 'app/host/server/native-control-spawn.mjs', 'app/host/server/rx7800xt/linux-rocm-telemetry.mjs'),
        ('test_node_syntax_check_all_owned_mjs', 'test_linux_rocm_telemetry_invariants_and_runtime', 'test_native_control_spawn_invariants_and_runtime', 'test_native_control_models_invariants_and_runtime', 'test_native_control_health_invariants_and_runtime', 'test_index_turns_and_agent_bridge_invariants'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_router_governor_invariants.py', 766,
        ('app/host/server/rx7800xt/multitask-governor.mjs', 'app/host/server/rx7800xt/optin-control.mjs', 'app/host/server/rx7800xt/ram-guard.mjs', 'app/host/server/rx7800xt/router.mjs'),
        ('test_all_owned_mjs_pass_node_check', 'test_router_o1_dispatch_ring_buffer_and_hoisted_constants', 'test_multitask_governor_o1_state_map_ring_history_and_hoisted_regexes', 'test_ram_guard_hoisted_regexes_single_pass_and_caps', 'test_optin_control_default_off_hoisted_sets_and_bounded_buffer', 'test_ram_guard_parity_and_5_step_evictions', 'test_multitask_governor_parity_ring_history_and_0ssd', 'test_optin_control_default_off_and_ab_winner_gates', 'test_router_o1_dispatch_voice_ring_optin_and_ultra_telemetry'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_routes_invariants.py', 726,
        ('app/host/server/index-routes-agent.mjs', 'app/host/server/index-routes-core.mjs', 'app/host/server/index-routes-workspace.mjs', 'app/host/server/index.mjs'),
        ('test_node_syntax_check_all_owned_modules', 'test_static_optimization_invariants', 'test_node_esm_behavioral_invariants'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_runtime_hw_invariants.py', 380,
        ('app/host/server/control-runtime.mjs', 'app/host/server/engine.mjs', 'app/host/server/hardware.mjs', 'app/host/server/models.mjs', 'app/host/server/monitor.mjs'),
        ('test_syntax_all_target_modules', 'test_runtime_behavior_cases', 'test_static_optimization_and_safety_invariants'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_rx_modules_invariants.py', 481,
        ('app/host/server/rx7800xt/multitask-governor.mjs', 'app/host/server/rx7800xt/prefix-kv-cascade.mjs', 'app/host/server/rx7800xt/radix-prefix-cache.mjs', 'app/host/server/rx7800xt/router.mjs'),
        ('test_all_owned_mjs_syntax_ok', 'test_static_r58_optimization_invariants', 'test_radix_prefix_cache_behavioral_parity', 'test_prefix_kv_cascade_behavioral_parity', 'test_multitask_governor_behavioral_parity', 'test_router_behavioral_parity'),
    ),
    InvariantEntry(
        'test_rx7800xt_host_telemetry_invariants.py', 516,
        ('app/host/server/rx7800xt/linux-rocm-telemetry.mjs', 'app/host/server/rx7800xt/thermal-roofline-shifter.mjs', 'app/host/server/rx7800xt/ultra-telemetry-kpis.mjs', 'app/host/server/rx7800xt/ultra-telemetry.mjs'),
        ('test_node_syntax_check_all_targets', 'test_static_hoisting_and_o1_ring_buffer_invariants', 'test_linux_rocm_telemetry_behavioral_parity', 'test_ultra_telemetry_and_kpis_behavioral_parity', 'test_thermal_roofline_shifter_behavioral_parity'),
    ),
    InvariantEntry(
        'test_rx7800xt_iq_kernels_invariants.py', 206,
        ('engine/src/kernels/cuda/iq_kernels_amd_lds.cuh', 'engine/src/kernels/cuda/iq_kernels_dequant.cuh', 'engine/src/kernels/cuda/iq_kernels_vecdot.cuh'),
        ('test_zero_nontemporal_load_and_slc_bypass', 'test_lds_shared_alignment_16b_hygiene', 'test_zero_dpp_bound_ctrl_false', 'test_env_hygiene_no_static_const_getenv_or_raw_atoi', 'test_zero_redundant_zero_shifts_and_duplicate_loads', 'test_audit_shared_align_zero_findings', 'test_audit_rdna3_roofline_zero_findings'),
    ),
    InvariantEntry(
        'test_rx7800xt_kernels_gr_router_invariants.py', 203,
        ('engine/src/kernels/cuda/fused_gr_persist.cuh', 'engine/src/kernels/cuda/router_top10.cu', 'engine/src/kernels/cuda/verify_kernels_gdn.cuh'),
        ('test_zero_device_synchronize_and_query_before_sync', 'test_env_hygiene_and_safe_parsing', 'test_zero_work_and_null_launch_guards', 'test_wave32_guards_and_optin_defaults_intact', 'test_rdna3_static_audits_zero_findings'),
    ),
    InvariantEntry(
        'test_rx7800xt_kernels_mmvq_qsa_topk_invariants.py', 210,
        ('engine/src/kernels/cuda/native_mmvq_packed.cuh', 'engine/src/kernels/cuda/native_mmvq_quant_single.cuh', 'engine/src/kernels/cuda/qsa_select_topk_kernels.cuh', 'engine/src/kernels/cuda/vhead_bitplane.cu'),
        ('test_env_hygiene_no_static_getenv_or_raw_atoi', 'test_wave32_compile_guards_and_rdna3_safety', 'test_lds_alignas16_hygiene_including_qsa_topk', 'test_query_before_synchronize_and_zero_device_sync', 'test_hoisted_env_and_device_caches', 'test_zero_grid_null_bounds_and_64bit_indexing_guards', 'test_audit_shared_align_zero_findings', 'test_audit_rdna3_roofline_zero_findings'),
    ),
    InvariantEntry(
        'test_rx7800xt_kernels_qsa_sampler_invariants.py', 162,
        ('engine/src/kernels/cuda/qsa_decode_attn.cu', 'engine/src/kernels/cuda/rdna_mmvq.cu', 'engine/src/kernels/cuda/sampler.cu'),
        ('test_env_hygiene_no_static_getenv_or_raw_atoi', 'test_wave32_compile_guards_and_no_dpp_bound_ctrl_false', 'test_sampler_query_before_synchronize_and_zero_device_sync', 'test_host_overhead_hoisting_and_lock_free_caches', 'test_zero_grid_launch_guards_and_64bit_indexing', 'test_audit_shared_align_zero_findings', 'test_audit_rdna3_roofline_zero_findings'),
    ),
    InvariantEntry(
        'test_rx7800xt_kernels_rdna_gr_invariants.py', 204,
        ('engine/src/kernels/cuda/fused_gr_base.cuh', 'engine/src/kernels/cuda/fused_gr_split_amd.cuh', 'engine/src/kernels/cuda/rdna_gr.cu'),
        ('test_env_hygiene_and_safe_parsing', 'test_zero_grid_null_and_bounds_guards', 'test_host_launch_overhead_hoisting_and_sync_hygiene', 'test_wave32_lds_64bit_indexing_and_optin_defaults', 'test_rdna3_static_audits_zero_findings'),
    ),
    InvariantEntry(
        'test_rx7800xt_kernels_verify_dflash2_invariants.py', 218,
        ('engine/src/kernels/cuda/dflash2.cu', 'engine/src/kernels/cuda/dflash2_kernels.cuh', 'engine/src/kernels/cuda/verify_kernels.cu', 'engine/src/kernels/cuda/verify_kernels_head.cuh'),
        ('test_env_hygiene_no_static_getenv_or_raw_atoi', 'test_wave32_compile_guards_and_no_dpp_bound_ctrl_false', 'test_zero_blocking_host_synchronizations', 'test_host_overhead_hoisting_and_sticky_error_cleanup', 'test_zero_grid_null_and_bounds_guards', 'test_64bit_overflow_safe_indexing', 'test_audit_shared_align_zero_findings', 'test_audit_rdna3_roofline_zero_findings'),
    ),
    InvariantEntry(
        'test_rx7800xt_kv_elastic_invariants.py', 193,
        ('engine/src/q4lite/q4_kv_elastic.cu', 'engine/src/q4lite/q4_kv_elastic.hpp'),
        ('test_edge_cases_and_overflow_clamping', 'test_property_5000_random_tuples_never_exceed_mapped_or_full', 'test_active_range_only_memset_and_memcpy_invariants', 'test_vram_trim_optin_default_off_and_reclaim_invariants', 'test_dynamic_env_hygiene_no_static_const_or_raw_atoi_getenv', 'test_audit_shared_align_zero_findings', 'test_audit_rdna3_roofline_zero_findings'),
    ),
    InvariantEntry(
        'test_rx7800xt_layer_qsa_invariants.py', 134,
        ('engine/src/core/layer_qsa_block_ple.inl', 'engine/src/core/layer_qsa_kv.inl'),
        ('test_zero_static_getenv_and_zero_raw_atoi', 'test_strict_env_parsing_and_opt_in_defaults', 'test_query_before_synchronize', 'test_zero_byte_guards_and_slimming_invariants'),
    ),
)


def cmd_list() -> int:
    for entry in REGISTRY:
        print(f"{entry.filename} | lines={entry.orig_lines} | targets={len(entry.targets)} | checks={len(entry.checks)}")
    total_lines = sum(e.orig_lines for e in REGISTRY)
    print(f"Total entries: {len(REGISTRY)} (original lines consolidated: {total_lines})")
    return 0


def cmd_self_test() -> int:
    assert len(REGISTRY) > 0, "REGISTRY must not be empty"
    names = [e.filename for e in REGISTRY]
    assert names == sorted(names), "REGISTRY must be sorted alphabetically"
    assert len(names) == len(set(names)), "REGISTRY must not contain duplicates"
    missing: list[str] = []
    for entry in REGISTRY:
        assert entry.filename.startswith("test_rx7800xt_")
        assert entry.filename.endswith("_invariants.py")
        assert entry.orig_lines > 0
        assert len(entry.checks) > 0, f"{entry.filename} has no checks"
        for target in entry.targets:
            if not (ROOT / target).is_file():
                missing.append(f"{entry.filename}: {target}")
    if missing:
        print("Missing target files:", *missing, sep="\n  ", file=sys.stderr)
        return 1
    total_checks = sum(len(e.checks) for e in REGISTRY)
    print(f"OK: {len(REGISTRY)} entries, {total_checks} checks, all target paths verified.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RX 7800 XT invariants registry (part A).")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list", action="store_true", help="List consolidated invariant entries.")
    group.add_argument("--self-test", action="store_true", help="Validate registry metadata and target paths.")
    args = parser.parse_args(argv)
    if args.self_test:
        return cmd_self_test()
    return cmd_list()


if __name__ == "__main__":
    raise SystemExit(main())
