# Hardware-free C++17 and C++20 unit tests.
# Opt-in via -DSTRATA_BUILD_HARDWARE_FREE_TESTS=ON so default ROCm/Vulkan builds
# are completely unaffected.

include_guard(GLOBAL)

option(STRATA_BUILD_HARDWARE_FREE_TESTS "Build hardware-free C++ unit tests" OFF)

if(STRATA_BUILD_HARDWARE_FREE_TESTS)
  enable_testing()
  find_package(Threads REQUIRED)

  include("${CMAKE_CURRENT_LIST_DIR}/EnableTestAssertions.cmake")

  get_filename_component(_strata_hf_repo_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
  set(_strata_hf_tests_dir "${_strata_hf_repo_root}/tests")

  function(_strata_hf_defaults target)
    _strata_hardware_free_enable_assertions(${target})
    target_include_directories(${target} PRIVATE
      "${_strata_hf_repo_root}"
      "${_strata_hf_repo_root}/engine/include"
    )
    target_compile_features(${target} PRIVATE cxx_std_23)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_definitions(${target} PRIVATE
      $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
      $<$<BOOL:${WIN32}>:NOMINMAX>
    )
    target_compile_options(${target} PRIVATE
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4;/utf-8;/permissive->
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang>,$<BOOL:${MSVC}>>:/W4;/utf-8>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Wall;-Wextra>
    )
    if(STRATA_WERROR)
      target_compile_options(${target} PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/WX>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Werror>
      )
    endif()
    target_link_libraries(${target} PRIVATE Threads::Threads)
  endfunction()

  set(_strata_hardware_free_tests
    test_mix_composite_drafter
    test_mix_longctx_yarn_leansparse
    test_mix_lossless_sampler
    test_mix_quality_guards
    test_mix_serve_session
    test_mix_track1_4_runtime_facade
    test_adversarial_cpp_edge_cases
    test_adversarial_mix_numerical_safety
    hipblaslt_algo_cache_test
    hipblaslt_secondary_layout_test
    swift_hipblaslt_test
    kv_mall_dispatch_test
    kv_hot_window_test
    kv_pool_grow_test
    kv_grow_rules_test
    qsa_prefix_test
    qsa_wide_masks_test
    mtp_attn_live_chunks_test
    kv_cold_q4_test
    expert_activation_test
    router_lookahead_test
    swift_mid_topk_test
    ple_q8_transfer_test
    swift_resident_test
    swift_mall_cold_test
    layer_lookup_test
    fused_gr_device_test
    mix_prefill_workspace_test
    weight_staging_test
    native_dense_staging_test
    cpu_moe_pool_test
    universal_h2d_test
    pinned_ring_test
    conversation_token_match_test
    ple_stream_gather_test
    ple_job_order_test
    q4_ple_hash_test
    safetensors_read_test
    ple_retired_pages_test
    ple_keepalive_test
    hipblaslt_workspace_test
    mmvq_fused_plan_test
    mmvf_tile2_test
    sampler_penalty_count_test
    sampler_scratch_cache_test
    prompt_wire_test
    generate_numeric_test
    generate_adapt_test
    generate_slot_test
    verify_replay_host_test
    swift_prefill_embedding_test
    mtp_serial_layout_test
    flag_order_host_test
    batch_graph_key_test
    native_core_review_test
    prefill_paged_kv_test
    prefill_qsa_score_slab_test
    prefill_route_tiles_test
    prefill_h11p_act_stage_test
    prefill_shared_pfg_test
    memory_plan_test
    slot_sample_runs_test
    verify_mapped_test
    verify_commit_words_test
    ple_history_restore_test
    ple_window_copy_test
    split_handoff_copy_test
    device_hits_plan_test
    dense_arena_test
    batch_layout_fast_test
    guarded_head_test
    df2_topk_lane_test
    df2_causal_prefix_test
    df2_host_log_test
    test_cuda_semantic_plan
    test_df2_pack_resources
    q6_head_dpp_layout_test
    hc_down_pair_plan_test
    hc_exact_q8_plan_test
    greedy_split_test
    split_pool_index_test
    mtp_q4_packed_test
    mtp_dense_io_test
    swift_lm_router_handoff_test
    qsa_legacy_layout_test
    swift_lm_qsa_test
    lm_walk_rule_test
    swift_resident_plan_mask_test
    verify_logit_replay_test
    verify_sparse_quality_dump_test
    gdn_rolling_test
  )

  # Linux research fixtures share the HOST compiler, assertions and CTest
  # registration. List them explicitly: deleting a source must fail configure.
  if(STRATA_CHECKS_ONLY STREQUAL "HOST" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND _strata_hardware_free_tests
      r19_nine_pillar_primitives_test
      r20_adaptive_spec_engine_test
      r20_gdn_compact_decode_test
      r20_moe_cross_row_dma_test
      r20_moe_shared_fusion_plan_test
      r20_q6_head_norm_prune_test
      r20_qsa_kv_hot_window_test
      r21_gdn_state_vgpr_fusion_test
      r21_hip_graph_supernode_plan_test
      r21_mtp_draft_head_prune_test
      r21_ple_window_dedup_test
      r21_prefill_causal_prefix_elision_test
      r21_qsa_qknorm_rope_quant_fuse_test
      r21_residual_delta_gate_test
      r21_router_wave32_top8_fuse_test
      r21_shared_q8_act_reuse_test
      r22_gdn_conv1d_silu_ring_fuse_test
      r22_kv_zero_copy_rollback_test
      r22_mall_residency_scheduler_test
      r22_moe_token_group_pack_test
      r22_qsa_flash_decode_splitkv_test
      r22_swiglu_dequant_register_fuse_test
      r22_target_head_batch_fusion_test
      r22_tiered_kv_compression_guard_test
      r24_aql_doorbell_chain_test
      r24_autonomous_decode_burst_test
      r24_gfx1101_cu_partition_test
      r24_gpu_mcu_runtime_flags_test
      r24_in_wgp_constrained_sampling_test
      r24_in_wgp_dynamic_moe_test
      r24_micro_fsm_lifecycle_test
      r24_online_hidden_monitor_steering_test
      r24_spec_autonomous_loop_test
      test_plamo3_rx7800xt
    )
  endif()

  foreach(_strata_hf_test IN LISTS _strata_hardware_free_tests)
    set(_strata_hf_src "${_strata_hf_tests_dir}/${_strata_hf_test}.cpp")
    if(NOT EXISTS "${_strata_hf_src}")
      set(_strata_hf_src "${_strata_hf_repo_root}/engine/tests/${_strata_hf_test}.cpp")
    endif()
    if(NOT EXISTS "${_strata_hf_src}" AND _strata_hf_test MATCHES "^(verify_replay_host|verify_logit_replay|verify_sparse_quality_dump|kv_grow_rules)_test$")
      set(_strata_hf_src "${_strata_hf_repo_root}/engine/tests/core/${_strata_hf_test}.cpp")
    endif()
    if(NOT EXISTS "${_strata_hf_src}" AND _strata_hf_test MATCHES "^(qsa_legacy_layout|swift_lm_qsa|lm_walk_rule)_test$")
      set(_strata_hf_src "${_strata_hf_repo_root}/engine/tests/prefill/${_strata_hf_test}.cpp")
    endif()
    if(NOT EXISTS "${_strata_hf_src}" AND _strata_hf_test STREQUAL "device_hits_plan_test")
      set(_strata_hf_src "${_strata_hf_repo_root}/engine/src/core/device_hits_plan_test.cpp")
    endif()
    if(NOT EXISTS "${_strata_hf_src}" AND _strata_hf_test STREQUAL "dense_arena_test")
      set(_strata_hf_src "${_strata_hf_repo_root}/engine/src/core/dense_arena_test.cpp")
    endif()
    if(NOT EXISTS "${_strata_hf_src}" AND _strata_hf_test STREQUAL "cpu_moe_pool_test")
      set(_strata_hf_src "${_strata_hf_repo_root}/engine/src/core/cpu_moe_pool_test.cpp")
    endif()
    if(STRATA_CHECKS_ONLY STREQUAL "HOST" AND NOT EXISTS "${_strata_hf_src}")
      message(FATAL_ERROR "Missing declared HOST test source: ${_strata_hf_test}")
    endif()
    if(EXISTS "${_strata_hf_src}" AND NOT TARGET ${_strata_hf_test})
      add_executable(${_strata_hf_test} "${_strata_hf_src}")
      _strata_hf_defaults(${_strata_hf_test})
      if(_strata_hf_test MATCHES "^(weight_staging|native_dense_staging|split_pool_index)_test$")
        set(_mock_dir "${_strata_hf_repo_root}/engine/tests/weight_staging_mock")
        target_include_directories(${_strata_hf_test} BEFORE PRIVATE "${_mock_dir}")
        if(_strata_hf_test STREQUAL "native_dense_staging_test")
          # This fixture needs its own C++20 build of the loader.
          target_sources(native_dense_staging_test PRIVATE
            "${_strata_hf_repo_root}/engine/src/core/weights.cpp"
            "${_strata_hf_repo_root}/engine/src/core/native_dense.cpp")
          target_compile_features(native_dense_staging_test PRIVATE cxx_std_23)
        else()
          if(NOT TARGET strata_hf_mock_weights)
            add_library(strata_hf_mock_weights OBJECT "${_strata_hf_repo_root}/engine/src/core/weights.cpp")
            _strata_hf_defaults(strata_hf_mock_weights)
            target_include_directories(strata_hf_mock_weights BEFORE PRIVATE "${_mock_dir}")
          endif()
          target_link_libraries(${_strata_hf_test} PRIVATE strata_hf_mock_weights)
        endif()
      elseif(_strata_hf_test STREQUAL "swift_prefill_embedding_test")
        target_compile_features(swift_prefill_embedding_test PRIVATE cxx_std_23)
      elseif(_strata_hf_test STREQUAL "pinned_ring_test")
        target_include_directories(pinned_ring_test BEFORE PRIVATE
          "${_strata_hf_repo_root}/engine/tests/pinned_ring_mock")
      elseif(_strata_hf_test STREQUAL "verify_replay_host_test")
        target_include_directories(verify_replay_host_test BEFORE PRIVATE
          "${_strata_hf_repo_root}/engine/tests/core/verify_host_mock")
      elseif(_strata_hf_test STREQUAL "flag_order_host_test")
        target_include_directories(flag_order_host_test BEFORE PRIVATE
          "${_strata_hf_repo_root}/engine/tests/flag_order_mock")
      elseif(_strata_hf_test STREQUAL "q4_ple_hash_test")
        target_sources(q4_ple_hash_test PRIVATE "${_strata_hf_repo_root}/engine/src/q4lite/q4_ple.cpp")
      elseif(_strata_hf_test STREQUAL "test_plamo3_rx7800xt")
        target_include_directories(test_plamo3_rx7800xt PRIVATE "${_strata_hf_repo_root}/engine/src/plamo3")
      elseif(_strata_hf_test STREQUAL "layer_lookup_test")
        target_sources(layer_lookup_test PRIVATE "${_strata_hf_repo_root}/engine/src/core/layout.cpp")
      elseif(_strata_hf_test STREQUAL "cpu_moe_pool_test")
        target_sources(cpu_moe_pool_test PRIVATE "${_strata_hf_repo_root}/engine/src/core/cpu_moe_pool.cpp")
      endif()
      add_test(
        NAME ${_strata_hf_test}
        COMMAND ${_strata_hf_test}
        WORKING_DIRECTORY "${_strata_hf_repo_root}"
      )
      set_tests_properties(${_strata_hf_test} PROPERTIES LABELS "hardware_free")
      if(_strata_hf_test MATCHES "^(r[0-9]+)_")
        set(_round "${CMAKE_MATCH_1}")
        target_compile_features(${_strata_hf_test} PRIVATE cxx_std_23)
        set_property(TEST ${_strata_hf_test} APPEND PROPERTY LABELS "${_round}")
        if(NOT TARGET ${_round}_host)
          add_custom_target(${_round}_host)
        endif()
        add_dependencies(${_round}_host ${_strata_hf_test})
      endif()
    endif()
  endforeach()

  # The normal engine build already registers the same executable with
  # strata_spec; the standalone HOST tier returns before entering that build.
  if(STRATA_CHECKS_ONLY STREQUAL "HOST" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(suffix_drafter_test
      "${_strata_hf_repo_root}/engine/src/spec/suffix_drafter_test.cpp"
      "${_strata_hf_repo_root}/engine/src/spec/suffix_drafter.cpp"
      "${_strata_hf_repo_root}/engine/src/spec/draft_source.cpp")
    target_include_directories(suffix_drafter_test PRIVATE "${_strata_hf_repo_root}/engine/include")
    target_compile_features(suffix_drafter_test PRIVATE cxx_std_20)
    _strata_hardware_free_enable_assertions(suffix_drafter_test)
    add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
    set_tests_properties(suffix_drafter_test PROPERTIES LABELS hardware_free TIMEOUT 30)
    add_executable(draft_policy_test
      "${_strata_hf_repo_root}/engine/src/spec/draft_policy_test.cpp"
      "${_strata_hf_repo_root}/engine/src/spec/draft_policy.cpp")
    _strata_hf_defaults(draft_policy_test)
    target_compile_features(draft_policy_test PRIVATE cxx_std_23)
    add_test(NAME draft_policy_test COMMAND draft_policy_test)
    set_tests_properties(draft_policy_test PROPERTIES LABELS hardware_free TIMEOUT 30)
    add_executable(r37_tap_plan_test "${_strata_hf_repo_root}/engine/tests/core/r37_tap_plan_test.cpp")
    _strata_hf_defaults(r37_tap_plan_test)
    add_test(NAME r37_tap_plan_test COMMAND r37_tap_plan_test)
    set_tests_properties(r37_tap_plan_test PROPERTIES LABELS hardware_free TIMEOUT 30)
  endif()

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(NOT TARGET conversation_file_test)
      add_executable(conversation_file_test
        "${_strata_hf_repo_root}/engine/src/core/conversation_file_test.cpp"
        "${_strata_hf_repo_root}/engine/src/core/conversation_file.cpp")
      _strata_hf_defaults(conversation_file_test)
      target_compile_features(conversation_file_test PRIVATE cxx_std_23)
      add_test(NAME conversation_file_test COMMAND conversation_file_test)
      set_tests_properties(conversation_file_test PROPERTIES LABELS hardware_free TIMEOUT 30)
    endif()
    # One reader object, separate DirectFile implementations (real vs mock).
    add_library(strata_hf_ple_reader OBJECT "${_strata_hf_repo_root}/engine/src/ngram/ple_reader.cpp")
    target_compile_features(strata_hf_ple_reader PUBLIC cxx_std_17)
    _strata_hardware_free_enable_assertions(strata_hf_ple_reader)
    target_include_directories(strata_hf_ple_reader PUBLIC "${_strata_hf_repo_root}/engine/include")
    target_link_libraries(strata_hf_ple_reader PUBLIC Threads::Threads)

    add_executable(ple_lifecycle_test
      "${_strata_hf_repo_root}/engine/tests/ple_lifecycle_test.cpp"
      "${_strata_hf_repo_root}/engine/src/platform/direct_file.cpp")
    _strata_hardware_free_enable_assertions(ple_lifecycle_test)
    target_link_libraries(ple_lifecycle_test PRIVATE strata_hf_ple_reader)
    foreach(_case short closed caller worker)
      add_test(NAME ple_lifecycle_${_case} COMMAND ple_lifecycle_test ${_case})
      set_tests_properties(ple_lifecycle_${_case} PROPERTIES LABELS hardware_free TIMEOUT 15)
    endforeach()

    add_executable(ple_submit_batch_test "${_strata_hf_repo_root}/engine/tests/ple_submit_batch_test.cpp")
    _strata_hardware_free_enable_assertions(ple_submit_batch_test)
    target_link_libraries(ple_submit_batch_test PRIVATE strata_hf_ple_reader)
    add_test(NAME ple_submit_batch_test COMMAND ple_submit_batch_test)
    set_tests_properties(ple_submit_batch_test PROPERTIES LABELS hardware_free TIMEOUT 15)
  endif()

  if(STRATA_GEOMETRY STREQUAL "q4_lite" AND NOT STRATA_GEOMETRY_FILE)
    add_executable(swift_host_geometry_test "${_strata_hf_repo_root}/engine/tests/swift_host_geometry_test.cpp")
    target_compile_features(swift_host_geometry_test PRIVATE cxx_std_17)
    target_include_directories(swift_host_geometry_test PRIVATE "${_strata_hf_repo_root}/engine/include")
    target_compile_definitions(swift_host_geometry_test PRIVATE STRATA_EXPECT_KV_FP8=$<BOOL:${STRATA_ENABLE_KV_FP8}>)
    add_test(NAME swift_host_geometry_test COMMAND swift_host_geometry_test)
    set_tests_properties(swift_host_geometry_test PROPERTIES LABELS hardware_free)
  endif()

  if(NOT TARGET swift_nibble_mirror_test AND EXISTS "${_strata_hf_repo_root}/engine/tests/core/swift_nibble_mirror_test.cpp")
    add_executable(swift_nibble_mirror_test "${_strata_hf_repo_root}/engine/tests/core/swift_nibble_mirror_test.cpp")
    target_compile_features(swift_nibble_mirror_test PRIVATE cxx_std_17)
    _strata_hardware_free_enable_assertions(swift_nibble_mirror_test)
    target_include_directories(swift_nibble_mirror_test PRIVATE "${_strata_hf_repo_root}/engine/include")
    target_compile_definitions(swift_nibble_mirror_test PRIVATE STRATA_HIP_NIBBLE_MIRROR=1)
    add_test(NAME swift_nibble_mirror_test COMMAND swift_nibble_mirror_test)
    set_tests_properties(swift_nibble_mirror_test PROPERTIES LABELS hardware_free)
  endif()

  if(TEST gdn_rolling_test)
    add_executable(gdn_rolling_grouped_test "${_strata_hf_repo_root}/engine/tests/gdn_rolling_test.cpp")
    target_compile_features(gdn_rolling_grouped_test PRIVATE cxx_std_17)
    _strata_hardware_free_enable_assertions(gdn_rolling_grouped_test)
    target_include_directories(gdn_rolling_grouped_test PRIVATE "${_strata_hf_repo_root}/engine/include")
    target_compile_definitions(gdn_rolling_grouped_test PRIVATE STRATA_GDN_PAIR_GROUPED=1)
    add_test(NAME gdn_rolling_grouped_test COMMAND gdn_rolling_grouped_test)
    set_tests_properties(gdn_rolling_grouped_test PROPERTIES LABELS hardware_free)
    set_property(TEST gdn_rolling_test gdn_rolling_grouped_test APPEND PROPERTY LABELS gdn_host)
    add_custom_target(strata_gdn_host_checks DEPENDS gdn_rolling_test gdn_rolling_grouped_test)
  endif()

  set(_head_tests guarded_head_test q6_head_dpp_layout_test greedy_split_test sampler_penalty_count_test sampler_scratch_cache_test slot_sample_runs_test)
  add_custom_target(strata_head_host_checks)
  foreach(_head_test IN LISTS _head_tests)
    if(TEST ${_head_test})
      add_dependencies(strata_head_host_checks ${_head_test})
      set_property(TEST ${_head_test} APPEND PROPERTY LABELS head_host)
    endif()
  endforeach()
  if(NOT TARGET common_dedup_primitives_test AND EXISTS "${_strata_hf_repo_root}/engine/tests/common_dedup_primitives_test.cpp")
    add_executable(common_dedup_primitives_test "${_strata_hf_repo_root}/engine/tests/common_dedup_primitives_test.cpp")
    _strata_hf_defaults(common_dedup_primitives_test)
    target_compile_features(common_dedup_primitives_test PRIVATE cxx_std_23)
    target_link_libraries(common_dedup_primitives_test PRIVATE Threads::Threads)
    add_test(NAME common_dedup_primitives_test COMMAND common_dedup_primitives_test)
    set_tests_properties(common_dedup_primitives_test PROPERTIES LABELS hardware_free TIMEOUT 30)
  endif()
endif()
