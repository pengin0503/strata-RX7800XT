# Only two production HIP translation units; no model, engine or ggml.
enable_testing()
set(STRATA_ENABLE_HIP ON)
include("${CMAKE_CURRENT_LIST_DIR}/hip_backend.cmake")
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1101")
  message(FATAL_ERROR "Use -DCMAKE_HIP_ARCHITECTURES=gfx1101 for the head checks")
endif()
add_library(strata_head_kernels STATIC src/kernels/cuda/verify_kernels.cu src/kernels/cuda/sampler.cu)
set_target_properties(strata_head_kernels PROPERTIES HIP_STANDARD 23 HIP_STANDARD_REQUIRED ON
                      HIP_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_link_libraries(strata_head_kernels PUBLIC strata_hip_runtime)
target_compile_definitions(strata_head_kernels PUBLIC STRATA_VERIFY_MAX_T=16 PRIVATE STRATA_HEAD_CHECKS=1)
add_executable(guarded_head_parity tests/hip/guarded_head_parity.cpp)
target_link_libraries(guarded_head_parity PRIVATE strata_head_kernels)
target_compile_features(guarded_head_parity PRIVATE cxx_std_23)
set_target_properties(guarded_head_parity PROPERTIES LINKER_LANGUAGE HIP)
add_test(NAME guarded_head_parity COMMAND guarded_head_parity)
set_tests_properties(guarded_head_parity PROPERTIES LABELS head_device SKIP_RETURN_CODE 2
                     ENVIRONMENT "STRATA_VERIFY_FUSED_GUARD=1;STRATA_SAMPLER_PLAIN=1")

# The existing end-to-end sampler oracle is cheap to link once the HIP
# objects exist. Run the grouped and per-row paths with and without history.
add_executable(sampler_parity src/kernels/sampler_parity.cpp)
target_link_libraries(sampler_parity PRIVATE strata_head_kernels)
target_compile_features(sampler_parity PRIVATE cxx_std_23)
set_target_properties(sampler_parity PROPERTIES LINKER_LANGUAGE HIP)
foreach(_plain 0 1)
  add_test(NAME slot_run_plain_${_plain} COMMAND sampler_parity --slot-runs)
  set_tests_properties(slot_run_plain_${_plain} PROPERTIES LABELS head_device SKIP_RETURN_CODE 2
    ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=0;STRATA_SAMPLER_PLAIN=${_plain}")
  add_test(NAME sample_tail_plain_${_plain} COMMAND sampler_parity --same-stream-tail)
  set_tests_properties(sample_tail_plain_${_plain} PROPERTIES LABELS head_device SKIP_RETURN_CODE 2
    ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=0;STRATA_SAMPLER_PLAIN=${_plain};STRATA_SPEC_GUMBEL=${_plain}")
endforeach()

add_executable(spec_proposal_parity src/kernels/spec_proposal_parity.cpp)
target_link_libraries(spec_proposal_parity PRIVATE strata_head_kernels)
target_compile_features(spec_proposal_parity PRIVATE cxx_std_23)
set_target_properties(spec_proposal_parity PROPERTIES LINKER_LANGUAGE HIP)
add_test(NAME spec_proposal_parity COMMAND spec_proposal_parity)
set_tests_properties(spec_proposal_parity PROPERTIES LABELS head_device SKIP_RETURN_CODE 2
  ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=0" TIMEOUT 120)

# GDN commit shares verify_kernels.cu; no new HIP translation unit.
add_executable(gdn_rolling_parity tests/hip/gdn_rolling_parity.cpp)
target_link_libraries(gdn_rolling_parity PRIVATE strata_head_kernels)
target_compile_features(gdn_rolling_parity PRIVATE cxx_std_23)
set_target_properties(gdn_rolling_parity PROPERTIES LINKER_LANGUAGE HIP)
foreach(_route layers step split fused recorded prefix)
  add_test(NAME gdn_rolling_${_route} COMMAND gdn_rolling_parity ${_route})
  set_tests_properties(gdn_rolling_${_route} PROPERTIES LABELS gdn_device SKIP_RETURN_CODE 2)
endforeach()

# Independent of the sampled top-k switch. Exercise the master disable as well.
add_executable(greedy_split_parity tests/hip/greedy_split_parity.cpp)
target_link_libraries(greedy_split_parity PRIVATE strata_head_kernels)
target_compile_features(greedy_split_parity PRIVATE cxx_std_23)
set_target_properties(greedy_split_parity PROPERTIES LINKER_LANGUAGE HIP)
foreach(_multi 0 1)
  add_test(NAME greedy_split_${_multi} COMMAND greedy_split_parity ${_multi})
  set_tests_properties(greedy_split_${_multi} PROPERTIES LABELS head_device SKIP_RETURN_CODE 2
    ENVIRONMENT "STRATA_ARGMAX_MULTI=${_multi};STRATA_MULTI_BLOCK_ARGMAX=1;STRATA_SAMPLER_PLAIN=0")
endforeach()
add_test(NAME greedy_split_master_off COMMAND greedy_split_parity 0)
set_tests_properties(greedy_split_master_off PROPERTIES LABELS head_device SKIP_RETURN_CODE 2
  ENVIRONMENT "STRATA_ARGMAX_MULTI=1;STRATA_MULTI_BLOCK_ARGMAX=0;STRATA_SAMPLER_PLAIN=1")
