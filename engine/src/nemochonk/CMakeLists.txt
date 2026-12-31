cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_nemochonk LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NEMOCHONK_ENABLE_HIP "Enable ROCm HIP gfx1101 kernels" OFF)
option(NEMOCHONK_ENABLE_ZEN5_AVX512 "Enable Zen 5 AVX-512F/BW/VL/VBMI/VNNI codegen" OFF)
option(NEMOCHONK_BUILD_CLI "Build strata-nemochonk standalone CLI/server binary" ON)
option(NEMOCHONK_BUILD_TESTS "Build NemoChonk C++20 verification tests" ON)

find_package(Threads REQUIRED)

add_library(nemochonk_headers INTERFACE)
target_include_directories(nemochonk_headers INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpu"
  "${CMAKE_CURRENT_SOURCE_DIR}/hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/.."
  "${CMAKE_CURRENT_SOURCE_DIR}/../kernels/hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
)

add_library(nemochonk_runtime STATIC
  nemochonk_cpu_backend.cpp
  nemochonk_loop.cpp
)
target_link_libraries(nemochonk_runtime PUBLIC nemochonk_headers Threads::Threads)
# Use the same physical GGUF decoder as the main engine. Standalone Nano
# builds contain only the three relevant sources, not a second quant codec.
if(TARGET strata_quant)
  target_link_libraries(nemochonk_runtime PUBLIC strata_quant)
else()
  add_library(nemochonk_row_decoder STATIC
    ../quant/dequant.cpp ../quant/types.cpp ../quant/isa.cpp)
  target_include_directories(nemochonk_row_decoder PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
  target_include_directories(nemochonk_row_decoder PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../quant")
  target_link_libraries(nemochonk_runtime PUBLIC nemochonk_row_decoder)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nemochonk_runtime PRIVATE -Wall -Wextra -Wconversion -Werror)
  if(NEMOCHONK_ENABLE_ZEN5_AVX512)
    target_compile_options(nemochonk_headers INTERFACE
      $<$<COMPILE_LANGUAGE:CXX>:-mavx512f;-mavx512bw;-mavx512vl;-mavx512vbmi;-mavx512vnni>)
  endif()
endif()

if(NEMOCHONK_ENABLE_HIP)
  if((NOT DEFINED CMAKE_HIP_ARCHITECTURES OR "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "")
     AND "$ENV{HIPARCHS}" STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES "gfx1101" CACHE STRING "Target RDNA3 gfx1101 architecture" FORCE)
  endif()
  set(CMAKE_HIP_STANDARD 23)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  enable_language(HIP)
  find_package(hip CONFIG REQUIRED)
  add_library(nemochonk_hip STATIC
    hip/nemochonk_gdp_householder3_gfx1101.hip
    hip/nemochonk_dsa_indexer_topk2048_gfx1101.hip
    hip/nemochonk_moe_router_sqrelu_gfx1101.hip
    hip/nemochonk_hip_dispatch_gfx1101.hip
    hip/nemochonk_wide_residual_rope_gfx1101.hip
    hip/nemochonk_dequant_gemv_gfx1101.hip
    hip/nemochonk_gdp_bf16_gated_norm_gfx1101.hip
    hip/nemochonk_dsa_prefill_fused_gfx1101.hip
    hip/nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip
    hip/nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip
    hip/nemochonk_gdp_fused_gates_decode_gfx1101.hip
    hip/nemochonk_moe_wmma_mxfp4_rdna3_gfx1101.hip
  )
  target_compile_options(nemochonk_hip PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-mno-wavefrontsize64>)
  target_link_libraries(nemochonk_hip PUBLIC nemochonk_headers hip::host)
endif()

if(NEMOCHONK_BUILD_CLI)
  add_executable(strata-nemochonk nemochonk_main.cpp)
  target_link_libraries(strata-nemochonk PRIVATE nemochonk_runtime)
  if(NEMOCHONK_ENABLE_HIP)
    target_link_libraries(strata-nemochonk PRIVATE nemochonk_hip)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(strata-nemochonk PRIVATE -Wall -Wextra -Wconversion -Werror)
  endif()
endif()

if(NEMOCHONK_BUILD_TESTS)
  enable_testing()
  set(NEMOCHONK_TEST_SOURCES
    tests/test_gdp_householder3.cpp
    tests/test_dsa_sparse_mqa.cpp
    tests/test_moe_router_sqrelu.cpp
    tests/test_avx512_expert_dispatch.cpp
    tests/test_checkpoint_loader.cpp
    tests/test_prefix_cache.cpp
    tests/test_tekken_tokenizer.cpp
    tests/test_gguf_reader.cpp
    tests/test_safetensors_reader.cpp
    tests/test_cpu_backend.cpp
    tests/test_hip_backend_contract.cpp
    tests/test_sampler.cpp
    tests/test_nemochonk_loop.cpp
    tests/test_nemochonk_serve.cpp
    tests/test_wide_residual_rope.cpp
    tests/test_dequant_gemv.cpp
    tests/test_gguf_95b_mapper.cpp
    tests/test_zen5_threadpool.cpp
    tests/test_pcie_prefetch.cpp
    tests/test_mistral5_chat.cpp
    tests/test_http_server.cpp
    tests/test_strata_desktop_bridge.cpp
    tests/test_gguf_upstream_schema.cpp
    tests/test_gdp_replay.cpp
    tests/test_wide_residual_shortcut.cpp
    tests/test_builtin_mtp.cpp
    tests/test_mistral5_v15_template.cpp
    tests/test_dsa_lightning_indexer.cpp
    tests/test_engine_pipeline.cpp
    tests/test_nemochonk_cli_e2e.cpp
    tests/test_qwen4_gfx1101_reuse_bridge.cpp
    tests/test_quant_engine_bridge.cpp
    tests/test_spec_sam_bridge.cpp
    tests/test_pinned_staging_ring.cpp
    tests/test_gdp_bf16_gated_norm.cpp
    tests/test_mistral_params_loader.cpp
    tests/test_dsa_prefill_fused.cpp
    tests/test_gdp_wmma_and_gfx11_splitk_safe.cpp
    tests/test_hisparse_host_kv.cpp
    tests/test_snapshot_prefix_cache.cpp
    tests/test_quant_draft_lm_head.cpp
    tests/test_mall_64mib_residency.cpp
    tests/test_direct_file_bridge.cpp
    tests/test_gdp_fused_gates_decode.cpp
    tests/test_moe_wmma_mxfp4_rdna3.cpp
    tests/test_rdna3_isa_primitives.cpp
    tests/test_io_uring_direct_loader.cpp
    tests/test_avx512_simd_lexer.cpp
    tests/test_wave32_radix_sampler.cpp
    tests/test_hip_graph_aql_dispatch.cpp
  )
  foreach(src IN LISTS NEMOCHONK_TEST_SOURCES)
    get_filename_component(tname "${src}" NAME_WE)
    add_executable("nemochonk_${tname}" "${src}")
    target_link_libraries("nemochonk_${tname}" PRIVATE nemochonk_runtime)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options("nemochonk_${tname}" PRIVATE -UNDEBUG -Wall -Wextra -Wconversion -Werror)
    endif()
    add_test(NAME "nemochonk_${tname}" COMMAND "nemochonk_${tname}")
  endforeach()
  if(NEMOCHONK_BUILD_CLI AND TARGET nemochonk_test_nemochonk_cli_e2e)
    add_dependencies(nemochonk_test_nemochonk_cli_e2e strata-nemochonk)
    set_tests_properties(nemochonk_test_nemochonk_cli_e2e PROPERTIES
      ENVIRONMENT "NEMOCHONK_CLI_BIN=$<TARGET_FILE:strata-nemochonk>")
  endif()
endif()
