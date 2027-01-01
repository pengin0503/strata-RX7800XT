# Pure C++23 Linux RX 7800 XT (gfx1101) Native KFD / PM4 / SDMA v6 Runtime
# ZERO libamdhip64.so (HIP Runtime), ZERO libhsa-runtime64.so (ROCr Runtime) linkage.
cmake_minimum_required(VERSION 3.22)
project(strata_kfd_native LANGUAGES CXX)

add_library(strata_kfd_native INTERFACE)
target_include_directories(strata_kfd_native INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
target_compile_features(strata_kfd_native INTERFACE cxx_std_23)
# Ubuntu 24.04 GCC 13 detects the 9700X with -march=native but has no znver5 flag.
target_compile_options(strata_kfd_native INTERFACE -O3 -march=native -Wall -Wextra -Wconversion)

# Hardware-free C++23 verification test binary (links ONLY libc + libpthread/libstdc++)
add_executable(test_kfd_native_cxx23 tests/test_kfd_native_cxx23.cpp)
set_target_properties(test_kfd_native_cxx23 PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_link_libraries(test_kfd_native_cxx23 PRIVATE strata_kfd_native)

add_executable(test_cuda_relay_owners tests/test_cuda_relay_owners.cpp)
target_link_libraries(test_cuda_relay_owners PRIVATE strata_kfd_native)
target_compile_options(test_cuda_relay_owners PRIVATE -UNDEBUG)

add_executable(test_ffn_execution_plan tests/test_ffn_execution_plan.cpp)
target_link_libraries(test_ffn_execution_plan PRIVATE strata_kfd_native)
target_compile_options(test_ffn_execution_plan PRIVATE -UNDEBUG)

add_executable(test_cuda_ple_raw_wire tests/test_cuda_ple_raw_wire.cpp)
target_link_libraries(test_cuda_ple_raw_wire PRIVATE strata_kfd_native)
target_compile_options(test_cuda_ple_raw_wire PRIVATE -UNDEBUG)

add_executable(test_hetero_gen3_resident_cost "../../tests/hetero_gen3_resident_cost_test.cpp")
target_link_libraries(test_hetero_gen3_resident_cost PRIVATE strata_kfd_native)
target_compile_options(test_hetero_gen3_resident_cost PRIVATE -UNDEBUG)

# Hardware-free C++23 Wave A-D & RDNA3 port verification suite (0 HIP, 0 ROCr)
add_executable(test_kfd_wave_abcd_ports tests/test_kfd_wave_abcd_ports.cpp)
set_target_properties(test_kfd_wave_abcd_ports PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_link_libraries(test_kfd_wave_abcd_ports PRIVATE strata_kfd_native)
# Keep the native test assertions active in the same Release profile used for benchmarks.
target_compile_options(test_kfd_native_cxx23 PRIVATE -UNDEBUG)
target_compile_options(test_kfd_wave_abcd_ports PRIVATE -UNDEBUG)

# Hardware-free C++23 Citri port verification suite (0 HIP, 0 ROCr)
add_executable(test_citri_ports_cxx23 tests/test_citri_ports_cxx23.cpp)
set_target_properties(test_citri_ports_cxx23 PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_link_libraries(test_citri_ports_cxx23 PRIVATE strata_kfd_native)
target_compile_options(test_citri_ports_cxx23 PRIVATE -Wall -Wextra -Werror -pthread -UNDEBUG)
target_link_options(test_citri_ports_cxx23 PRIVATE -pthread)

# Host-only request preparation, long-context cache and 2-GPU staging benchmarks.
foreach(bench IN ITEMS bench_host_pipeline bench_prefix_reuse bench_hetero_relay)
  add_executable(${bench} EXCLUDE_FROM_ALL bench/${bench}.cpp)
  target_link_libraries(${bench} PRIVATE strata_kfd_native)
  target_include_directories(${bench} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../glimmer"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
endforeach()

# Real RX 7800 XT hardware benchmark binary (4-chain PM4 IB microsecond latency probe)
add_executable(bench_kfd_4chain_gfx1101 bench/bench_kfd_4chain_gfx1101.cpp)
set_target_properties(bench_kfd_4chain_gfx1101 PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_link_libraries(bench_kfd_4chain_gfx1101 PRIVATE strata_kfd_native)

# Real RX 7800 XT offline .hsaco ELF64 kernel dispatch & bit-exact verification (0 HIP, 0 ROCr)
add_executable(bench_kfd_hsaco_dispatch_gfx1101 bench/bench_kfd_hsaco_dispatch_gfx1101.cpp)
set_target_properties(bench_kfd_hsaco_dispatch_gfx1101 PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_link_libraries(bench_kfd_hsaco_dispatch_gfx1101 PRIVATE strata_kfd_native)

# Real RX 7800 XT 52-layer production Glimmer .hsaco StaticIB benchmark (0 HIP, 0 ROCr)
add_executable(bench_kfd_glimmer_52layer_gfx1101 bench/bench_kfd_glimmer_52layer_gfx1101.cpp)
set_target_properties(bench_kfd_glimmer_52layer_gfx1101 PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_link_libraries(bench_kfd_glimmer_52layer_gfx1101 PRIVATE strata_kfd_native)

# Fast RX 7800 XT RotG4:k5v4 Global Attention A/B & bit-exact microbenchmark (0 HIP, 0 ROCr)
add_executable(bench_kfd_rotg4_gfx1101 bench/bench_kfd_rotg4_gfx1101.cpp)
set_target_properties(bench_kfd_rotg4_gfx1101 PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_link_libraries(bench_kfd_rotg4_gfx1101 PRIVATE strata_kfd_native)

# Model-free Q8_0 native projection qualification; build only when requested.
add_executable(bench_kfd_q8_projection EXCLUDE_FROM_ALL bench/bench_kfd_q8_projection.cpp)
target_include_directories(bench_kfd_q8_projection PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
target_link_libraries(bench_kfd_q8_projection PRIVATE strata_kfd_native)

# Full 0-HIP / 0-ROCr Native KFD Muse-Glimmer-1.5-30B E2E Inference Binary
find_package(Threads REQUIRED)
add_executable(strata-glimmer-kfd strata_glimmer_kfd.cpp)
set_target_properties(strata-glimmer-kfd PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_include_directories(strata-glimmer-kfd PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../glimmer"
  "${CMAKE_CURRENT_SOURCE_DIR}/.."
  "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
)
find_package(PkgConfig REQUIRED)
pkg_check_modules(KFD_PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)
# Exercise the production tokenizer splitter rather than silently skipping its
# parity fixtures in the offline Wave suite.
target_compile_definitions(test_kfd_wave_abcd_ports PRIVATE GLIMMER_HAVE_PCRE2=1)
target_link_libraries(test_kfd_wave_abcd_ports PRIVATE PkgConfig::KFD_PCRE2)
target_compile_definitions(bench_host_pipeline PRIVATE GLIMMER_HAVE_PCRE2=1)
target_link_libraries(bench_host_pipeline PRIVATE PkgConfig::KFD_PCRE2)
target_compile_definitions(strata-glimmer-kfd PRIVATE GLIMMER_HAVE_PCRE2=1)
target_link_libraries(strata-glimmer-kfd PRIVATE strata_kfd_native Threads::Threads PkgConfig::KFD_PCRE2)

# Focused edit-to-result loop: standalone CTest needs no HIP, model, or board.
# Also expose a single target that rebuilds only the binary/test dependencies.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  include(CTest)
  if(BUILD_TESTING)
    add_executable(test_v247_host_ports tests/test_v247_host_ports.cpp)
    target_link_libraries(test_v247_host_ports PRIVATE strata_kfd_native)
    target_compile_options(test_v247_host_ports PRIVATE -UNDEBUG)
    add_executable(test_generic_projection_contract tests/test_generic_projection_contract.cpp)
    target_link_libraries(test_generic_projection_contract PRIVATE strata_kfd_native)
    target_compile_options(test_generic_projection_contract PRIVATE -UNDEBUG)
    add_test(NAME kfd_generic_projection COMMAND test_generic_projection_contract)
    add_executable(test_hsaco_bounds tests/test_hsaco_bounds.cpp)
    target_link_libraries(test_hsaco_bounds PRIVATE strata_kfd_native)
    target_compile_options(test_hsaco_bounds PRIVATE -UNDEBUG)
    add_test(NAME kfd_hsaco_bounds COMMAND test_hsaco_bounds)
    add_executable(test_kfd_dispatch_bounds tests/test_kfd_dispatch_bounds.cpp)
    target_link_libraries(test_kfd_dispatch_bounds PRIVATE strata_kfd_native)
    add_test(NAME kfd_dispatch_bounds COMMAND test_kfd_dispatch_bounds)
    add_executable(test_kfd_sdma_safety tests/test_kfd_sdma_safety.cpp)
    target_link_libraries(test_kfd_sdma_safety PRIVATE strata_kfd_native Threads::Threads)
    add_test(NAME kfd_sdma_safety COMMAND test_kfd_sdma_safety)
    add_executable(test_kfd_queue_submission tests/test_kfd_queue_submission.cpp)
    target_link_libraries(test_kfd_queue_submission PRIVATE strata_kfd_native Threads::Threads)
    add_test(NAME kfd_queue_submission COMMAND test_kfd_queue_submission)
    add_executable(test_kfd_resource_retirement tests/test_kfd_resource_retirement.cpp)
    target_link_libraries(test_kfd_resource_retirement PRIVATE strata_kfd_native)
    add_test(NAME kfd_resource_retirement COMMAND test_kfd_resource_retirement)
    add_executable(test_kfd_topology_bounds tests/test_kfd_topology_bounds.cpp)
    target_link_libraries(test_kfd_topology_bounds PRIVATE strata_kfd_native)
    add_test(NAME kfd_topology_bounds COMMAND test_kfd_topology_bounds)
    add_executable(test_scoria_sorted_merge tests/test_scoria_sorted_merge.cpp)
    target_link_libraries(test_scoria_sorted_merge PRIVATE strata_kfd_native)
    target_compile_options(test_scoria_sorted_merge PRIVATE -UNDEBUG)
    add_test(NAME kfd_sorted_merge COMMAND test_scoria_sorted_merge)
    add_executable(test_shared_row_m1 tests/test_shared_row_m1.cpp)
    target_link_libraries(test_shared_row_m1 PRIVATE strata_kfd_native)
    target_compile_options(test_shared_row_m1 PRIVATE -UNDEBUG)
    add_test(NAME kfd_shared_row_m1 COMMAND test_shared_row_m1)
    add_executable(test_shared_row_combine tests/test_shared_row_combine.cpp)
    target_link_libraries(test_shared_row_combine PRIVATE strata_kfd_native)
    target_compile_options(test_shared_row_combine PRIVATE -UNDEBUG)
    add_test(NAME kfd_shared_row_combine COMMAND test_shared_row_combine)
    add_executable(test_kfd_q8_projection_fixture_ref "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_kfd_q8_projection_fixture_ref.cpp")
    target_link_libraries(test_kfd_q8_projection_fixture_ref PRIVATE strata_kfd_native)
    add_test(NAME kfd_q8_projection_fixture_ref COMMAND test_kfd_q8_projection_fixture_ref)
    add_test(NAME kfd_v247_host COMMAND test_v247_host_ports)
    add_test(NAME kfd_native_host COMMAND test_kfd_native_cxx23)
    add_test(NAME kfd_cuda_relay_owners COMMAND test_cuda_relay_owners)
    add_test(NAME kfd_ffn_execution_plan COMMAND test_ffn_execution_plan)
    add_test(NAME kfd_cuda_ple_raw_wire COMMAND test_cuda_ple_raw_wire)
    add_test(NAME kfd_hetero_gen3_resident_cost COMMAND test_hetero_gen3_resident_cost)
    add_test(NAME kfd_wave_host COMMAND test_kfd_wave_abcd_ports)
    add_test(NAME kfd_citri_host COMMAND test_citri_ports_cxx23)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      add_test(NAME kfd_cli_preflight COMMAND "${Python3_EXECUTABLE}"
               "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli_preflight.py"
               $<TARGET_FILE:strata-glimmer-kfd>)
    endif()
    add_custom_target(check-kfd-host
      COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure -R "^kfd_"
      DEPENDS test_cuda_relay_owners test_ffn_execution_plan test_kfd_topology_bounds test_kfd_resource_retirement test_kfd_queue_submission test_kfd_sdma_safety test_kfd_dispatch_bounds test_hsaco_bounds test_kfd_q8_projection_fixture_ref test_shared_row_combine test_shared_row_m1 test_scoria_sorted_merge test_generic_projection_contract test_v247_host_ports test_kfd_native_cxx23 test_cuda_ple_raw_wire test_hetero_gen3_resident_cost test_kfd_wave_abcd_ports test_citri_ports_cxx23 strata-glimmer-kfd
      USES_TERMINAL VERBATIM)
  endif()
endif()

# Optional Heterogeneous 2-GPU RTX 3060 (sm_86) CUDA FFN Backend
option(STRATA_KFD_ENABLE_CUDA_SM86 "Enable heterogeneous RTX 3060 (sm_86) CUDA FFN slice engine" OFF)
if(STRATA_KFD_ENABLE_CUDA_SM86)
  enable_language(CUDA)
  set(CMAKE_CUDA_ARCHITECTURES 86)
  find_package(CUDAToolkit REQUIRED)

  add_library(strata_cuda_ffn_sm86 STATIC cuda_ffn_sm86.cu)
  set_target_properties(strata_cuda_ffn_sm86 PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_ARCHITECTURES 86
  )
  target_include_directories(strata_cuda_ffn_sm86 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
  )
  target_compile_options(strata_cuda_ffn_sm86 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;-Xptxas=-v>
  )
  target_link_libraries(strata_cuda_ffn_sm86 PUBLIC CUDA::cudart)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND BUILD_TESTING AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
     AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0 AND CUDAToolkit_VERSION VERSION_LESS 14)
    # Exercise the actual engine's owner/rollback control flow; no GPU or model.
    add_executable(test_cuda_relay_owner_lifecycle tests/test_cuda_relay_owner_lifecycle.cpp)
    target_link_libraries(test_cuda_relay_owner_lifecycle PRIVATE strata_kfd_native strata_cuda_ffn_sm86)
    target_compile_options(test_cuda_relay_owner_lifecycle PRIVATE -UNDEBUG)
    add_test(NAME kfd_cuda_relay_owner_lifecycle COMMAND test_cuda_relay_owner_lifecycle)
    if(TARGET check-kfd-host)
      add_dependencies(check-kfd-host test_cuda_relay_owner_lifecycle)
    endif()
  endif()

  target_compile_definitions(strata-glimmer-kfd PRIVATE STRATA_KFD_HAS_CUDA_SM86=1)
  target_link_libraries(strata-glimmer-kfd PRIVATE strata_cuda_ffn_sm86)

  add_executable(bench_cuda_ffn_sm86 bench/bench_cuda_ffn_sm86.cpp)
  set_target_properties(bench_cuda_ffn_sm86 PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )
  target_include_directories(bench_cuda_ffn_sm86 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../glimmer"
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
  )
  target_link_libraries(bench_cuda_ffn_sm86 PRIVATE strata_kfd_native strata_cuda_ffn_sm86)

  # Lightweight model-free Q8 qualification without GGUF or AMD hardware.
  add_executable(bench_cuda_q8_ffn_sm86 bench/bench_cuda_q8_ffn_sm86.cpp)
  set_target_properties(bench_cuda_q8_ffn_sm86 PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  target_include_directories(bench_cuda_q8_ffn_sm86 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
  target_link_libraries(bench_cuda_q8_ffn_sm86 PRIVATE strata_cuda_ffn_sm86)


  # Stage 1 Qwen4 2-GPU: RTX 3060 12 GB VRAM Resident / Tiered PLE Engine (dlopen C ABI)
  add_library(strata_cuda_ple_sm86 SHARED ../ngram/cuda_ple_sm86.cu)
  set_target_properties(strata_cuda_ple_sm86 PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_ARCHITECTURES 86
  )
  target_include_directories(strata_cuda_ple_sm86 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
  )
  target_compile_options(strata_cuda_ple_sm86 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xptxas=-v>
  )
  target_link_libraries(strata_cuda_ple_sm86 PRIVATE CUDA::cudart)

  add_executable(bench_cuda_ple_sm86 ../ngram/bench_cuda_ple_sm86.cpp ../artifact/gguf_reader.cpp)
  set_target_properties(bench_cuda_ple_sm86 PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )
  target_compile_definitions(bench_cuda_ple_sm86 PRIVATE STRATA_GGUF_MAIN_DISABLED=1)
  target_include_directories(bench_cuda_ple_sm86 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
  )
  target_link_libraries(bench_cuda_ple_sm86 PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

  # Stage 2A Qwen4 2-GPU: RTX 3060 Resident DFlash2 Q8 Engine (dlopen C ABI, 0 B RX 7800 XT VRAM)
  add_library(strata_cuda_dflash2_sm86 SHARED
    ../core/cuda_dflash2_sm86.cu
    ../kernels/cuda/dflash2.cu
  )
  set_target_properties(strata_cuda_dflash2_sm86 PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_ARCHITECTURES 86
  )
  target_include_directories(strata_cuda_dflash2_sm86 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../kernels/cuda"
  )
  target_compile_options(strata_cuda_dflash2_sm86 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;-Xptxas=-v>
  )
  target_link_libraries(strata_cuda_dflash2_sm86 PRIVATE CUDA::cudart)

  add_executable(bench_cuda_dflash2_sm86 ../core/bench_cuda_dflash2_sm86.cpp ../artifact/gguf_reader.cpp)
  set_target_properties(bench_cuda_dflash2_sm86 PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )
  target_compile_definitions(bench_cuda_dflash2_sm86 PRIVATE STRATA_GGUF_MAIN_DISABLED=1)
  target_include_directories(bench_cuda_dflash2_sm86 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
  )
  target_link_libraries(bench_cuda_dflash2_sm86 PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
endif()

# Offline .hsaco code object compilation pipeline (amdclang++ --cuda-device-only)
option(STRATA_BUILD_OFFLINE_HSACO "Compile Glimmer gfx1101 .hip kernels offline to standalone .hsaco ELFs" OFF)
if(STRATA_BUILD_OFFLINE_HSACO)
  find_program(STRATA_OFFLINE_HIPCLANG NAMES amdclang++ clang++
    HINTS "$ENV{ROCM_PATH}/llvm/bin" "$ENV{ROCM_PATH}/bin" "/opt/rocm/core-10.2/llvm/bin" "/opt/rocm/core-10.2/bin" "/opt/rocm/llvm/bin" "/opt/rocm/bin" "/opt/rocm-10.2/llvm/bin" "/opt/rocm-10.2/bin" REQUIRED)
  find_program(STRATA_LLVM_READOBJ NAMES llvm-readobj
    HINTS "$ENV{ROCM_PATH}/llvm/bin" "$ENV{ROCM_PATH}/bin" "/opt/rocm/core-10.2/llvm/bin" "/opt/rocm/core-10.2/bin" "/opt/rocm/llvm/bin" "/opt/rocm/bin" "/opt/rocm-10.2/llvm/bin" "/opt/rocm-10.2/bin" REQUIRED)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)

  set(_glimmer_dir "${CMAKE_CURRENT_SOURCE_DIR}/../glimmer")
  set(_hsaco_dir "${CMAKE_CURRENT_BINARY_DIR}/hsaco")
  file(MAKE_DIRECTORY "${_hsaco_dir}")
  set(_hip_sources
    "${_glimmer_dir}/hip/glimmer_attention_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_qad_int4_gemm_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_mckp_q3k_iq3s_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_e2e_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_dflash2_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_df2_dynamic_topk_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_native_norm_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_q8_projection_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_q4_0_projection_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_iq4_nl_projection_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_q4_1_projection_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_block32_m1_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_block32_gu_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_rotg4_prepared_gfx1101.hip"
    "${_glimmer_dir}/hip/glimmer_rotg4_tree_pair_gfx1101.hip"
  )
  set(_hsaco_outputs "")
  foreach(_src IN LISTS _hip_sources)
    get_filename_component(_stem "${_src}" NAME_WE)
    set(_out "${_hsaco_dir}/${_stem}.gfx1101.hsaco")
    # In HIP device-only mode the driver ignores -MF. Ask the device frontend directly.
    add_custom_command(
      OUTPUT "${_out}"
      COMMAND "${STRATA_OFFLINE_HIPCLANG}"
        -x hip --cuda-device-only --no-gpu-bundle-output
        --offload-arch=gfx1101
        -mno-wavefrontsize64
        -mcode-object-version=5
        -fno-gpu-rdc -O3 -std=c++23
        -DSTRATA_ENABLE_HIP=1 -DSTRATA_WMMA_GFX11=1
        -DSTRATA_NATIVE_KFD_ONLY=1 -D__HIP_PLATFORM_AMD__=1
        "-I${_glimmer_dir}" "-I${_glimmer_dir}/hip"
        "-I${CMAKE_CURRENT_SOURCE_DIR}/.." "-I${CMAKE_CURRENT_SOURCE_DIR}/../../include"
        -Xclang -dependency-file -Xclang "${_out}.d" -Xclang -MT -Xclang "${_out}"
        -o "${_out}" "${_src}"
      DEPENDS "${_src}" "${STRATA_OFFLINE_HIPCLANG}"
      DEPFILE "${_out}.d"
      COMMENT "Compiling offline gfx1101 .hsaco: ${_stem}.gfx1101.hsaco"
      VERBATIM
    )
    list(APPEND _hsaco_outputs "${_out}")
  endforeach()

  set(_meta_hdr "${_hsaco_dir}/glimmer_hsaco_metadata_gen.hpp")
  add_custom_command(
    OUTPUT "${_meta_hdr}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_hsaco_metadata.py"
      --llvm-readobj "${STRATA_LLVM_READOBJ}" --strict-gfx1101 --output "${_meta_hdr}" ${_hsaco_outputs}
    DEPENDS ${_hsaco_outputs} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_hsaco_metadata.py"
      "${STRATA_LLVM_READOBJ}" "${Python3_EXECUTABLE}"
    COMMENT "Generating C++23 constexpr HSACO metadata header"
    VERBATIM
  )
  add_custom_target(glimmer_attention_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_attention_gfx1101.gfx1101.hsaco")
  add_custom_target(glimmer_rotg4_tree_pair_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_rotg4_tree_pair_gfx1101.gfx1101.hsaco")
  add_custom_target(glimmer_rotg4_prepared_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_rotg4_prepared_gfx1101.gfx1101.hsaco")
  add_custom_target(glimmer_block32_m1_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_block32_m1_gfx1101.gfx1101.hsaco")
  add_custom_target(glimmer_block32_gu_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_block32_gu_gfx1101.gfx1101.hsaco")
  add_custom_target(glimmer_iq4_nl_projection_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_iq4_nl_projection_gfx1101.gfx1101.hsaco")
  add_custom_target(glimmer_q4_1_projection_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_q4_1_projection_gfx1101.gfx1101.hsaco")
  add_custom_target(glimmer_q4_0_projection_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_q4_0_projection_gfx1101.gfx1101.hsaco")
  add_custom_target(glimmer_q8_projection_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_q8_projection_gfx1101.gfx1101.hsaco")
  add_custom_target(glimmer_dflash2_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_dflash2_gfx1101.gfx1101.hsaco")
  # Select exact per-format fixture artifacts; the shared benchmark binary is
  # built once even if both formats are requested.
  add_custom_target(build_kfd_q8_projection_fixture
    DEPENDS bench_kfd_q8_projection glimmer_q8_projection_gfx1101_hsaco glimmer_dflash2_gfx1101_hsaco)
  add_custom_target(build_kfd_q4_projection_fixture
    DEPENDS bench_kfd_q8_projection glimmer_q4_0_projection_gfx1101_hsaco)
  add_custom_target(build_kfd_iq4_nl_projection_fixture
    DEPENDS bench_kfd_q8_projection glimmer_iq4_nl_projection_gfx1101_hsaco)
  add_custom_target(build_kfd_q4_1_projection_fixture
    DEPENDS bench_kfd_q8_projection glimmer_q4_1_projection_gfx1101_hsaco)
  add_custom_target(glimmer_native_norm_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_native_norm_gfx1101.gfx1101.hsaco")
  add_custom_target(glimmer_hsaco_offline ALL DEPENDS ${_hsaco_outputs} "${_meta_hdr}")
endif()
