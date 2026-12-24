# Pure C++23 Linux RX 7800 XT (gfx1101) Native KFD / PM4 / SDMA v6 Runtime
# ZERO libamdhip64.so (HIP Runtime), ZERO libhsa-runtime64.so (ROCr Runtime) linkage.
cmake_minimum_required(VERSION 3.22)
project(strata_kfd_native LANGUAGES CXX)

add_library(strata_kfd_native INTERFACE)
target_include_directories(strata_kfd_native INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(strata_kfd_native INTERFACE cxx_std_23)
target_compile_options(strata_kfd_native INTERFACE -Wall -Wextra -Wconversion)

# Hardware-free C++23 verification test binary (links ONLY libc + libpthread/libstdc++)
add_executable(test_kfd_native_cxx23 tests/test_kfd_native_cxx23.cpp)
set_target_properties(test_kfd_native_cxx23 PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_link_libraries(test_kfd_native_cxx23 PRIVATE strata_kfd_native)

# Hardware-free C++23 Wave A-D & RDNA3 port verification suite (0 HIP, 0 ROCr)
add_executable(test_kfd_wave_abcd_ports tests/test_kfd_wave_abcd_ports.cpp)
set_target_properties(test_kfd_wave_abcd_ports PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
target_link_libraries(test_kfd_wave_abcd_ports PRIVATE strata_kfd_native)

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

# Full 0-HIP / 0-ROCr Native KFD Muse-Glimmer-1.5-30B E2E Inference Binary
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
target_link_libraries(strata-glimmer-kfd PRIVATE strata_kfd_native)

# Offline .hsaco code object compilation pipeline (amdclang++ --cuda-device-only)
option(STRATA_BUILD_OFFLINE_HSACO "Compile Glimmer gfx1101 .hip kernels offline to standalone .hsaco ELFs" OFF)
if(STRATA_BUILD_OFFLINE_HSACO)
  find_program(STRATA_OFFLINE_HIPCLANG NAMES amdclang++ clang++
    HINTS "$ENV{ROCM_PATH}/llvm/bin" "$ENV{ROCM_PATH}/bin" "/opt/rocm/llvm/bin" "/opt/rocm/bin" REQUIRED)
  find_program(STRATA_LLVM_READOBJ NAMES llvm-readobj
    HINTS "$ENV{ROCM_PATH}/llvm/bin" "$ENV{ROCM_PATH}/bin" "/opt/rocm/llvm/bin" "/opt/rocm/bin" REQUIRED)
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
  )
  set(_hsaco_outputs "")
  foreach(_src IN LISTS _hip_sources)
    get_filename_component(_stem "${_src}" NAME_WE)
    set(_out "${_hsaco_dir}/${_stem}.gfx1101.hsaco")
    set(_verify_headers "")
    if(_stem MATCHES "^glimmer_(dflash2|e2e)_gfx1101$")
      list(APPEND _verify_headers "${_glimmer_dir}/hip/glimmer_device_common.cuh")
    endif()
    if(_stem STREQUAL "glimmer_dflash2_gfx1101")
      list(APPEND _verify_headers
        "${_glimmer_dir}/hip/glimmer_rdna3_isa_asm_gfx1101.hpp"
        "${_glimmer_dir}/hip/glimmer_verify_w2_gfx1101.hpp"
        "${_glimmer_dir}/hip/glimmer_pf64_batch_gfx1101.hpp"
        "${_glimmer_dir}/hip/glimmer_df2_wave_b_gfx1101.hpp")
    elseif(_stem STREQUAL "glimmer_attention_gfx1101")
      list(APPEND _verify_headers
        "${_glimmer_dir}/hip/glimmer_shared_row_attn_gfx1101.hpp"
        "${_glimmer_dir}/hip/glimmer_global_kv_2bit_gfx1101.hpp"
        "${_glimmer_dir}/hip/glimmer_tree32_gfx1101.hpp")
    endif()
    add_custom_command(
      OUTPUT "${_out}"
      COMMAND "${STRATA_OFFLINE_HIPCLANG}"
        -x hip --cuda-device-only --no-gpu-bundle-output
        --offload-arch=gfx1101
        -mno-wavefrontsize64
        -mcode-object-version=5
        -fno-gpu-rdc -O3 -std=c++20
        -DSTRATA_ENABLE_HIP=1 -DSTRATA_WMMA_GFX11=1
        -DSTRATA_NATIVE_KFD_ONLY=1 -D__HIP_PLATFORM_AMD__=1
        "-I${_glimmer_dir}" "-I${_glimmer_dir}/hip"
        "-I${CMAKE_CURRENT_SOURCE_DIR}/.." "-I${CMAKE_CURRENT_SOURCE_DIR}/../../include"
        -o "${_out}" "${_src}"
      DEPENDS "${_src}" ${_verify_headers}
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
    COMMENT "Generating C++23 constexpr HSACO metadata header"
    VERBATIM
  )
  add_custom_target(glimmer_attention_gfx1101_hsaco DEPENDS "${_hsaco_dir}/glimmer_attention_gfx1101.gfx1101.hsaco")
  add_custom_target(glimmer_hsaco_offline ALL DEPENDS ${_hsaco_outputs} "${_meta_hdr}")
endif()
