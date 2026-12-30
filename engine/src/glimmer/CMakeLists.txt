cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_glimmer_standalone ON)
  project(strata_glimmer LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 23)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(_glimmer_hip_default OFF)
  if(DEFINED STRATA_BUILD_TESTS)
    set(_glimmer_tests_default ${STRATA_BUILD_TESTS})
  else()
    set(_glimmer_tests_default ON)
  endif()
  set(_glimmer_werror ON)
else()
  set(_glimmer_standalone OFF)
  set(_glimmer_hip_default ${STRATA_ENABLE_HIP})
  set(_glimmer_tests_default ${STRATA_BUILD_TESTS})
  set(_glimmer_werror ${STRATA_WERROR})
endif()

option(GLIMMER_ENABLE_HIP "Enable ROCm HIP gfx1101 kernels for Muse Glimmer 1.5 30B" ${_glimmer_hip_default})
option(GLIMMER_ENABLE_ZEN5_AVX512 "Enable Zen 5 AVX-512F/BW/VL/VBMI/VNNI codegen" ON)
option(GLIMMER_BUILD_CLI "Build strata-glimmer standalone CLI/server binary" ON)
option(GLIMMER_BUILD_TESTS "Build Muse Glimmer 1.5 C++20 verification tests" ${_glimmer_tests_default})

find_package(Threads REQUIRED)

add_library(glimmer_headers INTERFACE)
target_include_directories(glimmer_headers INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/.."
  "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
)

set(_glimmer_asm_sources "")
if(UNIX AND NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  enable_language(ASM)
  set(_glimmer_asm_sources
    asm/glimmer_x86_64_q8_dot_avx2.S
    asm/glimmer_x86_64_fwht128_rmsnorm_avx2.S
    asm/glimmer_x86_64_swiglu_rope_avx2.S
    asm/glimmer_x86_64_q8_vnni_avx512.S
    asm/glimmer_x86_64_grammar_softmax_avx512.S
    asm/glimmer_x86_64_q4_f16_avx2.S
    asm/glimmer_x86_64_q3k_q6k_avx512.S
    asm/glimmer_x86_64_fwht128_rope_avx512.S
    asm/glimmer_x86_64_flash_attn_kv_avx512.S
    asm/glimmer_x86_64_softmax_topk_avx512.S
    asm/glimmer_x86_64_q4k_q5k_avx512.S
    asm/glimmer_x86_64_q2k_iq3_avx512.S
    asm/glimmer_x86_64_gemm_microkernel_avx512.S
    asm/glimmer_x86_64_turboquant_kv_avx512.S
    asm/glimmer_x86_64_iq4xs_q50_avx512.S
    asm/glimmer_x86_64_q8k_avx512.S
    asm/glimmer_x86_64_layernorm_gelu_avx512.S
    asm/glimmer_x86_64_sampling_avx512.S
    asm/glimmer_x86_64_q41_q51_avx512.S
    asm/glimmer_x86_64_f16_bf16_dot_avx512.S
    asm/glimmer_x86_64_causal_softmax_axpy_avx512.S
    asm/glimmer_x86_64_iq2xxs_avx512.S
    asm/glimmer_x86_64_qknorm_gated_attn_avx512.S
    asm/glimmer_x86_64_iq4nl_gemv4_avx512.S
    asm/glimmer_x86_64_minp_topp_avx512.S
    asm/glimmer_x86_64_gqa16_decode_avx512.S
  )
endif()

add_library(glimmer_runtime STATIC
  glimmer_cpu_backend.cpp
  ${_glimmer_asm_sources}
)
if(_glimmer_asm_sources)
  target_compile_definitions(glimmer_runtime PUBLIC GLIMMER_HAVE_X86_64_ASM=1)
endif()
target_link_libraries(glimmer_runtime PUBLIC glimmer_headers Threads::Threads)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(GLIMMER_PCRE2 QUIET IMPORTED_TARGET libpcre2-8)
  if(TARGET PkgConfig::GLIMMER_PCRE2)
    target_link_libraries(glimmer_runtime PUBLIC PkgConfig::GLIMMER_PCRE2)
    target_compile_definitions(glimmer_runtime PUBLIC GLIMMER_HAVE_PCRE2=1)
  endif()
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(glimmer_runtime PRIVATE -O3 -Wall -Wextra -Wconversion $<$<BOOL:${_glimmer_werror}>:-Werror>)
  if(GLIMMER_ENABLE_ZEN5_AVX512 AND NOT STRATA_HOST_ZEN5)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=znver5" _glimmer_has_znver5)
    if(_glimmer_has_znver5)
      set(_glimmer_march "-march=znver5")
      set(_glimmer_mtune "-mtune=znver5")
    else()
      set(_glimmer_march "-march=znver4")
      set(_glimmer_mtune "-mtune=znver4")
    endif()
    target_compile_options(glimmer_runtime PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${_glimmer_march};${_glimmer_mtune};-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl;-mavx512vbmi;-mavx512vnni;-mavx512bf16;-mf16c;-mfma;-mbmi2;-mprefer-vector-width=512>)
    target_compile_options(glimmer_headers INTERFACE
      $<$<COMPILE_LANGUAGE:CXX>:${_glimmer_march};${_glimmer_mtune};-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl;-mavx512vbmi;-mavx512vnni;-mavx512bf16;-mf16c;-mfma;-mbmi2;-mprefer-vector-width=512>
      $<$<COMPILE_LANGUAGE:HIP>:-Xarch_host;${_glimmer_march}>)
  endif()
endif()

if(GLIMMER_ENABLE_HIP)
  if((NOT DEFINED CMAKE_HIP_ARCHITECTURES OR "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "")
     AND "$ENV{HIPARCHS}" STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES "gfx1101" CACHE STRING "Target RDNA3 gfx1101 architecture" FORCE)
  endif()
  enable_language(HIP)
  find_package(hip CONFIG REQUIRED)
  add_library(glimmer_hip STATIC
    hip/glimmer_attention_gfx1101.hip
    hip/glimmer_qad_int4_gemm_gfx1101.hip
    hip/glimmer_mckp_q3k_iq3s_gfx1101.hip
    hip/glimmer_e2e_gfx1101.hip
    hip/glimmer_dflash2_gfx1101.hip
  )
  set_target_properties(glimmer_hip PROPERTIES
    HIP_STANDARD 23
    HIP_STANDARD_REQUIRED ON
    HIP_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
  )
  target_link_libraries(glimmer_hip PUBLIC glimmer_headers hip::host)
  target_compile_definitions(glimmer_hip PUBLIC STRATA_ENABLE_HIP=1)
  target_compile_options(glimmer_hip PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-mno-wavefrontsize64>)
endif()

if(GLIMMER_BUILD_CLI)
  add_executable(strata-glimmer glimmer_main.cpp glimmer_e2e_runner.cpp)
  target_link_libraries(strata-glimmer PRIVATE glimmer_runtime)
  if(GLIMMER_ENABLE_HIP)
    target_link_libraries(strata-glimmer PRIVATE glimmer_hip)
    set_target_properties(strata-glimmer PROPERTIES
      BUILD_RPATH "$ORIGIN;/opt/rocm/lib;/opt/rocm-10.2/lib;/opt/rocm/core-10.2/lib"
    )
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(strata-glimmer PRIVATE -Wall -Wextra -Wconversion $<$<BOOL:${_glimmer_werror}>:-Werror>)
  endif()
endif()

if(GLIMMER_BUILD_TESTS)
  if(_glimmer_standalone)
    enable_testing()
  endif()
  add_executable(glimmer_test_suite tests/test_glimmer_suite.cpp)
  target_link_libraries(glimmer_test_suite PRIVATE glimmer_runtime)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(glimmer_test_suite PRIVATE -UNDEBUG -Wall -Wextra -Wconversion $<$<BOOL:${_glimmer_werror}>:-Werror>)
  endif()
  add_test(NAME glimmer_test_suite COMMAND glimmer_test_suite)

    add_executable(glimmer_protocol_test tests/glimmer_protocol_test.cpp)
    target_link_libraries(glimmer_protocol_test PRIVATE glimmer_headers)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(glimmer_protocol_test PRIVATE -UNDEBUG -Wall -Wextra -Wconversion $<$<BOOL:${_glimmer_werror}>:-Werror>)
    endif()
    add_test(NAME glimmer_protocol_test COMMAND glimmer_protocol_test)

    add_executable(glimmer_suffix_test tests/glimmer_suffix_test.cpp)
    target_link_libraries(glimmer_suffix_test PRIVATE glimmer_headers)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(glimmer_suffix_test PRIVATE -UNDEBUG -Wall -Wextra -Wconversion $<$<BOOL:${_glimmer_werror}>:-Werror>)
    endif()
    add_test(NAME glimmer_suffix_test COMMAND glimmer_suffix_test)

add_executable(glimmer_vision_cpu_kernels_test tests/glimmer_vision_cpu_kernels_test.cpp)
target_link_libraries(glimmer_vision_cpu_kernels_test PRIVATE glimmer_headers)
add_test(NAME glimmer_vision_cpu_kernels_test COMMAND glimmer_vision_cpu_kernels_test)
  if(GLIMMER_ENABLE_HIP)
    add_executable(glimmer_swa_test EXCLUDE_FROM_ALL tests/test_swa_prefill.cpp)
    target_link_libraries(glimmer_swa_test PRIVATE glimmer_hip)
    set_target_properties(glimmer_swa_test PROPERTIES BUILD_RPATH "$ORIGIN;/opt/rocm/lib;/opt/rocm-10.2/lib;/opt/rocm/core-10.2/lib")
  endif()
endif()
