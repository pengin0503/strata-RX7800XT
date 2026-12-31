# Strata Engine - top-level build.
#
# One project builds the engine for every backend: CUDA (STRATA_ENABLE_CUDA), HIP (STRATA_ENABLE_HIP), the CPU-only
# build, and the test programs.  CMakePresets.json has the CPU check preset (`cmake --preset cpu-check`) and the compile-only
# backend presets used by tools/check and the CI workflows; the release scripts in packaging/ pass their own flags.
#
# The CUDA kernels need sm_80 or newer (tf32 mma, bf16 math) and the guard below refuses anything older: silently
# building for a pre-Ampere arch would produce a binary that runs and is wrong about its own performance, which is
# the worst of both outcomes.
cmake_minimum_required(VERSION 3.24)
project(strata VERSION 0.1.72 LANGUAGES CXX)
# Standalone checks: stop before resolving unrelated model, vendor and engine targets.
set(STRATA_CHECKS_ONLY "" CACHE STRING "Build only a test tier: HOST or GFX1101 (empty: normal engine)")
set_property(CACHE STRATA_CHECKS_ONLY PROPERTY STRINGS "" HOST GFX1101)
if(STRATA_CHECKS_ONLY STREQUAL "HOST")
  include(cmake/strata_geometry.cmake)
  set(STRATA_BUILD_HARDWARE_FREE_TESTS ON)
  include(cmake/HardwareFreeTests.cmake)
  return()
elseif(STRATA_CHECKS_ONLY STREQUAL "GFX1101")
  include(cmake/HeadChecks.cmake)
  return()
elseif(NOT STRATA_CHECKS_ONLY STREQUAL "")
  message(FATAL_ERROR "STRATA_CHECKS_ONLY must be HOST, GFX1101 or empty")
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_geometry.cmake)   # -DSTRATA_GEOMETRY=<name>: the model shape the kernels are compiled for (default flash_next, no flag added)
# The build is cut by backend (cleanup 5.4): each file below only DEFINES macros (strata_<part>()), which run here, in this scope, at the place their
# block used to be - so this file reads in the order the old single CMakeLists.txt evaluated.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_ggml.cmake)          # which ggml: the vendored third_party/strata-ggml, or -DSTRATA_GGML_DIR
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/cpu.cmake)         # strata_kernels_cpu, the native (ggml-cpu) expert rows, the CPU tests
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/quant.cmake)       # strata_quant: the Strata quant layer (no ggml) and its oracle tests
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/cuda.cmake)        # NVIDIA: toolchain, Strata's prompt kernels (strata_pf_own)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/hip.cmake)         # AMD: gfx906 compat, Strata's prompt kernels on HIP
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_gpu_engine.cmake)    # the GPU engine both of them build
add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_symbols.cmake)   # -DSTRATA_KEEP_SYMBOLS=ON: host debug information, same machine code (release scripts keep the symbol files)
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line
if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT STRATA_KEEP_SYMBOLS)   # (STRATA_KEEP_SYMBOLS has its own /Z7 + /DEBUG, cmake/strata_symbols.cmake)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Strata's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(STRATA_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
# EXPERIMENTAL, opt-in: an engine for CPUs without AVX2 (#394, #595, #623), compiled on that PC.  ggml-cpu, which then
# computes every CPU expert row, is built for this floor instead of AVX2 or the build host: "avx" (Sandy/Ivy Bridge:
# AVX, no FMA/F16C/AVX2) or "none" (SSE4.2 + POPCNT: Nehalem/Westmere).  Strata's own AVX2/AVX-512 kernels stay in the
# binary behind their CPU checks; the router lookahead gets an AVX1 kernel.  Empty (the default) changes nothing.
set(STRATA_ISA_FLOOR "" CACHE STRING "experimental older-CPU build: empty (default, AVX2 floor), avx, or none (SSE4.2)")
set_property(CACHE STRATA_ISA_FLOOR PROPERTY STRINGS "" avx none)
if(NOT STRATA_ISA_FLOOR STREQUAL "" AND NOT STRATA_ISA_FLOOR STREQUAL "avx" AND NOT STRATA_ISA_FLOOR STREQUAL "none")
  message(FATAL_ERROR "STRATA_ISA_FLOOR must be empty, avx or none (got '${STRATA_ISA_FLOOR}')")
endif()
if(STRATA_ISA_FLOOR AND STRATA_PORTABLE)
  message(FATAL_ERROR "STRATA_ISA_FLOOR (an older-CPU build) and STRATA_PORTABLE (the AVX2 release build) exclude each other")
endif()
if(STRATA_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

# The AVX kernels exist for x86 only.  On aarch64 (DGX Spark / GB10) portable.cpp stands in for them and
# native experts run on ggml-cpu's NEON dot products.
if(NOT CMAKE_SYSTEM_PROCESSOR OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$")   # an unset processor stays the x86 build, as before
  set(STRATA_CPU_X86 ON)
else()
  set(STRATA_CPU_X86 OFF)
endif()

# Opt-in Zen 5 host codegen, host ThinLTO, and sccache (strictly default-OFF so portable builds stay untouched)
option(STRATA_HOST_ZEN5 "Tune host C/C++ codegen for AMD Zen 5 (Ryzen 7 9700X, native 512-bit AVX-512)" ON)
if(STRATA_HOST_ZEN5)
  if(STRATA_PORTABLE OR STRATA_ISA_FLOOR)
    message(FATAL_ERROR "STRATA_HOST_ZEN5 is incompatible with STRATA_PORTABLE and STRATA_ISA_FLOOR")
  endif()
  if(NOT STRATA_CPU_X86)
    message(FATAL_ERROR "STRATA_HOST_ZEN5 requires an x86_64 host (got '${CMAKE_SYSTEM_PROCESSOR}')")
  endif()
  if(MSVC)
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:C,CXX>:/arch:AVX512>"
      "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:Clang>>:/clang:-march=znver5>"
      "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:Clang>>:/clang:-mtune=znver5>"
      "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:Clang>>:/clang:-mprefer-vector-width=512>"
      "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:-Xcompiler=/arch:AVX512>")
    message(STATUS "Strata: Zen 5 host codegen enabled (MSVC /arch:AVX512)")
  else()
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=znver5" STRATA_CXX_HAS_ZNVER5)
    check_cxx_compiler_flag("-march=znver4" STRATA_CXX_HAS_ZNVER4)
    check_cxx_compiler_flag("-mavx512bf16" STRATA_CXX_HAS_AVX512BF16)
    check_cxx_compiler_flag("-mprefer-vector-width=512" STRATA_CXX_HAS_PREFER_VW512)
    set(_strata_zen5_cc_flags "")
    if(STRATA_CXX_HAS_ZNVER5)
      list(APPEND _strata_zen5_cc_flags "-march=znver5" "-mtune=znver5")
      set(_strata_zen5_desc "-march=znver5 -mtune=znver5")
    elseif(STRATA_CXX_HAS_ZNVER4)
      # Ubuntu 24.04 default GCC 13.3 predates -march=znver5; znver4 enables Zen 4/5 scheduling + AVX-512/BF16/VNNI.
      list(APPEND _strata_zen5_cc_flags "-march=znver4" "-mtune=znver4")
      set(_strata_zen5_desc "-march=znver4 -mtune=znver4 (Zen 5 fallback)")
    else()
      # Older compilers predating znver4/znver5: emit explicit Zen 5 ISA flags instead.
      list(APPEND _strata_zen5_cc_flags
        "-mavx512f" "-mavx512bw" "-mavx512vl" "-mavx512dq" "-mavx512vnni"
        "-mavx512vbmi" "-mavx512vpopcntdq" "-mf16c" "-mbmi2" "-mfma")
      if(STRATA_CXX_HAS_AVX512BF16)
        list(APPEND _strata_zen5_cc_flags "-mavx512bf16")
      endif()
      set(_strata_zen5_desc "explicit Zen 5 AVX-512/VNNI/F16C/BMI2/FMA fallback")
    endif()
    if(STRATA_CXX_HAS_PREFER_VW512)
      list(APPEND _strata_zen5_cc_flags "-mprefer-vector-width=512")
      string(APPEND _strata_zen5_desc " -mprefer-vector-width=512")
    endif()
    foreach(_zflag IN LISTS _strata_zen5_cc_flags)
      add_compile_options(
        "$<$<COMPILE_LANGUAGE:C,CXX>:${_zflag}>"
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:-Xcompiler=${_zflag}>")
    endforeach()
    # Use SHELL: so CMake never deduplicates -Xarch_host and leaks host flags into AMDGPU device codegen.
    foreach(_zflag IN LISTS _strata_zen5_cc_flags)
      add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:SHELL:-Xarch_host ${_zflag}>")
    endforeach()
    message(STATUS "Strata: Zen 5 host codegen enabled (${_strata_zen5_desc})")
  endif()
endif()

option(STRATA_ENABLE_THINLTO "Opt-in: enable host ThinLTO with lld (C/C++ TUs only; safe with HIP)" OFF)
if(STRATA_ENABLE_THINLTO)
  if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/GL>")
    add_link_options("LINKER:/LTCG")
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # GCC does not accept Clang's -flto=thin / --thinlto-jobs; use parallel LTO instead.
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-flto=auto>")
    add_link_options("-flto=auto")
  else()
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-flto=thin>")
    if(WIN32)
      add_link_options("-fuse-ld=lld" "LINKER:/opt:lldltojobs=all" "LINKER:/OPT:REF" "LINKER:/OPT:ICF")
    else()
      add_link_options("-flto=thin" "-fuse-ld=lld" "-Wl,--thinlto-jobs=all")
    endif()
  endif()
  message(STATUS "Strata: host LTO/ThinLTO enabled")
endif()

option(STRATA_ENABLE_SCCACHE "Opt-in: use sccache/ccache as compiler launcher for C/CXX/HIP/CUDA" OFF)
if(STRATA_ENABLE_SCCACHE)
  find_program(_strata_cache NAMES sccache ccache)
  if(_strata_cache)
    set(CMAKE_C_COMPILER_LAUNCHER "${_strata_cache}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${_strata_cache}")
    set(CMAKE_HIP_COMPILER_LAUNCHER "${_strata_cache}")
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${_strata_cache}")
    message(STATUS "Strata: compiler launcher -> ${_strata_cache}")
  endif()
endif()

# #3202: Windows hands a program its command line in the system's ANSI code page (cp1251 / cp866 on a Russian Windows, cp1252 on an
# English one), but the engine reads every path as UTF-8 (the run configs and the server write UTF-8). A model folder with
# Cyrillic letters arrived as other bytes, or as "?" where the page has no such letter, and the model did not open. This manifest
# makes the process's ANSI code page UTF-8 (Windows 10 1903 and newer; older Windows ignores it and nothing changes), so the
# command line, fopen and std::ifstream all take UTF-8.
function(strata_utf8_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cmake/strata-utf8.manifest)
  endif()
endfunction()
if(STRATA_ISA_FLOOR AND NOT STRATA_CPU_X86)
  message(WARNING "STRATA_ISA_FLOOR is an x86 older-CPU build and does not apply to ${CMAKE_SYSTEM_PROCESSOR}; ignored")
  set(STRATA_ISA_FLOOR "" CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 23)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(STRATA_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
# AMD gfx906 (MI50, wave64): the same .cu sources compiled as HIP through the gfx906 compat layer.  The CUDA runtime and
# cuBLAS names are mapped by the headers in include/strata/platform/hip_compat/, which go first on the include path,
# and CUDA::cudart / CUDA::cublas become aliases of HIP's targets, so every CUDA target below stays as it is.  This is
# separate from STRATA_ENABLE_HIP (the wave32 RDNA backend): with it on, STRATA_ENABLE_CUDA is on and
# STRATA_ENABLE_HIP stays off, so every "CUDA" branch of the tree is the one taken.
option(STRATA_HIP_GFX906 "Build the CUDA targets for AMD gfx906 through HIP (wave64 compat layer)" OFF)
if(STRATA_HIP_GFX906)
  if(STRATA_ENABLE_HIP)
    message(FATAL_ERROR "STRATA_HIP_GFX906 and STRATA_ENABLE_HIP are separate backends; enable only one")
  endif()
  set(STRATA_ENABLE_CUDA ON CACHE BOOL "" FORCE)
endif()
option(STRATA_ENABLE_HIP "Build the HIP targets for wave32 AMD GPUs (gfx1100, gfx1201; gfx1012/gfx1030 unvalidated)" OFF)
# llama.cpp's MMQ prompt kernels are no longer in the tree (0.2.16): every CUDA and HIP build compiles Strata's own prompt kernels (strata_pf_own)
# and the FP16 path.  MMQ comparison builds come from the v0.2.15 tag.
# The community-made AMD changes (include/strata/core/amd_community.hpp): on by default.  This option is the build half of the one
# switch STRATA_AMD_COMMUNITY_TUNING: OFF compiles the portable signed-byte dot for gfx1010 again (the SDWA sequence of #4855).
# The rocBLAS tables are switched at run time (STRATA_AMD_COMMUNITY_TUNING=0).
option(STRATA_AMD_COMMUNITY_TUNING "Compile the community-made gfx1010 SDWA dot product (the runtime switch of the same name controls the gfx1030 rocBLAS tables)" ON)
if(NOT STRATA_AMD_COMMUNITY_TUNING)
  add_compile_definitions(STRATA_AMD_COMMUNITY_DOT_OFF=1)
endif()
# The rows one verify / batch window holds (include/strata/kernels/window_limits.hpp): 8, the 0.2.7 window, or 16 (four pipelined
# groups of 16 slots = 64 slots on a four-card split, docs/BATCHING.md).  Only the CUDA and HIP engines are built from
# these sources with a wide window.  A window of up to
# 8 rows runs the kernels it always ran, whichever is chosen (the wide instantiations are extra code).  "auto" = 16 for
# the HIP engines (a HIP code object loads on first use, so the extra kernels cost nothing until a wide window forms)
# and 8 for CUDA, which loads every kernel at start (CUDA_MODULE_LOADING=EAGER: the wide kernels would take VRAM from
# the expert cache of every card); -DSTRATA_WINDOW_MAX_T=16 builds the wide CUDA engine.
set(STRATA_WINDOW_MAX_T "auto" CACHE STRING "rows of a verify / batch window: 8, 12, 16 or auto (HIP 16, CUDA 8)")
set_property(CACHE STRATA_WINDOW_MAX_T PROPERTY STRINGS auto 8 12 16)
if(NOT STRATA_WINDOW_MAX_T STREQUAL "auto" AND NOT STRATA_WINDOW_MAX_T STREQUAL "8" AND NOT STRATA_WINDOW_MAX_T STREQUAL "12" AND NOT STRATA_WINDOW_MAX_T STREQUAL "16")
  message(FATAL_ERROR "STRATA_WINDOW_MAX_T must be auto, 8, 12 or 16 (got '${STRATA_WINDOW_MAX_T}')")
endif()
if(STRATA_ENABLE_HIP OR STRATA_ENABLE_CUDA)
  if(STRATA_WINDOW_MAX_T STREQUAL "auto")
    if(STRATA_ENABLE_HIP)
      set(_strata_window_max_t 16)
    else()
      set(_strata_window_max_t 8)
    endif()
  else()
    set(_strata_window_max_t ${STRATA_WINDOW_MAX_T})
  endif()
  add_compile_definitions(STRATA_VERIFY_MAX_T=${_strata_window_max_t})
  message(STATUS "Strata: verify / batch windows hold up to ${_strata_window_max_t} rows")
endif()
# Q6_K gate/up in the grouped expert kernels (Unsloth's UD-Q6_K_XL, and layer 2 of UD-Q5_K_XL; docs/QUANTS.md).  On by
# default since MODEL-UPDATE Phase 1: one more instance per grouped kernel in iq_kernels.cu, +19 KB of sm_60 code,
# measured to leave every expert-cache slot count as it was (P100, R9700).  -DSTRATA_Q6K_EXPERTS=OFF drops it.
option(STRATA_Q6K_EXPERTS "Build the Q6_K gate/up grouped expert kernels (UD-Q6_K_XL, UD-Q5_K_XL)" ON)
if(STRATA_Q6K_EXPERTS)
  add_compile_definitions(STRATA_Q6K_EXPERTS=1)
endif()
if(STRATA_ENABLE_CUDA AND STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
  message(FATAL_ERROR "STRATA_ENABLE_CUDA and STRATA_ENABLE_HIP are separate backends; enable only one")
endif()
if(STRATA_ENABLE_HIP)
  include(cmake/hip_backend.cmake)
endif()
# Tests are on by default when the build can run them.  What they need: their sources (src/**/*_test.cpp, tests/core,
# bench/micro; a source drop without them has nothing to build) and the x86 CPU kernels, which most of the CPU suite drives
# (arm64 stays off by default: -DSTRATA_BUILD_TESTS=ON still builds what builds there).  GPU tests are registered only
# when STRATA_ENABLE_CUDA / STRATA_ENABLE_HIP is on, and the configure summary below says which kinds were registered, so
# a missing GPU is a stated skip and never a silent pass.  Release builds say -DSTRATA_BUILD_TESTS=OFF themselves
# (packaging/, setup.py, Dockerfile, spark/).
set(_strata_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/core AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro AND STRATA_CPU_X86)
  set(_strata_tests_default ON)
endif()
option(STRATA_BUILD_TESTS "Build the test suite" ${_strata_tests_default})
# A test that needs a model file (a real expert blob from a pack, which is not in the source tree): registered as the real test
# when the file is there, and otherwise as a stated skip that ctest lists as "Skipped" with this reason, never as a pass of nothing
# and not as a failure on a machine that has no pack.
function(strata_add_pack_test name needs)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${needs}")
    add_test(NAME ${name} COMMAND ${ARGN} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  else()
    add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -E echo "SKIPPED: ${name} needs ${needs} (a Q2_0 expert pack, a model file), which is not in this tree")
    set_tests_properties(${name} PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED: ")
  endif()
endfunction()
option(STRATA_BUILD_CONVERSATION_TESTS "Build standalone conversation cache tests" OFF)
option(STRATA_WERROR "Treat compiler warnings as errors" OFF)
# #2027: defined here, before the GPU section reads it to register the native-expert tests (it was defined at the
# native-experts section far below, so a first configure registered four tests fewer than the second)
option(STRATA_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)
option(STRATA_GFX1101_NIBBLE_MIRROR "Experimental, checked Swift gate/up mirror for one layer (STRATA_HIP_NIBBLE_LAYER)" OFF)
if(STRATA_GFX1101_NIBBLE_MIRROR)
  if(NOT STRATA_ENABLE_HIP OR NOT STRATA_NATIVE_EXPERTS OR NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1101"
     OR NOT STRATA_GEOMETRY STREQUAL "q4_lite" OR STRATA_GEOMETRY_FILE)
    message(FATAL_ERROR "STRATA_GFX1101_NIBBLE_MIRROR requires native HIP gfx1101 and STRATA_GEOMETRY=q4_lite")
  endif()
  add_compile_definitions(STRATA_HIP_NIBBLE_MIRROR=1)
endif()
option(STRATA_GFX1101_NIBBLE_PARITY "Build the standalone RX 7800 XT expert-slot parity probe (not engine support)" OFF)

# RX 7800 XT (gfx1101) opt-in HIP prototype kernel switches (strictly default OFF).
# Single-point wiring header: include/strata/kernels/rx7800xt_hip_optin_wiring.hpp
# Prototypes live in ../tools/patches/hip_prototypes/*.cuh and are added to the include path only when enabled.
option(STRATA_RX7800XT_D256_WMMA_FA "Opt-in: RX 7800 XT (gfx1101) D=256 Wave32 WMMA FlashAttention prototype" OFF)
option(STRATA_RX7800XT_FRSPEC48K_MTP "Opt-in: RX 7800 XT (gfx1101) FR-Spec 48K MALL-resident MTP draft head prototype" OFF)
option(STRATA_RX7800XT_GDN_SPECLA_BOLE "Opt-in: RX 7800 XT (gfx1101) GDN SpecLA + BOLE linear-attention prototype" OFF)
option(STRATA_RX7800XT_GROUPED_WMMA_PREFILL "Opt-in: RX 7800 XT (gfx1101) Grouped Wave32 WMMA MoE prefill prototype" OFF)
option(STRATA_RX7800XT_HC_FUSION_SAMPLE "Opt-in: RX 7800 XT (gfx1101) Hyper-Connection fusion + Wave32 sampler prototype" OFF)
option(STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH "Opt-in: RX 7800 XT (gfx1101) Linux ROCm KFD + MALL/DLC fast-path prototype" OFF)
option(STRATA_RX7800XT_MALL_DLC_MOE "Opt-in: RX 7800 XT (gfx1101) MALL/DLC cache-policy MoE buffer-load prototype" OFF)
option(STRATA_RX7800XT_OCTAVE_K3V4 "Opt-in: RX 7800 XT (gfx1101) Octave K3/V4 248-byte KV compression prototype" OFF)
option(STRATA_RX7800XT_POOLED_QSA_INDEXER "Opt-in: RX 7800 XT (gfx1101) Pooled r=4 QSA sparse-attention indexer prototype" OFF)
option(STRATA_RX7800XT_QSA_UDOT8_FA "Opt-in: RX 7800 XT (gfx1101) QSA v_dot8_u32_u4 Wave32 FlashAttention prototype" OFF)
option(STRATA_RX7800XT_TURBOQUANT_POLAR_QJL "Opt-in: RX 7800 XT (gfx1101) TurboQuant PolarQuant + QJL KV prototype" OFF)
option(STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE "Opt-in: RX 7800 XT (gfx1101) GPU-autonomous zero-CPU-sync decode prototype" OFF)
option(STRATA_QSA_VERIFY_FUSED "Opt-in: enable fused QSA verify path (default OFF)" OFF)
option(STRATA_SPEC_SAMPLING_COUPLING "Opt-in: enable speculative sampling coupling (default OFF)" OFF)

set(_strata_rx7800xt_optin_macros
  STRATA_RX7800XT_D256_WMMA_FA
  STRATA_RX7800XT_FRSPEC48K_MTP
  STRATA_RX7800XT_GDN_SPECLA_BOLE
  STRATA_RX7800XT_GROUPED_WMMA_PREFILL
  STRATA_RX7800XT_HC_FUSION_SAMPLE
  STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH
  STRATA_RX7800XT_MALL_DLC_MOE
  STRATA_RX7800XT_OCTAVE_K3V4
  STRATA_RX7800XT_POOLED_QSA_INDEXER
  STRATA_RX7800XT_QSA_UDOT8_FA
  STRATA_RX7800XT_TURBOQUANT_POLAR_QJL
  STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE
)
set(_strata_rx7800xt_any_optin OFF)
set(_strata_rx7800xt_enabled_list "")
foreach(_rx_opt IN LISTS _strata_rx7800xt_optin_macros)
  if(${_rx_opt})
    add_compile_definitions(${_rx_opt}=1)
    set(_strata_rx7800xt_any_optin ON)
    list(APPEND _strata_rx7800xt_enabled_list "${_rx_opt}")
  else()
    add_compile_definitions(${_rx_opt}=0)
  endif()
endforeach()
if(_strata_rx7800xt_any_optin)
  include_directories("${CMAKE_CURRENT_SOURCE_DIR}/../tools/patches/hip_prototypes")
  message(STATUS "Strata: RX 7800 XT opt-in HIP prototypes enabled (${_strata_rx7800xt_enabled_list})")
endif()
if(STRATA_QSA_VERIFY_FUSED)
  add_compile_definitions(STRATA_QSA_VERIFY_FUSED=1)
else()
  add_compile_definitions(STRATA_QSA_VERIFY_FUSED=0)
endif()
if(STRATA_SPEC_SAMPLING_COUPLING)
  add_compile_definitions(STRATA_SPEC_SAMPLING_COUPLING=1)
else()
  add_compile_definitions(STRATA_SPEC_SAMPLING_COUPLING=0)
endif()
# Own-stack phase 2: the CPU expert pool's dot products, activation quantizers and the --mtp-q4 requantizer come from the Strata quant layer
# (src/quant, no ggml-cpu in the pool) instead of ggml-cpu's type traits.  OFF keeps the ggml path, selectable for two releases.  Default ON on x86 (AVX /
# AVX2 tiers) and on arm64 (the NEON tier: bit-exact against ggml-cpu's NEON dots, tests/quant/run_oracle.sh and pool_rows_bench on the Spark and the Mac,
# token gates identical).  arm64 was OFF until the gate/up loop's store-forwarding stall was fixed (OWN-2N2); the Spark pool decode then measured
# 0.992 of ggml's over 18 interleaved pairs.  -DSTRATA_OWN_CPU_QUANT=OFF builds the ggml-cpu pool.
option(STRATA_OWN_CPU_QUANT "CPU expert pool on the Strata quant layer (src/quant) instead of ggml-cpu's type traits" ON)

if(STRATA_BUILD_CONVERSATION_TESTS)
  enable_testing()
  add_executable(conversation_cache_test src/core/conversation_cache_test.cpp)
  target_include_directories(conversation_cache_test PRIVATE include)
  add_test(NAME conversation_cache_test COMMAND conversation_cache_test)
  # STRATA_PARK_SEGPOOL_MIB: the arena behind the conversation buffers' segments (header-only; a fake OS counts the calls)
  find_package(Threads REQUIRED)
  add_executable(conversation_segment_pool_test src/core/conversation_segment_pool_test.cpp)
  target_include_directories(conversation_segment_pool_test PRIVATE include)
  target_compile_features(conversation_segment_pool_test PRIVATE cxx_std_17)
  target_link_libraries(conversation_segment_pool_test PRIVATE Threads::Threads)
  add_test(NAME conversation_segment_pool_test COMMAND conversation_segment_pool_test)
  add_executable(conversation_buffer_pool_test src/core/conversation_buffer_pool_test.cpp)
  target_include_directories(conversation_buffer_pool_test PRIVATE include)
  target_compile_features(conversation_buffer_pool_test PRIVATE cxx_std_17)
  target_link_libraries(conversation_buffer_pool_test PRIVATE Threads::Threads)
  add_test(NAME conversation_buffer_pool_test COMMAND conversation_buffer_pool_test)
  # the park pools' sizes from the cache budget (header-only), with the sizes small machines get
  add_executable(park_pool_policy_test src/core/park_pool_policy_test.cpp)
  target_include_directories(park_pool_policy_test PRIVATE include)
  target_compile_features(park_pool_policy_test PRIVATE cxx_std_17)
  add_test(NAME park_pool_policy_test COMMAND park_pool_policy_test)
  # the conversation cache's SSD tier: one folder per engine process (a lock), dead ones cleaned, and its budget (header-only)
  add_executable(conversation_spill_test src/core/conversation_spill_test.cpp src/core/conversation_file.cpp)
  target_include_directories(conversation_spill_test PRIVATE include)
  target_compile_features(conversation_spill_test PRIVATE cxx_std_20)
  target_link_libraries(conversation_spill_test PRIVATE Threads::Threads)   # (P2 step 2c: the background writer)
  add_test(NAME conversation_spill_test COMMAND conversation_spill_test)
  # #6052: the periodic conversation checkpoints (--prompt-cache-every) on the resumed request's grid (header-only)
  add_executable(prompt_checkpoint_grid_test src/core/prompt_checkpoint_grid_test.cpp)
  target_include_directories(prompt_checkpoint_grid_test PRIVATE include)
  target_compile_features(prompt_checkpoint_grid_test PRIVATE cxx_std_17)
  add_test(NAME prompt_checkpoint_grid_test COMMAND prompt_checkpoint_grid_test)
  add_executable(conversation_split_failure_test src/core/conversation_split_failure_test.cpp)
  target_include_directories(conversation_split_failure_test PRIVATE include)
  add_test(NAME conversation_split_failure_test COMMAND conversation_split_failure_test)
  add_executable(checkpoint_dma_ring_test src/core/checkpoint_dma_ring_test.cpp)
  target_include_directories(checkpoint_dma_ring_test PRIVATE include)
  target_compile_features(checkpoint_dma_ring_test PRIVATE cxx_std_17)
  add_test(NAME checkpoint_dma_ring_test COMMAND checkpoint_dma_ring_test)
  add_executable(verified_host_copy_test src/core/verified_host_copy_test.cpp)
  target_include_directories(verified_host_copy_test PRIVATE include)
  target_compile_features(verified_host_copy_test PRIVATE cxx_std_17)
  add_test(NAME verified_host_copy_test COMMAND verified_host_copy_test)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(raw_host_memory_room_test src/core/raw_host_memory_room_test.cpp)
    target_include_directories(raw_host_memory_room_test PRIVATE include)
    target_compile_features(raw_host_memory_room_test PRIVATE cxx_std_17)
    add_test(NAME raw_host_memory_room_test COMMAND raw_host_memory_room_test)
  endif()
  add_executable(shared_arena_reader_lease_test src/core/shared_arena_reader_lease_test.cpp)
  target_include_directories(shared_arena_reader_lease_test PRIVATE include)
  target_compile_features(shared_arena_reader_lease_test PRIVATE cxx_std_17)
  target_link_libraries(shared_arena_reader_lease_test PRIVATE Threads::Threads)
  add_test(NAME shared_arena_reader_lease_test COMMAND shared_arena_reader_lease_test)
  add_executable(stage_directory_test src/core/stage_directory_test.cpp)
  target_include_directories(stage_directory_test PRIVATE include)
  target_compile_features(stage_directory_test PRIVATE cxx_std_17)
  add_test(NAME stage_directory_test COMMAND stage_directory_test)
  include(cmake/EnableTestAssertions.cmake)
  add_executable(vmm_lifetime_mock_test tests/core/vmm_lifetime_mock_test.cpp src/core/vmm.cpp)
  _strata_hardware_free_enable_assertions(vmm_lifetime_mock_test)
  target_include_directories(vmm_lifetime_mock_test PRIVATE tests/vmm_hip_mock include)
  target_compile_definitions(vmm_lifetime_mock_test PRIVATE STRATA_USE_HIP=1)
  target_compile_features(vmm_lifetime_mock_test PRIVATE cxx_std_17)
  target_link_libraries(vmm_lifetime_mock_test PRIVATE Threads::Threads)
  add_test(NAME vmm_lifetime_mock_test COMMAND vmm_lifetime_mock_test)
  add_executable(dma_batch_host_test tests/core/dma_batch_host_test.cpp)
  _strata_hardware_free_enable_assertions(dma_batch_host_test)
  target_include_directories(dma_batch_host_test PRIVATE tests/dma_batch_mock include)
  target_compile_features(dma_batch_host_test PRIVATE cxx_std_17)
  target_link_libraries(dma_batch_host_test PRIVATE Threads::Threads)
  add_test(NAME dma_batch_host_test COMMAND dma_batch_host_test)
  add_executable(conversation_memory_test src/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  add_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(conversation_file_test src/core/conversation_file_test.cpp src/core/conversation_file.cpp)
  target_include_directories(conversation_file_test PRIVATE include)
  add_test(NAME conversation_file_test COMMAND conversation_file_test)
  add_executable(session_save_reclaim_test src/core/session_save_reclaim_test.cpp src/core/conversation_file.cpp)
  target_include_directories(session_save_reclaim_test PRIVATE include)
  add_test(NAME session_save_reclaim_test COMMAND session_save_reclaim_test)
endif()

find_package(Threads REQUIRED)
set(_strata_gpu_runtime_target "")
set(_strata_gpu_blas_target "")
set(_strata_gpu_include_directories "")
if(STRATA_HIP_GFX906)
  strata_hip_gfx906_toolchain()
elseif(STRATA_ENABLE_CUDA)
  strata_cuda_toolchain()
elseif(STRATA_ENABLE_HIP)
  set(_strata_gpu_runtime_target strata_hip_runtime)
  set(_strata_gpu_blas_target ${STRATA_HIP_BLAS_TARGETS})
  set(_strata_gpu_include_directories ${STRATA_HIP_COMPAT_INCLUDE_DIR})
endif()

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
add_library(strata_warnings INTERFACE)
target_compile_options(strata_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(STRATA_WERROR)
  target_compile_options(strata_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- strata_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(strata_artifact INTERFACE)
target_include_directories(strata_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_artifact INTERFACE strata_warnings)

add_executable(strata-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(strata-gguf PRIVATE strata_artifact)

add_executable(strata-dequant src/artifact/dequant.cpp)
target_link_libraries(strata-dequant PRIVATE strata_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(strata-dequant PRIVATE STRATA_DEQUANT_SELFTEST)
if(STRATA_BUILD_TESTS)
  enable_testing()
  add_executable(batch_telemetry_test src/core/batch_telemetry_test.cpp)
  target_include_directories(batch_telemetry_test PRIVATE include)
  add_test(NAME batch_telemetry_test COMMAND batch_telemetry_test)
  # #5697: an evicted parked conversation gives its RAM back to the system (glibc's heap; RSS before and after)
  add_executable(conversation_heap_test src/core/conversation_heap_test.cpp)
  target_include_directories(conversation_heap_test PRIVATE include)
  add_test(NAME conversation_heap_test COMMAND conversation_heap_test)
  # the residency entries past what the shrinking expert cache still maps, also after a shrink refused part way (no GPU)
  add_executable(residency_trim_test tests/core/residency_trim_test.cpp)
  target_include_directories(residency_trim_test PRIVATE include)
  add_test(NAME residency_trim_test COMMAND residency_trim_test)
  # #5718 follow-up: the stall report's list of GPU streams a host may wait on, and its lines (faked queries, no GPU)
  add_executable(stream_watch_test tests/core/stream_watch_test.cpp)
  target_include_directories(stream_watch_test PRIVATE include)
  add_test(NAME stream_watch_test COMMAND stream_watch_test)
  # AMD on Linux: how long the driver paused this process's GPU work (a fake KFD tree; the stall and request lines)
  add_executable(gpu_pause_time_test tests/core/gpu_pause_time_test.cpp)
  target_include_directories(gpu_pause_time_test PRIVATE include)
  add_test(NAME gpu_pause_time_test COMMAND gpu_pause_time_test)
  # the picture reader's room in the resident RAM mode (owner 11-11, reader on demand): the reserve rule, no GPU
  add_executable(reader_room_test tests/core/reader_room_test.cpp)
  target_include_directories(reader_room_test PRIVATE include)
  add_test(NAME reader_room_test COMMAND reader_room_test)
  # #6054: a kernel library's error check under --serve: the ERR line the server reads and an immediate end (no GPU)
  add_executable(device_error_exit_test tests/core/device_error_exit_test.cpp)
  target_include_directories(device_error_exit_test PRIVATE include)
  add_test(NAME device_error_exit_test COMMAND device_error_exit_test)
  set_tests_properties(device_error_exit_test PROPERTIES SKIP_RETURN_CODE 77)
  # the elastic K/V once the expert cache is known: it always grows when the pools are elastic, from the cache only when it can give (no GPU)
  add_executable(kv_grow_rules_test tests/core/kv_grow_rules_test.cpp)
  target_include_directories(kv_grow_rules_test PRIVATE include)
  add_test(NAME kv_grow_rules_test COMMAND kv_grow_rules_test)
  # #6681: KV dtype guard truth table for HIP/Metal/SYCL pools (no GPU)
  add_executable(kv_dtype_guard_test tests/core/kv_dtype_guard_test.cpp)
  target_include_directories(kv_dtype_guard_test PRIVATE src/inkling2)
  add_test(NAME kv_dtype_guard_test COMMAND kv_dtype_guard_test)
  # placement leaves room for the N-slot K/V and the batch scratch before it fills the card with experts (no GPU)
  add_executable(ink_batch_budget_test tests/core/ink_batch_budget_test.cpp)
  target_include_directories(ink_batch_budget_test PRIVATE src/inkling2)
  add_test(NAME ink_batch_budget_test COMMAND ink_batch_budget_test)
  # #6770 / #6755: when strata-inkling's CUDA global K/V may grow in VRAM (net growth, not the whole new K/V; no GPU)
  add_executable(ink_kv_grow_test tests/core/ink_kv_grow_test.cpp)
  target_include_directories(ink_kv_grow_test PRIVATE include)
  add_test(NAME ink_kv_grow_test COMMAND ink_kv_grow_test)
  # #6759: the message an engine gives when its binary has no GPU code for the card (no GPU)
  add_executable(arch_probe_test tests/core/arch_probe_test.cpp)
  target_include_directories(arch_probe_test PRIVATE include)
  add_test(NAME arch_probe_test COMMAND arch_probe_test)
  add_executable(ink_caps_test tests/core/ink_caps_test.cpp)
  target_include_directories(ink_caps_test PRIVATE include)
  add_test(NAME ink_caps_test COMMAND ink_caps_test)
  # the RTX 50 (sm_120) switch set and per-card table (no GPU)
  add_executable(ink_sm120_table_test tests/core/ink_sm120_table_test.cpp)
  target_include_directories(ink_sm120_table_test PRIVATE include)
  add_test(NAME ink_sm120_table_test COMMAND ink_sm120_table_test)
  # the ONE drafter on/off rule (residency first, plain steps by context on hybrid cards; no GPU)
  add_executable(ink_draft_rule_test tests/core/ink_draft_rule_test.cpp)
  target_include_directories(ink_draft_rule_test PRIVATE include)
  add_test(NAME ink_draft_rule_test COMMAND ink_draft_rule_test)
  add_executable(mapped_pages_test tests/core/mapped_pages_test.cpp)
  target_include_directories(mapped_pages_test PRIVATE include)
  add_test(NAME mapped_pages_test COMMAND mapped_pages_test)
  # strata-inkling's hot-expert tier: the Qwen-style adaptive rules over a pool of slots (no GPU)
  add_executable(ink_expert_policy_test tests/core/ink_expert_policy_test.cpp)
  target_include_directories(ink_expert_policy_test PRIVATE include)
  add_test(NAME ink_expert_policy_test COMMAND ink_expert_policy_test)
  # the pinned host arena rule of strata-inkling (cap, floor, override, no GPU)
  add_executable(ink_pin_rule_test tests/core/ink_pin_rule_test.cpp)
  target_include_directories(ink_pin_rule_test PRIVATE include)
  add_test(NAME ink_pin_rule_test COMMAND ink_pin_rule_test)
  # #6762 / #6784 / #6717: the DSpark drafter GGUF's tensors reach every backend as "dspark.<name>" (no GPU)
  add_executable(ink_names_test tests/core/ink_names_test.cpp)
  target_include_directories(ink_names_test PRIVATE include)
  add_test(NAME ink_names_test COMMAND ink_names_test)
  # the HIP hybrid engine uses a promoted expert at a fixed point, not when its copy happens to be done (repeat-run logits, no GPU)
  add_executable(ink_hip_promote_policy_test tests/core/ink_hip_promote_policy_test.cpp)
  target_include_directories(ink_hip_promote_policy_test PRIVATE src/inkling2/hip)
  add_test(NAME ink_hip_promote_policy_test COMMAND ink_hip_promote_policy_test)
  # a BF16 / F16 mtp.safetensors: the drafter's norm weights, biases and fuse_weight are widened to F32 (no GPU)
  add_executable(ink_widen_test tests/core/ink_widen_test.cpp)
  target_include_directories(ink_widen_test PRIVATE include)
  add_test(NAME ink_widen_test COMMAND ink_widen_test)
  # a drafter file in a layout the runners do not read (Unsloth's llama.cpp mainline "dflash" file of 2026-11-23) is dropped, never fatal (no GPU)
  add_executable(ink_dspark_layout_test tests/core/ink_dspark_layout_test.cpp)
  target_include_directories(ink_dspark_layout_test PRIVATE include)
  add_test(NAME ink_dspark_layout_test COMMAND ink_dspark_layout_test)
  # the architecture list the FP4 sm_120 file is built for, from a bare or an inherited CMAKE_CUDA_ARCHITECTURES list (configure-only, no compiler)
  # the prefill chunk the CUDA engine picks without --chunk: the memory left after the experts decides, the slot count caps it (no GPU)
  # the K/V auto-offload's reserve for the runner's workspaces (no GPU)
  add_executable(ink_kv_reserve_test tests/core/ink_kv_reserve_test.cpp)
  target_include_directories(ink_kv_reserve_test PRIVATE include)
  add_test(NAME ink_kv_reserve_test COMMAND ink_kv_reserve_test)
  add_executable(ink_chunk_test tests/core/ink_chunk_test.cpp)
  target_include_directories(ink_chunk_test PRIVATE include)
  add_test(NAME ink_chunk_test COMMAND ink_chunk_test)
  add_test(NAME ink_sm120a_cmake COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/ink_sm120a_test.cmake)
  # the SYCL runner's memory need per slot and the most --parallel a card holds, checked before it allocates (no GPU)
  add_executable(ink_sy_fit_test tests/core/ink_sy_fit_test.cpp)
  target_include_directories(ink_sy_fit_test PRIVATE src/inkling2/sycl)
  add_test(NAME ink_sy_fit_test COMMAND ink_sy_fit_test)
  # #6779: the host sampler's top-K selection (one pass) leaves exactly what partial_sort left, ties included (no GPU)
  add_executable(ink_sample_topk_test tests/core/ink_sample_topk_test.cpp)
  target_include_directories(ink_sample_topk_test PRIVATE include src/inkling2)
  add_test(NAME ink_sample_topk_test COMMAND ink_sample_topk_test)
  # how the prompt path's K/V append reaches the host copy under KV streaming: the switch both ways, the backend defaults, no pool (no GPU)
  add_executable(kv_host_dma_test tests/core/kv_host_dma_test.cpp)
  target_include_directories(kv_host_dma_test PRIVATE include)
  add_test(NAME kv_host_dma_test COMMAND kv_host_dma_test)
  # the wait before READY on an integrated AMD GPU (the counter reader and the wait, faked clock; no GPU)
  add_executable(kfd_settle_test tests/core/kfd_settle_test.cpp)
  target_include_directories(kfd_settle_test PRIVATE include)
  add_test(NAME kfd_settle_test COMMAND kfd_settle_test)
  # keeping the KFD quiet on an integrated gfx11 GPU: the switches, the load order's rule (no GPU)
  add_executable(kfd_quiet_test tests/core/kfd_quiet_test.cpp)
  target_include_directories(kfd_quiet_test PRIVATE include)
  add_test(NAME kfd_quiet_test COMMAND kfd_quiet_test)
  # the file-cache give-back during and after the expert load on an integrated AMD GPU (a temporary file; no GPU)
  add_executable(page_cache_drop_test tests/core/page_cache_drop_test.cpp)
  target_include_directories(page_cache_drop_test PRIVATE include)
  add_test(NAME page_cache_drop_test COMMAND page_cache_drop_test)
  add_executable(logit_bias_test src/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE include)
  add_test(NAME logit_bias_test COMMAND logit_bias_test)
  # Jason Titus alesha-v3 recurrent-depth loop adapter loader, zero-LoRA check, T=1 identity & T=2/3 smoke test (no GPU)
  add_executable(alesha_v3_loop_test src/core/alesha_v3_loop.cpp tests/alesha_v3_loop_test.cpp)
  target_include_directories(alesha_v3_loop_test PRIVATE include)
  add_test(NAME alesha_v3_loop_test COMMAND alesha_v3_loop_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE strata_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_link_libraries(gguf_split_test PRIVATE strata_artifact)
  add_test(NAME gguf_split_test COMMAND gguf_split_test)
  # the model families (qwen4exp, qwen35moe): the guards, the geometry from metadata, the layout tables (synthetic)
  add_executable(model_family_test tests/core/model_family_test.cpp)
  target_link_libraries(model_family_test PRIVATE strata_artifact)
  add_test(NAME model_family_test COMMAND model_family_test)
  # how --batch cuts a prompt read into pieces (a layer split with no slot decoding must still reach a BYIELD)
  add_executable(batch_read_test tests/program/batch_read_test.cpp)
  target_include_directories(batch_read_test PRIVATE include)
  add_test(NAME batch_read_test COMMAND batch_read_test)
  # the model's geometry from its metadata, and the check against the kernels' compiled shape (synthetic)
  add_executable(gguf_geometry_test tests/core/gguf_geometry_test.cpp)
  target_link_libraries(gguf_geometry_test PRIVATE strata_artifact)
  add_test(NAME gguf_geometry_test COMMAND gguf_geometry_test)

  # the hipBLASLt tuning header's architecture gate: RDNA4 siblings share solution IDs, RDNA3 siblings share
  # theirs, cross-family pairs and version mismatches stay rejected (synthetic tables: no model, no GPU)
  add_executable(tuning_header_arch_family_test tests/prefill/tuning_header_arch_family_test.cpp)
  target_include_directories(tuning_header_arch_family_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
  add_test(NAME tuning_header_arch_family_test COMMAND tuning_header_arch_family_test)

  # #5722: each layer-split participant's prompt loan priced on its own device (faked devices, no GPU)
  add_executable(split_part_price_test tests/program/split_part_price_test.cpp)
  target_include_directories(split_part_price_test PRIVATE include)
  add_test(NAME split_part_price_test COMMAND split_part_price_test)
  # STRATA_RESIDENT_PIN read for the automatic RAM copy too, and that copy's clamp line names no flag (header-only, no GPU)
  add_executable(resident_ram_copy_test tests/core/resident_ram_copy_test.cpp)
  target_include_directories(resident_ram_copy_test PRIVATE include)
  add_test(NAME resident_ram_copy_test COMMAND resident_ram_copy_test)
  # the auto layer split's minimum stage size (#1616): header-only rule, no GPU
  add_executable(split_rules_test tests/program/split_rules_test.cpp)
  target_include_directories(split_rules_test PRIVATE include)
  add_test(NAME split_rules_test COMMAND split_rules_test)

  # #3797: the out-of-memory report at start (per card free/total, the largest other programs): the text is a pure
  # function; the driver query (NVML, loaded at run time) is only checked to be safe to call. No GPU needed.
  add_executable(gpu_report_test tests/program/gpu_report_test.cpp)
  target_include_directories(gpu_report_test PRIVATE include)
  target_link_libraries(gpu_report_test PRIVATE ${CMAKE_DL_LIBS})
  add_test(NAME gpu_report_test COMMAND gpu_report_test)

  # #3702: the later-stage reserve of the layer split search (header-only arithmetic, pinned against the old expression)
  add_executable(stage_reserve_test tests/program/stage_reserve_test.cpp)
  target_include_directories(stage_reserve_test PRIVATE include)
  add_test(NAME stage_reserve_test COMMAND stage_reserve_test)

  # the layer split's spill walk (header-only arithmetic: who is short, which step comes next)
  add_executable(split_walk_test tests/program/split_walk_test.cpp)
  target_include_directories(split_walk_test PRIVATE include)
  add_test(NAME split_walk_test COMMAND split_walk_test)

  # the prompt planner's host-memory model (#2824): header-only, no GPU
  add_executable(prefill_plan_test tests/program/prefill_plan_test.cpp)
  target_include_directories(prefill_plan_test PRIVATE include)
  add_test(NAME prefill_plan_test COMMAND prefill_plan_test)
  # the Qwen3.6 hybrid placement's slots and VRAM need, with the fallback without the staging pair (#5533 #5285; header-only, no GPU)
  add_executable(q36_hybrid_fit_test tests/program/q36_hybrid_fit_test.cpp)
  target_include_directories(q36_hybrid_fit_test PRIVATE include)
  add_test(NAME q36_hybrid_fit_test COMMAND q36_hybrid_fit_test)
  # #5841: the MTP draft head subset buffer holds the wider of the head row and the Q4_0 row (header-only, no GPU)
  add_executable(mtp_head_rule_test tests/core/mtp_head_rule_test.cpp)
  target_include_directories(mtp_head_rule_test PRIVATE include)
  add_test(NAME mtp_head_rule_test COMMAND mtp_head_rule_test)
  # #5822: the batch indexer append names the predicate that failed, with its values (header-only, no GPU)
  add_executable(qsa_batch_check_test tests/prefill/qsa_batch_check_test.cpp)
  target_include_directories(qsa_batch_check_test PRIVATE include)
  add_test(NAME qsa_batch_check_test COMMAND qsa_batch_check_test)

  # #5715: strata-q36's one-session context check (the reporter's 12 GB card from its log): header-only, no GPU
  add_executable(q36_context_fit_test tests/program/q36_context_fit_test.cpp)
  target_include_directories(q36_context_fit_test PRIVATE include)
  add_test(NAME q36_context_fit_test COMMAND q36_context_fit_test)
  # #5012: the qwen35moe engine's INFO line for the Monitor's expert cache (strata/qwen35/expert_info.hpp; no GPU)
  add_executable(q36_expert_info_test tests/program/q36_expert_info_test.cpp)
  target_include_directories(q36_expert_info_test PRIVATE include)
  add_test(NAME q36_expert_info_test COMMAND q36_expert_info_test)
  # #6522 / #6425: qwen35moe per-layer head_count_kv array, feed_forward_length=0, and hybrid staging headroom (no GPU)
  add_executable(q36_metadata_test src/qwen35/q36_metadata_test.cpp)
  target_link_libraries(q36_metadata_test PRIVATE strata_artifact)
  add_test(NAME q36_metadata_test COMMAND q36_metadata_test)

  # the default CPU prefill share is not armed when every expert is resident (#1595): header-only rule, no GPU
  add_executable(share_rules_test tests/prefill/share_rules_test.cpp)
  target_include_directories(share_rules_test PRIVATE include)
  add_test(NAME share_rules_test COMMAND share_rules_test)

  # Track 6A: low-VRAM (<= 13 GiB) consumer GPU rules (auto reserve, tiny-cache anti-thrash, Zipf pinning, auto L3_PF)
  add_executable(low_vram_rules_test src/core/low_vram_rules_test.cpp)
  target_include_directories(low_vram_rules_test PRIVATE include)
  add_test(NAME low_vram_rules_test COMMAND low_vram_rules_test)

  # the Turing (sm_75) kernel series is on by default, STRATA_SM75_PERF=0 turns it off (#7041, #7076): header-only rule
  add_executable(sm75_series_test src/core/sm75_series_test.cpp)
  target_include_directories(sm75_series_test PRIVATE include)
  add_test(NAME sm75_series_test COMMAND sm75_series_test)

  # the 4-row dot kernels of the native expert path follow the token count (STRATA_DOT_X4=1 / 0 force them; #6552, #7075): header-only rule
  add_executable(dot_x4_policy_test src/core/dot_x4_policy_test.cpp)
  target_include_directories(dot_x4_policy_test PRIVATE include)
  add_test(NAME dot_x4_policy_test COMMAND dot_x4_policy_test)

  # the serve watchdog's limits (STRATA_WATCHDOG_S / _IO_S) parse without undefined behaviour (#6861: negative seconds in the log)
  add_executable(watchdog_limits_test src/core/watchdog_limits_test.cpp)
  target_include_directories(watchdog_limits_test PRIVATE include)
  add_test(NAME watchdog_limits_test COMMAND watchdog_limits_test)

  # #4870 mid-coverage adaptive defaults (every 2 / 192 swaps / decay 0.92) are opt-in (STRATA_ADAPT_MID=1): header-only rule, no GPU
  add_executable(adapt_coverage_rules_test src/core/adapt_coverage_rules_test.cpp)
  target_include_directories(adapt_coverage_rules_test PRIVATE include)
  add_test(NAME adapt_coverage_rules_test COMMAND adapt_coverage_rules_test)

  # the chunk a prompt piece below the walk floor lends its buffers for (the staged layout, not the rounded chunk's streamed one): header-only rule, no GPU
  add_executable(loan_rules_test tests/prefill/loan_rules_test.cpp)
  target_include_directories(loan_rules_test PRIVATE include)
  add_test(NAME loan_rules_test COMMAND loan_rules_test)

  # how a long prompt segment is cut into chunks: equal chunks, ceil(tokens / chunk) of them, on one GPU in a build without MMQ (header-only rule, no GPU)
  add_executable(equal_cut_rule_test tests/prefill/equal_cut_rule_test.cpp)
  target_include_directories(equal_cut_rule_test PRIVATE include)
  add_test(NAME equal_cut_rule_test COMMAND equal_cut_rule_test)

  # which tail the serve auto chunk scan counts in a build without MMQ with the equal cut on (header-only rule, no GPU)
  add_executable(fit_out_rule_test tests/prefill/fit_out_rule_test.cpp)
  target_include_directories(fit_out_rule_test PRIVATE include)
  add_test(NAME fit_out_rule_test COMMAND fit_out_rule_test)

  # which work item (128 or 64 routed rows) the CUDA fused prompt kernels take, per card class (pick_ww): the pure rule, pinned at the two sides of every threshold for the
  # measured classes and compared with the previous rule for every class that must not change (header-only, no GPU)
  add_executable(fused_tile_rule_test tests/prefill/fused_tile_rule_test.cpp)
  target_include_directories(fused_tile_rule_test PRIVATE include)
  add_test(NAME fused_tile_rule_test COMMAND fused_tile_rule_test)

  # whether the staged walk (chunks below 1,024 tokens) takes the batched group entry: on by default in a CUDA build, opt-in in a HIP build, STRATA_PF_FUSED=1 / =0 both ways
  # (header-only, no GPU)
  add_executable(staged_group_rule_test tests/prefill/staged_group_rule_test.cpp)
  target_include_directories(staged_group_rule_test PRIVATE include)
  add_test(NAME staged_group_rule_test COMMAND staged_group_rule_test)

  # when a prompt layer's expert groups take our own int8 kernels (native_expert_i8): STRATA_EXPERT_I8 = 1 / 0 / unset, where unset means the HIP cards gfx1030 / 1031 / 1032 from
  # 256 entries per group and every other card keeps MMQ (header-only, no GPU)
  add_executable(i8_expert_rule_test tests/prefill/i8_expert_rule_test.cpp)
  target_include_directories(i8_expert_rule_test PRIVATE include)
  add_test(NAME i8_expert_rule_test COMMAND i8_expert_rule_test)
  # which kernels carry one Qwen3.6 layer's prompt experts (strata-q36): fused > int8 (switch set to 1) > MMQ > int8 > grouped, in a build with and without MMQ (header-only, no GPU)
  add_executable(q36_prompt_route_test tests/prefill/q36_prompt_route_test.cpp)
  target_include_directories(q36_prompt_route_test PRIVATE include)
  add_test(NAME q36_prompt_route_test COMMAND q36_prompt_route_test)
  # from which chunk size a prompt chunk takes the long-prompt path: 1,024, or the lower floor of a layer set that is fused-only on every layer on Windows gfx1151 (header-only, no GPU)
  add_executable(stream_floor_rule_test tests/prefill/stream_floor_rule_test.cpp)
  target_include_directories(stream_floor_rule_test PRIVATE include)
  add_test(NAME stream_floor_rule_test COMMAND stream_floor_rule_test)
  # which experts the layer-major prompt walk counts and streams: the model's, not the compiled shape's (a 256-expert Coder pack on the 512-expert build, #5104 #6018; header-only, no GPU)
  add_executable(lm_walk_rule_test tests/prefill/lm_walk_rule_test.cpp)
  target_include_directories(lm_walk_rule_test PRIVATE include)
  add_test(NAME lm_walk_rule_test COMMAND lm_walk_rule_test)

  # whether the staged walk's group entry also takes a layer with no MMQ tile that the fused kernels cover (research switch STRATA_PF_STAGED_FO=1, off by default; header-only, no GPU)
  add_executable(staged_fo_rule_test tests/prefill/staged_fo_rule_test.cpp)
  target_include_directories(staged_fo_rule_test PRIVATE include)
  add_test(NAME staged_fo_rule_test COMMAND staged_fo_rule_test)

  # whether a layer the CPU share took experts of keeps the staged fused entry and the int8 kernels for the GPU's own experts: yes in a build without MMQ, no in a build with MMQ (header-only, no GPU)
  add_executable(share_own_rule_test tests/prefill/share_own_rule_test.cpp)
  target_include_directories(share_own_rule_test PRIVATE include)
  add_test(NAME share_own_rule_test COMMAND share_own_rule_test)

  # the long-prompt floor of the plain pack by card class and share state: 1,536 tokens on a discrete CUDA card in a build without MMQ, the old answer elsewhere (header-only, no GPU)
  add_executable(plain_floor_rule_test tests/prefill/plain_floor_rule_test.cpp)
  target_include_directories(plain_floor_rule_test PRIVATE include)
  add_test(NAME plain_floor_rule_test COMMAND plain_floor_rule_test)

  # the start-up sentence of an engine built without llama.cpp's MMQ prompt kernels (layer counts per path; header-only, no GPU)
  add_executable(own_only_line_test tests/prefill/own_only_line_test.cpp)
  target_include_directories(own_only_line_test PRIVATE include)
  add_test(NAME own_only_line_test COMMAND own_only_line_test)

  # #6269: the start-up line for a STRATA_DENSE_MMQ that is set on in an engine without MMQ (header-only, no GPU)
  add_executable(dense_mmq_notice_test tests/prefill/dense_mmq_notice_test.cpp)
  target_include_directories(dense_mmq_notice_test PRIVATE include)
  add_test(NAME dense_mmq_notice_test COMMAND dense_mmq_notice_test)

  # the opt-in fused-kernel switches a build without MMQ turns on by default, per backend (header-only, no GPU)
  add_executable(own_only_switches_test tests/prefill/own_only_switches_test.cpp)
  target_include_directories(own_only_switches_test PRIVATE include)
  add_test(NAME own_only_switches_test COMMAND own_only_switches_test)

  # how many tokens the FP16 expert path's buffers (Xs, Hh) are sized for: the tail below the stream floor in a fused layout, the full chunk elsewhere (header-only, no GPU)
  add_executable(fp16_rows_rule_test tests/prefill/fp16_rows_rule_test.cpp)
  target_include_directories(fp16_rows_rule_test PRIVATE include)
  add_test(NAME fp16_rows_rule_test COMMAND fp16_rows_rule_test)

  # the expert-paths bench's per-expert blob change never touches a scale byte of the gate/up format's block (test-only header; no GPU, no ggml)
  add_executable(bench_blob_layout_test tests/prefill/bench_blob_layout_test.cpp)
  # with the quant layer (STRATA_NATIVE_EXPERTS, defined further down): the table's geometry against strata::quant::type_info too
  target_link_libraries(bench_blob_layout_test PRIVATE $<TARGET_NAME_IF_EXISTS:strata_quant>)
  target_compile_definitions(bench_blob_layout_test PRIVATE $<$<TARGET_EXISTS:strata_quant>:BBL_HAVE_QUANT=1>)
  add_test(NAME bench_blob_layout_test COMMAND bench_blob_layout_test)

  # STRATA_SWITCH_POINT (on by default for NVIDIA sm_86, one GPU): the floor from the card's share of non-resident experts, a cost estimate of the staged and the streamed walk (header-only, no GPU)
  add_executable(switch_point_rule_test tests/prefill/switch_point_rule_test.cpp)
  target_include_directories(switch_point_rule_test PRIVATE include)
  add_test(NAME switch_point_rule_test COMMAND switch_point_rule_test)

  # whether the CUDA fused prompt kernels take the Gyro trellis experts by default (STRATA_PF_FUSED_TQ unset: the sm_86 cards with 80+ SMs; =1 any card; =0 off): the pure
  # rule, pinned for every card class (header-only, no GPU)
  add_executable(fused_tq_default_test tests/prefill/fused_tq_default_test.cpp)
  target_include_directories(fused_tq_default_test PRIVATE include)
  add_test(NAME fused_tq_default_test COMMAND fused_tq_default_test)

  # whether a HIP device's fused prompt kernels take the Gyro trellis experts (gfx12 with STRATA_PF_FUSED_TQ=1; gfx1151 by STRATA_PF_TQ_G1151 and its Windows
  # default): the pure rule, pinned over every input (header-only, no GPU)
  add_executable(fused_tq_hip_test tests/prefill/fused_tq_hip_test.cpp)
  target_include_directories(fused_tq_hip_test PRIVATE include)
  add_test(NAME fused_tq_hip_test COMMAND fused_tq_hip_test)

  # GPUOS readiness-tier and row-count MMQ expert sorting (src/prefill/mmq_resident_sort.hpp): header-only, no GPU
  add_executable(mmq_resident_sort_test tests/prefill/mmq_resident_sort_test.cpp)
  target_include_directories(mmq_resident_sort_test PRIVATE include)
  add_test(NAME mmq_resident_sort_test COMMAND mmq_resident_sort_test)

  # STRATA_SELECT_TWO_PASS: the bound between the single-pass and 3xTF32 QSA block scores and the cut-off rule that
  # keeps the selection (header-only, no GPU)
  add_executable(qsa_two_pass_test tests/prefill/qsa_two_pass_test.cpp)
  target_include_directories(qsa_two_pass_test PRIVATE include)
  add_test(NAME qsa_two_pass_test COMMAND qsa_two_pass_test)
  # STRATA_SELECT_TWO_PASS: the request's parse and the line it prints once where the scorer cannot run (no GPU)
  add_executable(qsa_two_pass_status_test tests/prefill/qsa_two_pass_status_test.cpp)
  target_include_directories(qsa_two_pass_status_test PRIVATE include)
  add_test(NAME qsa_two_pass_status_test COMMAND qsa_two_pass_status_test
           "${CMAKE_CURRENT_BINARY_DIR}/qsa_two_pass_status_test.log")
           
  # STRATA_PREFILL_ROUTED_STREAM: the prompt stream's issuer walk and route gate, on a simulated link and consumer
  # (header-only, no GPU)
  add_executable(routed_stream_test tests/prefill/routed_stream_test.cpp)
  target_include_directories(routed_stream_test PRIVATE include)
  target_link_libraries(routed_stream_test PRIVATE Threads::Threads)
  add_test(NAME routed_stream_test COMMAND routed_stream_test)

  # PR #4006: STRATA_PREFILL_TIMING does not record a mark in the phase already running (header-only, no GPU)
  add_executable(timer_marks_test tests/prefill/timer_marks_test.cpp)
  target_include_directories(timer_marks_test PRIVATE include)
  add_test(NAME timer_marks_test COMMAND timer_marks_test)

  # PR #5108: the MMQ row table's over-read margin follows the backend tile bound; every fixup read stays inside (header-only, no GPU)
  add_executable(mmq_ids_margin_test tests/prefill/mmq_ids_margin_test.cpp)
  target_include_directories(mmq_ids_margin_test PRIVATE include)
  add_test(NAME mmq_ids_margin_test COMMAND mmq_ids_margin_test)

  # few-row experts on the FP16 prompt path: the research switch and the rule (header-only, no GPU)
  add_executable(fewrows_rule_test tests/prefill/fewrows_rule_test.cpp)
  target_include_directories(fewrows_rule_test PRIVATE include)
  add_test(NAME fewrows_rule_test COMMAND fewrows_rule_test)

  # Tesla P100: when the prompt experts take the FP16 path by default instead of MMQ (header-only, no GPU)
  add_executable(gp100_prompt_default_test tests/prefill/gp100_prompt_default_test.cpp)
  target_include_directories(gp100_prompt_default_test PRIVATE include)
  add_test(NAME gp100_prompt_default_test COMMAND gp100_prompt_default_test)

  # PR #4844: the adaptive tier's copy-in range across serial, pipelined and drained rounds (header-only, no GPU)
  add_executable(adaptive_range_test tests/program/adaptive_range_test.cpp)
  target_include_directories(adaptive_range_test PRIVATE include)
  add_test(NAME adaptive_range_test COMMAND adaptive_range_test)

  # P0.1 (lite): STRATA_MANIFEST, the machine-readable record of the selected paths, tensor formats, engine and budgets (header-only, no GPU)
  add_executable(run_manifest_test tests/core/run_manifest_test.cpp)
  target_include_directories(run_manifest_test PRIVATE include)
  add_test(NAME run_manifest_test COMMAND run_manifest_test)

  # the Windows HIP auto prefill chunk cap (#1630) and the commit-limit verdict (#1607): header-only, no GPU
  add_executable(host_limits_test tests/platform/host_limits_test.cpp)
  target_include_directories(host_limits_test PRIVATE include)
  add_test(NAME host_limits_test COMMAND host_limits_test)

  # the opt-out from the kernel's automatic NUMA balancing (KFD userptr queue evictions, #4866): header-only, no GPU
  add_executable(numa_balancing_test tests/platform/numa_balancing_test.cpp)
  target_include_directories(numa_balancing_test PRIVATE include)
  add_test(NAME numa_balancing_test COMMAND numa_balancing_test)

  # #4431: a per-card answer (the arch of each stage of a mixed gfx11 + gfx12 split) is asked once per card (header-only, no GPU); --legacy is the process-wide form and must fail
  add_executable(per_device_flag_test tests/core/per_device_flag_test.cpp)
  target_include_directories(per_device_flag_test PRIVATE include)
  add_test(NAME per_device_flag_test COMMAND per_device_flag_test)
  add_test(NAME per_device_flag_test_legacy COMMAND per_device_flag_test --legacy)
  set_tests_properties(per_device_flag_test_legacy PROPERTIES WILL_FAIL TRUE)

  # #5672, #5738: --adapt-async 1 and STRATA_ADAPT_OVERLAP=1 are refused on Windows HIP unless STRATA_WIN_HIP_RISKY=1 (the decision and the two lines; header-only, no GPU)
  add_executable(win_hip_risky_test tests/core/win_hip_risky_test.cpp)
  target_include_directories(win_hip_risky_test PRIVATE include)
  add_test(NAME win_hip_risky_test COMMAND win_hip_risky_test)
  # #4733: an engine started at Low I/O priority goes back to Normal (Windows; else skips)
  add_executable(io_priority_test tests/platform/io_priority_test.cpp src/platform/io_priority.cpp)
  target_include_directories(io_priority_test PRIVATE include)
  add_test(NAME io_priority_test COMMAND io_priority_test)
  set_tests_properties(io_priority_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# ---- strata_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(strata_plan INTERFACE)
target_include_directories(strata_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_plan INTERFACE strata_warnings)

add_executable(strata-plan src/plan/plan_main.cpp)
target_link_libraries(strata-plan PRIVATE strata_plan)

# ---- strata_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
strata_gpu_engine()

# Two processes, each still built with its own existing GPU backend.
option(STRATA_MIXED_SPLIT "Build the experimental Linux CUDA/HIP inter-process layer split" OFF)
if(STRATA_MIXED_SPLIT)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT TARGET strata_engine OR STRATA_HIP_GFX906
      OR NOT (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) OR NOT STRATA_GEOMETRY STREQUAL "q4_lite")
    message(FATAL_ERROR "STRATA_MIXED_SPLIT requires Linux, q4_lite and one native CUDA or HIP engine")
  endif()
  add_subdirectory(mixed_split)
  target_compile_definitions(strata_engine PUBLIC STRATA_MIXED_SPLIT=1)
  target_compile_definitions(strata_prefill PUBLIC STRATA_MIXED_SPLIT=1)
  target_link_libraries(strata_engine PUBLIC strata_mixed_split)
  target_link_libraries(strata_prefill PUBLIC strata_mixed_split)
  # A mixed pair must agree on the execution seam, not just the socket
  # protocol. These source hashes are backend-independent.
  set(_mixed_seam_files
    src/program/generate.cpp src/core/verify.cpp src/core/verify_runtime.inl
    include/strata/core/mixed_verify_front.hpp include/strata/core/verify.hpp
    src/prefill/prefill.cpp src/prefill/prefill_run.inl src/prefill/prefill_run_chunk_setup.inl
    src/prefill/prefill_run_handoff.inl include/strata/prefill/prefill.hpp
    mixed_split/src/front_link.cpp mixed_split/src/worker_process.cpp mixed_split/include/strata/mixed_split/front_handoff.hpp
    mixed_split/include/strata/mixed_split/front_link.hpp mixed_split/include/strata/mixed_split/front_session.hpp)
  set(_mixed_source_id "")
  foreach(_mixed_file IN LISTS _mixed_seam_files)
    set(_mixed_path "${CMAKE_CURRENT_SOURCE_DIR}/${_mixed_file}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_mixed_path}")
    file(SHA256 "${_mixed_path}" _mixed_file_hash)
    string(APPEND _mixed_source_id "${_mixed_file_hash};")
  endforeach()
  string(SHA256 _mixed_source_digest "${_mixed_source_id}")
  target_compile_definitions(strata PRIVATE STRATA_MIXED_PORT_ABI_SHA="${_mixed_source_digest}")
  if(STRATA_BUILD_TESTS)
    add_executable(mixed_verify_front_test tests/core/mixed_verify_front_test.cpp)
    target_include_directories(mixed_verify_front_test PRIVATE include)
    add_test(NAME mixed_verify_front_test COMMAND mixed_verify_front_test)
  endif()
endif()

strata_cpu_kernels()

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from the tree vendored in
# third_party/strata-ggml (frozen at the llama.cpp commit in third_party/ggml/VERSION.txt, see its UPSTREAM.md): no download.
# -DSTRATA_GGML_DIR=<llama.cpp checkout> still builds from that checkout instead (an override kept for two releases).
strata_ggml_resolve("${CMAKE_CURRENT_SOURCE_DIR}")
if(STRATA_NATIVE_EXPERTS)
  enable_language(C)
  # ggml-base / ggml-cpu only where something links them: the tests (ggml as the oracle) and the ggml-cpu pool (STRATA_OWN_CPU_QUANT=OFF).
  # A release engine (tests off, Strata's own pool) configures, builds and links no ggml; the ggml tools below exist only with it.
  if(STRATA_BUILD_TESTS OR NOT STRATA_OWN_CPU_QUANT)
    strata_ggml_configure_root()
  else()
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)   # (what strata_ggml_configure_root sets for the whole project)
    message(STATUS "Strata: no ggml in this build (own CPU pool, no MMQ, tests off)")
  endif()
  strata_cpu_native_experts()
  strata_quant_layer()
  if(STRATA_ENABLE_CUDA)
    strata_cuda_pf_own()   # Strata's own prompt kernels
  elseif(STRATA_ENABLE_HIP)
    strata_hip_pf_own()
  endif()
  if(STRATA_ENABLE_CUDA)
    strata_cuda_prompt_tests()
  elseif(STRATA_ENABLE_HIP AND TARGET ggml-base)   # (these test programs read ggml's headers and link ggml-base as their oracle)
    strata_hip_prompt_tests()
  endif()
  if(STRATA_ENABLE_HIP AND TARGET ggml-base)
    # Optional real-model diagnostic: pass the GGUF shard containing the native PLE key.
    add_executable(hip_ple_iq4 tests/hip/ple_iq4.cpp)
    target_link_libraries(hip_ple_iq4 PRIVATE strata_kernels strata_hip_runtime ggml-base)
  endif()
  if(TARGET ggml-cpu)   # (the programs against ggml, to the matching endif: only in a build that has ggml)
  # the NVFP4 AVX-512 and AVX2 rows vs ggml-cpu's vec_dot, and their speed (CPU only; optional arg: a pack's experts.bin)
  add_executable(nvfp4_avx512_parity src/kernels/cpu/nvfp4_avx512_parity.cpp)
  target_link_libraries(nvfp4_avx512_parity PRIVATE strata_kernels_cpu)
  if(STRATA_ISA_FLOOR)   # ggml-cpu without AVX2 / FMA: its dot is not the AVX2 one, so no bit-equality check (cmake/backends/cpu.cmake)
    target_compile_definitions(nvfp4_avx512_parity PRIVATE STRATA_TEST_GGML_WITHOUT_AVX2=1)
  endif()
  add_test(NAME nvfp4_cpu_parity COMMAND nvfp4_avx512_parity)   # random blocks; the AVX2 rows bit-equal to ggml's
  set_tests_properties(nvfp4_cpu_parity PROPERTIES TIMEOUT 120)
  if(STRATA_ENABLE_CUDA)   # the NVFP4 decode kernels vs ggml's reference
    add_executable(nvfp4_expert_gpu_parity src/kernels/nvfp4_expert_gpu_parity.cpp)
    target_link_libraries(nvfp4_expert_gpu_parity PRIVATE strata_kernels ggml-base CUDA::cudart)
  endif()
  endif()   # TARGET ggml-cpu
  if(STRATA_ENABLE_CUDA)
    # the decode experts' weight bandwidth on random blobs of a format pair, and an output hash (bit-for-bit checks)
    add_executable(nvfp4_decode_bench src/kernels/nvfp4_decode_bench.cpp)
    target_link_libraries(nvfp4_decode_bench PRIVATE strata_kernels CUDA::cudart)
  endif()
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    if(TARGET ggml-cpu)   # (both read ggml's headers and run ggml-cpu as the reference)
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_strata_gpu_include_directories})
    # strata_engine: the --load-check mode runs the engine's start-up checks (NativeDense, check_experts_gguf)
    target_link_libraries(native_expert_parity PRIVATE strata_engine strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})
    add_executable(native_expert_bench src/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})
    endif()
    if(STRATA_GFX1101_NIBBLE_MIRROR AND STRATA_BUILD_TESTS)
      add_executable(swift_nibble_mirror_test tests/core/swift_nibble_mirror_test.cpp)
      target_include_directories(swift_nibble_mirror_test PRIVATE include)
      add_test(NAME swift_nibble_mirror_test COMMAND swift_nibble_mirror_test)
    endif()
    if(STRATA_ENABLE_HIP AND STRATA_GFX1101_NIBBLE_PARITY)
      if(NOT TARGET ggml-base OR NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1101")
        message(FATAL_ERROR "STRATA_GFX1101_NIBBLE_PARITY requires STRATA_BUILD_TESTS=ON and CMAKE_HIP_ARCHITECTURES=gfx1101")
      endif()
      # Build an isolated copy, not a definition on strata_kernels: the real
      # HIP engine still refuses converted slots on a partially resident pack.
      add_executable(iq_nibble_parity src/kernels/iq_nibble_parity.cpp src/kernels/cuda/iq_kernels.cu
                     src/kernels/hip/hip_unsloth_wmma.cu src/kernels/hip/hip_unsloth_dp4a.cu)
      target_compile_definitions(iq_nibble_parity PRIVATE STRATA_HIP_NIBBLE_PARITY=1)
      target_include_directories(iq_nibble_parity PRIVATE ${_strata_gpu_include_directories} third_party/ggml)
      target_link_libraries(iq_nibble_parity PRIVATE strata_kernels_cpu strata_artifact ggml-base ${_strata_gpu_runtime_target})
    elseif(STRATA_ENABLE_CUDA AND STRATA_EXPERIMENTAL_SM60 AND TARGET ggml-base)
      # STRATA_EXPERT_NIBBLE (include/strata/core/expert_nibble.hpp): the 4-bit gate/up expert slots against the
      # production kernels and the GGUF blobs, bit for bit, on a real model's layers (needs a GP100); --header: the
      # contract's host half, no GPU
      add_executable(iq_nibble_parity src/kernels/iq_nibble_parity.cpp)
      target_include_directories(iq_nibble_parity PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(iq_nibble_parity PRIVATE strata_kernels strata_kernels_cpu strata_artifact ggml-base ${_strata_gpu_runtime_target})
    endif()
    if(TARGET iq_nibble_parity)
      if(STRATA_BUILD_TESTS)
        add_test(NAME iq_nibble_parity_header COMMAND iq_nibble_parity --header)
        # the synthetic experts of every gate/up x down format pair, no model (skips with 77 on an unsupported card)
        add_test(NAME iq_nibble_parity_synthetic COMMAND iq_nibble_parity --synthetic-only)
        set_tests_properties(iq_nibble_parity_synthetic PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
      endif()
    endif()
    # MODEL-UPDATE: the dense Q8_0 GEMVs at the engine's shapes against the memory bandwidth (a benchmark, no test)
    add_executable(q8_gemv_bench src/kernels/q8_gemv_bench.cpp)
    target_include_directories(q8_gemv_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q8_gemv_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    # EXPDEC (docs/EXPERTDEC.md): the grouped experts' default kernels against STRATA_EXPDEC=1 at T = 1..4, bit for bit
    # and in microseconds, on synthetic blobs read cold from DRAM
    add_executable(expdec_bench EXCLUDE_FROM_ALL src/kernels/expdec_bench.cpp)
    target_include_directories(expdec_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(expdec_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
      # Unsloth UD-Q4_K_XL's three expert pairs (and Q8_0 alone, its embedding) on synthetic ggml-quantized weights
      # at 2560/640: GPU and CPU experts against the float reference, GPU dequantizers against to_float.
      # q4_K/q5_0 and q5_0/q8_0: a plain llama-quantize "_M" tier GGUF (not Unsloth's dynamic method) commonly
      # puts Q5_0 on down-projections (sometimes gate/up too) where this model's native_experts.txt had no GPU
      # kernel for it before; q5_0/q5_0 (both roles Q5_0) is left out of this list since stacking the same
      # lower-precision format on both roles pushes the GPU path over this test's 3% threshold (quantization
      # noise, not a kernel bug -- see the PR).
      # q4_0/q4_0 and q4_0/q4_1: a plain llama-quantize Q4_0 file (bartowski's Qwen3.8-Flash-Next-Q4_0: gate/up Q4_0,
      # down Q4_0 on 42 layers and Q4_1 on 6)
      # q6_K/q8_0: Unsloth UD-Q6_K_XL gate/up Q6_K with Q8_0 down (docs/UNSLOTH_Q6.md). Layer 2 is q8_0/q8_0, already listed.
      set(_strata_parity_pairs q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q4_0/q4_0 q4_0/q4_1)
      if(STRATA_Q6K_EXPERTS)
        list(APPEND _strata_parity_pairs q6_K/q8_0)
      else()   # a pair without GPU kernels (Q6_K gate/up) is refused by native_expert_supported, not run
        add_test(NAME native_expert_parity_refuses_q6_K COMMAND native_expert_parity --synthetic q6_K/q8_0)
        set_tests_properties(native_expert_parity_refuses_q6_K PROPERTIES WILL_FAIL TRUE)
      endif()
      foreach(_pair ${_strata_parity_pairs})
        string(REPLACE "/" "_" _name "${_pair}")
        add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
        set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
      endforeach()
      add_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
      # Unsloth v3.1 Qwen3.8-Flash-Next sets (UD-IQ1_M .. UD-IQ4_XS, round 0214): every gate/up x down pair their layers use,
      # at the real shapes (hidden 2560, FF 640): gate/up IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ4_XS (+ IQ1_M, the GSQ-RCO packs'),
      # down Q2_0 IQ4_NL Q5_0 Q8_0.  Q5_0 down (UD-IQ4_XS 33 layers, UD-Q3_K_XL 20) had no test on this model before.
      foreach(_gu iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq4_xs)
        foreach(_dn q2_0 iq4_nl q5_0 q8_0)
          add_test(NAME native_expert_parity_v31_${_gu}_${_dn} COMMAND native_expert_parity --synthetic ${_gu}/${_dn})
          set_tests_properties(native_expert_parity_v31_${_gu}_${_dn} PROPERTIES TIMEOUT 180)
        endforeach()
      endforeach()
      # the dense projections (Q5_0, Q6_K, Q5_K, Q4_K, Q8_0, IQ4_XS, IQ4_NL ...): decode MMVQ and the prompt's dequantizers
      add_executable(native_dense_parity src/kernels/native_dense_parity.cpp)
      target_include_directories(native_dense_parity PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(native_dense_parity PRIVATE strata_kernels ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME native_dense_parity COMMAND native_dense_parity)
      add_test(NAME native_dense_q4_1_parity COMMAND native_dense_parity --only=Q4_1)
      add_test(NAME native_dense_q2_k_parity COMMAND native_dense_parity --only=Q2_K)
      set_tests_properties(native_dense_q2_k_parity PROPERTIES ENVIRONMENT "STRATA_DENSE_Q2_K=1" SKIP_RETURN_CODE 77 TIMEOUT 180)
      add_test(NAME native_dense_bad_selector COMMAND native_dense_parity --only=DOES_NOT_EXIST)
      set_tests_properties(native_dense_bad_selector PROPERTIES WILL_FAIL TRUE)
      # Model-free rejection cases execute before probing for a physical GPU.
      add_test(NAME native_dense_bad_shape COMMAND native_dense_parity --only=Q4_1 --shape=33x128)
      add_test(NAME native_dense_bad_shape_block COMMAND native_dense_parity --only=Q2_K --shape=640x128)
      add_test(NAME native_dense_bad_shape_budget COMMAND native_dense_parity --only=Q4_1 --shape=8192x8192)
      add_test(NAME native_dense_duplicate_shape COMMAND native_dense_parity --only=Q4_1 --shape=1024x128 --shape=1024x128)
      add_test(NAME native_dense_shape_without_format COMMAND native_dense_parity --shape=1024x128)
      set_tests_properties(native_dense_bad_shape native_dense_bad_shape_block native_dense_bad_shape_budget
        native_dense_duplicate_shape native_dense_shape_without_format PROPERTIES WILL_FAIL TRUE)

      set_tests_properties(native_dense_q4_1_parity PROPERTIES ENVIRONMENT "STRATA_DENSE_Q4_1=1" SKIP_RETURN_CODE 77 TIMEOUT 180)
      set_tests_properties(native_dense_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      # APR: the trellis expert types and the Hadamard activation rotation, when ggml comes from the agention fork
      # (the only tree with these types; marked by its ggml-cuda/tq.cuh)
      if(STRATA_GGML_DIR AND EXISTS "${STRATA_GGML_DIR}/ggml/src/ggml-cuda/tq.cuh")
        set(_strata_tq_pairs tqk6/tqk7 tq2_t/tq2_t)
        if(EXISTS "${STRATA_GGML_DIR}/ggml/src/ggml-cuda/template-instances/mmq-instance-tqp5.cu")   # Gyro-L's pair trellis
          list(APPEND _strata_tq_pairs tqp5/tqp5 tqp6/tqp6 tqp7/tqp7)
        endif()
        foreach(_pair ${_strata_tq_pairs})
          string(REPLACE "/" "_" _name "${_pair}")
          add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
          add_test(NAME native_expert_parity_hadamard_${_name} COMMAND native_expert_parity --synthetic-hadamard ${_pair})
          set_tests_properties(native_expert_parity_${_name} native_expert_parity_hadamard_${_name} PROPERTIES TIMEOUT 300)
        endforeach()
      endif()
      # #290: the BF16 token embedding (--embd-gguf) gathered and dequantized bit for bit
      add_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
    endif()
  endif()
  # Round 0214 (the new Unsloth Qwen3.8-Flash-Next quants UD-IQ1_M .. UD-IQ4_XS), CUDA and HIP: every expert type pair the
  # sets use at 2560/640 (GPU decode kernels, the CPU pool and the prompt path's dequantizers against ggml), and the dense
  # tensor types (Q5_0, Q6_K, the K-quants, IQ4_NL, IQ4_XS, Q2_0) through native_mmvq.
  if(STRATA_BUILD_TESTS AND (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP))
    if(TARGET native_expert_parity)
      set(_strata_new_gu iq1_m iq2_xxs iq2_xs iq2_s q2_0 iq3_xxs iq4_xs)
      set(_strata_new_dn q2_0 iq4_nl q5_0 q8_0)
      foreach(_g ${_strata_new_gu})
        foreach(_d ${_strata_new_dn})
          add_test(NAME native_expert_parity_new_${_g}_${_d} COMMAND native_expert_parity --synthetic ${_g}/${_d})
          set_tests_properties(native_expert_parity_new_${_g}_${_d} PROPERTIES TIMEOUT 300)
        endforeach()
      endforeach()
    endif()
    if(STRATA_ENABLE_HIP)
      add_executable(hip_swift_resident tests/hip/swift_resident.cpp)
      target_include_directories(hip_swift_resident PRIVATE include)
      target_link_libraries(hip_swift_resident PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_swift_resident COMMAND hip_swift_resident)
      set_tests_properties(hip_swift_resident PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
      add_executable(hip_swift_mall_cold tests/hip/swift_mall_cold.cpp)
      target_include_directories(hip_swift_mall_cold PRIVATE include)
      target_link_libraries(hip_swift_mall_cold PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_swift_mall_cold COMMAND hip_swift_mall_cold)
      set_tests_properties(hip_swift_mall_cold PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
      if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(hip_fetch_rebase tests/hip/fetch_rebase.cpp)
        target_include_directories(hip_fetch_rebase PRIVATE include)
        target_link_libraries(hip_fetch_rebase PRIVATE strata_kernels strata_kernels_cpu strata_hip_runtime)
        add_test(NAME hip_fetch_rebase COMMAND hip_fetch_rebase)
        set_tests_properties(hip_fetch_rebase PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
      endif()
      add_executable(hip_swift_mid_topk tests/hip/swift_mid_topk.cpp)
      target_include_directories(hip_swift_mid_topk PRIVATE include)
      target_link_libraries(hip_swift_mid_topk PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_swift_mid_topk COMMAND hip_swift_mid_topk)
      set_tests_properties(hip_swift_mid_topk PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
    add_executable(native_dense_types_parity src/kernels/native_dense_types_parity.cpp)
    target_include_directories(native_dense_types_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(native_dense_types_parity PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
    add_test(NAME native_dense_types_parity COMMAND native_dense_types_parity)
    set_tests_properties(native_dense_types_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # #296's real-weight checks (OrcaRouter Q4_K_S files; docs/ORCA_Q4_K_S.md) - test programs, not part of a release
  if((STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND STRATA_BUILD_TESTS)
    add_executable(ple_q5_parity src/kernels/ple_q5_parity.cpp)
    target_link_libraries(ple_q5_parity PRIVATE strata_kernels strata_artifact ggml-base ${_strata_gpu_runtime_target})
    add_executable(q5_projection_parity src/kernels/q5_projection_parity.cpp)
    target_include_directories(q5_projection_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q5_projection_parity PRIVATE strata_kernels strata_artifact ggml-base ${_strata_gpu_runtime_target})
    # #291: the FP8 PLE table (tools/ple_fp8_pack.py) through PleTable vs the checkpoint's own values
    add_executable(ple_fp8_parity src/kernels/ple_fp8_parity.cpp)
    target_link_libraries(ple_fp8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
elseif(STRATA_BUILD_TESTS)
  # without the native experts (the cpu-check preset) there is no ggml, but the quant layer needs none: its own tests (quant_selftest,
  # nvfp4_decode_model_test) are built and run here too; the ggml oracle tests (quant_parity and the benches against ggml-cpu) stay native-only
  set(STRATA_QUANT_NO_GGML ON)
  strata_quant_layer()
endif()

if(STRATA_ENABLE_CUDA AND STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/hit_cpu_order_parity.cu")
  add_executable(hit_cpu_order_parity bench/micro/hit_cpu_order_parity.cu)
  target_link_libraries(hit_cpu_order_parity PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
endif()

strata_cpu_tests()

# CUDA release kernels must not spill or keep a per-thread array in local memory: every access there is a round trip
# to device memory in the hottest loops the engine has, and nothing on the build machine says so without -Xptxas -v
# or a GPU.  tools/check_cuda_spills.py reads the resource usage the compiler wrote into the kernel libraries
# (cuobjdump: STACK and LOCAL per entry function and per sm_) and fails on any kernel outside its ALLOWED table, which
# carries the measured allowance of the kernels that hold such an array on purpose.  CUDA only: HIP has no cuobjdump.
strata_cuda_spill_guard()

if(STRATA_BUILD_TESTS)
  enable_testing()
  # PR #18 (Waves K-P) & PR #19 (10-Lane Full-Engine Overhaul) C++17 CTest suite.
  # Guarded per-file with EXISTS so CMake configures cleanly regardless of lane commit order.
  find_package(Threads REQUIRED)
  foreach(_strata_pr_test IN ITEMS
    # PR #18 (Waves K-P)
    pr18_pkg_k1_k2_kld_speed_test
    wave_l_pkg_l1_l2_test
    wave_m_pkg_m1_m2_test
    wave_n_pkg_n2_runtime_hooks_test
    wave_o_pkg_o1_o3_test
    wave_o_pkg_o2_remoe_test
    wave_p_pr18_umbrella_test
    # PR #19 (10-Lane Full-Engine Overhaul)
    pr19_lane01_hip_gfx1101_test
    pr19_lane02_kv_1m_test
    pr19_lane03_quant_kld_test
    pr19_lane04_moe_dense_test
    pr19_lane05_zen5_cpu_test
    pr19_lane06_spec_dflash2_test
    pr19_lane07_vram_startup_test
    pr19_lane10_full_engine_integration_test
    # Breakthrough Phase B/C/E/F (tests/)
    rx7800xt_breakthrough_phase_bc_test
    rx7800xt_phase_ef_test
  )
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${_strata_pr_test}.cpp")
      add_executable(${_strata_pr_test} "tests/${_strata_pr_test}.cpp")
      target_include_directories(${_strata_pr_test} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/core"
      )
      target_compile_features(${_strata_pr_test} PRIVATE cxx_std_17)
      set_target_properties(${_strata_pr_test} PROPERTIES CXX_EXTENSIONS OFF)
      target_compile_definitions(${_strata_pr_test} PRIVATE
        $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
      )
      target_compile_options(${_strata_pr_test} PRIVATE
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4;/utf-8;/permissive->"
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang>,$<BOOL:${MSVC}>>:/W4;/utf-8>"
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Wall;-Wextra>"
      )
      if(STRATA_WERROR)
        target_compile_options(${_strata_pr_test} PRIVATE
          $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/WX>
          $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Werror>
        )
      endif()
      target_link_libraries(${_strata_pr_test} PRIVATE Threads::Threads)
      add_test(NAME ${_strata_pr_test} COMMAND ${_strata_pr_test} WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")
    endif()
  endforeach()
  # R47 Stream A: RX 7800 XT (gfx1101) HIP opt-in wiring + ScriptGuard smoke test (C++20, no GPU)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/rx7800xt_hip_optin_wiring_test.cpp" AND NOT TARGET rx7800xt_hip_optin_wiring_test)
    add_executable(rx7800xt_hip_optin_wiring_test "tests/rx7800xt_hip_optin_wiring_test.cpp")
    target_include_directories(rx7800xt_hip_optin_wiring_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
    target_compile_features(rx7800xt_hip_optin_wiring_test PRIVATE cxx_std_20)
    set_target_properties(rx7800xt_hip_optin_wiring_test PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_definitions(rx7800xt_hip_optin_wiring_test PRIVATE
      $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
    )
    target_compile_options(rx7800xt_hip_optin_wiring_test PRIVATE
      "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4;/utf-8;/permissive->"
      "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang>,$<BOOL:${MSVC}>>:/W4;/utf-8>"
      "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Wall;-Wextra>"
    )
    if(STRATA_WERROR)
      target_compile_options(rx7800xt_hip_optin_wiring_test PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/WX>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Werror>
      )
    endif()
    add_test(NAME rx7800xt_hip_optin_wiring_test COMMAND rx7800xt_hip_optin_wiring_test WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")
  endif()
  # Breakthrough Phase B/C/E/F & Waves O-Y host C++17 tests in tests/core/
  set(_strata_wave_core_tests
    qsa_photon_residual_test
    qsa_indexer_int8_test
    qsa_host_kv_offload_test
    qsa_photon_hip_wave32_test
    wddm_anti_sawtooth_test
    wave_vw_regression_test
    wave_y_q4lite_wave32_test
    wave_aa_breakthrough_test
  )
  if(UNIX AND NOT APPLE)
    list(APPEND _strata_wave_core_tests linux_mem_tune_test)
  endif()
  foreach(_strata_core_test IN LISTS _strata_wave_core_tests)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/${_strata_core_test}.cpp" AND NOT TARGET ${_strata_core_test})
      add_executable(${_strata_core_test} "tests/core/${_strata_core_test}.cpp")
      target_include_directories(${_strata_core_test} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/core"
      )
      target_compile_features(${_strata_core_test} PRIVATE cxx_std_17)
      set_target_properties(${_strata_core_test} PROPERTIES CXX_EXTENSIONS OFF)
      target_compile_definitions(${_strata_core_test} PRIVATE
        $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
      )
      target_compile_options(${_strata_core_test} PRIVATE
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4;/utf-8;/permissive->"
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang>,$<BOOL:${MSVC}>>:/W4;/utf-8>"
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Wall;-Wextra>"
      )
      if(STRATA_WERROR)
        target_compile_options(${_strata_core_test} PRIVATE
          $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/WX>
          $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Werror>
        )
      endif()
      target_link_libraries(${_strata_core_test} PRIVATE Threads::Threads)
      add_test(NAME ${_strata_core_test} COMMAND ${_strata_core_test})
    endif()
  endforeach()
  # CPU-only C++17 strata-mix multi-LoRA unit tests (repo-root tests/)
  include(cmake/EnableTestAssertions.cmake)
  foreach(_strata_mix_lora_test IN ITEMS
    test_mix_multi_lora
    test_mix_lora_edge_cases
    test_mix_lora_q8_inspect
  )
    if(EXISTS "${CMAKE_SOURCE_DIR}/../tests/${_strata_mix_lora_test}.cpp" AND NOT TARGET ${_strata_mix_lora_test})
      add_executable(${_strata_mix_lora_test} "${CMAKE_SOURCE_DIR}/../tests/${_strata_mix_lora_test}.cpp")
      _strata_hardware_free_enable_assertions(${_strata_mix_lora_test})
      target_include_directories(${_strata_mix_lora_test} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/mix"
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
      )
      target_compile_features(${_strata_mix_lora_test} PRIVATE cxx_std_17)
      set_target_properties(${_strata_mix_lora_test} PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
      )
      target_compile_definitions(${_strata_mix_lora_test} PRIVATE
        $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
      )
      target_compile_options(${_strata_mix_lora_test} PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4;/utf-8;/permissive->
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang>,$<BOOL:${MSVC}>>:/W4;/utf-8>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Wall;-Wextra>
      )
      if(STRATA_WERROR)
        target_compile_options(${_strata_mix_lora_test} PRIVATE
          $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/WX>
          $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Werror>
        )
      endif()
      add_test(NAME ${_strata_mix_lora_test} COMMAND ${_strata_mix_lora_test} WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")
    endif()
  endforeach()
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
  endif()
endif()

option(STRATA_BUILD_HARDWARE_FREE_TESTS "Build hardware-free C++17 unit tests" OFF)
if(STRATA_BUILD_HARDWARE_FREE_TESTS)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/HardwareFreeTests.cmake)
endif()

# ---- HIP gfx906: every CUDA source of the tree is compiled as HIP ----
strata_hip_gfx906_sources()

# ---- strata-split: the opt-in engine that splits every layer across 2-4 cards (src/split, from sFNX, MIT, John Fink) ----
# OFF by default, Linux + CUDA or HIP only, no other target depends on it; see src/split/CMakeLists.txt and docs/SPLIT_ENGINE.md.
option(STRATA_BUILD_SPLIT "Build strata-split: sFNX's split-every-layer engine, host-memory exchange (Linux, CUDA or HIP gfx1201, 2-4 cards)" OFF)
if(STRATA_BUILD_SPLIT)
  add_subdirectory(src/split)
endif()

# ---- strata-inkling: standalone Inkling-2-Mini (.strata v1.1) shape-engine binary (CMake component `inkling2`) ----
option(STRATA_BUILD_INKLING "Build strata-inkling: Inkling-2-Mini (.strata v1.1) looped MoE engine (alias of STRATA_BUILD_INKLING2)" ON)
option(STRATA_BUILD_INKLING2 "Build strata-inkling: Inkling-2-Mini (.strata v1.1) looped MoE engine + Vision + 1..64 continuous batching" ON)
if((STRATA_BUILD_INKLING AND STRATA_BUILD_INKLING2) AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/inkling2/CMakeLists.txt")
  add_subdirectory(src/inkling2)
endif()

# ---- strata-glimmer: opt-in Muse Glimmer 1.5 30B standalone binary & test suite ----
option(STRATA_BUILD_GLIMMER "Build strata-glimmer: Muse Glimmer 1.5 30B engine (src/glimmer)" OFF)
if(STRATA_BUILD_GLIMMER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/glimmer/CMakeLists.txt")
  add_subdirectory(src/glimmer)
endif()

# ---- strata-glimmer-kfd: Pure C++23 Linux RX 7800 XT (gfx1101) Native KFD/PM4/SDMA Runtime ----
# Bypasses libamdhip64.so (HIP Runtime) and libhsa-runtime64.so (ROCr Runtime) completely.
option(STRATA_BUILD_GLIMMER_KFD "Build pure C++23 native KFD/PM4/SDMA runtime for RX 7800 XT (zero HIP/ROCr)" ON)
if(STRATA_BUILD_GLIMMER_KFD AND UNIX AND NOT APPLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/kfd_native/CMakeLists.txt")
  add_subdirectory(src/kfd_native)
endif()

option(STRATA_BUILD_NEMOCHONK "Opt-in: build NemoChonk engine (src/nemochonk)" OFF)
if(STRATA_BUILD_NEMOCHONK AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/nemochonk/CMakeLists.txt")
  add_subdirectory(src/nemochonk)
endif()

option(STRATA_BUILD_PLAMO3 "Opt-in: build PLaMo-3 engine (src/plamo3)" OFF)
if(STRATA_BUILD_PLAMO3 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/plamo3/CMakeLists.txt")
  add_subdirectory(src/plamo3)
endif()

# What this configure registered, so a missing capability is a stated skip (tools/check prints this line too).
if(STRATA_BUILD_TESTS)
  set(_strata_test_kinds "cpu")
  if(STRATA_ENABLE_CUDA)
    string(APPEND _strata_test_kinds ", cuda")
  elseif(STRATA_ENABLE_HIP)
    string(APPEND _strata_test_kinds ", hip")
  else()
    string(APPEND _strata_test_kinds " (gpu tests not registered: neither STRATA_ENABLE_CUDA nor STRATA_ENABLE_HIP is on)")
  endif()
  if(NOT STRATA_NATIVE_EXPERTS)
    string(APPEND _strata_test_kinds " (native-expert tests not registered: STRATA_NATIVE_EXPERTS=OFF)")
  endif()
  message(STATUS "strata tests: ON - ${_strata_test_kinds}")
else()
  message(STATUS "strata tests: OFF (STRATA_BUILD_TESTS=OFF)")
endif()
