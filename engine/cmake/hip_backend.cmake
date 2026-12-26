# Opt-in HIP configuration. Strata's CUDA-shaped kernels target wave32 RDNA2 / RDNA3 / RDNA4 (64 KiB LDS per
# workgroup, a signed dot4 instruction). Primary target: RX 7800 XT (gfx1101) on ROCm 10.2 / Ubuntu 24.04.5 LTS.
# CMake/compiler discovery stays machine-independent; pass CMAKE_HIP_COMPILER or STRATA_ROCM_PATH when not on PATH.

# ---- ROCm 10.2 path discovery (Ubuntu 24.04.5 LTS apt amdrocm10.2-gfx1101 / /opt/rocm / $ENV{ROCM_PATH}) ----
set(STRATA_ROCM_PATH "" CACHE PATH "Optional ROCm installation root override (default: $ENV{ROCM_PATH}, $ENV{HIP_PATH}, /opt/rocm)")
set(_strata_rocm_candidates "")
if(NOT STRATA_ROCM_PATH STREQUAL "")
  list(APPEND _strata_rocm_candidates "${STRATA_ROCM_PATH}")
endif()
if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
  list(APPEND _strata_rocm_candidates "$ENV{ROCM_PATH}")
endif()
if(DEFINED ENV{HIP_PATH} AND NOT "$ENV{HIP_PATH}" STREQUAL "")
  list(APPEND _strata_rocm_candidates "$ENV{HIP_PATH}")
endif()
if(UNIX AND NOT APPLE)
  list(APPEND _strata_rocm_candidates "/opt/rocm" "/opt/rocm-10.2")
  file(GLOB _strata_rocm_102_dirs LIST_DIRECTORIES true "/opt/rocm-10.2*")
  if(_strata_rocm_102_dirs)
    list(SORT _strata_rocm_102_dirs ORDER DESCENDING)
    list(APPEND _strata_rocm_candidates ${_strata_rocm_102_dirs})
  endif()
endif()

set(_strata_rocm_roots "")
foreach(_cand IN LISTS _strata_rocm_candidates)
  if(NOT _cand STREQUAL "" AND EXISTS "${_cand}")
    file(TO_CMAKE_PATH "${_cand}" _cand_norm)
    list(APPEND _strata_rocm_roots "${_cand_norm}")
  endif()
endforeach()
if(_strata_rocm_roots)
  list(REMOVE_DUPLICATES _strata_rocm_roots)
  foreach(_root IN LISTS _strata_rocm_roots)
    foreach(_sub "" "/hip" "/lib/cmake" "/lib64/cmake")
      set(_p "${_root}${_sub}")
      if(EXISTS "${_p}")
        list(APPEND CMAKE_PREFIX_PATH "${_p}")
      endif()
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES CMAKE_PREFIX_PATH)
endif()

# On Linux, if CMAKE_HIP_COMPILER and ENV{HIPCXX} were not specified explicitly, discover ROCm's clang++.
if(UNIX AND NOT APPLE AND NOT DEFINED CMAKE_HIP_COMPILER AND NOT DEFINED ENV{HIPCXX})
  set(_strata_hip_compiler_hints "")
  foreach(_root IN LISTS _strata_rocm_roots)
    list(APPEND _strata_hip_compiler_hints "${_root}/llvm/bin" "${_root}/bin")
  endforeach()
  find_program(_strata_hip_clang NAMES amdclang++ clang++ HINTS ${_strata_hip_compiler_hints} NO_DEFAULT_PATH)
  if(_strata_hip_clang)
    set(CMAKE_HIP_COMPILER "${_strata_hip_clang}" CACHE FILEPATH "HIP compiler" FORCE)
    message(STATUS "Strata HIP: discovered compiler -> ${CMAKE_HIP_COMPILER}")
  endif()
endif()

# ---- Target architecture validation (Wave32 RDNA; default gfx1101 for RX 7800 XT) ----
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
  set(CMAKE_HIP_ARCHITECTURES gfx1101 CACHE STRING "Strata HIP target architecture(s), e.g. gfx1101 or gfx1100;gfx1201" FORCE)
endif()
# Validated on real cards: gfx1101 (RX 7800 XT, primary target), gfx1100 (RX 7900 XT / XTX), gfx1103, gfx1151,
# and gfx1201 (RX 9070 / 9070 XT, Radeon AI PRO R9700); gfx1150 / gfx1200 community-validated.
# RDNA2 gfx1030 (RX 6800 / 6900) has the same LDS limit and wave32 with v_dot4_i32_i8.
set(_strata_hip_validated gfx1101 gfx1100 gfx1103 gfx1151 gfx1201)
set(_strata_hip_community gfx1150 gfx1200)
set(_strata_hip_unvalidated gfx1010 gfx1011 gfx1012 gfx1102 gfx1030 gfx1031 gfx1032 gfx1034 gfx1152 gfx1153 gfx1170 gfx1171 gfx1172 gfx1250)   # gfx1103: Radeon 780M iGPU; gfx1150: Strix Point 890M/880M; gfx1151: Strix Halo; gfx1152: Krackan, Radeon 860M / 840M (#1625); ROCm 10.2 adds gfx1153 (Ryzen AI 400), gfx1170/1171/1172 (RDNA3.5+/Medusa), and gfx1250 (wave32/matrix preview)
# CMake hands HIP a ';' list, but a -DCMAKE_HIP_ARCHITECTURES typed by hand (or ROCm's own Windows tooling) may use
# spaces, which foreach(IN LISTS) would otherwise treat as one element.
string(REPLACE " " ";" _strata_hip_norm "${CMAKE_HIP_ARCHITECTURES}")
set(STRATA_HIP_ARCH_LIST "")
set(_strata_hip_norm_clean "")
foreach(_arch IN LISTS _strata_hip_norm)
  if(_arch STREQUAL "")
    continue()
  endif()
  string(REGEX REPLACE ":.*$" "" _base "${_arch}")      # gfx1101:xnack- -> gfx1101
  if(_base MATCHES "generic")
    message(FATAL_ERROR
      "Strata HIP disallows generic architecture targets ('${_arch}') because generic codegen disables "
      "arch-specific RDNA3 Wave32/WMMA optimizations; specify an explicit target such as gfx1101.")
  endif()
  if(_base IN_LIST _strata_hip_validated)
  elseif(_base IN_LIST _strata_hip_community)
    message(STATUS "Strata HIP: ${_base} was validated by community reports (docs/AMD_HIP.md)")
  elseif(_base IN_LIST _strata_hip_unvalidated)
    message(WARNING "Strata HIP: ${_base} builds, but it is not validated on a real card yet; please report results")
  else()
    message(FATAL_ERROR
      "Strata HIP supports wave32 gfx1101, gfx1100, gfx1200 and gfx1201 (unvalidated: ${_strata_hip_unvalidated}); "
      "CMAKE_HIP_ARCHITECTURES is '${CMAKE_HIP_ARCHITECTURES}'")
  endif()
  list(APPEND STRATA_HIP_ARCH_LIST "${_base}")
  list(APPEND _strata_hip_norm_clean "${_arch}")
endforeach()
list(REMOVE_DUPLICATES STRATA_HIP_ARCH_LIST)
list(REMOVE_DUPLICATES _strata_hip_norm_clean)
if(NOT STRATA_HIP_ARCH_LIST)
  message(FATAL_ERROR "Strata HIP: CMAKE_HIP_ARCHITECTURES is empty")
endif()
# Keep CMAKE_HIP_ARCHITECTURES normalized as a clean semicolon-separated list so CMake never sees stray spaces.
set(CMAKE_HIP_ARCHITECTURES "${_strata_hip_norm_clean}" CACHE STRING "Strata HIP target architecture(s)" FORCE)
# The compiled architectures reach the runtime device check (src/core/device.cu) as "gfx1101" or "gfx1100,gfx1201":
# a binary carried to a card it has no code for stops at startup with a clear message instead of "invalid device function".
string(REPLACE ";" "," STRATA_HIP_ARCHS "${STRATA_HIP_ARCH_LIST}")

# Guard against accidental wave64 flags in user/environment CMAKE_HIP_FLAGS* (Strata HIP kernels assume Wave32).
set(_strata_hip_flags_guard "${CMAKE_HIP_FLAGS}")
foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  if(DEFINED CMAKE_HIP_FLAGS_${_cfg})
    string(APPEND _strata_hip_flags_guard " ${CMAKE_HIP_FLAGS_${_cfg}}")
  endif()
endforeach()
if(DEFINED ENV{HIPFLAGS})
  string(APPEND _strata_hip_flags_guard " $ENV{HIPFLAGS}")
endif()
if(_strata_hip_flags_guard MATCHES "(^|[ \t])-mwavefrontsize64([ \t]|$)")
  message(FATAL_ERROR
    "Strata HIP requires Wave32 on RDNA targets (${STRATA_HIP_ARCHS}); remove -mwavefrontsize64 from CMAKE_HIP_FLAGS*/HIPFLAGS.")
endif()

if(NOT DEFINED CMAKE_HIP_STANDARD OR CMAKE_HIP_STANDARD LESS 23)
  set(CMAKE_HIP_STANDARD 23)
endif()
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
enable_language(HIP)
# Opt-in parallel fatbinary LTO codegen (#9971, ported from upstream v0.2.38 642d27b6): splits per-arch fatbinary
# codegen over N ld.lld partitions for faster HIP rebuilds on multi-core hosts.
set(STRATA_HIP_LTO_PARTITIONS "0" CACHE STRING "Parallel HIP fatbinary LTO partitions: 0/off (default), auto (ProcessorCount), or an integer >= 1")
if(NOT STRATA_HIP_LTO_PARTITIONS STREQUAL "0" AND NOT STRATA_HIP_LTO_PARTITIONS MATCHES "^[Oo][Ff][Ff]$")
  if(STRATA_HIP_LTO_PARTITIONS STREQUAL "auto")
    include(ProcessorCount)
    ProcessorCount(_strata_lto_partitions)
    if(_strata_lto_partitions LESS 1)
      set(_strata_lto_partitions 4)
    endif()
  elseif(STRATA_HIP_LTO_PARTITIONS MATCHES "^[0-9]+$" AND NOT STRATA_HIP_LTO_PARTITIONS STREQUAL "0")
    set(_strata_lto_partitions "${STRATA_HIP_LTO_PARTITIONS}")
  else()
    message(FATAL_ERROR "STRATA_HIP_LTO_PARTITIONS is '${STRATA_HIP_LTO_PARTITIONS}': use 0 (off), auto, or an integer >= 1")
  endif()
  if(CMAKE_HIP_COMPILER_ID MATCHES "Clang")
    if(NOT CMAKE_HIP_FLAGS MATCHES "flto-partitions")
      string(APPEND CMAKE_HIP_FLAGS " -flto -flto-partitions=${_strata_lto_partitions} -fuse-ld=lld")
    endif()
    message(STATUS "Strata HIP: parallel fatbinary LTO with ${_strata_lto_partitions} partitions (STRATA_HIP_LTO_PARTITIONS=${STRATA_HIP_LTO_PARTITIONS})")
  else()
    message(WARNING "Strata HIP: STRATA_HIP_LTO_PARTITIONS needs a Clang HIP compiler (got ${CMAKE_HIP_COMPILER_ID}); ignoring it")
  endif()
endif()
# The Windows HIP build uses clang's GNU-style driver, so the MSVC-only manifest helper does not run.
# Embed the Windows settings in every HIP executable, including the tests. Tensile opens its kernel files
# with ordinary paths; without longPathAware it fails above MAX_PATH even when Windows long paths are on.
if(WIN32)
  add_library(strata_hip_windows_settings INTERFACE)
  target_link_options(strata_hip_windows_settings INTERFACE "LINKER:/MANIFEST:EMBED"
    "LINKER:/MANIFESTINPUT:${CMAKE_CURRENT_LIST_DIR}/strata-utf8.manifest")
  set_property(TARGET strata_hip_windows_settings PROPERTY INTERFACE_LINK_DEPENDS
    "${CMAKE_CURRENT_LIST_DIR}/strata-utf8.manifest")
  link_libraries(strata_hip_windows_settings)
endif()
# CMake caches CMAKE_HIP_FLAGS_<CONFIG> while it enables HIP, before it tests the compiler.  A configure that stopped
# there because HIP could not compile at all (Visual Studio 2026's <cmath> with the HIP SDK 7.2, a wrong ROCm path)
# cached them empty, and every later configure of that build folder keeps them: setup's Release build then compiled
# all kernels at -O0 (an RX 6800 decoded at 0.24-0.27 tok/s instead of 28).  Empty ones get what CMake gives a fresh
# build folder.
foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  if(DEFINED CMAKE_HIP_FLAGS_${_cfg}_INIT)
    string(STRIP "${CMAKE_HIP_FLAGS_${_cfg}_INIT}" _strata_init)
    if("${CMAKE_HIP_FLAGS_${_cfg}}" STREQUAL "" AND NOT "${_strata_init}" STREQUAL "")
      set(CMAKE_HIP_FLAGS_${_cfg} "${_strata_init}" CACHE STRING
          "Flags used by the HIP compiler during ${_cfg} builds." FORCE)
    endif()
  endif()
endforeach()
find_package(hip CONFIG REQUIRED)
find_package(hipblas CONFIG REQUIRED)
# Older distro hipBLAS has no workspace API. The compatibility shim uses
# rocBLAS directly for that version; newer hipBLAS keeps its existing path.
set(STRATA_HIP_BLAS_TARGETS roc::hipblas)
if(DEFINED hipblas_VERSION AND hipblas_VERSION VERSION_LESS "1.0")
  find_package(rocblas CONFIG REQUIRED)
  list(APPEND STRATA_HIP_BLAS_TARGETS roc::rocblas)
else()
  # the prompt path's rocBLAS solution table (STRATA_ROCBLAS_TUNING, gfx103x) calls rocBLAS by name
  find_package(rocblas CONFIG QUIET)
endif()
find_package(hipblaslt CONFIG QUIET)

if(NOT TARGET hip::host)
  message(FATAL_ERROR "The ROCm hip CMake package did not provide hip::host")
endif()
if(NOT TARGET roc::hipblas)
  message(FATAL_ERROR "The ROCm hipblas CMake package did not provide roc::hipblas")
endif()
if(TARGET roc::hipblaslt)
  set(STRATA_HIPBLASLT_AVAILABLE ON)
else()
  set(STRATA_HIPBLASLT_AVAILABLE OFF)
  message(STATUS "Strata: hipBLASLt not found; solution-table dispatch is unavailable")
endif()
if(TARGET roc::rocblas)
  set(STRATA_ROCBLAS_AVAILABLE ON)
else()
  set(STRATA_ROCBLAS_AVAILABLE OFF)
  message(STATUS "Strata: rocBLAS CMake package not found; the rocBLAS solution table (gfx103x) is unavailable")
endif()

# ---- Linux RPATH embedding for ROCm 10.2 (libamdhip64.so / libhipblaslt.so / librocblas.so) ----
# Set CMAKE_BUILD_RPATH and CMAKE_INSTALL_RPATH before any GPU executables are created so every binary
# finds ROCm shared libraries without requiring LD_LIBRARY_PATH at runtime.
if(UNIX AND NOT APPLE)
  set(_strata_rocm_rpaths "\$ORIGIN" "\$ORIGIN/../lib")
  foreach(_root IN LISTS _strata_rocm_roots)
    foreach(_libdir "lib" "lib64" "hip/lib" "hip/lib64" "llvm/lib")
      if(EXISTS "${_root}/${_libdir}")
        list(APPEND _strata_rocm_rpaths "${_root}/${_libdir}")
      endif()
    endforeach()
  endforeach()
  foreach(_tgt IN ITEMS hip::host roc::hipblas roc::hipblaslt roc::rocblas)
    if(TARGET ${_tgt})
      foreach(_prop IN ITEMS IMPORTED_LOCATION IMPORTED_LOCATION_RELEASE IMPORTED_LOCATION_NOCONFIG)
        get_target_property(_loc ${_tgt} ${_prop})
        if(_loc AND NOT _loc STREQUAL "_loc-NOTFOUND" AND NOT _loc MATCHES "\\$<")
          get_filename_component(_loc_dir "${_loc}" DIRECTORY)
          if(EXISTS "${_loc_dir}")
            list(APPEND _strata_rocm_rpaths "${_loc_dir}")
          endif()
        endif()
      endforeach()
      get_target_property(_link_dirs ${_tgt} INTERFACE_LINK_DIRECTORIES)
      if(_link_dirs AND NOT _link_dirs STREQUAL "_link_dirs-NOTFOUND")
        foreach(_ld IN LISTS _link_dirs)
          if(NOT _ld MATCHES "\\$<" AND EXISTS "${_ld}")
            list(APPEND _strata_rocm_rpaths "${_ld}")
          endif()
        endforeach()
      endif()
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _strata_rocm_rpaths)
  set(STRATA_HIP_RPATH_DIRS "${_strata_rocm_rpaths}")
  list(APPEND CMAKE_BUILD_RPATH ${_strata_rocm_rpaths})
  list(REMOVE_DUPLICATES CMAKE_BUILD_RPATH)
  list(APPEND CMAKE_INSTALL_RPATH ${_strata_rocm_rpaths})
  list(REMOVE_DUPLICATES CMAKE_INSTALL_RPATH)
  set(CMAKE_BUILD_WITH_INSTALL_RPATH OFF)
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
  message(STATUS "Strata HIP: Linux RPATH -> ${STRATA_HIP_RPATH_DIRS}")
endif()

# HIP's link step produces a PIE; make Strata and ggml objects PIC for the ROCm linker.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(STRATA_HIP_COMPAT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/hip_compat")
add_library(strata_hip_runtime INTERFACE)
target_include_directories(strata_hip_runtime BEFORE INTERFACE
  "${STRATA_HIP_COMPAT_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(strata_hip_runtime INTERFACE STRATA_USE_HIP=1 "STRATA_HIP_ARCHS=\"${STRATA_HIP_ARCHS}\"")
# Enforce Wave32 unconditionally on all RDNA HIP translation units (prevents accidental wave64 regressions).
target_compile_options(strata_hip_runtime INTERFACE
  "$<$<COMPILE_LANGUAGE:HIP>:-mno-wavefrontsize64>")
option(STRATA_GFX1012_PORTABLE_DOT "Use the portable signed-byte dot control on gfx1012" OFF)
if(STRATA_GFX1012_PORTABLE_DOT)
  target_compile_definitions(strata_hip_runtime INTERFACE STRATA_GFX1012_PORTABLE_DOT=1)
endif()
# (opt-in) wave32 HIP variants of the IQ2/IQ3 expert decode kernels for RDNA (gfx11 / gfx12 / gfx103x): the sign math, the DPP
# reductions, the LDS-only barriers and the smaller LDS staging of iq_kernels.cu (STRATA_IQ_W32 there).  OFF = the kernels of upstream.
# The variants are written to give the same integers; they are NOT yet proven bitwise equal on every card.
option(STRATA_HIP_WAVE32_KERNELS "HIP wave32: use the rewritten RDNA IQ2/IQ3 decode kernels (opt-in; OFF keeps upstream's kernels)" OFF)
if(STRATA_HIP_WAVE32_KERNELS)
  target_compile_definitions(strata_hip_runtime INTERFACE STRATA_HIP_WAVE32_KERNELS=1)
  message(STATUS "Strata: HIP wave32 kernel variants ON (STRATA_HIP_WAVE32_KERNELS)")
endif()
# Opt-in ROCm 10.1/10.2 gfx1101/RDNA3 HIP compiler tuning knobs (strictly default OFF).
option(STRATA_HIP_NO_OFFLOAD_LTO "Pass -fno-offload-lto to hipcc (mitigates ROCm 10.1/10.2 Full LTO VGPR bloat on gfx11)" OFF)
option(STRATA_HIP_CU_MODE "Pass -mcumode to hipcc for RDNA3 CU-mode scheduling" OFF)
option(STRATA_HIP_EARLY_INLINE_LDS "Pass -mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false to prevent LDS ABI call spills" OFF)
if(STRATA_HIP_NO_OFFLOAD_LTO)
  target_compile_options(strata_hip_runtime INTERFACE
    "$<$<COMPILE_LANGUAGE:HIP>:-fno-offload-lto>")
  message(STATUS "Strata HIP: STRATA_HIP_NO_OFFLOAD_LTO=ON (-fno-offload-lto)")
endif()
if(STRATA_HIP_CU_MODE)
  target_compile_options(strata_hip_runtime INTERFACE
    "$<$<COMPILE_LANGUAGE:HIP>:-mcumode>")
  message(STATUS "Strata HIP: STRATA_HIP_CU_MODE=ON (-mcumode)")
endif()
if(STRATA_HIP_EARLY_INLINE_LDS)
  target_compile_options(strata_hip_runtime INTERFACE
    "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-mllvm -amdgpu-early-inline-all=true>"
    "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-mllvm -amdgpu-function-calls=false>")
  message(STATUS "Strata HIP: STRATA_HIP_EARLY_INLINE_LDS=ON (-mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false)")
endif()
# #313: the RDNA3 WMMA GEMM's intrinsics only compile for gfx11 targets and the host pass does not define
# __gfx11xx__, so the build supplies the macro for gfx11 configs (the kernels also gate on the device at runtime)
if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx11")
  target_compile_definitions(strata_hip_runtime INTERFACE STRATA_WMMA_GFX11=1)
endif()
target_link_libraries(strata_hip_runtime INTERFACE hip::host)
# The shim renames the CUDA runtime to HIP, force-included into every host and device source. On Windows the host
# compiler is ROCm's clang++ too (tools/hip/build_windows.bat: CMake refuses to mix cl.exe with Clang HIP), which takes
# -include like it does on Linux; an MSVC-style front end (cl / clang-cl) takes /FI instead. Forward slashes, so /FI
# does not read the path's backslashes as escapes.
file(TO_CMAKE_PATH "${STRATA_HIP_COMPAT_INCLUDE_DIR}/cuda_runtime.h" _strata_hip_force)
if(MSVC)
  target_compile_options(strata_hip_runtime INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:/FI${_strata_hip_force}>")
else()
  target_compile_options(strata_hip_runtime INTERFACE
    "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include \"${_strata_hip_force}\">")
endif()
target_compile_options(strata_hip_runtime INTERFACE
  "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include \"${_strata_hip_force}\">")

option(STRATA_HIP_GFX1101_FAST_CODEGEN "Opt-in: aggressive RDNA3 (gfx1101) AMDGPU LLVM codegen flags" OFF)
if(STRATA_HIP_GFX1101_FAST_CODEGEN)
  target_compile_options(strata_hip_runtime INTERFACE
    "$<$<COMPILE_LANGUAGE:HIP>:--offload-compress>"
    "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-mllvm -amdgpu-dpp-combine=true>")
  if(NOT STRATA_HIP_EARLY_INLINE_LDS)
    target_compile_options(strata_hip_runtime INTERFACE
      "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-mllvm -amdgpu-early-inline-all=true>"
      "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-mllvm -amdgpu-function-calls=false>")
  endif()
  message(STATUS "Strata HIP: RDNA3 (gfx1101) fast codegen enabled (Wave32 + offload-compress + DPP combine)")
endif()

option(STRATA_HIP_FAST_BUILD "Opt-in: fast incremental gfx1101 HIP compilation (-parallel-jobs, lld, offload-compress, no RDC)" OFF)
if(STRATA_HIP_FAST_BUILD AND UNIX AND NOT APPLE)
  set(_strata_hip_fast_flags "-fno-gpu-rdc")
  target_compile_options(strata_hip_runtime INTERFACE
    "$<$<COMPILE_LANGUAGE:HIP>:-fno-gpu-rdc>")
  if(NOT STRATA_HIP_GFX1101_FAST_CODEGEN)
    target_compile_options(strata_hip_runtime INTERFACE
      "$<$<COMPILE_LANGUAGE:HIP>:--offload-compress>")
    list(APPEND _strata_hip_fast_flags "--offload-compress")
  endif()
  include(CheckCompilerFlag)
  check_compiler_flag(HIP "-parallel-jobs=4" STRATA_HIP_HAS_PARALLEL_JOBS)
  if(STRATA_HIP_HAS_PARALLEL_JOBS)
    target_compile_options(strata_hip_runtime INTERFACE
      "$<$<COMPILE_LANGUAGE:HIP>:-parallel-jobs=4>")
    list(APPEND _strata_hip_fast_flags "-parallel-jobs=4")
  endif()
  set(_strata_lld_hints "")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    foreach(_root IN LISTS _strata_rocm_roots)
      list(APPEND _strata_lld_hints "${_root}/llvm/bin" "${_root}/bin")
    endforeach()
  endif()
  find_program(STRATA_HIP_LLD_EXECUTABLE NAMES ld.lld HINTS ${_strata_lld_hints})
  if(STRATA_HIP_LLD_EXECUTABLE)
    target_link_options(strata_hip_runtime INTERFACE "-fuse-ld=lld")
    list(APPEND _strata_hip_fast_flags "-fuse-ld=lld (${STRATA_HIP_LLD_EXECUTABLE})")
  else()
    message(STATUS "Strata HIP: STRATA_HIP_FAST_BUILD=ON but ld.lld not found; using default linker")
  endif()
  string(JOIN ", " _strata_hip_fast_desc ${_strata_hip_fast_flags})
  message(STATUS "Strata HIP: STRATA_HIP_FAST_BUILD=ON (${_strata_hip_fast_desc})")
endif()

# CMake does not infer HIP from Strata's existing CUDA-shaped .cu suffixes.
file(GLOB_RECURSE _strata_hip_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/bench/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cu")
if(_strata_hip_sources)
  set_source_files_properties(${_strata_hip_sources} PROPERTIES LANGUAGE HIP)
endif()
foreach(_source IN ITEMS tests/hip/intrinsics.cpp tests/hip/native_qsa_score.cpp)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_source}")
    set_source_files_properties("${_source}" PROPERTIES LANGUAGE HIP)
  endif()
endforeach()

message(STATUS "Strata: HIP enabled, arch ${STRATA_HIP_ARCHS}")
