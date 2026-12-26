# FastIncrementalBuild.cmake — Opt-in local fast incremental build helper.
#
# Usage:
#   - Automatically enabled via engine/CMakePresets.json presets
#     (`rx7800xt-fast-incremental`, `rx7800xt-host-fast`) through
#     CMAKE_PROJECT_strata_INCLUDE, OR
#   - Manual opt-in:
#       cmake -DSTRATA_FAST_INCREMENTAL=ON \
#             -DCMAKE_PROJECT_strata_INCLUDE=cmake/FastIncrementalBuild.cmake ..
#
# Default builds (without STRATA_FAST_INCREMENTAL=ON) are 100% unaffected.

include_guard(GLOBAL)

option(STRATA_FAST_INCREMENTAL
  "Opt-in: enable fast incremental build knobs (mold/lld linker, safe ccache/sccache, split-DWARF, parallel job pools)"
  OFF)

if(NOT STRATA_FAST_INCREMENTAL)
  return()
endif()

option(STRATA_FAST_LINKER
  "Fast incremental: prefer mold or lld linker when available"
  ON)
option(STRATA_FAST_LINKER_PREFER_MOLD
  "Fast incremental: prefer mold over lld even when STRATA_ENABLE_HIP=ON"
  OFF)
option(STRATA_FAST_CCACHE
  "Fast incremental: use sccache/ccache for C/C++ (and HIP only when ROCm/HIP safety checks pass)"
  ON)
option(STRATA_FAST_CCACHE_HIP
  "Fast incremental: allow sccache/ccache on HIP TUs after ROCm/HIP safety checks"
  ON)
option(STRATA_FAST_SPLIT_DWARF
  "Fast incremental: enable -gsplit-dwarf for host C/C++ TUs when debug info is present"
  ON)
set(STRATA_FAST_COMPILE_JOBS "" CACHE STRING
  "Fast incremental: Ninja compile pool concurrency (empty = auto logical cores)")
set(STRATA_FAST_LINK_JOBS "" CACHE STRING
  "Fast incremental: Ninja link pool concurrency (empty = auto, capped to avoid swap pressure)")

set(_strata_fib_summary "")

# ---- 1. Propagate single-arch GPU_TARGETS to CMAKE_HIP_ARCHITECTURES if unset ----
if(DEFINED GPU_TARGETS AND NOT "${GPU_TARGETS}" STREQUAL "")
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES "${GPU_TARGETS}" CACHE STRING
      "Strata HIP target architecture(s) propagated from GPU_TARGETS" FORCE)
    list(APPEND _strata_fib_summary "arch=${GPU_TARGETS}")
  endif()
endif()

# ---- 2. Fast linker detection (mold / lld) ----
set(_strata_fib_chosen_linker "")
if(STRATA_FAST_LINKER AND UNIX AND NOT APPLE)
  set(_strata_fib_rocm_hints "")
  foreach(_env_var IN ITEMS ROCM_PATH HIP_PATH)
    if(DEFINED ENV{${_env_var}} AND NOT "$ENV{${_env_var}}" STREQUAL "")
      list(APPEND _strata_fib_rocm_hints "$ENV{${_env_var}}/llvm/bin" "$ENV{${_env_var}}/bin")
    endif()
  endforeach()
  if(EXISTS "/opt/rocm/llvm/bin")
    list(APPEND _strata_fib_rocm_hints "/opt/rocm/llvm/bin")
  endif()

  find_program(STRATA_FAST_MOLD_EXECUTABLE NAMES mold)
  find_program(STRATA_FAST_LLD_EXECUTABLE NAMES ld.lld HINTS ${_strata_fib_rocm_hints})

  # On HIP builds, prefer lld (ROCm's native linker for AMDGPU offload fatbins) unless mold is explicitly forced.
  if(STRATA_ENABLE_HIP AND NOT STRATA_FAST_LINKER_PREFER_MOLD)
    set(_strata_fib_linker_order lld mold)
  else()
    set(_strata_fib_linker_order mold lld)
  endif()

  if(CMAKE_CXX_COMPILER_LOADED)
    include(CheckLinkerFlag)
  endif()

  foreach(_lnk IN LISTS _strata_fib_linker_order)
    if(_lnk STREQUAL "mold" AND STRATA_FAST_MOLD_EXECUTABLE)
      set(_strata_fib_mold_ok TRUE)
      if(CMAKE_CXX_COMPILER_LOADED)
        check_linker_flag(CXX "-fuse-ld=mold" STRATA_FAST_HAS_LD_MOLD)
        set(_strata_fib_mold_ok ${STRATA_FAST_HAS_LD_MOLD})
      endif()
      if(_strata_fib_mold_ok)
        # hip_backend.cmake injects -fuse-ld=lld when STRATA_HIP_FAST_BUILD=ON and ld.lld exists;
        # avoid emitting conflicting -fuse-ld=mold + -fuse-ld=lld on the same link command.
        if(STRATA_ENABLE_HIP AND STRATA_HIP_FAST_BUILD AND STRATA_FAST_LLD_EXECUTABLE)
          message(STATUS "Strata FastIncrementalBuild: skipping -fuse-ld=mold because STRATA_HIP_FAST_BUILD=ON uses lld")
        else()
          add_link_options("-fuse-ld=mold")
          set(_strata_fib_chosen_linker "mold (${STRATA_FAST_MOLD_EXECUTABLE})")
          break()
        endif()
      endif()
    elseif(_lnk STREQUAL "lld" AND STRATA_FAST_LLD_EXECUTABLE)
      set(_strata_fib_lld_ok TRUE)
      if(CMAKE_CXX_COMPILER_LOADED)
        check_linker_flag(CXX "-fuse-ld=lld" STRATA_FAST_HAS_LD_LLD)
        set(_strata_fib_lld_ok ${STRATA_FAST_HAS_LD_LLD})
      endif()
      if(_strata_fib_lld_ok)
        # Avoid duplicate -fuse-ld=lld if hip_backend.cmake already injects it via STRATA_HIP_FAST_BUILD.
        if(NOT (STRATA_ENABLE_HIP AND STRATA_HIP_FAST_BUILD))
          add_link_options("-fuse-ld=lld")
        endif()
        set(_strata_fib_chosen_linker "lld (${STRATA_FAST_LLD_EXECUTABLE})")
        break()
      endif()
    endif()
  endforeach()

  if(_strata_fib_chosen_linker)
    list(APPEND _strata_fib_summary "linker=${_strata_fib_chosen_linker}")
  else()
    list(APPEND _strata_fib_summary "linker=default")
  endif()
endif()

# ---- 3. Compiler cache (sccache / ccache) with ROCm/HIP safety checks ----
if(STRATA_FAST_CCACHE)
  find_program(STRATA_FAST_SCCACHE_EXECUTABLE NAMES sccache)
  find_program(STRATA_FAST_CCACHE_EXECUTABLE NAMES ccache)

  set(_strata_fib_cache_tool "")
  set(_strata_fib_cache_kind "")
  if(STRATA_FAST_SCCACHE_EXECUTABLE)
    set(_strata_fib_cache_tool "${STRATA_FAST_SCCACHE_EXECUTABLE}")
    set(_strata_fib_cache_kind "sccache")
  elseif(STRATA_FAST_CCACHE_EXECUTABLE)
    set(_strata_fib_cache_tool "${STRATA_FAST_CCACHE_EXECUTABLE}")
    set(_strata_fib_cache_kind "ccache")
  endif()

  if(_strata_fib_cache_tool)
    if(NOT CMAKE_C_COMPILER_LAUNCHER)
      set(CMAKE_C_COMPILER_LAUNCHER "${_strata_fib_cache_tool}" CACHE FILEPATH
        "Fast incremental C compiler launcher" FORCE)
    endif()
    if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
      set(CMAKE_CXX_COMPILER_LAUNCHER "${_strata_fib_cache_tool}" CACHE FILEPATH
        "Fast incremental CXX compiler launcher" FORCE)
    endif()

    set(_strata_fib_hip_cache_note "hip=off")
    if(STRATA_ENABLE_HIP AND STRATA_FAST_CCACHE_HIP AND NOT CMAKE_HIP_COMPILER_LAUNCHER)
      set(_strata_fib_hip_safe TRUE)
      set(_strata_fib_hip_skip_reason "")

      # Safety check A: relocatable device code (-fgpu-rdc / separable compilation) breaks compiler-cache device object bundling.
      # Check CMAKE_HIP_FLAGS, per-config CMAKE_HIP_FLAGS_*, and ENV{HIPFLAGS} because enable_language(HIP) runs after this hook.
      set(_strata_fib_hip_flags_all "${CMAKE_HIP_FLAGS}")
      foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        if(DEFINED CMAKE_HIP_FLAGS_${_cfg} AND NOT "${CMAKE_HIP_FLAGS_${_cfg}}" STREQUAL "")
          string(APPEND _strata_fib_hip_flags_all " ${CMAKE_HIP_FLAGS_${_cfg}}")
        endif()
      endforeach()
      if(DEFINED ENV{HIPFLAGS} AND NOT "$ENV{HIPFLAGS}" STREQUAL "")
        string(APPEND _strata_fib_hip_flags_all " $ENV{HIPFLAGS}")
      endif()
      if(CMAKE_HIP_SEPARABLE_COMPILATION)
        set(_strata_fib_hip_safe FALSE)
        set(_strata_fib_hip_skip_reason "CMAKE_HIP_SEPARABLE_COMPILATION active")
      elseif(_strata_fib_hip_flags_all MATCHES "(^|[ \t])-fgpu-rdc([ \t]|$)")
        set(_strata_fib_hip_safe FALSE)
        set(_strata_fib_hip_skip_reason "-fgpu-rdc active")
      endif()

      # Safety check B: require explicit non-generic HIP architecture for deterministic cache keys.
      set(_strata_fib_arch_check "${CMAKE_HIP_ARCHITECTURES}")
      if("${_strata_fib_arch_check}" STREQUAL "" AND DEFINED GPU_TARGETS)
        set(_strata_fib_arch_check "${GPU_TARGETS}")
      endif()
      if(_strata_fib_hip_safe AND ("${_strata_fib_arch_check}" STREQUAL "" OR _strata_fib_arch_check MATCHES "generic"))
        set(_strata_fib_hip_safe FALSE)
        set(_strata_fib_hip_skip_reason "non-explicit/generic HIP arch")
      endif()

      # Safety check C: ccache < 4.8 has known HIP --offload-arch / fatbin hashing bugs; require >= 4.8.
      if(_strata_fib_hip_safe AND _strata_fib_cache_kind STREQUAL "ccache")
        execute_process(
          COMMAND "${_strata_fib_cache_tool}" --version
          OUTPUT_VARIABLE _strata_ccache_ver_out
          ERROR_QUIET
          OUTPUT_STRIP_TRAILING_WHITESPACE
          RESULT_VARIABLE _strata_ccache_ver_rc)
        set(_strata_ccache_ver "")
        if(_strata_ccache_ver_rc EQUAL 0 AND _strata_ccache_ver_out MATCHES "ccache version ([0-9]+\\.[0-9]+(\\.[0-9]+)?)")
          set(_strata_ccache_ver "${CMAKE_MATCH_1}")
        endif()
        if("${_strata_ccache_ver}" STREQUAL "" OR _strata_ccache_ver VERSION_LESS "4.8")
          set(_strata_fib_hip_safe FALSE)
          set(_strata_fib_hip_skip_reason "ccache version '${_strata_ccache_ver}' < 4.8")
        endif()
      endif()

      if(_strata_fib_hip_safe)
        set(CMAKE_HIP_COMPILER_LAUNCHER "${_strata_fib_cache_tool}" CACHE FILEPATH
          "Fast incremental HIP compiler launcher" FORCE)
        set(_strata_fib_hip_cache_note "hip=on")
      else()
        set(_strata_fib_hip_cache_note "hip=skipped(${_strata_fib_hip_skip_reason})")
      endif()
    elseif(CMAKE_HIP_COMPILER_LAUNCHER)
      set(_strata_fib_hip_cache_note "hip=preset")
    endif()

    list(APPEND _strata_fib_summary "cache=${_strata_fib_cache_kind}(c/cxx=on,${_strata_fib_hip_cache_note})")
  else()
    list(APPEND _strata_fib_summary "cache=none")
  endif()
endif()

# ---- 4. Split-DWARF for host C/C++ TUs when debug info is active ----
if(STRATA_FAST_SPLIT_DWARF AND UNIX AND NOT APPLE)
  set(_strata_fib_has_debug OFF)
  if(CMAKE_BUILD_TYPE MATCHES "^(Debug|RelWithDebInfo)$" OR STRATA_KEEP_SYMBOLS)
    set(_strata_fib_has_debug ON)
  endif()
  if(_strata_fib_has_debug)
    set(_strata_fib_dwarf_ok TRUE)
    if(CMAKE_CXX_COMPILER_LOADED)
      include(CheckCXXCompilerFlag)
      check_cxx_compiler_flag("-gsplit-dwarf" STRATA_FAST_HAS_SPLIT_DWARF)
      set(_strata_fib_dwarf_ok ${STRATA_FAST_HAS_SPLIT_DWARF})
    endif()
    if(_strata_fib_dwarf_ok)
      add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-gsplit-dwarf>")
      set(_strata_fib_dwarf_desc "on")
      if(_strata_fib_chosen_linker AND CMAKE_CXX_COMPILER_LOADED)
        include(CheckLinkerFlag)
        check_linker_flag(CXX "-Wl,--gdb-index" STRATA_FAST_HAS_GDB_INDEX)
        if(STRATA_FAST_HAS_GDB_INDEX)
          add_link_options("-Wl,--gdb-index")
          set(_strata_fib_dwarf_desc "on+gdb-index")
        endif()
      endif()
      list(APPEND _strata_fib_summary "split-dwarf=${_strata_fib_dwarf_desc}")
    endif()
  else()
    list(APPEND _strata_fib_summary "split-dwarf=skipped(Release)")
  endif()
endif()

# ---- 5. Parallel compile / link job pools (Ninja) & compile_commands.json ----
cmake_host_system_information(RESULT _strata_fib_ncpu QUERY NUMBER_OF_LOGICAL_CORES)
if(NOT _strata_fib_ncpu OR _strata_fib_ncpu LESS 1)
  set(_strata_fib_ncpu 4)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  if("${STRATA_FAST_COMPILE_JOBS}" STREQUAL "")
    set(_strata_fib_cjobs ${_strata_fib_ncpu})
  elseif("${STRATA_FAST_COMPILE_JOBS}" MATCHES "^[1-9][0-9]*$")
    set(_strata_fib_cjobs ${STRATA_FAST_COMPILE_JOBS})
  else()
    message(WARNING "Strata FastIncrementalBuild: invalid STRATA_FAST_COMPILE_JOBS='${STRATA_FAST_COMPILE_JOBS}'; using ${_strata_fib_ncpu}")
    set(_strata_fib_cjobs ${_strata_fib_ncpu})
  endif()
  if("${STRATA_FAST_LINK_JOBS}" STREQUAL "")
    math(EXPR _strata_fib_ljobs "${_strata_fib_ncpu} / 4")
    if(_strata_fib_ljobs LESS 1)
      set(_strata_fib_ljobs 1)
    elseif(_strata_fib_ljobs GREATER 4)
      set(_strata_fib_ljobs 4)
    endif()
  elseif("${STRATA_FAST_LINK_JOBS}" MATCHES "^[1-9][0-9]*$")
    set(_strata_fib_ljobs ${STRATA_FAST_LINK_JOBS})
  else()
    math(EXPR _strata_fib_ljobs "${_strata_fib_ncpu} / 4")
    if(_strata_fib_ljobs LESS 1)
      set(_strata_fib_ljobs 1)
    elseif(_strata_fib_ljobs GREATER 4)
      set(_strata_fib_ljobs 4)
    endif()
    message(WARNING "Strata FastIncrementalBuild: invalid STRATA_FAST_LINK_JOBS='${STRATA_FAST_LINK_JOBS}'; using ${_strata_fib_ljobs}")
  endif()
  set_property(GLOBAL PROPERTY JOB_POOLS
    "compile=${_strata_fib_cjobs}"
    "link=${_strata_fib_ljobs}")
  set(CMAKE_JOB_POOL_COMPILE compile)
  set(CMAKE_JOB_POOL_LINK link)
  list(APPEND _strata_fib_summary "ninja-pools=compile:${_strata_fib_cjobs}/link:${_strata_fib_ljobs}")
endif()

if(NOT DEFINED CMAKE_EXPORT_COMPILE_COMMANDS)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "Export compile_commands.json for IDE/clangd" FORCE)
endif()

if(_strata_fib_summary)
  string(JOIN ", " _strata_fib_summary_str ${_strata_fib_summary})
else()
  set(_strata_fib_summary_str "none")
endif()
message(STATUS "Strata FastIncrementalBuild: enabled (${_strata_fib_summary_str})")
