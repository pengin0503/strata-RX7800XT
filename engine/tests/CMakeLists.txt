# Cross-lane CTest link fixups and Wave 2 + Wave 3 C++17 test registration (invoked from engine/CMakeLists.txt).
find_package(Threads REQUIRED)

function(_strata_configure_cpp17_test _target)
  target_include_directories(${_target} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../include/strata/core"
  )
  target_compile_features(${_target} PRIVATE cxx_std_17)
  set_target_properties(${_target} PROPERTIES CXX_EXTENSIONS OFF)
  target_compile_definitions(${_target} PRIVATE $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>)
  target_compile_options(${_target} PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4;/utf-8;/permissive->
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang>,$<BOOL:${MSVC}>>:/W4;/utf-8>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Wall;-Wextra>
  )
  target_link_libraries(${_target} PRIVATE Threads::Threads)
  add_test(NAME ${_target} COMMAND ${_target} WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../..")
endfunction()

# Wave 1 link fixup
if(TARGET pr19_lane03_quant_kld_test)
  target_sources(pr19_lane03_quant_kld_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/artifact/dequant.cpp"
  )
  if(TARGET strata_quant)
    target_link_libraries(pr19_lane03_quant_kld_test PRIVATE strata_quant)
  else()
    target_sources(pr19_lane03_quant_kld_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/dispatch.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/selfcheck.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/types.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/isa.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/dot_generic.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/act_ref.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/dequant.cpp"
    )
  endif()
endif()

# PR #19 Wave 2 standalone C++17 tests
foreach(_w2_test IN ITEMS
  pr19_w2_prefill_splitk_test
  pr19_w2_qsa_flash_test
  pr19_w2_sampler_rope_test
  pr19_w2_moe_kernels_test
  pr19_w2_common_dedup_test
  pr19_w2_zero_kld_pack_test
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_w2_test}.cpp" AND NOT TARGET ${_w2_test})
    add_executable(${_w2_test} "${CMAKE_CURRENT_SOURCE_DIR}/${_w2_test}.cpp")
    _strata_configure_cpp17_test(${_w2_test})
  endif()
endforeach()

# Wave 2 linked C++17 tests
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_session_verify_test.cpp" AND NOT TARGET pr19_w2_session_verify_test)
  add_executable(pr19_w2_session_verify_test
    "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_session_verify_test.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/core/conversation_memory.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/platform/memory.cpp"
  )
  _strata_configure_cpp17_test(pr19_w2_session_verify_test)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_reader_ple_test.cpp" AND NOT TARGET pr19_w2_reader_ple_test)
  if(TARGET strata_zstd_dec)
    add_executable(pr19_w2_reader_ple_test
      "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_reader_ple_test.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/ngram/ple_reader.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/platform/direct_file.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/artifact/strata_reader.cpp"
    )
    _strata_configure_cpp17_test(pr19_w2_reader_ple_test)
    target_link_libraries(pr19_w2_reader_ple_test PRIVATE strata_zstd_dec)
  endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_zen5_quant_test.cpp" AND TARGET strata_quant AND STRATA_CPU_X86 AND NOT TARGET pr19_w2_zen5_quant_test)
  add_executable(pr19_w2_zen5_quant_test
    "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_zen5_quant_test.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/kernels/cpu/tq_avx512.cpp"
  )
  target_include_directories(pr19_w2_zen5_quant_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant")
  if(STRATA_CPU_X86 AND NOT MSVC)
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/../src/kernels/cpu/tq_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni;-mf16c;-mfma")
  elseif(STRATA_CPU_X86 AND MSVC)
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/../src/kernels/cpu/tq_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  endif()
  _strata_configure_cpp17_test(pr19_w2_zen5_quant_test)
  target_link_libraries(pr19_w2_zen5_quant_test PRIVATE strata_quant)
endif()

# PR #19 Wave 3 standalone C++17 tests
foreach(_w3_test IN ITEMS
  pr19_w3_prefill_moe_test
  pr19_w3_native_gdn_moe_test
  pr19_w3_native_qsa_router_test
  pr19_w3_core_graph_layout_test
  pr19_w3_planners_dedup_test
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_w3_test}.cpp" AND NOT TARGET ${_w3_test})
    add_executable(${_w3_test} "${CMAKE_CURRENT_SOURCE_DIR}/${_w3_test}.cpp")
    _strata_configure_cpp17_test(${_w3_test})
  endif()
endforeach()

# PR #19 Wave 3 linked C++17 tests
set(_w3_test pr19_w3_spec_sam_suffix_test)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_w3_test}.cpp" AND NOT TARGET ${_w3_test})
  set(_w3_srcs "${CMAKE_CURRENT_SOURCE_DIR}/${_w3_test}.cpp")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../src/spec/suffix_drafter.cpp")
    list(APPEND _w3_srcs "${CMAKE_CURRENT_SOURCE_DIR}/../src/spec/suffix_drafter.cpp")
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../src/spec/draft_source.cpp")
    list(APPEND _w3_srcs "${CMAKE_CURRENT_SOURCE_DIR}/../src/spec/draft_source.cpp")
  endif()
  add_executable(${_w3_test} ${_w3_srcs})
  _strata_configure_cpp17_test(${_w3_test})
endif()

set(_w3_test pr19_w3_cpu_hadamard_native_test)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_w3_test}.cpp" AND NOT TARGET ${_w3_test})
  set(_w3_srcs "${CMAKE_CURRENT_SOURCE_DIR}/${_w3_test}.cpp")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../src/kernels/cpu/hadamard.cpp")
    list(APPEND _w3_srcs "${CMAKE_CURRENT_SOURCE_DIR}/../src/kernels/cpu/hadamard.cpp")
  endif()
  add_executable(${_w3_test} ${_w3_srcs})
  _strata_configure_cpp17_test(${_w3_test})
endif()

set(_w3_test pr19_w3_quant_sk_test)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_w3_test}.cpp" AND NOT TARGET ${_w3_test})
  add_executable(${_w3_test} "${CMAKE_CURRENT_SOURCE_DIR}/${_w3_test}.cpp")
  target_include_directories(${_w3_test} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant")
  _strata_configure_cpp17_test(${_w3_test})
  if(TARGET strata_quant)
    target_link_libraries(${_w3_test} PRIVATE strata_quant)
  endif()
endif()
