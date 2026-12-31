cmake_minimum_required(VERSION 3.21)

# Independent of the Nano model loader and experimental full runtime.
# Do not let the build machine's iGPU choose the code object.
set(CMAKE_HIP_ARCHITECTURES gfx1101)
project(strata_nemochonk_board LANGUAGES HIP)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

enable_testing()
foreach(family IN ITEMS router gdp dsa prefill dequant)
  set(target "nemochonk_board_${family}")
  add_executable("${target}" "${family}.hip")
  target_include_directories("${target}" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../kernels/hip" "${CMAKE_CURRENT_SOURCE_DIR}/../../../include")
  target_compile_options("${target}" PRIVATE -mno-wavefrontsize64)
  add_test(NAME "${target}" COMMAND "${target}")
  set_tests_properties("${target}" PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120 RUN_SERIAL TRUE)
endforeach()
