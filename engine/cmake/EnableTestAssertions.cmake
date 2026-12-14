include_guard(GLOBAL)

# These fixtures use runtime assert() as their oracle. Keep it active in
# Release/RelWithDebInfo as well as Debug, without changing engine targets.
function(_strata_hardware_free_enable_assertions target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /UNDEBUG)
  else()
    target_compile_options(${target} PRIVATE -UNDEBUG)
  endif()
endfunction()
