#pragma once

#include <cstddef>

namespace strata::qwen35 {
// Same free-compatible CPU allocation policy as the Q36 pageable fallbacks.
// Keep libc's POSIX declaration out of CUDA's generated host object.
void* host_alloc64(std::size_t bytes) noexcept;
}  // namespace strata::qwen35
