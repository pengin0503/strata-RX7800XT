#include "q36_host_alloc.hpp"

#include <cstdlib>

namespace strata::qwen35 {
void* host_alloc64(std::size_t bytes) noexcept {
#if defined(_WIN32)
    return std::malloc(bytes);
#else
    void* p = nullptr;
    return ::posix_memalign(&p, 64, bytes) == 0 ? p : nullptr;
#endif
}
}  // namespace strata::qwen35
