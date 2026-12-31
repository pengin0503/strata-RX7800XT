#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::quant::detail {

// The public legacy void kernel ABI uses a zero result for invalid input
// (existing optimized paths). Never execute a truncated row or dereference
// a null pointer; admission planners remain responsible for reporting errors.
inline bool dot_args_valid(int n, int block, float* out,
                           const void* w, const void* a) noexcept {
    if (!out) [[unlikely]] return false;
    if (n <= 0 || (n % block) != 0 || !w || !a) [[unlikely]] {
        *out = 0.0f;
        return false;
    }
    return true;
}

inline bool dot_x4_args_valid(int n, int block, size_t wire_bytes, float* out,
                             const void* w, size_t stride, const void* a) noexcept {
    if (!out) [[unlikely]] return false;
    const auto reject = [&] {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return false;
    };
    if (n <= 0 || n % block || !w || !a) [[unlikely]] return reject();
    constexpr size_t cap = (std::numeric_limits<size_t>::max)();
    const size_t blocks = static_cast<size_t>(n / block);
    if (blocks > cap / wire_bytes) [[unlikely]] return reject();
    const size_t payload = blocks * wire_bytes;
    if (stride < payload || stride > (cap - payload) / 3u) [[unlikely]] return reject();
    const size_t extent = 3u * stride + payload;
    if (extent > (std::numeric_limits<uintptr_t>::max)() - reinterpret_cast<uintptr_t>(w))
        [[unlikely]] return reject();
    return true;
}
}  // namespace strata::quant::detail
