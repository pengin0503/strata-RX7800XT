#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::df2_hip::shared_row {

// Keep the original absolute ownership and ascending reduction order.
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#endif
constexpr int32_t first_owned_split(int32_t begin, int32_t id, int32_t count) noexcept {
    const int32_t rem = begin % count;
    return begin + (id >= rem ? id - rem : id + count - rem);
}

// The combine kernel checks the denominator before reading either the
// maximum or the output vector. All threads of a workgroup return together.
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#endif
constexpr bool publish_empty_split(int last, float* weights, int base, int rows,
                                   int head, int lane, int count, int id) noexcept {
    // A split owns id, id + count, ... . Reject the empty upper range
    // before doing any division. A wrapped window keeps its usual loop.
    if (id <= last) return false;
    if (lane < rows) {
        const size_t index = (static_cast<size_t>(base + lane) * 32 + head) * count + id;
        weights[index] = 0.0f;
    }
    return true;
}

} // namespace strata::glimmer::df2_hip::shared_row
