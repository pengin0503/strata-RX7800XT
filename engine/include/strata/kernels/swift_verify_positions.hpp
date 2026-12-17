#pragma once

#include <cstdint>

namespace strata::kernels {

// Existing RoPE consumers still see the same three device planes. Only
// active rows are written; their pitch remains the verifier's capacity.
struct SwiftVerifyPositions {
    static constexpr int q = 16, kv = 2, index = 4, width = q + kv + index;
    int pitch;

    static constexpr bool matches(int64_t nq, int64_t nkv, int64_t ni) {
        return nq == q && nkv == kv && ni == index;
    }

#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    void write(int32_t* dst, int row, int lane, int32_t cell) const {
        if (lane < q) dst[row * q + lane] = cell;
        else if (lane < q + kv) dst[pitch * q + row * kv + lane - q] = cell;
        else if (lane < width) dst[pitch * (q + kv) + row * index + lane - q - kv] = cell;
    }
};

}  // namespace strata::kernels
