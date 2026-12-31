#pragma once
#include "strata/kernels/kv_stream.hpp"
#include <array>
#include <climits>
#include <cstdint>

namespace strata::kernels {
struct KvPageRuns {
    std::array<int,4> len{};
    int n = 0;
    constexpr uint64_t bytes() const {
        uint64_t sum=0; for (int i=0;i<n;++i) sum += len[i]; return sum;
    }
};
// Device Runs stores each plane length as int. All supported wire
// geometries are accepted if their actual run size fits, independent of alignment.
constexpr KvPageRuns kv_page_runs(int fmt, int64_t heads, int64_t page, int64_t dim) noexcept {
    if (heads <= 0 || page <= 0 || dim <= 0 || heads > INT32_MAX / page || dim > INT32_MAX) return {};
    const int64_t rows = heads * page;
    if (fmt < kKvF16 || fmt > kKvHybrid || rows > INT64_MAX / dim) return {};
    const int64_t codes = rows * dim;
    switch (fmt) {
        case kKvF16:
            if (codes > INT32_MAX/2) return {};
            return {{{int(codes*2),int(codes*2),0,0}},2};
        case kKvQ4:
            if (dim % 32 || (codes / 32) * 18 > INT32_MAX) return {};
            return {{{int((codes/32)*18),int((codes/32)*18),0,0}},2};
        case kKvInt8:
            if (dim % 64 || codes > INT32_MAX) return {};
            return {{{int(codes),int(codes),int(codes/64*2),int(codes/64*2)}},4};
        case kKvHybrid:
            if (dim % 64 || codes > INT32_MAX) return {};
            return {{{int(codes),int(codes/64*2),int(codes/32*18),0}},3};
        default: return {};
    }
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int kv_sweep_width(int slots, int threads) noexcept {
    return slots > 0 && threads > 0 ? (slots < threads ? slots : threads) : 0;
}
constexpr bool kv_run_span(int64_t end, int bytes) noexcept {
    return end >= 0 && bytes > 0 && uint64_t(end) <= SIZE_MAX / uint64_t(bytes);
}
} // namespace strata::kernels
