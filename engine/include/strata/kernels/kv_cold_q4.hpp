// Fixed cold prompt pages for Swift's 2x256, 4-cell INT8 QSA stream. Only the host codes
// shrink. Scales retain their original FP16 bits and indexing, one per 64 values.
#pragma once
#include "strata/kernels/kv_hot_window.hpp"
#include <cstdint>

namespace strata::kernels {
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_COLD_HD __host__ __device__
#else
#define STRATA_COLD_HD
#endif

struct KvColdSpan {
    uint64_t begin = 0, end = 0;   // half-open *unpacked code* indices within K or V
    STRATA_COLD_HD bool active() const { return end > begin; }
    STRATA_COLD_HD bool contains(uint64_t i) const { return i >= begin && i < end; }
    STRATA_COLD_HD uint64_t saved_per_pool() const { return (end - begin) / 2; }
    STRATA_COLD_HD uint64_t offset(uint64_t i) const {
        if (i < begin) return i;
        return i < end ? begin + (i - begin) / 2 : i - saved_per_pool();
    }
};

// Round inwards. Neither a partial sink page nor a partial page before the recent tail may
// be quantized. Keep the interval frozen across all speculative writes, resets and graph replays.
inline KvColdSpan kv_cold_span(int64_t prompt, KvHotConfig hot) {
    if (!hot.enabled() || hot.sink < 0 || prompt <= hot.recent || prompt > INT32_MAX) return {};
    const uint64_t first = (uint64_t(hot.sink) + 3) / 4;
    const uint64_t last = uint64_t(prompt - hot.recent) / 4;
    if (last <= first) return {};
    return {first * 2048, last * 2048};
}

// Q4_64, NOT GGML Q4_0. Scale-free companding of symmetric INT8 codes to 15 levels
// retains zero and both extrema exactly. Round-trip error is at most 9 input code steps.
STRATA_COLD_HD inline int kv_q4_nibble(int q) {
    const int magnitude = ((q < 0 ? -q : q) * 7 + 63) / 127;
    return 7 + (q < 0 ? -magnitude : magnitude);
}
STRATA_COLD_HD inline int8_t kv_q4_expand(int nibble) {
    if (nibble == 15) return 0;
    const int q = nibble - 7;
    const int magnitude = ((q < 0 ? -q : q) * 127 + 3) / 7;
    return int8_t(q < 0 ? -magnitude : magnitude);
}
STRATA_COLD_HD inline uint8_t kv_q4_pair(int low, int high) {
    return uint8_t(low | (high << 4));
}

#undef STRATA_COLD_HD
}  // namespace strata::kernels
