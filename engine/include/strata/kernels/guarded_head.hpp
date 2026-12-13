#pragma once

#include <cstdint>

// Shared by the HIP/CUDA head and its hardware-free layout/encoding oracle.
namespace strata::kernels::guarded_head {
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_HEAD_HD __host__ __device__
#else
#define STRATA_HEAD_HD
#endif

inline constexpr int stripes = 16;
inline constexpr int max_parts = 8;
inline constexpr int max_vocab = stripes * max_parts * 4096;
struct Range { int first, end; };
struct Plan {
    int span, parts;
    STRATA_HEAD_HD constexpr int blocks() const { return stripes * parts; }
    // Every stripe has the precise bounds used by logits_nonfinite_rows.
    // Interleave its sub-blocks so a final wave reads adjacent partials.
    STRATA_HEAD_HD constexpr Range range(int b, int n) const {
        if (parts <= 0 || span <= 0 || n <= 0 || b < 0 || b >= blocks()) return {0, 0};
        const int base = (b % stripes) * span;
        const int size = (span + parts - 1) / parts;
        const int first = base + (b / stripes) * size;
        const int end = first + size < base + span ? first + size : base + span;
        return {first < n ? first : n, end < n ? end : n};
    }
};
constexpr Plan plan(int n) {
    if (n < 4096 || n > max_vocab) return {0, 0};
    return {(n + stripes - 1) / stripes, n <= 65536 ? 1 : n <= 131072 ? 2 : n <= 262144 ? 4 : 8};
}
// Both a token ID and the no-candidate sentinel n are non-negative.
// Encode the nonfinite bit without adding a scratch buffer or reset.
STRATA_HEAD_HD constexpr int pack(int id, bool bad) { return bad ? ~id : id; }
STRATA_HEAD_HD constexpr int pack_safe(int id, bool bad) {
    const int safe_id = id < 0 ? 0 : id;
    return bad ? ~safe_id : safe_id;
}
STRATA_HEAD_HD constexpr int unpack(int value) { return value < 0 ? ~value : value; }
STRATA_HEAD_HD constexpr bool is_bad(int packed) { return packed < 0; }
STRATA_HEAD_HD constexpr bool nonfinite(uint32_t bits) { return (bits & 0x7f800000u) == 0x7f800000u; }
STRATA_HEAD_HD constexpr bool nonfinite_vec4(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    return (((b0 & 0x7f800000u) == 0x7f800000u) |
            ((b1 & 0x7f800000u) == 0x7f800000u) |
            ((b2 & 0x7f800000u) == 0x7f800000u) |
            ((b3 & 0x7f800000u) == 0x7f800000u)) != 0;
}
STRATA_HEAD_HD constexpr bool is_aligned4_range(const Range& r) {
    return r.first < r.end && ((r.first & 3) == 0) && ((r.end & 3) == 0);
}

#undef STRATA_HEAD_HD
}  // namespace strata::kernels::guarded_head
