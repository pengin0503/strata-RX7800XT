#pragma once

#include <cstdint>

// Shared by the HIP head and its hardware-free layout/encoding oracle.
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
STRATA_HEAD_HD constexpr int unpack(int value) { return value < 0 ? ~value : value; }
STRATA_HEAD_HD constexpr bool nonfinite(uint32_t bits) { return (bits & 0x7f800000u) == 0x7f800000u; }

#undef STRATA_HEAD_HD
}  // namespace strata::kernels::guarded_head
