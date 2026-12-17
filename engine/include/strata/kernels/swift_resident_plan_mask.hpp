#pragma once

#include <cstdint>

namespace strata::kernels::swift_resident {

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_PLAN_HD __host__ __device__
#else
#define STRATA_PLAN_HD
#endif

constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kMaskWords = 2 * kExperts;
constexpr int kMaxEntries = 64;

STRATA_PLAN_HD constexpr int plane_index(int expert, int entry) noexcept {
    return 2 * expert + (entry >> 5);
}
STRATA_PLAN_HD constexpr uint32_t member_bit(int entry) noexcept {
    return uint32_t{1} << (entry & 31);
}

struct Occurrence { int first, rank, count; };

// Each caller has inserted its own entry. Popcount below that bit keeps
// tokens in the same order as the scan over [0,n); ctz gives the group's
// original first encounter. Keep the two 32-bit planes separate on RDNA3.
STRATA_PLAN_HD inline Occurrence occurrence(uint32_t lo, uint32_t hi, int entry) noexcept {
    const uint32_t earlier = member_bit(entry) - 1u;
    const int lower_count = __builtin_popcount(lo);
    const int rank = entry < 32 ? __builtin_popcount(lo & earlier) : lower_count + __builtin_popcount(hi & earlier);
    const int first = lo ? __builtin_ctz(lo) : (hi ? 32 + __builtin_ctz(hi) : -1);
    return {first, rank, lower_count + __builtin_popcount(hi)};
}

#undef STRATA_PLAN_HD

}   // namespace strata::kernels::swift_resident
