#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_SCREEN_INLINE __host__ __device__ __forceinline__
#else
#define STRATA_SCREEN_INLINE inline
#endif

namespace strata::kernels::head_screen {

inline bool enabled(const char* value) {
    return value && value[0] == '1' && !value[1];
}

inline bool cache_x(bool requested, int t) {
    return requested && t >= 3 && t <= 6;
}

// The original 16 receipts retain their values. Route 1 changes weight
// ownership only; route 2 also folds bucket selection into the same wave.
// Route 3 independently changes P1 staging, keeping the baseline rescore.
inline uint8_t route(int k, bool wave_rescore, bool wave_pick, bool cached = false, int swift = 0) {
    return uint8_t(1 + 16 * swift + 8 * int(cached) + (k == 512 ? 4 : 0) + 2 * int(wave_rescore) + int(wave_pick));
}

inline int swift_route(const char* s, bool swift, bool wave_rescore) {
    return swift && wave_rescore && s && (s[0] >= '1' && s[0] <= '3') && !s[1] ? s[0] - '0' : 0;
}

inline int active_route(int mode, bool cached) { return mode == 3 && !cached ? 0 : mode; }

// Swizzle the low 3 bits of word into the high 3 bits of the bank
// index. Each group occupies one aligned 8-lane segment of a wave.
STRATA_SCREEN_INLINE int tile_lane(int group, int word) { return group ^ ((word & 7) << 2); }

// Each 210-byte block has just 26 complete octets. Owner 26 overlaps
// the last six scale bytes instead of reading past the FP16 tail.
STRATA_SCREEN_INLINE int payload_offset(int lane) { return lane == 26 ? 202 : lane * 8; }

struct Fragment {
    uint32_t ql, qh;
    int sc0, sc1;
    uint16_t d;
};
template<class Fetch>
STRATA_SCREEN_INLINE Fragment fragment(int lane, Fetch fetch) {
    const int half = lane >> 4;
    const int shift = (lane & 1) * 32;
    const auto ql = fetch(lane >> 1);
    const auto qh = fetch(16 + half * 4 + ((lane & 7) >> 1));
    const auto sc = fetch(24 + half) >> ((lane & 12) * 2);
    return {uint32_t(ql >> shift), uint32_t(qh >> shift), int8_t(sc), int8_t(sc >> 32), uint16_t(fetch(26) >> 48)};
}

// Strict descending insertion into each 256-way bucket, including the
// original -1e30 sentinel. Every lane calls fetch in lockstep, even padding.
// The selector is the earlier *bucket position*, not the smaller token ID.
template<class Fetch>
STRATA_SCREEN_INLINE int bucket_rank(float value, int pos, Fetch fetch) {
    int rank = 0;
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (int j = 0; j < 16; ++j) {
        const float other = fetch(j);
        rank += other > value || (other == value && j < pos);
    }
    return value > -1e30f ? rank : 16;
}

// Input is four unsigned Q6 codes (each <=63). Adding 96 maps them to
// [96,159], so no byte carries. Flipping bit 7 converts to signed [-32,31].
// Subtracting 32 from two halfwords at once would let byte 0 borrow from 2.
STRATA_SCREEN_INLINE uint32_t center_q6(uint32_t codes) {
    return (codes + 0x60606060u) ^ 0x80808080u;
}

// Stable descending insertion, preserving the previous strict comparisons.
// Fixed offsets keep the four entries in registers instead of per-thread
// private scratch. A tie never displaces an earlier candidate.
STRATA_SCREEN_INLINE void insert_four(float (&s)[4], int32_t (&ids)[4], float score, int32_t id) {
    if (score <= s[3]) return;
    if (score > s[2]) {
        s[3] = s[2]; ids[3] = ids[2];
        if (score > s[1]) {
            s[2] = s[1]; ids[2] = ids[1];
            if (score > s[0]) {
                s[1] = s[0]; ids[1] = ids[0];
                s[0] = score; ids[0] = id;
            } else {
                s[1] = score; ids[1] = id;
            }
        } else {
            s[2] = score; ids[2] = id;
        }
    } else {
        s[3] = score; ids[3] = id;
    }
}

struct Winner {
    float score;
    int32_t id;
    uint32_t bad;
};

// Match the existing screened head's nonfinite sentinel, tie-break and
// OR-of-all-candidates guard, even when the winning candidate is finite.
STRATA_SCREEN_INLINE Winner combine(Winner a, Winner b) {
    if (b.score > a.score || (b.score == a.score && b.id < a.id)) {
        a.score = b.score;
        a.id = b.id;
    }
    a.bad |= b.bad;
    return a;
}

}  // namespace strata::kernels::head_screen

#undef STRATA_SCREEN_INLINE
