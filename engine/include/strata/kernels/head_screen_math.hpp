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

// Zero means not observed, 1..16 identify the actual combination captured.
inline uint8_t route(int k, bool wave_rescore, bool wave_pick, bool cached = false) {
    return uint8_t(1 + 8 * int(cached) + (k == 512 ? 4 : 0) + 2 * int(wave_rescore) + int(wave_pick));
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
