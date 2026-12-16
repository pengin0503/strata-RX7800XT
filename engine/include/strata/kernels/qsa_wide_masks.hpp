// Exact weighted emit from the Wave32 wide QSA selector's cached class masks.
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_QSA_MASK_HD __host__ __device__
#else
#define STRATA_QSA_MASK_HD
#endif

namespace strata::kernels {

// Separate decode-only 0/1 trial: the existing legacy switch also
// controls prefill and therefore cannot isolate a decode A/B.
inline constexpr int qsa_verify_masks_mode(const char* flag) {
    return flag && (flag[0] == '0' || flag[0] == '1') && !flag[1] ? flag[0] - '0' : -1;
}

struct QsaWideMasks {
    static constexpr int kLanes = 32;
    static constexpr int kMaxBlocks = 1 << 18; // four cells per block, up to 1M live cells
    static constexpr int kMaxPitch = kMaxBlocks + 2;
    // Eight rounds at 1M. Cover the two padding blocks too so even a
    // direct API caller using the whole accepted pitch never drops a block.
    static constexpr int kRounds = (kMaxPitch + kLanes * kLanes * 32 - 1) / (kLanes * kLanes * 32);
    uint32_t gt, eq;               // strict winners and equal threshold, disjoint
    uint32_t tail_bit;             // at most one lane names an incomplete last block
    int tail_cells;
    struct Pick { int before, count; };

    STRATA_QSA_MASK_HD static constexpr int tiles_per_wave(int blocks) {
        return (blocks + kLanes * 32 - 1) / (kLanes * 32);
    }
    STRATA_QSA_MASK_HD static inline int popc(uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        return __popc(v);
#else
        v -= (v >> 1) & 0x55555555u;
        v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
        v = (v + (v >> 4)) & 0x0f0f0f0fu;
        return (int) ((v * 0x01010101u) >> 24);
#endif
    }
    STRATA_QSA_MASK_HD inline int cells(uint32_t mask) const {
        return 4 * popc(mask) - ((mask & tail_bit) ? 4 - tail_cells : 0);
    }
    STRATA_QSA_MASK_HD inline Pick lane(int i, int eq_left) const {
        const uint32_t bit = uint32_t{1} << i, prior = bit - 1;
        const int eq_before = cells(eq & prior);
        const int take_before = eq_left < eq_before ? eq_left : eq_before;
        const int left = eq_left - take_before;
        const int w = tail_bit & bit ? tail_cells : 4;
        const int count = gt & bit ? w : eq & bit ? (left < w ? left : w) : 0;
        return {cells(gt & prior) + take_before, count};
    }
};

}  // namespace strata::kernels

#undef STRATA_QSA_MASK_HD
