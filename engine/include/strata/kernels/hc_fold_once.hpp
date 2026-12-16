// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "strata/kernels/hc_up_exact_q8.hpp"
#include <cmath>
#include <cstdint>

namespace strata::kernels::hc_fold_once {

// Select by full verifier window, never by the width of a split group.
// Neither switch admits final head, draft network, stage split, batch or Prefill.
inline bool requested(const char* single, const char* multi, int rows, bool batch,
                      int64_t begin, int64_t end, int64_t layers) {
    const char* flag = rows == 1 ? single : multi;
    return rows >= 1 && rows <= 3 && flag && flag[0] == '1' && !flag[1] && !batch &&
           begin == 0 && end == 40 && layers == 40;
}

inline constexpr bool permitted(hc_up_exact_q8::Reader reader, bool gfx1101, bool fp16, bool scaled,
                                int n, int hc, int lr) {
    // Use the strictest existing policy even with canonical BF16 Up.
    return !fp16 && !scaled && reader.accepts(gfx1101, n, hc, lr, true);
}

inline bool input_requested(const char* value, bool fold, int64_t words_per_row) {
    return fold && value && value[0] == '1' && !value[1] && words_per_row == 8192;
}

// Select by full window so a one-row subgroup in T2/T3 cannot
// accidentally join the T1 experiment.
inline uint8_t input_mods(const char* down, const char* up, int width) {
    uint8_t mods = 0;
    if (width == 1 && down && down[0] == '1' && !down[1]) mods |= HcInputStage::kDownPair;
    if (width >= 1 && width <= 3 && up && up[0] == '1' && !up[1]) mods |= HcInputStage::kLocalQ8;
    return mods;
}

// Only borrow an entire row-aligned plane. The verifier owns the lifetime
// of the Q|gate tile; also reject overlaps before any in-place residual write.
inline bool input_valid(const HcInputStage& stage, int rows, int rw, const FusedGrArgs* a, const float* scratch) {
    constexpr size_t n = 2048, d = 4*n;
    const auto base = reinterpret_cast<uintptr_t>(stage.data);
    if (!base || (base & 15) || rows < 1 || rows > 3 || rw != 2 || stage.elements < rows*d) return false;
    const size_t bytes = rows*d*sizeof(float);
    if (base > UINTPTR_MAX - bytes) return false;
    const auto overlaps = [=](const void* ptr, size_t length) {
        const auto start = reinterpret_cast<uintptr_t>(ptr);
        return ptr && (start < base ? base - start < length : start - base < bytes);
    };
    if (overlaps(scratch, bytes) || overlaps(a->w_norm, d*sizeof(float)) ||
        overlaps(a->w_down, d*256*sizeof(uint16_t)) || overlaps(a->w_up, d*256*sizeof(uint16_t)) ||
        !a->w_inject || overlaps(a->w_inject, d*4*sizeof(uint16_t))) return false;
    for (int k = 0; k < rows; ++k) {
        const auto& r = a[k];
        if ((r.apply && (r.R != r.R_out || (reinterpret_cast<uintptr_t>(r.R_out) & 15u))) ||
            r.s_down || r.s_up || r.q8_down || r.q8_up || r.q8_inject || r.up_fp16 ||
            overlaps(r.R, d*sizeof(float)) || overlaps(r.R_out, d*sizeof(float)) ||
            overlaps(r.bo_prev, n*sizeof(float)) || overlaps(r.inj_prev, 4*sizeof(float)) ||
            overlaps(r.inject_out, 4*sizeof(float)) || overlaps(r.rs, 4*sizeof(float)) ||
            overlaps(r.lo, 256*sizeof(float)) || overlaps(r.mixed, n*sizeof(float)) ||
            overlaps(r.q8_mixed, n/32*36) || overlaps(r.q8_cnt, n/32*sizeof(unsigned))) return false;
    }
    return true;
}

#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
float input_word(float& r, float norm, bool apply, float b, float gate) {
    if (apply) r = fmaf(b, gate, r);
    return r * norm;
}

// A launch check is not a timing or parity result. Require each half in
// each layer exactly once per group within one record_window. In particular
// a split T=3 window needs both its two-row and its one-row dispatches.
struct Receipt {
    uint64_t seen[2][2]{};
    bool invalid = false;
    void record(int64_t layer, int half, int group = 0) {
        if (layer < 0 || layer >= 40 || half < 0 || half > 1 || group < 0 || group > 1) {
            invalid = true;
            return;
        }
        const uint64_t bit = uint64_t{1} << layer;
        if (seen[group][half] & bit) invalid = true;
        seen[group][half] |= bit;
    }
    bool complete(int groups = 1) const {
        constexpr uint64_t all = (uint64_t{1} << 40) - 1;
        const uint64_t second = groups == 2 ? all : 0;
        return !invalid && (groups == 1 || groups == 2) && seen[0][0] == all && seen[0][1] == all &&
               seen[1][0] == second && seen[1][1] == second;
    }
};

// Swift: store four injection gates per row AFTER all rows' sums of squares.
// Producer CTAs may run in any order; never borrow another row's input.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr int gate_index(int rows, int row, int channel) {
    return 8 * rows + 4 * row + channel;
}

template<int Stride>
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
float reduce(const float* p, const float* rs) {
    float s = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int c = 0; c < 4; ++c)
        s = fmaf(rs[c], p[2*c*Stride] + p[(2*c+1)*Stride], s);
    return s;
}

}  // namespace strata::kernels::hc_fold_once
