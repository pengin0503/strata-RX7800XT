#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_SHARED_PFG_HD __host__ __device__
#else
#define STRATA_SHARED_PFG_HD
#endif

namespace strata::prefill::shared_pfg {

constexpr int kM = 128, kN = 64, kGroupM = 8;
constexpr int kFeatures = 512, kInput = 2048, kMinTokens = 4096;
struct Origin { int row, feature; };

// Same group-M traversal as pfg, over pairs of 64 gate/up columns.
STRATA_SHARED_PFG_HD constexpr Origin block_origin(int block, int rows) {
    if (rows <= 0 || block < 0) return {0, 0};
    const int mt = (rows - 1) / kM + 1;
    const int nt = kFeatures / kN;
    const int first_m = block / (kGroupM * nt) * kGroupM;
    const int remaining = mt - first_m;
    if (remaining <= 0) return {0, 0};
    const int gm = remaining < kGroupM ? remaining : kGroupM;
    const int rem = block % (kGroupM * nt);
    return {(first_m + rem % gm) * kM, (rem / gm) * kN};
}
STRATA_SHARED_PFG_HD constexpr int output_feature(int lane) { return (lane / 64) * 16 + (lane & 15); }
STRATA_SHARED_PFG_HD constexpr int output_row(int lane, int i, int e) {
    return ((lane >> 5) & 1) * 64 + 16 * i + 2 * e + ((lane >> 4) & 1);
}
STRATA_SHARED_PFG_HD constexpr int weight_stage_row(int lane, bool up) { return output_feature(lane) + (up ? kN : 0); }
STRATA_SHARED_PFG_HD constexpr bool weight_branch(int row) { return row >= kN; }
STRATA_SHARED_PFG_HD constexpr int weight_feature(int row) { return row % kN; }

constexpr int64_t weight_stride(bool pad) { return kInput + (pad ? 64 : 0); }
constexpr bool shape(int64_t t, int64_t n, int64_t k, int64_t scratch, bool pad) {
    return t >= kMinTokens && t <= (int64_t(1) << 30) && n == kFeatures && k == kInput &&
           scratch >= 2 * kFeatures * weight_stride(pad);
}

template<class Exp>
STRATA_SHARED_PFG_HD inline float swiglu_value(float g, float u, Exp exp) { return g / (1.0f + exp(-g)) * u; }

}  // namespace strata::prefill::shared_pfg

#undef STRATA_SHARED_PFG_HD
