// SPDX-License-Identifier: MIT
#pragma once
#include "strata/kernels/guarded_head.hpp"

namespace strata::kernels::q6_head_reduce {
namespace guard = guarded_head;
inline constexpr int width = 2048, vocab = 248320, rows = 32;
inline constexpr int parts = vocab / guard::stripes / rows;
static_assert(guard::stripes * parts * rows == vocab);
constexpr bool shape_ok(int n_in, int n_out, int t) {
    return n_in == width && n_out == vocab && t == 1;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_Q6_REDUCE_HD __host__ __device__
#else
#define STRATA_Q6_REDUCE_HD
#endif
STRATA_Q6_REDUCE_HD constexpr int first(int stripe, int block) {
    return (stripe * parts + block) * rows;
}

// Lanes 0..15 own the sixteen 8-byte ql fragments; 16..23 own qh.
STRATA_Q6_REDUCE_HD constexpr int low_lane(int lane) { return (lane >> 4) * 8 + (lane & 7); }
STRATA_Q6_REDUCE_HD constexpr int high_lane(int lane) { return 16 + (lane >> 4) * 4 + (lane & 3); }

// Start with {-infinity, vocab}. Within one wave logits arrive in token
// order; across waves they do not. Preserve both the first maximal token and
// the nonfinite bit even if it belongs to a losing or all-invalid group.
struct Pick {
    float score;
    int encoded;

    STRATA_Q6_REDUCE_HD void append(float v, uint32_t bits, int i) {
        const bool take = v > score;
        encoded = guard::pack(take ? i : guard::unpack(encoded),
                              guard::is_bad(encoded) || guard::nonfinite(bits));
        if (take) score = v;
    }
    STRATA_Q6_REDUCE_HD void merge(Pick rhs) {
        const int a = guard::unpack(encoded), b = guard::unpack(rhs.encoded);
        const bool take = rhs.score > score || (rhs.score == score && b < a);
        encoded = guard::pack(take ? b : a, guard::is_bad(encoded) || guard::is_bad(rhs.encoded));
        if (take) score = rhs.score;
    }
    STRATA_Q6_REDUCE_HD int result() const {
        const int id = guard::unpack(encoded);
        return id == vocab ? 0 : id;
    }
};
static_assert(sizeof(Pick) == 8);
#undef STRATA_Q6_REDUCE_HD
}  // namespace strata::kernels::q6_head_reduce

namespace strata::kernels {
// A native raw Q6_K target only. Reuses the front of a full logits buffer;
// the caller must mark full logits pending until recomputed.
bool try_q6_head_reduce(const void* weights, const void* xq, float* scratch, int n_in, int n_out, int t,
                        int32_t* out, uint32_t* flags, void* stream);
}  // namespace strata::kernels
