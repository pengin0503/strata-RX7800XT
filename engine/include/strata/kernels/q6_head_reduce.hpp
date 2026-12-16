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

// No job crosses a guard stripe: 15520 = 485*32 = 97*160. Layout 3
// keeps layout 2 geometry but moves the Q6 bias into the activation tile.
// Layout 4 additionally assigns each half-block to one 16-lane row.
struct Layout {
    int mode, rows_per_wave, parts_per_stripe;
    STRATA_Q6_REDUCE_HD constexpr int start(int stripe, int part) const {
        return (stripe * parts_per_stripe + part) * rows_per_wave;
    }
};
inline constexpr int num_layouts = 5;
constexpr Layout for_mode(int mode) {
    if (mode >= 2 && mode < num_layouts) return {mode, 5 * rows, parts / 5};
    return {mode == 1 ? 1 : 0, rows, parts};
}
constexpr Layout layout(const char* flag) {
    return for_mode(flag && *flag && !flag[1] ? *flag - '0' : 0);
}
static_assert(parts % 5 == 0);

// Adapt the signed DP4A correction from ggml-org/llama.cpp at
// 15f00d21603db490f0a563b12e85080ae44a91d6, ggml/src/ggml-cuda/vecdotq.cuh
// (vec_dot_q6_K_q8_1_impl_mmvq; MIT, see engine/third_party/ggml/LICENSE).
// One pair of corrections per activation octet, not per weight row.
// Dot accepts signed bytes, so raw codes 0..63 work unchanged. Even the
// loose bound 8 * (63 + 32) * 128 fits int32, before the first FP op.
template<class Dot>
STRATA_Q6_REDUCE_HD inline int activation_bias(uint64_t x, Dot dot) {
    constexpr int minus32 = int(0xe0e0e0e0u);
    return dot(minus32, int(x >> 32), dot(minus32, int(uint32_t(x)), 0));
}
template<class Dot>
STRATA_Q6_REDUCE_HD inline int biased_dot(uint64_t lo, uint64_t hi, int ns, int hs, uint64_t x, int bias, Dot dot) {
    const auto codes = [=](uint32_t l, uint32_t h) {
        return int(((l >> ns) & 0x0f0f0f0fu) | (((h >> hs) & 0x03030303u) << 4));
    };
    const int first = dot(codes(uint32_t(lo), uint32_t(hi)), int(uint32_t(x)), bias);
    return dot(codes(uint32_t(lo >> 32), uint32_t(hi >> 32)), int(x >> 32), first);
}

// Two 16-lane rows can exchange QL, QH and signed scales locally.
// In each, 0..7 carry QL, 8..11 QH, 12 scales. Lane 13 in the first
// row owns the halfword scale d at the tail of the same 210-byte block.
inline constexpr int row_d_owner = 13;
inline constexpr uint32_t row_ql = 0x76543210u, row_qh = 0xba98ba98u, row_scale = 0xccccccccu;
STRATA_Q6_REDUCE_HD constexpr int row_owner_offset(int lane) {
    const int h = lane >> 4, l = lane & 15;
    if (l < 8) return 64 * h + 8 * l;
    if (l < 12) return 128 + 32 * h + 8 * (l - 8);
    if (l == 12) return 192 + 8 * h;
    return lane == row_d_owner ? 202 : -1;
}

// A 27th halfword-aligned owner backs up six bytes to include the FP16
// superblock scale without touching the next block, even for the last row.
STRATA_Q6_REDUCE_HD constexpr int owner_offset(int lane) { return lane == 26 ? 202 : lane * 8; }

// Lanes 0..15 own the sixteen 8-byte ql fragments; 16..23 own qh.
STRATA_Q6_REDUCE_HD constexpr int low_lane(int lane) { return (lane >> 4) * 8 + (lane & 7); }
STRATA_Q6_REDUCE_HD constexpr int high_lane(int lane) { return 16 + (lane >> 4) * 4 + (lane & 3); }

// Full-logit Q6_K v1: the two remaining 8-byte owners hold all 16
// signed scales. GGUF is little endian, one scale per two lanes.
STRATA_Q6_REDUCE_HD constexpr int scale_lane(int lane) { return 24 + (lane >> 4); }
STRATA_Q6_REDUCE_HD constexpr int scale_byte(uint64_t scales, int lane) {
    return int(int8_t(scales >> (((lane >> 1) & 7) * 8)));
}
// Require a whole number of Wave32 jobs; partial workgroups are OK.
constexpr int wide_rows(const char* flag, int n_in, int n_out, int t) {
    if (!flag || (flag[0] != '1' && flag[0] != '2') || flag[1] ||
        n_in != width || n_out < 65536 || n_out > guard::max_vocab || t < 1 || t > 3) return 0;
    const int count = flag[0] - '0';
    return n_out % count == 0 ? count : 0;
}

// The verifier can observe its own native projection without routing
// around native_mmvq's packed, tensor-core or interleaved precedence.
enum class WideRoute : uint8_t { other, raw_v1, wide1, wide2, probe_fallback };
inline thread_local WideRoute* current_wide_observer = nullptr;
class ObserveWideRoute {
public:
    explicit ObserveWideRoute(WideRoute* out) : prev_(current_wide_observer) { current_wide_observer = out; }
    ~ObserveWideRoute() { current_wide_observer = prev_; }
    ObserveWideRoute(const ObserveWideRoute&) = delete;
    ObserveWideRoute& operator=(const ObserveWideRoute&) = delete;
private:
    WideRoute* prev_;
};
inline void note_wide_route(WideRoute route) {
    if (current_wide_observer) *current_wide_observer = route;
}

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
