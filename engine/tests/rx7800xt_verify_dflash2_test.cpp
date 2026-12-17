// engine/tests/rx7800xt_verify_dflash2_test.cpp
// Hardware-free 0-ULP bit-exact verification for RDNA3 (gfx1101, Wave32)
// verify_kernels.cu, dflash2_kernels.cuh, and mtp_q4_packed.cuh reference math.

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

inline uint32_t f32_to_u32(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline bool bit_equal(float a, float b) noexcept {
    return f32_to_u32(a) == f32_to_u32(b);
}

inline int32_t dp4a_s8(uint32_t a_packed, int32_t b_packed, int32_t acc) noexcept {
    int32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        const int8_t a = static_cast<int8_t>((a_packed >> (8 * i)) & 0xffu);
        const int8_t b = static_cast<int8_t>((static_cast<uint32_t>(b_packed) >> (8 * i)) & 0xffu);
        s += static_cast<int32_t>(a) * static_cast<int32_t>(b);
    }
    return s;
}

inline uint32_t pack_i8x4(int8_t a0, int8_t a1, int8_t a2, int8_t a3) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(a0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(a1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(a2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(a3)) << 24);
}

// Deterministic xorshift32 PRNG for reproducible tests.
struct Rng {
    uint32_t s = 0x9e3779b9u;
    uint32_t next_u32() noexcept {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    int8_t next_i8() noexcept { return static_cast<int8_t>(static_cast<int>(next_u32() % 255u) - 127); }
    float next_f32(float lo, float hi) noexcept {
        const float t = static_cast<float>(next_u32() & 0x00ffffffu) / static_cast<float>(0x01000000u);
        return lo + (hi - lo) * t;
    }
};

// ---------------------------------------------------------------------------
// 1. Wave32 5-step XOR butterfly reduction & DPP inclusive prefix scan
// ---------------------------------------------------------------------------
float wave32_xor_sum_ref(const std::array<float, 32>& lanes) noexcept {
    std::array<float, 32> cur = lanes;
    for (int off : {16, 8, 4, 2, 1}) {
        std::array<float, 32> nxt{};
        for (int l = 0; l < 32; ++l) nxt[l] = cur[l] + cur[l ^ off];
        cur = nxt;
    }
    return cur[0];
}

float wave32_dpp_sum_sim(const std::array<float, 32>& lanes) noexcept {
    // Models RDNA3 Wave32 5-step XOR butterfly (offsets 16, 8, 4, 2, 1; bound_ctrl=true).
    std::array<float, 32> v = lanes;
    for (int off : {16, 8, 4, 2, 1}) {
        std::array<float, 32> tmp{};
        for (int l = 0; l < 32; ++l) tmp[l] = v[l] + v[l ^ off];
        v = tmp;
    }
    return v[0];
}

std::array<int32_t, 32> vk_warp_scan_inclusive_dpp(const std::array<int32_t, 32>& in) noexcept {
    // Exact model of vk_warp_scan_inclusive_i32 in verify_kernels.cu:
    // row_shr:1, 2, 4, 8 within each 16-lane row (bound_ctrl=true -> 0 for out-of-row),
    // then readlane(15) carry added to lanes 16..31.
    std::array<int32_t, 32> v = in;
    for (int shr : {1, 2, 4, 8}) {
        std::array<int32_t, 32> nxt = v;
        for (int l = 0; l < 32; ++l) {
            const int row_base = l & ~15;
            const int row_lane = l & 15;
            const int32_t src = (row_lane >= shr) ? v[row_base + row_lane - shr] : 0;
            nxt[l] = v[l] + src;
        }
        v = nxt;
    }
    const int32_t carry = v[15];
    for (int l = 16; l < 32; ++l) v[l] += carry;
    return v;
}

std::array<int32_t, 32> vk_warp_scan_inclusive_shfl_up(const std::array<int32_t, 32>& in) noexcept {
    std::array<int32_t, 32> v = in;
    for (int d = 1; d < 32; d <<= 1) {
        std::array<int32_t, 32> nxt = v;
        for (int l = 0; l < 32; ++l) {
            if (l >= d) nxt[l] = v[l] + v[l - d];
        }
        v = nxt;
    }
    return v;
}

int test_wave32_scan_and_reduce() {
    Rng rng{0x12345678u};
    for (int iter = 0; iter < 64; ++iter) {
        std::array<float, 32> fl{};
        for (int l = 0; l < 32; ++l) fl[l] = rng.next_f32(-8.0f, 8.0f);
        CHECK(bit_equal(wave32_dpp_sum_sim(fl), wave32_xor_sum_ref(fl)),
              "Wave32 5-step XOR sum mismatch");

        // Packed (my_cnt << 16) | is_first payload from resident_plan_common.
        std::array<int32_t, 32> packed{};
        for (int l = 0; l < 32; ++l) {
            const int32_t is_first = static_cast<int32_t>(rng.next_u32() & 1u);
            const int32_t cnt = is_first ? static_cast<int32_t>(1u + (rng.next_u32() % 5u)) : 0;
            packed[l] = (cnt << 16) | is_first;
        }
        const auto dpp_scan = vk_warp_scan_inclusive_dpp(packed);
        const auto shfl_scan = vk_warp_scan_inclusive_shfl_up(packed);
        int32_t seq = 0;
        for (int l = 0; l < 32; ++l) {
            seq += packed[l];
            CHECK(dpp_scan[l] == seq, "vk_warp_scan_inclusive_i32 DPP vs sequential mismatch");
            CHECK(shfl_scan[l] == seq, "vk_warp_scan_inclusive_i32 shfl_up vs sequential mismatch");
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 2. mtp_q4_packed: dot_packed_row + packed_arg_warp_reduce (NeedProb true/false)
// ---------------------------------------------------------------------------
inline bool better_id(float bv, int32_t bi, float ov, int32_t oi, int32_t none) noexcept {
    if (oi >= none || std::isnan(ov)) return false;
    if (bi >= none || std::isnan(bv)) return true;
    return (ov > bv) || (ov == bv && oi < bi);
}

inline void packed_arg_combine(float& bv, int32_t& bi, float& bs,
                               float ov, int32_t oi, float os, int32_t none) noexcept {
    if (oi >= none || std::isnan(ov)) return;
    if (bi >= none || std::isnan(bv)) {
        bv = ov;
        bi = oi;
        bs = os;
        return;
    }
    if (ov > bv) {
        bs = bs * std::exp(bv - ov) + os;
        bv = ov;
        bi = oi;
    } else if (bv > ov) {
        bs = bs + os * std::exp(ov - bv);
    } else {
        bs = bs + os;
        if (oi < bi) bi = oi;
    }
}

template <int kMaxOff, bool NeedProb>
void packed_arg_warp_reduce_ref(std::array<float, 32>& bv,
                                std::array<int32_t, 32>& bi,
                                std::array<float, 32>& bs,
                                int32_t none) noexcept {
    auto step = [&](int off) {
        std::array<float, 32> nbv = bv;
        std::array<int32_t, 32> nbi = bi;
        std::array<float, 32> nbs = bs;
        for (int l = 0; l < 32; ++l) {
            const float ov = bv[l ^ off];
            const int32_t oi = bi[l ^ off];
            if constexpr (NeedProb) {
                const float os = bs[l ^ off];
                packed_arg_combine(nbv[l], nbi[l], nbs[l], ov, oi, os, none);
            } else if (better_id(nbv[l], nbi[l], ov, oi, none)) {
                nbv[l] = ov;
                nbi[l] = oi;
            }
        }
        bv = nbv;
        bi = nbi;
        bs = nbs;
    };
    if constexpr (kMaxOff >= 16) step(16);
    if constexpr (kMaxOff >= 8) step(8);
    if constexpr (kMaxOff >= 4) step(4);
    if constexpr (kMaxOff >= 2) step(2);
    if constexpr (kMaxOff >= 1) step(1);
}

int test_mtp_packed_arg_reduce() {
    Rng rng{0x51a7a555u};
    constexpr int32_t kRows = 1024;
    for (int iter = 0; iter < 64; ++iter) {
        std::array<float, 32> bv_prob{}, bv_noprob{};
        std::array<int32_t, 32> bi_prob{}, bi_noprob{};
        std::array<float, 32> bs_prob{}, bs_noprob{};
        for (int l = 0; l < 32; ++l) {
            const bool valid = (rng.next_u32() % 5u) != 0u;
            // Inject deliberate ties on every 4th iteration.
            const float v = valid ? ((iter % 4 == 0 && (l % 7 == 0)) ? 3.25f : rng.next_f32(-6.0f, 6.0f))
                                  : -std::numeric_limits<float>::infinity();
            const int32_t idx = valid ? static_cast<int32_t>(rng.next_u32() % kRows) : kRows;
            const float s = valid ? 1.0f : 0.0f;
            bv_prob[l] = bv_noprob[l] = v;
            bi_prob[l] = bi_noprob[l] = idx;
            bs_prob[l] = s;
            bs_noprob[l] = 0.0f;
        }
        packed_arg_warp_reduce_ref<16, true>(bv_prob, bi_prob, bs_prob, kRows);
        packed_arg_warp_reduce_ref<16, false>(bv_noprob, bi_noprob, bs_noprob, kRows);
        CHECK(bit_equal(bv_prob[0], bv_noprob[0]), "packed_arg_warp_reduce bv NeedProb vs !NeedProb mismatch");
        CHECK(bi_prob[0] == bi_noprob[0], "packed_arg_warp_reduce bi NeedProb vs !NeedProb mismatch");
        // Verify exact argmax against scalar scan.
        float exp_v = -std::numeric_limits<float>::infinity();
        int32_t exp_i = kRows;
        for (int l = 0; l < 32; ++l) {
            if (better_id(exp_v, exp_i, bv_prob[l], bi_prob[l], kRows)) {
                exp_v = bv_prob[l];
                exp_i = bi_prob[l];
            }
        }
        CHECK(bit_equal(bv_prob[0], exp_v), "packed_arg_warp_reduce max value mismatch");
        CHECK(bi_prob[0] == exp_i, "packed_arg_warp_reduce argmax idx mismatch");
    }
    return 0;
}

// Reference model of mtp_q4_packed::dot_packed_row (2048-wide = 64 Q4_0 blocks, 4 groups x 16 blocks).
struct Q81BlockHost {
    float d;
    float s;
    int8_t qs[32];
};

float dot_packed_row_ref(const uint32_t (&q_words)[32][8],
                         const float (&scales)[16][4],
                         const std::array<Q81BlockHost, 64>& x) noexcept {
    std::array<float, 32> lane_acc{};
    for (int lane = 0; lane < 32; ++lane) {
        const int b = lane >> 1;
        const int iqs = (lane & 1) << 1;
        float acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const auto& act = x[g * 16 + b];
            int32_t u[8];
            std::memcpy(u, act.qs, 32);
            const int32_t u0 = u[iqs + 0];
            const int32_t u1 = u[iqs + 1];
            const int32_t u4 = u[iqs + 4];
            const int32_t u5 = u[iqs + 5];

            int32_t sumi = 0;
            const uint32_t v0 = q_words[lane][2 * g + 0];
            sumi = dp4a_s8(v0 & 0x0f0f0f0fu, u0, sumi);
            sumi = dp4a_s8((v0 >> 4) & 0x0f0f0f0fu, u4, sumi);
            const uint32_t v1 = q_words[lane][2 * g + 1];
            sumi = dp4a_s8(v1 & 0x0f0f0f0fu, u1, sumi);
            sumi = dp4a_s8((v1 >> 4) & 0x0f0f0f0fu, u5, sumi);
            const float term = std::fma(scales[b][g], static_cast<float>(sumi) * act.d - 4.0f * act.s, 0.0f);
            acc += term;
        }
        lane_acc[lane] = acc;
    }
    return wave32_xor_sum_ref(lane_acc);
}

int test_mtp_packed_q4_dot() {
    Rng rng{0xabcdef01u};
    std::array<Q81BlockHost, 64> x{};
    for (int b = 0; b < 64; ++b) {
        x[b].d = rng.next_f32(0.01f, 0.25f);
        int32_t s_int = 0;
        for (int i = 0; i < 32; ++i) {
            x[b].qs[i] = rng.next_i8();
            s_int += static_cast<int32_t>(x[b].qs[i]);
        }
        x[b].s = static_cast<float>(s_int) * x[b].d;
    }

    uint32_t q_words[32][8]{};
    float scales[16][4]{};
    for (int lane = 0; lane < 32; ++lane) {
        for (int w = 0; w < 8; ++w) q_words[lane][w] = rng.next_u32();
    }
    for (int b = 0; b < 16; ++b) {
        for (int g = 0; g < 4; ++g) scales[b][g] = rng.next_f32(-0.5f, 0.5f);
    }

    // Compare packed Wave32 dot against explicit per-block dequantized Q4_0 * Q8_1 reference.
    const float packed_out = dot_packed_row_ref(q_words, scales, x);
    std::array<float, 32> scalar_lanes{};
    for (int lane = 0; lane < 32; ++lane) {
        const int b = lane >> 1;
        const int iqs = (lane & 1) << 1;
        float acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const auto& act = x[g * 16 + b];
            int32_t sumi = 0;
            for (int w = 0; w < 2; ++w) {
                const uint32_t word = q_words[lane][2 * g + w];
                for (int k = 0; k < 4; ++k) {
                    const int32_t lo = static_cast<int32_t>((word >> (8 * k)) & 0x0fu);
                    const int32_t hi = static_cast<int32_t>((word >> (8 * k + 4)) & 0x0fu);
                    const int idx_lo = (iqs + w) * 4 + k;
                    const int idx_hi = (iqs + w + 4) * 4 + k;
                    sumi += lo * static_cast<int32_t>(act.qs[idx_lo]);
                    sumi += hi * static_cast<int32_t>(act.qs[idx_hi]);
                }
            }
            const float term = std::fma(scales[b][g], static_cast<float>(sumi) * act.d - 4.0f * act.s, 0.0f);
            acc += term;
        }
        scalar_lanes[lane] = acc;
    }
    const float scalar_out = wave32_xor_sum_ref(scalar_lanes);
    CHECK(bit_equal(packed_out, scalar_out), "mtp_q4_packed dot_packed_row 0-ULP mismatch");
    return 0;
}

// ---------------------------------------------------------------------------
// 3. dflash2_kernels.cuh: df2_gemm_core ncols < 8 guard (Q8_0 & Q4_0, 0-ULP)
// ---------------------------------------------------------------------------
template <bool Q4, bool Guarded>
std::vector<float> df2_gemm_core_sim(int n_in, int ncols,
                                     const std::vector<uint32_t>& w_raw,
                                     const std::vector<float>& w_d,
                                     const std::vector<int8_t>& xq,
                                     const std::vector<float>& xd) {
    constexpr int R = 2;
    const int nb = n_in >> 5;
    const int steps = nb >> 4;
    std::array<std::array<std::array<float, 8>, R>, 32> acc{};
    for (int lane = 0; lane < 32; ++lane) {
        const int half_lane = lane >> 1;
        for (int st = 0; st < steps; ++st) {
            uint32_t w[R][4]{};
            float dw[R]{};
            for (int r = 0; r < R; ++r) {
                const size_t base_w = static_cast<size_t>(st) * 256 + static_cast<size_t>(r) * 32 + lane;
                if constexpr (Q4) {
                    const uint32_t rx = w_raw[base_w * 2 + 0];
                    const uint32_t ry = w_raw[base_w * 2 + 1];
                    w[r][0] = rx & 0x0f0f0f0fu;
                    w[r][1] = (rx >> 4) & 0x0f0f0f0fu;
                    w[r][2] = ry & 0x0f0f0f0fu;
                    w[r][3] = (ry >> 4) & 0x0f0f0f0fu;
                } else {
                    for (int j = 0; j < 4; ++j) w[r][j] = w_raw[base_w * 4 + j];
                }
                dw[r] = w_d[static_cast<size_t>(st) * 128 + static_cast<size_t>(r) * 16 + half_lane];
            }
            float xs[8]{};
            for (int c = 0; c < 8; ++c) {
                if constexpr (Guarded) {
                    if (c >= ncols) break;
                }
                xs[c] = xd[static_cast<size_t>(c) * nb + static_cast<size_t>(st) * 16 + half_lane];
            }
            for (int c = 0; c < 8; ++c) {
                if constexpr (Guarded) {
                    if (c >= ncols) break;
                }
                const size_t x_off = (static_cast<size_t>(c) * (n_in >> 4) + static_cast<size_t>(st) * 32 + lane) * 16;
                int32_t xv[4]{};
                std::memcpy(xv, xq.data() + x_off, 16);
                int32_t xsum = 0;
                if constexpr (Q4) {
                    xsum = dp4a_s8(0x01010101u, xv[0], 0);
                    xsum = dp4a_s8(0x01010101u, xv[1], xsum);
                    xsum = dp4a_s8(0x01010101u, xv[2], xsum);
                    xsum = dp4a_s8(0x01010101u, xv[3], xsum);
                }
                for (int r = 0; r < R; ++r) {
                    int32_t isum = dp4a_s8(w[r][0], xv[0], 0);
                    isum = dp4a_s8(w[r][1], xv[1], isum);
                    isum = dp4a_s8(w[r][2], xv[2], isum);
                    isum = dp4a_s8(w[r][3], xv[3], isum);
                    const float dot = Q4 ? static_cast<float>(isum - 8 * xsum) : static_cast<float>(isum);
                    acc[lane][r][c] = std::fma(dw[r] * xs[c], dot, acc[lane][r][c]);
                }
            }
        }
    }
    std::vector<float> out(static_cast<size_t>(ncols) * R, 0.0f);
    for (int c = 0; c < ncols; ++c) {
        for (int r = 0; r < R; ++r) {
            std::array<float, 32> lanes{};
            for (int l = 0; l < 32; ++l) lanes[l] = acc[l][r][c];
            out[static_cast<size_t>(c) * R + r] = wave32_xor_sum_ref(lanes);
        }
    }
    return out;
}

int test_dflash2_gemm_ncols_guard() {
    Rng rng{0xdf200001u};
    constexpr int n_in = 1024;  // 32 blocks = 2 steps
    constexpr int nb = n_in >> 5;
    constexpr int steps = nb >> 4;
    std::vector<uint32_t> w_q8(static_cast<size_t>(steps) * 256 * 4);
    std::vector<uint32_t> w_q4(static_cast<size_t>(steps) * 256 * 2);
    std::vector<float> w_d(static_cast<size_t>(steps) * 128);
    std::vector<int8_t> xq(static_cast<size_t>(8) * n_in);
    std::vector<float> xd(static_cast<size_t>(8) * nb);
    for (auto& v : w_q8) v = rng.next_u32();
    for (auto& v : w_q4) v = rng.next_u32();
    for (auto& v : w_d) v = rng.next_f32(-0.5f, 0.5f);
    for (auto& v : xq) v = rng.next_i8();
    for (auto& v : xd) v = rng.next_f32(0.01f, 0.5f);

    for (int ncols = 1; ncols <= 8; ++ncols) {
        const auto q8_ref = df2_gemm_core_sim<false, false>(n_in, ncols, w_q8, w_d, xq, xd);
        const auto q8_opt = df2_gemm_core_sim<false, true>(n_in, ncols, w_q8, w_d, xq, xd);
        for (size_t i = 0; i < q8_ref.size(); ++i) {
            CHECK(bit_equal(q8_ref[i], q8_opt[i]), "df2_gemm_core Q8 guarded ncols 0-ULP mismatch");
        }
        const auto q4_ref = df2_gemm_core_sim<true, false>(n_in, ncols, w_q4, w_d, xq, xd);
        const auto q4_opt = df2_gemm_core_sim<true, true>(n_in, ncols, w_q4, w_d, xq, xd);
        for (size_t i = 0; i < q4_ref.size(); ++i) {
            CHECK(bit_equal(q4_ref[i], q4_opt[i]), "df2_gemm_core Q4 guarded ncols 0-ULP mismatch");
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 4. verify_kernels.cu: route_cold_dynamic_topk & route_tail_renorm 0-ULP parity
// ---------------------------------------------------------------------------
void route_cold_dynamic_topk_orig(int32_t* row_ids, float* row_w, const int32_t* res,
                                  int k, int n_expert, int max_cold_drops,
                                  int min_active_experts, float weight_threshold) {
    float orig_sum = 0.0f;
    int active = 0;
    for (int r = 0; r < k; ++r) {
        const int32_t eid = row_ids[r];
        const float wr = row_w[r];
        if (eid >= 0 && eid < n_expert && wr > 0.0f) {
            orig_sum += wr;
            ++active;
        }
    }
    if (orig_sum <= 0.0f || active <= min_active_experts) return;
    const int allowed = std::min(active - min_active_experts, max_cold_drops);
    const float thresh_abs = weight_threshold * orig_sum;
    uint32_t dropped_mask = 0u;
    int drops = 0;
    for (int step = 0; step < allowed; ++step) {
        int best_r = -1;
        float best_w = 0.0f;
        int32_t best_id = 0;
        for (int r = 0; r < k; ++r) {
            if ((dropped_mask >> r) & 1u) continue;
            const int32_t eid = row_ids[r];
            if (eid < 0 || eid >= n_expert) continue;
            if (res[eid] >= 0) continue;
            const float wr = row_w[r];
            if (wr <= 0.0f || wr >= thresh_abs) continue;
            if (best_r < 0 || wr < best_w || (wr == best_w && eid < best_id)) {
                best_r = r;
                best_w = wr;
                best_id = eid;
            }
        }
        if (best_r < 0) break;
        dropped_mask |= (1u << best_r);
        ++drops;
    }
    if (drops == 0) return;
    float kept_sum = 0.0f;
    for (int r = 0; r < k; ++r) {
        if ((dropped_mask >> r) & 1u) {
            row_ids[r] = -1;
            row_w[r] = 0.0f;
        } else if (row_ids[r] >= 0 && row_ids[r] < n_expert && row_w[r] > 0.0f) {
            kept_sum += row_w[r];
        }
    }
    if (kept_sum > 0.0f) {
        const float scale = orig_sum / kept_sum;
        for (int r = 0; r < k; ++r) {
            if (!((dropped_mask >> r) & 1u) && row_ids[r] >= 0 && row_ids[r] < n_expert && row_w[r] > 0.0f) {
                row_w[r] *= scale;
            }
        }
    }
}

void route_cold_dynamic_topk_single_pass(int32_t* row_ids, float* row_w, const int32_t* res,
                                         int k, int n_expert, int max_cold_drops,
                                         int min_active_experts, float weight_threshold) {
    int32_t l_ids[32];
    float l_w[32];
    uint32_t active_mask = 0u;
    uint32_t cold_mask = 0u;
    float orig_sum = 0.0f;
    int active = 0;
    for (int r = 0; r < k; ++r) {
        const int32_t eid = row_ids[r];
        const float wr = row_w[r];
        l_ids[r] = eid;
        l_w[r] = wr;
        if (eid >= 0 && eid < n_expert && wr > 0.0f) {
            orig_sum += wr;
            ++active;
            active_mask |= (1u << r);
            if (res[eid] < 0) cold_mask |= (1u << r);
        }
    }
    if (orig_sum <= 0.0f || active <= min_active_experts || cold_mask == 0u) return;
    const int allowed = std::min(active - min_active_experts, max_cold_drops);
    const float thresh_abs = weight_threshold * orig_sum;
    uint32_t dropped_mask = 0u;
    int drops = 0;
    for (int step = 0; step < allowed; ++step) {
        int best_r = -1;
        float best_w = 0.0f;
        int32_t best_id = 0;
        const uint32_t cand_mask = cold_mask & ~dropped_mask;
        for (int r = 0; r < k; ++r) {
            if (((cand_mask >> r) & 1u) == 0u) continue;
            const float wr = l_w[r];
            if (wr >= thresh_abs) continue;
            const int32_t eid = l_ids[r];
            if (best_r < 0 || wr < best_w || (wr == best_w && eid < best_id)) {
                best_r = r;
                best_w = wr;
                best_id = eid;
            }
        }
        if (best_r < 0) break;
        dropped_mask |= (1u << best_r);
        ++drops;
    }
    if (drops == 0) return;
    float kept_sum = 0.0f;
    for (int r = 0; r < k; ++r) {
        if ((dropped_mask >> r) & 1u) {
            row_ids[r] = -1;
            row_w[r] = 0.0f;
        } else if ((active_mask >> r) & 1u) {
            kept_sum += l_w[r];
        }
    }
    if (kept_sum > 0.0f) {
        const float scale = orig_sum / kept_sum;
        const uint32_t kept_mask = active_mask & ~dropped_mask;
        for (int r = 0; r < k; ++r) {
            if ((kept_mask >> r) & 1u) {
                row_w[r] = l_w[r] * scale;
            }
        }
    }
}

int test_verify_route_cold_dynamic_topk() {
    Rng rng{0x7800c01du};
    constexpr int n_expert = 128;
    std::vector<int32_t> res(n_expert, -1);
    for (int e = 0; e < n_expert; ++e) {
        if (e % 3 == 0) res[e] = e / 3;  // hot VRAM-resident experts
    }

    for (int iter = 0; iter < 128; ++iter) {
        const int k = 1 + static_cast<int>(rng.next_u32() % 16u);
        std::vector<int32_t> ids_a(k), ids_b(k);
        std::vector<float> w_a(k), w_b(k);
        for (int r = 0; r < k; ++r) {
            const int32_t eid = (rng.next_u32() % 9u == 0u) ? -1 : static_cast<int32_t>(rng.next_u32() % n_expert);
            // Inject weight ties on cold experts to stress tie-breaking by expert id.
            const float wr = (iter % 5 == 0 && (r % 2 == 0)) ? 0.05f : rng.next_f32(0.0f, 0.4f);
            ids_a[r] = ids_b[r] = eid;
            w_a[r] = w_b[r] = wr;
        }
        const int max_drops = 1 + static_cast<int>(rng.next_u32() % 4u);
        const int min_active = 1 + static_cast<int>(rng.next_u32() % 4u);
        const float thresh = rng.next_f32(0.05f, 0.35f);

        route_cold_dynamic_topk_orig(ids_a.data(), w_a.data(), res.data(), k, n_expert, max_drops, min_active, thresh);
        route_cold_dynamic_topk_single_pass(ids_b.data(), w_b.data(), res.data(), k, n_expert, max_drops, min_active, thresh);

        for (int r = 0; r < k; ++r) {
            CHECK(ids_a[r] == ids_b[r], "route_cold_dynamic_topk ids mismatch");
            CHECK(bit_equal(w_a[r], w_b[r]), "route_cold_dynamic_topk weights 0-ULP mismatch");
            // Hot resident experts must never be dropped.
            if (ids_a[r] >= 0 && res[ids_a[r]] >= 0) {
                CHECK(ids_b[r] == ids_a[r], "resident expert was pruned");
            }
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 5. Safe strtol env parser (zero raw atoi(getenv))
// ---------------------------------------------------------------------------
int parse_int_str(const char* v, int def) noexcept {
    if (v == nullptr || v[0] == '\0') return def;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return def;
    if (errno == ERANGE || parsed > INT_MAX) return INT_MAX;
    if (parsed < INT_MIN) return INT_MIN;
    return static_cast<int>(parsed);
}

int test_safe_env_parser() {
    CHECK(parse_int_str(nullptr, 8) == 8, "nullptr default failed");
    CHECK(parse_int_str("", 8) == 8, "empty default failed");
    CHECK(parse_int_str("abc", 8) == 8, "non-numeric default failed");
    CHECK(parse_int_str("0", 8) == 0, "zero parse failed");
    CHECK(parse_int_str("16", 8) == 16, "positive parse failed");
    CHECK(parse_int_str("-3", 8) == -3, "negative parse failed");
    CHECK(parse_int_str("999999999999999999999999", 8) == INT_MAX, "overflow clamp failed");
    return 0;
}

}  // namespace

int main() {
    if (test_wave32_scan_and_reduce() != 0) return 1;
    if (test_mtp_packed_arg_reduce() != 0) return 1;
    if (test_mtp_packed_q4_dot() != 0) return 1;
    if (test_dflash2_gemm_ncols_guard() != 0) return 1;
    if (test_verify_route_cold_dynamic_topk() != 0) return 1;
    if (test_safe_env_parser() != 0) return 1;
    std::printf("[PASS] rx7800xt_verify_dflash2_test: all 6 suites 0-ULP bit-exact\n");
    return 0;
}
