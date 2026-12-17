// engine/tests/rx7800xt_kv_q8_stream_test.cpp
// R51 Stream 3: 0-ULP bit-exact host parity test for RX 7800 XT (gfx1101, Wave32)
// KV Q8 / Q4_0 / TQ4 pack/unpack, Wave32 5-step reductions, cold Q4_64 LUT expansion,
// Wave32 DPP inclusive scan, and zero-length / redundant write guards.

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_cold_q4.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/octave_kv_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using strata::kernels::block_q4_0;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;
using strata::kernels::kv_q4_expand;
using strata::kernels::kv_q4_nibble;
using strata::kernels::kv_q4_pair;
using strata::kernels::KvColdSpan;
using strata::kernels::QK4_0;

constexpr int kWave32 = 32;
constexpr int kQ8Group = 64;
constexpr float kQ8Fp16MinSubnormal = 5.960464477539063e-8f;
constexpr float kQ8Fp16MaxFinite = 515.5f;
constexpr float kQ4Fp16MinSubnormal = 5.960464477539063e-8f;
constexpr float kQ4Fp16MaxFinite = 8188.0f;

#define CHECK_EQ(a, b, msg)                                                                           \
    do {                                                                                              \
        const auto _va = (a);                                                                         \
        const auto _vb = (b);                                                                         \
        if (_va != _vb) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (got %lld, expected %lld)\n", __FILE__, __LINE__,  \
                         (msg), static_cast<long long>(_va), static_cast<long long>(_vb));            \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                                         \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                    \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

inline float sanitize_finite(float x) {
    return std::isfinite(x) ? x : 0.0f;
}

inline float clamp_q8_scale(float scale) {
    if (!std::isfinite(scale) || scale < kQ8Fp16MinSubnormal) return 0.0f;
    return scale > kQ8Fp16MaxFinite ? kQ8Fp16MaxFinite : scale;
}

inline float clamp_q4_scale(float d) {
    if (!std::isfinite(d)) return 0.0f;
    const float ad = std::fabs(d);
    if (ad < kQ4Fp16MinSubnormal) return 0.0f;
    if (ad > kQ4Fp16MaxFinite) return d > 0.0f ? kQ4Fp16MaxFinite : -kQ4Fp16MaxFinite;
    return d;
}

inline int8_t quantize_q8_elem(float x, float sf, bool valid_sf) {
    if (!valid_sf) return 0;
    int q = static_cast<int>(std::nearbyint(x / sf));
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return static_cast<int8_t>(q);
}

inline uint32_t q8_pair_to_f16x2(const int8_t* c, float s) {
    return static_cast<uint32_t>(f16_from_f32(static_cast<float>(c[0]) * s)) |
           (static_cast<uint32_t>(f16_from_f32(static_cast<float>(c[1]) * s)) << 16);
}

// Exact host model of 5-step Wave32 XOR max reduction (offsets 16, 8, 4, 2, 1).
std::array<float, kWave32> wave32_reduce_max_f32_sim(std::array<float, kWave32> lanes) {
    for (int offset : {16, 8, 4, 2, 1}) {
        std::array<float, kWave32> next{};
        for (int t = 0; t < kWave32; ++t) {
            next[t] = std::fmax(lanes[t], lanes[t ^ offset]);
        }
        lanes = next;
    }
    return lanes;
}

// Exact host model of 4-step half-wave XOR max reduction (offsets 8, 4, 2, 1) used by kv_append_q8_x4_kernel.
std::array<float, kWave32> wave32_half_reduce_max_f32_sim(std::array<float, kWave32> lanes) {
    for (int offset : {8, 4, 2, 1}) {
        std::array<float, kWave32> next{};
        for (int t = 0; t < kWave32; ++t) {
            next[t] = std::fmax(lanes[t], lanes[t ^ offset]);
        }
        lanes = next;
    }
    return lanes;
}

// Exact host model of 5-step Wave32 XOR sum reduction (offsets 16, 8, 4, 2, 1).
std::array<float, kWave32> wave32_reduce_sum_f32_sim(std::array<float, kWave32> lanes) {
    for (int offset : {16, 8, 4, 2, 1}) {
        std::array<float, kWave32> next{};
        for (int t = 0; t < kWave32; ++t) {
            next[t] = lanes[t] + lanes[t ^ offset];
        }
        lanes = next;
    }
    return lanes;
}

// Exact host model of kv_q4.cu's 5-step Wave32 absmax reduction with deterministic tie-breaking.
void wave32_q4_absmax_sim(std::array<float, kWave32>& amax, std::array<float, kWave32>& mval) {
    for (int offset : {16, 8, 4, 2, 1}) {
        std::array<float, kWave32> next_a = amax;
        std::array<float, kWave32> next_v = mval;
        for (int t = 0; t < kWave32; ++t) {
            const float a = amax[t ^ offset];
            const float v = mval[t ^ offset];
            if (a > amax[t] || (a == amax[t] && v > mval[t])) {
                next_a[t] = a;
                next_v[t] = v;
            }
        }
        amax = next_a;
        mval = next_v;
    }
}

// Exact host model of kv_stream.cu's kv_q4_expand4_u32 LUT.
uint32_t kv_q4_expand4_u32_sim(uint32_t nib4) {
    constexpr uint8_t kLut[16] = {
        uint8_t(int8_t(-127)), uint8_t(int8_t(-109)), uint8_t(int8_t(-91)), uint8_t(int8_t(-73)),
        uint8_t(int8_t(-54)),  uint8_t(int8_t(-36)),  uint8_t(int8_t(-18)), uint8_t(int8_t(0)),
        uint8_t(int8_t(18)),   uint8_t(int8_t(36)),   uint8_t(int8_t(54)),  uint8_t(int8_t(73)),
        uint8_t(int8_t(91)),   uint8_t(int8_t(109)),  uint8_t(int8_t(127)), uint8_t(int8_t(0))
    };
    return uint32_t(kLut[nib4 & 15u]) |
           (uint32_t(kLut[(nib4 >> 4) & 15u]) << 8) |
           (uint32_t(kLut[(nib4 >> 8) & 15u]) << 16) |
           (uint32_t(kLut[(nib4 >> 12) & 15u]) << 24);
}

// Exact host model of kv_stream.cu's wave32_inclusive_scan_i32 (row_shr 1,2,4,8 + permlanex16 lane 15 carry).
std::array<int, kWave32> wave32_inclusive_scan_i32_sim(std::array<int, kWave32> x) {
    // RDNA3 DPP row_shr operates independently within lanes [0..15] and [16..31] with bound_ctrl=1 (zero fill).
    for (int sh : {1, 2, 4, 8}) {
        std::array<int, kWave32> next = x;
        for (int lane = 0; lane < kWave32; ++lane) {
            const int row_base = lane & ~15;
            const int row_lane = lane & 15;
            const int shifted = (row_lane >= sh) ? x[row_base + row_lane - sh] : 0;
            next[lane] = x[lane] + shifted;
        }
        x = next;
    }
    // permlanex16 broadcasts lane 15 of the opposite half-wave; lanes >= 16 add lane 15's sum.
    const int carry = x[15];
    for (int lane = 16; lane < kWave32; ++lane) {
        x[lane] += carry;
    }
    return x;
}

void test_kv_q8_pack_unpack_0ulp() {
    std::mt19937 rng(0x7800BEEFu);
    std::uniform_real_distribution<float> dist(-40.0f, 40.0f);

    constexpr int kHeadDim = 256;
    constexpr int kGroups = kHeadDim / kQ8Group;

    // Build edge-case + random test vectors of length 256 (4 groups of 64).
    std::vector<std::array<float, kHeadDim>> cases;
    {
        std::array<float, kHeadDim> all_zero{};
        cases.push_back(all_zero);
    }
    {
        std::array<float, kHeadDim> edge{};
        for (int i = 0; i < kHeadDim; ++i) edge[i] = dist(rng);
        edge[0] = std::numeric_limits<float>::quiet_NaN();
        edge[1] = std::numeric_limits<float>::infinity();
        edge[2] = -std::numeric_limits<float>::infinity();
        edge[64] = 1e-10f;   // below fp16 min subnormal -> scale clamps to 0
        edge[128] = 1e6f;    // above 127 * 515.5 -> scale clamps to 515.5f
        edge[192] = -1e6f;
        cases.push_back(edge);
    }
    for (int c = 0; c < 32; ++c) {
        std::array<float, kHeadDim> v{};
        const float scale = (c % 4 == 0) ? 1e-4f : (c % 4 == 1 ? 1.0f : (c % 4 == 2 ? 120.0f : 1e4f));
        for (int i = 0; i < kHeadDim; ++i) v[i] = dist(rng) * scale;
        cases.push_back(v);
    }

    for (const auto& src : cases) {
        // 1. Scalar reference
        std::array<int8_t, kHeadDim> ref_q{};
        std::array<uint16_t, kGroups> ref_s{};
        for (int g = 0; g < kGroups; ++g) {
            float amax = 0.0f;
            for (int j = 0; j < kQ8Group; ++j) {
                amax = std::fmax(amax, std::fabs(sanitize_finite(src[g * kQ8Group + j])));
            }
            const uint16_t sbits = f16_from_f32(clamp_q8_scale(amax / 127.0f));
            ref_s[g] = sbits;
            const float sf = f32_from_f16(sbits);
            const bool valid_sf = (sf > 0.0f && std::isfinite(sf));
            for (int j = 0; j < kQ8Group; ++j) {
                ref_q[g * kQ8Group + j] = quantize_q8_elem(sanitize_finite(src[g * kQ8Group + j]), sf, valid_sf);
            }
        }

        // 2. 1-group-per-Wave32 path (kv_append_q8_kernel: 5-step Wave32 XOR reduction)
        std::array<int8_t, kHeadDim> w32_q{};
        std::array<uint16_t, kGroups> w32_s{};
        for (int g = 0; g < kGroups; ++g) {
            std::array<float, kWave32> lane_max{};
            for (int t = 0; t < kWave32; ++t) {
                const float x0 = sanitize_finite(src[g * kQ8Group + (t << 1)]);
                const float x1 = sanitize_finite(src[g * kQ8Group + (t << 1) + 1]);
                lane_max[t] = std::fmax(std::fabs(x0), std::fabs(x1));
            }
            const auto amax_all = wave32_reduce_max_f32_sim(lane_max);
            for (int t = 0; t < kWave32; ++t) {
                CHECK_EQ(std::memcmp(&amax_all[t], &amax_all[0], sizeof(float)), 0,
                         "Wave32 max reduction must agree bit-exact across all 32 lanes");
                const uint16_t sbits = f16_from_f32(clamp_q8_scale(amax_all[t] / 127.0f));
                if (t == 0) w32_s[g] = sbits;
                const float sf = f32_from_f16(sbits);
                const bool valid_sf = (sf > 0.0f && std::isfinite(sf));
                const float x0 = sanitize_finite(src[g * kQ8Group + (t << 1)]);
                const float x1 = sanitize_finite(src[g * kQ8Group + (t << 1) + 1]);
                w32_q[g * kQ8Group + (t << 1)] = quantize_q8_elem(x0, sf, valid_sf);
                w32_q[g * kQ8Group + (t << 1) + 1] = quantize_q8_elem(x1, sf, valid_sf);
            }
        }

        // 3. 2-groups-per-Wave32 path (kv_append_q8_x4_kernel: float4 + 4-step half-wave XOR)
        std::array<int8_t, kHeadDim> x4_q{};
        std::array<uint16_t, kGroups> x4_s{};
        for (int bg = 0; bg < kGroups / 2; ++bg) {
            std::array<float, kWave32> lane_max{};
            for (int t = 0; t < kWave32; ++t) {
                const int sub_g = t >> 4;
                const int lane16 = t & 15;
                const int g = (bg << 1) + sub_g;
                const int base = g * kQ8Group + (lane16 << 2);
                const float x0 = sanitize_finite(src[base + 0]);
                const float x1 = sanitize_finite(src[base + 1]);
                const float x2 = sanitize_finite(src[base + 2]);
                const float x3 = sanitize_finite(src[base + 3]);
                lane_max[t] = std::fmax(std::fmax(std::fabs(x0), std::fabs(x1)),
                                        std::fmax(std::fabs(x2), std::fabs(x3)));
            }
            const auto amax_half = wave32_half_reduce_max_f32_sim(lane_max);
            for (int t = 0; t < kWave32; ++t) {
                const int sub_g = t >> 4;
                const int lane16 = t & 15;
                const int g = (bg << 1) + sub_g;
                const int base = g * kQ8Group + (lane16 << 2);
                const uint16_t sbits = f16_from_f32(clamp_q8_scale(amax_half[t] / 127.0f));
                if (lane16 == 0) x4_s[g] = sbits;
                const float sf = f32_from_f16(sbits);
                const bool valid_sf = (sf > 0.0f && std::isfinite(sf));
                for (int k = 0; k < 4; ++k) {
                    x4_q[base + k] = quantize_q8_elem(sanitize_finite(src[base + k]), sf, valid_sf);
                }
            }
        }

        // Verify 0-ULP bit-exact parity of scales and int8 codes across all 3 pack paths.
        for (int g = 0; g < kGroups; ++g) {
            CHECK_EQ(w32_s[g], ref_s[g], "kv_q8 Wave32 scale bits mismatch");
            CHECK_EQ(x4_s[g], ref_s[g], "kv_q8 x4 scale bits mismatch");
        }
        for (int i = 0; i < kHeadDim; ++i) {
            CHECK_EQ(w32_q[i], ref_q[i], "kv_q8 Wave32 code mismatch");
            CHECK_EQ(x4_q[i], ref_q[i], "kv_q8 x4 code mismatch");
        }

        // Verify 0-ULP bit-exact parity of 4-wide, 8-wide, and 16-wide gather unpack to FP16.
        std::array<uint16_t, kHeadDim> out_x4{};
        std::array<uint16_t, kHeadDim> out_x8{};
        std::array<uint16_t, kHeadDim> out_x16{};
        for (int i = 0; i < kHeadDim; ++i) {
            const float ks = sanitize_finite(f32_from_f16(ref_s[i / kQ8Group]));
            out_x4[i] = f16_from_f32(static_cast<float>(ref_q[i]) * ks);
        }
        for (int q8 = 0; q8 < kHeadDim / 8; ++q8) {
            const int d = q8 * 8;
            const float ks = sanitize_finite(f32_from_f16(ref_s[d / kQ8Group]));
            for (int p = 0; p < 4; ++p) {
                const uint32_t pair = q8_pair_to_f16x2(&ref_q[d + p * 2], ks);
                out_x8[d + p * 2 + 0] = static_cast<uint16_t>(pair & 0xFFFFu);
                out_x8[d + p * 2 + 1] = static_cast<uint16_t>(pair >> 16);
            }
        }
        for (int q16 = 0; q16 < kHeadDim / 16; ++q16) {
            const int d = q16 * 16;
            const float ks = sanitize_finite(f32_from_f16(ref_s[d / kQ8Group]));
            for (int p = 0; p < 8; ++p) {
                const uint32_t pair = q8_pair_to_f16x2(&ref_q[d + p * 2], ks);
                out_x16[d + p * 2 + 0] = static_cast<uint16_t>(pair & 0xFFFFu);
                out_x16[d + p * 2 + 1] = static_cast<uint16_t>(pair >> 16);
            }
        }
        for (int i = 0; i < kHeadDim; ++i) {
            CHECK_EQ(out_x8[i], out_x4[i], "kv_gather_q8 wide vs 4-wide FP16 bit mismatch");
            CHECK_EQ(out_x16[i], out_x4[i], "kv_gather_q8 x16 vs 4-wide FP16 bit mismatch");
        }
    }
}

void test_kv_q4_and_tq4_wave32_0ulp() {
    std::mt19937 rng(0x1101CAFEu);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);

    std::vector<std::array<float, QK4_0>> cases;
    {
        // Opposite-sign tie case: +7.5f at lane 3 and -7.5f at lane 19 -> +7.5f must win on EVERY lane.
        std::array<float, QK4_0> tie{};
        tie[3] = 7.5f;
        tie[19] = -7.5f;
        tie[0] = std::numeric_limits<float>::quiet_NaN();
        tie[31] = std::numeric_limits<float>::infinity();
        cases.push_back(tie);
    }
    {
        std::array<float, QK4_0> zero{};
        cases.push_back(zero);
    }
    {
        std::array<float, QK4_0> overflow{};
        overflow[5] = -1e7f;
        overflow[21] = 1e6f;
        cases.push_back(overflow);
    }
    for (int c = 0; c < 64; ++c) {
        std::array<float, QK4_0> v{};
        for (int i = 0; i < QK4_0; ++i) v[i] = dist(rng);
        cases.push_back(v);
    }

    for (const auto& src : cases) {
        // Scalar reference for q4_group
        float ref_amax = -1.0f;
        float ref_mval = 0.0f;
        for (int t = 0; t < QK4_0; ++t) {
            const float xf = sanitize_finite(src[t]);
            const float a = std::fabs(xf);
            if (a > ref_amax || (a == ref_amax && xf > ref_mval)) {
                ref_amax = a;
                ref_mval = xf;
            }
        }
        const float ref_d = clamp_q4_scale(ref_mval * -0.125f);
        const uint16_t ref_dbits = f16_from_f32(ref_d);

        // Wave32 5-step XOR simulation
        std::array<float, kWave32> amax{};
        std::array<float, kWave32> mval{};
        for (int t = 0; t < kWave32; ++t) {
            const float xf = sanitize_finite(src[t]);
            amax[t] = std::fabs(xf);
            mval[t] = xf;
        }
        wave32_q4_absmax_sim(amax, mval);

        block_q4_0 blk{};
        std::array<uint8_t, kWave32> qcodes{};
        for (int t = 0; t < kWave32; ++t) {
            CHECK_EQ(std::memcmp(&mval[t], &ref_mval, sizeof(float)), 0,
                     "Wave32 q4_0 absmax tie-breaking must agree bit-exact across all 32 lanes");
            const float d = clamp_q4_scale(mval[t] * -0.125f);
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const int q = static_cast<int>(std::trunc(sanitize_finite(src[t]) * id + 8.5f));
            qcodes[t] = static_cast<uint8_t>(q < 0 ? 0 : (q > 15 ? 15 : q));
            if (t == 0) blk.d = f16_from_f32(d);
        }
        CHECK_EQ(blk.d, ref_dbits, "q4_0 scale bits mismatch");
        for (int j = 0; j < 16; ++j) {
            blk.qs[j] = static_cast<uint8_t>(qcodes[j] | (qcodes[j + 16] << 4));
        }

        // Unpack parity check
        const float d_dec = sanitize_finite(f32_from_f16(blk.d));
        for (int t = 0; t < QK4_0; ++t) {
            const uint8_t b = blk.qs[t & 15];
            const int q = (t < 16) ? ((b & 0x0F) - 8) : ((b >> 4) - 8);
            const uint16_t got = f16_from_f32(static_cast<float>(q) * d_dec);
            const uint16_t exp = f16_from_f32(static_cast<float>(static_cast<int>(qcodes[t]) - 8) * d_dec);
            CHECK_EQ(got, exp, "q4_0 unpack FP16 bit mismatch");
        }

        // TQ4 (4-bit Gaussian Lloyd-Max) Wave32 sum reduction & pack/unpack parity
        std::array<float, kWave32> xf_arr{};
        std::array<float, kWave32> sq_arr{};
        for (int t = 0; t < kWave32; ++t) {
            xf_arr[t] = sanitize_finite(src[t]);
            sq_arr[t] = xf_arr[t] * xf_arr[t];
        }
        const auto s2_all = wave32_reduce_sum_f32_sim(sq_arr);
        for (int t = 1; t < kWave32; ++t) {
            CHECK_EQ(std::memcmp(&s2_all[t], &s2_all[0], sizeof(float)), 0,
                     "Wave32 TQ4 s2 reduction must agree bit-exact across all 32 lanes");
        }
        const float s2 = s2_all[0];
        std::array<uint8_t, kWave32> tq_codes{};
        std::array<float, kWave32> dot_terms{};
        tq_codes.fill(8u);
        if (s2 > 0.0f && std::isfinite(s2)) {
            const float rms = std::fmax(std::sqrt(s2 * (1.0f / 32.0f)), 1e-12f);
            for (int t = 0; t < kWave32; ++t) {
                const float y = xf_arr[t] * (strata::kernels::octave_gfx1101::kLutMult4 / rms);
                tq_codes[t] = strata::kernels::octave_gfx1101::quantize_lut4_code(y);
                dot_terms[t] = xf_arr[t] * static_cast<float>(strata::kernels::octave_gfx1101::lut4_val(tq_codes[t]));
            }
            const auto dot_all = wave32_reduce_sum_f32_sim(dot_terms);
            for (int t = 1; t < kWave32; ++t) {
                CHECK_EQ(std::memcmp(&dot_all[t], &dot_all[0], sizeof(float)), 0,
                         "Wave32 TQ4 dot reduction must agree bit-exact across all 32 lanes");
            }
        }
        block_q4_0 tq_blk{};
        for (int j = 0; j < 16; ++j) {
            tq_blk.qs[j] = static_cast<uint8_t>(tq_codes[j] | (tq_codes[j + 16] << 4));
        }
        for (int t = 0; t < QK4_0; ++t) {
            const uint8_t b = tq_blk.qs[t & 15];
            const uint8_t vc = (t < 16) ? (b & 0x0Fu) : (b >> 4);
            CHECK_EQ(vc, tq_codes[t], "TQ4 nibble unpack mismatch");
        }
    }
}

void test_kv_stream_cold_q4_lut_and_wave32_scan() {
    // 1. Exhaustive 65,536-entry check of kv_q4_expand4_u32 vs kv_q4_expand
    for (uint32_t nib4 = 0; nib4 < 65536u; ++nib4) {
        const uint32_t got = kv_q4_expand4_u32_sim(nib4);
        const uint32_t exp =
            uint32_t(uint8_t(kv_q4_expand(static_cast<int>(nib4 & 15u)))) |
            (uint32_t(uint8_t(kv_q4_expand(static_cast<int>((nib4 >> 4) & 15u)))) << 8) |
            (uint32_t(uint8_t(kv_q4_expand(static_cast<int>((nib4 >> 8) & 15u)))) << 16) |
            (uint32_t(uint8_t(kv_q4_expand(static_cast<int>((nib4 >> 12) & 15u)))) << 24);
        CHECK_EQ(got, exp, "kv_q4_expand4_u32 LUT must be bit-exact with kv_q4_expand");
    }

    // 2. Round-trip bounds for all symmetric INT8 codes [-127, 127]
    for (int q = -127; q <= 127; ++q) {
        const int nib = kv_q4_nibble(q);
        CHECK_TRUE(nib >= 0 && nib <= 14, "kv_q4_nibble out of [0, 14]");
        const int8_t back = kv_q4_expand(nib);
        CHECK_TRUE(std::abs(static_cast<int>(back) - q) <= 9, "kv_q4 round-trip error > 9");
    }
    CHECK_EQ(kv_q4_expand(kv_q4_nibble(0)), 0, "kv_q4 zero must round-trip exact");
    CHECK_EQ(kv_q4_expand(kv_q4_nibble(127)), 127, "kv_q4 +127 must round-trip exact");
    CHECK_EQ(kv_q4_expand(kv_q4_nibble(-127)), -127, "kv_q4 -127 must round-trip exact");
    CHECK_EQ(kv_q4_pair(0xA, 0x5), 0x5Au, "kv_q4_pair packing mismatch");

    // 3. KvColdSpan offset mapping & alignment
    const KvColdSpan span{2048, 8192};
    CHECK_TRUE(span.active(), "KvColdSpan should be active");
    CHECK_EQ(span.saved_per_pool(), 3072u, "KvColdSpan saved_per_pool mismatch");
    CHECK_EQ(span.offset(0), 0u, "KvColdSpan pre-span offset mismatch");
    CHECK_EQ(span.offset(2048), 2048u, "KvColdSpan begin offset mismatch");
    CHECK_EQ(span.offset(2050), 2049u, "KvColdSpan mid-span offset mismatch");
    CHECK_EQ(span.offset(8192), 5120u, "KvColdSpan post-span offset mismatch");

    // 4. Wave32 inclusive scan parity (DPP row_shr 1,2,4,8 + permlanex16 carry)
    std::mt19937 rng(0x51A30003u);
    std::uniform_int_distribution<int> bit_dist(0, 1);
    std::uniform_int_distribution<int> val_dist(0, 100);
    for (int trial = 0; trial < 128; ++trial) {
        std::array<int, kWave32> in{};
        for (int i = 0; i < kWave32; ++i) {
            in[i] = (trial == 0) ? 0 : (trial == 1 ? 1 : (trial < 64 ? bit_dist(rng) : val_dist(rng)));
        }
        const auto got = wave32_inclusive_scan_i32_sim(in);
        int acc = 0;
        for (int i = 0; i < kWave32; ++i) {
            acc += in[i];
            CHECK_EQ(got[i], acc, "wave32_inclusive_scan_i32 mismatch");
        }
    }
}

void test_zero_length_and_redundant_write_guards() {
    // Verify early-exit skip condition semantics: page < 0 && !write_host skips all work.
    auto should_skip_q8_append = [](long long pos, long long page, const void* hq, const void* hs, bool cold_active) {
        if (pos < 0) return true;
        const bool write_host = (hq != nullptr && (cold_active || hs != nullptr));
        return (page < 0 && !write_host);
    };
    int dummy = 0;
    CHECK_TRUE(should_skip_q8_append(-1, 0, &dummy, &dummy, false), "pos < 0 must skip");
    CHECK_TRUE(should_skip_q8_append(4, -1, nullptr, nullptr, false), "non-resident + no host must skip");
    CHECK_TRUE(should_skip_q8_append(4, -1, &dummy, nullptr, false), "non-resident + null scale non-cold must skip");
    CHECK_TRUE(!should_skip_q8_append(4, -1, &dummy, nullptr, true), "non-resident + cold host must not skip");
    CHECK_TRUE(!should_skip_q8_append(4, -1, &dummy, &dummy, false), "non-resident + full host must not skip");
    CHECK_TRUE(!should_skip_q8_append(4, 0, nullptr, nullptr, false), "resident VRAM page must not skip");
}

}  // namespace

int main() {
    test_kv_q8_pack_unpack_0ulp();
    test_kv_q4_and_tq4_wave32_0ulp();
    test_kv_stream_cold_q4_lut_and_wave32_scan();
    test_zero_length_and_redundant_write_guards();
    std::printf("PASS: rx7800xt_kv_q8_stream_test (0-ULP bit-exact KV Q8/Q4/TQ4/Stream parity)\n");
    return 0;
}
