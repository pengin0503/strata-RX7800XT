// Standalone C++20 host unit test for Track 3 gr_upmix_4s_kernel parity.
// Verifies exact bit/FP32 parity between the gr_upmix_v2 reference and gr_upmix_4s
// (including mixed == nullptr PR #39 H07 guard, mixed != nullptr, non-multiple-of-4
// tails, BF16/FP16 weight conversion parity, and 4x lo16 traffic reduction accounting).
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror tests/test_gr_upmix_4s.cpp -o /tmp/test_gr_upmix_4s && /tmp/test_gr_upmix_4s

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr int kHC = 4;

inline float u32_as_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint32_t f32_as_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bf16_to_f32(uint16_t b) {
    return u32_as_f32(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_as_u32(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// IEEE-754 binary16 round-to-nearest-even conversion (host equivalent of __half2float / __float2half_rn).
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03ffu;
    if (exp == 0) {
        if (mant == 0) return u32_as_f32(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x03ffu;
        return u32_as_f32(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31) {
        return u32_as_f32(sign | 0x7f800000u | (mant << 13));
    }
    return u32_as_f32(sign | ((exp - 15 + 127) << 23) | (mant << 13));
}

inline uint16_t f32_to_f16(float f) {
    const uint32_t u = f32_as_u32(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t res = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    if (exp >= 31) {
        if (((u >> 23) & 0xffu) == 0xffu && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    uint32_t res = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
}

inline uint16_t f32_to_f16_sat(float f) {
    if (std::isnan(f)) return f32_to_f16(f);
    return f32_to_f16(std::fmin(std::fmax(f, -65504.0f), 65504.0f));
}

inline float sigm_ref(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float gr_div_hc_ref(float v) {
    return v * (1.0f / static_cast<float>(kHC));
}

inline float u16_to_f32_sel(uint16_t u, bool f16) {
    return f16 ? f16_to_f32(u) : bf16_to_f32(u);
}

struct TrafficStats {
    uint64_t lo16_reads = 0;
    uint64_t w_up_reads = 0;
    uint64_t r_reads = 0;
};

// Naive 4-block-per-token reference (matches gr_upmix_v2 numerical formula, per-stream lo16 read).
void gr_upmix_v2_ref(const uint16_t* lo16, const uint16_t* wu,
                     const float* R, const float* rs, const float* w,
                     float* mixed, uint16_t* mixed16, uint16_t* mixed_h,
                     int64_t T, int N, int LR, bool f16,
                     TrafficStats* stats) {
    const int64_t D = static_cast<int64_t>(N) * kHC;
    for (int64_t t = 0; t < T; ++t) {
        const uint16_t* a_row = lo16 + t * LR;
        const float* rsb = rs + t * kHC;
        for (int d = 0; d < N; ++d) {
            float acc[kHC] = {0.f, 0.f, 0.f, 0.f};
            for (int c = 0; c < kHC; ++c) {
                const uint16_t* b_row = wu + static_cast<size_t>(c * N + d) * LR;
                for (int k = 0; k < LR; ++k) {
                    const float af = bf16_to_f32(a_row[k]);
                    const float bf = u16_to_f32_sel(b_row[k], f16);
                    acc[c] = std::fma(af, bf, acc[c]);
                    if (stats) {
                        stats->lo16_reads += 1;
                        stats->w_up_reads += 1;
                    }
                }
            }
            const float* rb = R + t * D + d;
            float s = std::fma(rb[0 * N] * rsb[0] * w[0 * N + d], sigm_ref(acc[0]), 0.0f);
            s = std::fma(rb[1 * N] * rsb[1] * w[1 * N + d], sigm_ref(acc[1]), s);
            s = std::fma(rb[2 * N] * rsb[2] * w[2 * N + d], sigm_ref(acc[2]), s);
            s = std::fma(rb[3 * N] * rsb[3] * w[3 * N + d], sigm_ref(acc[3]), s);
            if (stats) stats->r_reads += kHC;
            s = gr_div_hc_ref(s);
            if (mixed) mixed[t * N + d] = s;
            if (mixed16) mixed16[t * N + d] = f16 ? f32_to_f16_sat(s) : f32_to_bf16(s);
            if (mixed_h) mixed_h[t * N + d] = f32_to_f16(s);
        }
    }
}

// Host mirror of gr_upmix_4s_kernel (engine/src/prefill/kernels_gr.cuh):
// 1 block per token, single lo16 read reused across all HC=4 streams, 128-bit (8 x u16)
// packed path when (LR & 7) == 0, scalar tail fallback otherwise, PR #39 H07 nullptr guards.
void gr_upmix_4s_host(const uint16_t* lo16, const uint16_t* wu,
                      const float* R, const float* rs, const float* w,
                      float* mixed, uint16_t* mixed16, uint16_t* mixed_h,
                      int64_t T, int N, int LR, bool f16,
                      TrafficStats* stats) {
    if (T <= 0) return;
    const int64_t D = static_cast<int64_t>(N) * kHC;
    for (int64_t t = 0; t < T; ++t) {
        const uint16_t* a_row = lo16 + t * LR;
        const float* rsb = rs + t * kHC;
        const bool vec_k = ((LR & 7) == 0);
        for (int d = 0; d < N; ++d) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            const uint16_t* b0 = wu + static_cast<size_t>(0 * N + d) * LR;
            const uint16_t* b1 = wu + static_cast<size_t>(1 * N + d) * LR;
            const uint16_t* b2 = wu + static_cast<size_t>(2 * N + d) * LR;
            const uint16_t* b3 = wu + static_cast<size_t>(3 * N + d) * LR;
            if (vec_k) {
                const int lr8 = LR >> 3;
                for (int k8 = 0; k8 < lr8; ++k8) {
                    const int base = k8 << 3;
                    uint16_t av[8], v0[8], v1[8], v2[8], v3[8];
                    std::memcpy(av, a_row + base, sizeof(av));
                    std::memcpy(v0, b0 + base, sizeof(v0));
                    std::memcpy(v1, b1 + base, sizeof(v1));
                    std::memcpy(v2, b2 + base, sizeof(v2));
                    std::memcpy(v3, b3 + base, sizeof(v3));
                    if (stats) {
                        stats->lo16_reads += 8;
                        stats->w_up_reads += 8 * kHC;
                    }
                    for (int i = 0; i < 8; ++i) {
                        const float af = bf16_to_f32(av[i]);
                        acc0 = std::fma(af, u16_to_f32_sel(v0[i], f16), acc0);
                        acc1 = std::fma(af, u16_to_f32_sel(v1[i], f16), acc1);
                        acc2 = std::fma(af, u16_to_f32_sel(v2[i], f16), acc2);
                        acc3 = std::fma(af, u16_to_f32_sel(v3[i], f16), acc3);
                    }
                }
            } else {
                for (int k = 0; k < LR; ++k) {
                    const float af = bf16_to_f32(a_row[k]);
                    acc0 = std::fma(af, u16_to_f32_sel(b0[k], f16), acc0);
                    acc1 = std::fma(af, u16_to_f32_sel(b1[k], f16), acc1);
                    acc2 = std::fma(af, u16_to_f32_sel(b2[k], f16), acc2);
                    acc3 = std::fma(af, u16_to_f32_sel(b3[k], f16), acc3);
                    if (stats) {
                        stats->lo16_reads += 1;
                        stats->w_up_reads += kHC;
                    }
                }
            }
            const float* rb = R + t * D + d;
            float s = std::fma(rb[0 * N] * rsb[0] * w[0 * N + d], sigm_ref(acc0), 0.0f);
            s = std::fma(rb[1 * N] * rsb[1] * w[1 * N + d], sigm_ref(acc1), s);
            s = std::fma(rb[2 * N] * rsb[2] * w[2 * N + d], sigm_ref(acc2), s);
            s = std::fma(rb[3 * N] * rsb[3] * w[3 * N + d], sigm_ref(acc3), s);
            if (stats) stats->r_reads += kHC;
            s = gr_div_hc_ref(s);
            if (mixed) mixed[t * N + d] = s;
            if (mixed16) mixed16[t * N + d] = f16 ? f32_to_f16_sat(s) : f32_to_bf16(s);
            if (mixed_h) mixed_h[t * N + d] = f32_to_f16(s);
        }
    }
}

void run_case(const char* name, int64_t T, int N, int LR, bool f16, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> rs_dist(0.5f, 2.0f);

    const size_t D = static_cast<size_t>(N) * kHC;
    std::vector<uint16_t> lo16(static_cast<size_t>(T) * LR);
    std::vector<uint16_t> wu(D * LR);
    std::vector<float> R(static_cast<size_t>(T) * D);
    std::vector<float> rs(static_cast<size_t>(T) * kHC);
    std::vector<float> w(D);

    for (auto& x : lo16) x = f32_to_bf16(dist(rng));
    for (auto& x : wu) x = f16 ? f32_to_f16(dist(rng)) : f32_to_bf16(dist(rng));
    for (auto& x : R) x = dist(rng);
    for (auto& x : rs) x = rs_dist(rng);
    for (auto& x : w) x = dist(rng);

    const size_t out_n = static_cast<size_t>(T) * N;
    std::vector<float> ref_m(out_n, -1.f), got_m(out_n, -2.f);
    std::vector<uint16_t> ref_m16(out_n, 0xffffu), got_m16(out_n, 0xaaaau);
    std::vector<uint16_t> ref_mh(out_n, 0xffffu), got_mh(out_n, 0x5555u);

    TrafficStats s_ref{}, s_4s{};
    gr_upmix_v2_ref(lo16.data(), wu.data(), R.data(), rs.data(), w.data(),
                    ref_m.data(), ref_m16.data(), ref_mh.data(), T, N, LR, f16, &s_ref);
    gr_upmix_4s_host(lo16.data(), wu.data(), R.data(), rs.data(), w.data(),
                     got_m.data(), got_m16.data(), got_mh.data(), T, N, LR, f16, &s_4s);

    for (size_t i = 0; i < out_n; ++i) {
        assert(f32_as_u32(ref_m[i]) == f32_as_u32(got_m[i]));
        assert(ref_m16[i] == got_m16[i]);
        assert(ref_mh[i] == got_mh[i]);
    }
    assert(s_ref.lo16_reads == 4 * s_4s.lo16_reads);
    assert(s_ref.w_up_reads == s_4s.w_up_reads);
    assert(s_ref.r_reads == s_4s.r_reads);

    // PR #39 H07 nullptr guard checks: mixed == nullptr, mixed16 == nullptr, mixed_h == nullptr.
    std::fill(got_m16.begin(), got_m16.end(), 0);
    std::fill(got_mh.begin(), got_mh.end(), 0);
    gr_upmix_4s_host(lo16.data(), wu.data(), R.data(), rs.data(), w.data(),
                     nullptr, got_m16.data(), nullptr, T, N, LR, f16, nullptr);
    assert(got_m16 == ref_m16);

    gr_upmix_4s_host(lo16.data(), wu.data(), R.data(), rs.data(), w.data(),
                     nullptr, nullptr, got_mh.data(), T, N, LR, f16, nullptr);
    assert(got_mh == ref_mh);

    std::printf("[PASS] %-24s T=%lld N=%4d LR=%3d f16=%d | exact bit parity (0 ULP) | lo16_reads: %llu -> %llu (%.1fx reduction)\n",
                name, static_cast<long long>(T), N, LR, f16 ? 1 : 0,
                static_cast<unsigned long long>(s_ref.lo16_reads),
                static_cast<unsigned long long>(s_4s.lo16_reads),
                static_cast<double>(s_ref.lo16_reads) / static_cast<double>(s_4s.lo16_reads));
}

}  // namespace

int main() {
    run_case("aligned_bf16", 7, 64, 32, false, 101u);
    run_case("aligned_f16", 7, 64, 32, true, 102u);
    run_case("tail_odd_bf16", 5, 13, 19, false, 103u);
    run_case("tail_odd_f16", 3, 67, 35, true, 104u);
    run_case("flash_next_n2048_lr64", 2, 2048, 64, false, 105u);
    std::printf("RESULT: ALL 5 CASES PASSED (bit-exact FP32/BF16/FP16 parity, H07 nullptr guards, 4x lo16 traffic reduction)\n");
    return 0;
}
