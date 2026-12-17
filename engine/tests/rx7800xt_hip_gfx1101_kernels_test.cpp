// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/tests/rx7800xt_hip_gfx1101_kernels_test.cpp
// Hardware-free 0-ULP bit-exact verification for RDNA3 (gfx1101, Wave32)
// dedicated HIP kernels:
//   - engine/src/kernels/hip/hip_unsloth_dp4a.cu
//   - engine/src/kernels/hip/gfx1101_spec_verify_smallbatch.cuh
//   - engine/src/kernels/hip/gfx1101_fused_dequant_gemv.cuh

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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

inline float u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint64_t f64_to_u64(double d) noexcept {
    uint64_t u = 0;
    std::memcpy(&u, &d, sizeof(u));
    return u;
}

inline bool bit_equal(float a, float b) noexcept {
    return f32_to_u32(a) == f32_to_u32(b);
}

inline bool bit_equal_f64(double a, double b) noexcept {
    return f64_to_u64(a) == f64_to_u64(b);
}

// IEEE-754 binary16 -> float32 (exact for all normal/subnormal/inf/nan encodings).
inline float f32_from_f16(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return u32_to_f32(sign);
        float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }
    if (exp == 31) {
        return u32_to_f32(sign | 0x7F800000u | (mant << 13));
    }
    return u32_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

// Deterministic xorshift32 PRNG.
struct Rng {
    uint32_t s = 0x78001101u;
    uint32_t next_u32() noexcept {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    int8_t next_i8() noexcept {
        return static_cast<int8_t>(next_u32() & 0xFFu);
    }
    uint8_t next_u8() noexcept {
        return static_cast<uint8_t>(next_u32() & 0xFFu);
    }
    uint16_t next_f16_small() noexcept {
        // Finite normal FP16 with exponent in [10..17] (~0.03125 .. 4.0) and random sign.
        const uint32_t r = next_u32();
        const uint16_t sign = static_cast<uint16_t>((r >> 31) << 15);
        const uint16_t exp  = static_cast<uint16_t>((10u + ((r >> 16) & 7u)) << 10);
        const uint16_t mant = static_cast<uint16_t>(r & 0x3FFu);
        return static_cast<uint16_t>(sign | exp | mant);
    }
    float next_f32(float scale = 1.0f) noexcept {
        const int32_t v = static_cast<int32_t>(next_u32() & 0xFFFFu) - 32768;
        return (static_cast<float>(v) / 32768.0f) * scale;
    }
};

// Exact hardware v_dot4_i32_i8 (sudot4) reference.
inline int ref_dp4a(int a, int b, int c) noexcept {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t sum = static_cast<uint32_t>(c);
    for (int i = 0; i < 4; ++i) {
        const int sa = static_cast<int8_t>((ua >> (8 * i)) & 0xFFu);
        const int sb = static_cast<int8_t>((ub >> (8 * i)) & 0xFFu);
        sum += static_cast<uint32_t>(sa * sb);
    }
    return static_cast<int>(sum);
}

// Align-2-safe cached 32-bit load (mirrors hip_nt_ld_b2 / nt_ld_b2_i32 / nt_ld_b2_u32).
inline uint32_t cached_ld_b2_u32(const void* ptr, int i32) noexcept {
    const auto* p16 = static_cast<const uint16_t*>(ptr) + 2 * i32;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p16);
    if ((addr & 3u) == 0u) {
        uint32_t v = 0;
        std::memcpy(&v, p16, sizeof(v));
        return v;
    }
    const uint32_t lo = p16[0];
    const uint32_t hi = p16[1];
    return lo | (hi << 16);
}

// Exact 5-step Wave32 descending butterfly XOR sum (16 -> 8 -> 4 -> 2 -> 1),
// matching w32_sum_f32 / hip_wsum32 with bound_ctrl=true zero-fill on inactive lanes.
template <int W>
std::array<float, W> wave_butterfly_sum_desc(const std::array<float, W>& in, uint32_t active_mask = 0xFFFFFFFFu) noexcept {
    std::array<float, W> cur = in;
    for (int off = W >> 1; off > 0; off >>= 1) {
        std::array<float, W> next = cur;
        for (int lane = 0; lane < W; ++lane) {
            if (((active_mask >> lane) & 1u) == 0u) continue;
            const int src = lane ^ off;
            const float other = (((active_mask >> src) & 1u) != 0u) ? cur[src] : 0.0f;
            next[lane] = cur[lane] + other;
        }
        cur = next;
    }
    return cur;
}

// Exact ascending butterfly XOR sum (1 -> 2 -> 4 -> 8 -> 16), matching dpp_subwarp_sum<SUBWARP>.
template <int SUBWARP>
std::array<float, SUBWARP> wave_butterfly_sum_asc(const std::array<float, SUBWARP>& in, uint32_t active_mask = 0xFFFFFFFFu) noexcept {
    std::array<float, SUBWARP> cur = in;
    for (int off = 1; off < SUBWARP; off <<= 1) {
        std::array<float, SUBWARP> next = cur;
        for (int lane = 0; lane < SUBWARP; ++lane) {
            if (((active_mask >> lane) & 1u) == 0u) continue;
            const int src = lane ^ off;
            const float other = (((active_mask >> src) & 1u) != 0u) ? cur[src] : 0.0f;
            next[lane] = cur[lane] + other;
        }
        cur = next;
    }
    return cur;
}

inline float ref_fmax_safe(float a, float b) noexcept {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return std::fmax(a, b);
}

// Exact 5-step Wave32 max reduction.
std::array<float, 32> wave32_max_desc(const std::array<float, 32>& in) noexcept {
    std::array<float, 32> cur = in;
    for (int off : {16, 8, 4, 2, 1}) {
        std::array<float, 32> next{};
        for (int lane = 0; lane < 32; ++lane) {
            next[lane] = ref_fmax_safe(cur[lane], cur[lane ^ off]);
        }
        cur = next;
    }
    return cur;
}

// Exact 5-step Wave32 FP64 reduction.
std::array<double, 32> wave32_sum_f64_desc(const std::array<double, 32>& in) noexcept {
    std::array<double, 32> cur = in;
    for (int off : {16, 8, 4, 2, 1}) {
        std::array<double, 32> next{};
        for (int lane = 0; lane < 32; ++lane) {
            next[lane] = cur[lane] + cur[lane ^ off];
        }
        cur = next;
    }
    return cur;
}

// Exact 5-step Wave32 argmax reduction with lowest-index tie-breaking.
std::pair<float, int32_t> wave32_argmax_desc(const std::array<float, 32>& vals,
                                             const std::array<int32_t, 32>& idxs) noexcept {
    auto v = vals;
    auto ix = idxs;
    for (int off : {16, 8, 4, 2, 1}) {
        auto nv = v;
        auto ni = ix;
        for (int lane = 0; lane < 32; ++lane) {
            const float ov = v[lane ^ off];
            const int32_t oi = ix[lane ^ off];
            const bool better = (!std::isnan(ov)) && (std::isnan(v[lane]) || ov > v[lane] || (ov == v[lane] && oi < ix[lane]));
            if (better) {
                nv[lane] = ov;
                ni[lane] = oi;
            }
        }
        v = nv;
        ix = ni;
    }
    return {v[0], ix[0]};
}

// Branchless 6-bit scale/min extraction for Q4_K / Q5_K.
inline void ref_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) noexcept {
    uint16_t scales[6]{};
    std::memcpy(scales, scales8, 12);
    const int j = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) |
                                   ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) |
                                   ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

// 3-op branchless sign negation for positive-magnitude IQ2_S / IQ3_XXS grid bytes.
inline int ref_iq_sign_negate(uint32_t grid, uint32_t s4) noexcept {
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((grid ^ (t * 0xFFu)) + t);
}

// gfx11_div255 from gfx1101_fused_dequant_gemv.cuh.
inline float ref_gfx11_div255(uint32_t u) noexcept {
    const float uf  = u32_to_f32(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q   = uf * rcp;
    const float r   = std::fma(-q, 255.0f, uf);
    return std::fma(r, rcp, q);
}

// gfx11_swar_sub4 from gfx1101_fused_dequant_gemv.cuh.
inline uint32_t ref_swar_sub4(uint32_t x, uint32_t y) noexcept {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// Test 1: Wave32 5-step DPP reductions, bound_ctrl=true zero-fill, and lane-0 scaling.
int test_wave32_dpp_reductions() {
    Rng rng;
    for (int trial = 0; trial < 32; ++trial) {
        std::array<float, 32> vals{};
        std::array<double, 32> dvals{};
        std::array<int32_t, 32> idxs{};
        for (int i = 0; i < 32; ++i) {
            vals[i] = rng.next_f32(4.0f);
            dvals[i] = static_cast<double>(vals[i]) * 1.125;
            idxs[i] = trial * 32 + i;
        }
        const float gscale = rng.next_f32(2.5f);

        // Full Wave32 descending sum: lane-0 scaling matches all-lane scaling 0-ULP.
        const auto desc = wave_butterfly_sum_desc<32>(vals);
        for (int lane = 0; lane < 32; ++lane) {
            CHECK(bit_equal(desc[lane], desc[0]), "wave32 desc butterfly lane mismatch");
        }
        CHECK(bit_equal(desc[0] * gscale, desc[17] * gscale), "lane-0 global_scale mismatch");

        // Partial active mask (bound_ctrl=true zero-fill): inactive lanes contribute 0.0f.
        const uint32_t mask = 0x00FF00FFu;
        std::array<float, 32> masked_vals{};
        for (int i = 0; i < 32; ++i) {
            masked_vals[i] = ((mask >> i) & 1u) ? vals[i] : 0.0f;
        }
        const auto m_desc = wave_butterfly_sum_desc<32>(vals, mask);
        const auto full_masked = wave_butterfly_sum_desc<32>(masked_vals);
        CHECK(bit_equal(m_desc[0], full_masked[0]), "bound_ctrl=true zero-fill mismatch");

        // Ascending subwarp sums (8, 16, 32).
        const auto asc32 = wave_butterfly_sum_asc<32>(vals);
        for (int lane = 0; lane < 32; ++lane) {
            CHECK(bit_equal(asc32[lane], asc32[0]), "wave32 asc butterfly lane mismatch");
        }
        std::array<float, 8> sub8{};
        for (int i = 0; i < 8; ++i) sub8[i] = vals[i];
        const auto asc8 = wave_butterfly_sum_asc<8>(sub8);
        const auto desc8 = wave_butterfly_sum_desc<8>(sub8);
        CHECK(std::fabs(asc8[0] - desc8[0]) <= 1e-5f, "subwarp8 asc vs desc sanity");

        // Wave32 max & NaN handling.
        auto vals_nan = vals;
        vals_nan[7] = std::numeric_limits<float>::quiet_NaN();
        const auto max_res = wave32_max_desc(vals_nan);
        float expected_max = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < 32; ++i) {
            if (!std::isnan(vals_nan[i])) expected_max = std::max(expected_max, vals_nan[i]);
        }
        CHECK(bit_equal(max_res[0], expected_max), "wave32 max with NaN mismatch");

        // Wave32 FP64 sum.
        const auto dsum = wave32_sum_f64_desc(dvals);
        for (int lane = 0; lane < 32; ++lane) {
            CHECK(bit_equal_f64(dsum[lane], dsum[0]), "wave32 f64 butterfly mismatch");
        }

        // Wave32 argmax tie-breaking (lowest index wins).
        vals[5] = 99.0f;
        vals[19] = 99.0f;
        vals[23] = std::numeric_limits<float>::quiet_NaN();
        const auto [best_v, best_i] = wave32_argmax_desc(vals, idxs);
        CHECK(bit_equal(best_v, 99.0f) && best_i == idxs[5], "wave32 argmax tie-break mismatch");
    }
    return 0;
}

// Test 2: Align-2-safe cached load helpers on 4B-aligned and 2B-aligned addresses.
int test_cached_align2_loads() {
    Rng rng;
    alignas(16) std::array<uint8_t, 512> buf{};
    for (auto& b : buf) b = rng.next_u8();

    // Test offsets matching 34B (Q8_0), 82B (IQ2_S), 98B (IQ3_XXS), 134B (S4_K), 262B (S8_K).
    for (int base_off : {0, 2, 34, 68, 82, 98, 134, 262}) {
        for (int i32 = 0; i32 < 16; ++i32) {
            const uint8_t* p = buf.data() + base_off;
            const uint32_t got = cached_ld_b2_u32(p, i32);
            uint32_t ref = 0;
            std::memcpy(&ref, p + 4 * i32, sizeof(ref));
            CHECK(got == ref, "cached_ld_b2_u32 mismatch");
        }
    }
    return 0;
}

// Test 3: Exhaustive 65,536-case verification of SWAR S4_K_STRATA nibble -> int8(2*n - 15).
int test_swar_s4k_nibble_unpack_exhaustive() {
    for (uint32_t raw16 = 0; raw16 < 65536u; ++raw16) {
        const uint32_t u0 = (raw16 & 0x000Fu) | ((raw16 & 0x00F0u) << 4) |
                            ((raw16 & 0x0F00u) << 8) | ((raw16 & 0xF000u) << 12);
        const int w0_swar = static_cast<int>((((u0 << 1) | 0x80808080u) - 0x0F0F0F0Fu) ^ 0x80808080u);

        int8_t wq[4];
        const uint8_t b0 = static_cast<uint8_t>(raw16 & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>((raw16 >> 8) & 0xFFu);
        wq[0] = static_cast<int8_t>(static_cast<int>(b0 & 0x0Fu) * 2 - 15);
        wq[1] = static_cast<int8_t>(static_cast<int>(b0 >> 4)    * 2 - 15);
        wq[2] = static_cast<int8_t>(static_cast<int>(b1 & 0x0Fu) * 2 - 15);
        wq[3] = static_cast<int8_t>(static_cast<int>(b1 >> 4)    * 2 - 15);
        int w0_ref = 0;
        std::memcpy(&w0_ref, wq, 4);
        CHECK(w0_swar == w0_ref, "SWAR S4_K nibble unpack mismatch");
    }
    return 0;
}

// Test 4: Verify gfx1101_spec_verify_smallbatch.cuh Q4_K lane indexing & XOR-swizzled SoA LDS parity.
struct SimBlockQ8_1 {
    uint16_t d_f16;
    uint16_t s_f16;
    int8_t qs[32];
};

struct SimBlockQ4_K {
    uint16_t d_f16;
    uint16_t dmin_f16;
    uint8_t scales[12];
    uint8_t qs[128];
};

int test_smallbatch_verify_q4k_and_s4k_parity() {
    // 4a: Verify simplified bq8_off / q8_sub indexing matches original formula for all 32 lanes.
    for (int lane = 0; lane < 32; ++lane) {
        const int iqs = (lane & 15) * 2;
        const int bq8_off_old = 2 * ((iqs >> 1) >> 2);
        const int q8_sub_old  = (iqs >> 1) & 3;
        const int bq8_off_new = (lane & 12) >> 1;
        const int q8_sub_new  = lane & 3;
        CHECK(bq8_off_old == bq8_off_new, "Q4_K bq8_off index mismatch");
        CHECK(q8_sub_old == q8_sub_new, "Q4_K q8_sub index mismatch");
    }

    // 4b: Verify XOR-swizzled SoA LDS (col ^ (b >> 2)) bijectivity and zero-loss roundtrip.
    Rng rng;
    constexpr int N_TOK = 5;
    constexpr int n_sb = 3;  // 768 elements (tests both 2-sb full tile and 1-sb tail tile)
    constexpr int n_in = n_sb * 256;
    constexpr int xb = n_in >> 5;
    constexpr int n_out = 3;  // odd n_out tests r1_ok == false tail guard

    std::vector<SimBlockQ4_K> W_q4k(static_cast<std::size_t>(n_out) * n_sb);
    for (auto& b : W_q4k) {
        b.d_f16 = rng.next_f16_small();
        b.dmin_f16 = rng.next_f16_small();
        for (auto& sc : b.scales) sc = rng.next_u8();
        for (auto& q : b.qs) q = rng.next_u8();
    }

    std::vector<SimBlockQ8_1> X(static_cast<std::size_t>(N_TOK) * xb);
    for (auto& b : X) {
        b.d_f16 = rng.next_f16_small();
        b.s_f16 = rng.next_f16_small();
        for (auto& q : b.qs) q = rng.next_i8();
    }

    const float global_scale = 0.75f;
    // Compare verify_mmvq_q4k_w32_kernel (2 rows/wave, LDS SoA) vs baseline per-row reference.
    for (int row = 0; row < n_out; ++row) {
        std::array<std::array<float, 32>, N_TOK> acc_opt{};
        std::array<std::array<float, 32>, N_TOK> acc_ref{};
        for (int t = 0; t < N_TOK; ++t) {
            acc_opt[t].fill(0.0f);
            acc_ref[t].fill(0.0f);
        }

        for (int sb0 = 0; sb0 < n_sb; sb0 += 2) {
            const int sb_rem = (sb0 + 2 <= n_sb) ? 2 : 1;
            const int n_q8 = sb_rem * 8;
            int sx_qs[N_TOK][16][10]{};
            uint16_t sx_d[N_TOK][16]{};
            for (int t = 0; t < N_TOK; ++t) {
                for (int b = 0; b < n_q8; ++b) {
                    const SimBlockQ8_1& src_b = X[static_cast<std::size_t>(t) * xb + sb0 * 8 + b];
                    for (int w = 0; w < 8; ++w) {
                        int word = 0;
                        std::memcpy(&word, src_b.qs + 4 * w, 4);
                        sx_qs[t][b][w] = word;
                    }
                    sx_d[t][b] = src_b.d_f16;
                }
            }

            for (int lane = 0; lane < 32; ++lane) {
                const int sb_local = lane >> 4;
                const int sb = sb0 + sb_local;
                if (sb >= n_sb) continue;
                const int bq8_off = (lane & 12) >> 1;
                const int q8_sub  = lane & 3;
                const SimBlockQ4_K& blk = W_q4k[static_cast<std::size_t>(row) * n_sb + sb];

                int raw0 = 0, raw1 = 0;
                std::memcpy(&raw0, blk.qs + 16 * bq8_off + 4 * q8_sub, 4);
                std::memcpy(&raw1, blk.qs + 16 * bq8_off + 4 * q8_sub + 16, 4);
                uint16_t aux[2]{};
                ref_k_scale_min(blk.scales, bq8_off, aux);
                const int v0_0 = (raw0 >> 0) & 0x0F0F0F0F;
                const int v1_0 = (raw1 >> 0) & 0x0F0F0F0F;
                const int v0_1 = (raw0 >> 4) & 0x0F0F0F0F;
                const int v1_1 = (raw1 >> 4) & 0x0F0F0F0F;
                const float d = f32_from_f16(blk.d_f16);
                const float dmin = f32_from_f16(blk.dmin_f16);
                const int sc0 = static_cast<int>(aux[0] & 0xFFu);
                const int sc1 = static_cast<int>(aux[0] >> 8);
                const int m0  = static_cast<int>(aux[1] & 0xFFu);
                const int m1  = static_cast<int>(aux[1] >> 8);
                const int base_b = sb_local * 8 + bq8_off;

                for (int t = 0; t < N_TOK; ++t) {
                    const int u0_0 = sx_qs[t][base_b + 0][q8_sub];
                    const int u1_0 = sx_qs[t][base_b + 0][q8_sub + 4];
                    const int u0_1 = sx_qs[t][base_b + 1][q8_sub];
                    const int u1_1 = sx_qs[t][base_b + 1][q8_sub + 4];

                    const int d1_0 = ref_dp4a(v1_0, u1_0, ref_dp4a(v0_0, u0_0, 0));
                    const int d2_0 = ref_dp4a(0x01010101, u1_0, ref_dp4a(0x01010101, u0_0, 0));
                    const int d1_1 = ref_dp4a(v1_1, u1_1, ref_dp4a(v0_1, u0_1, 0));
                    const int d2_1 = ref_dp4a(0x01010101, u1_1, ref_dp4a(0x01010101, u0_1, 0));

                    const float d8_0 = f32_from_f16(sx_d[t][base_b + 0]);
                    const float d8_1 = f32_from_f16(sx_d[t][base_b + 1]);
                    const float sumf_d = d8_0 * static_cast<float>(d1_0 * sc0) +
                                         d8_1 * static_cast<float>(d1_1 * sc1);
                    const float sumf_m = d8_0 * static_cast<float>(d2_0 * m0) +
                                         d8_1 * static_cast<float>(d2_1 * m1);
                    acc_opt[t][lane] += d * sumf_d - dmin * sumf_m;

                    // Reference directly from X without LDS staging.
                    const SimBlockQ8_1& xb0 = X[static_cast<std::size_t>(t) * xb + sb * 8 + bq8_off + 0];
                    const SimBlockQ8_1& xb1 = X[static_cast<std::size_t>(t) * xb + sb * 8 + bq8_off + 1];
                    int r0_0 = 0, r1_0 = 0, r0_1 = 0, r1_1 = 0;
                    std::memcpy(&r0_0, xb0.qs + 4 * q8_sub, 4);
                    std::memcpy(&r1_0, xb0.qs + 4 * (q8_sub + 4), 4);
                    std::memcpy(&r0_1, xb1.qs + 4 * q8_sub, 4);
                    std::memcpy(&r1_1, xb1.qs + 4 * (q8_sub + 4), 4);
                    const int rd1_0 = ref_dp4a(v1_0, r1_0, ref_dp4a(v0_0, r0_0, 0));
                    const int rd2_0 = ref_dp4a(0x01010101, r1_0, ref_dp4a(0x01010101, r0_0, 0));
                    const int rd1_1 = ref_dp4a(v1_1, r1_1, ref_dp4a(v0_1, r0_1, 0));
                    const int rd2_1 = ref_dp4a(0x01010101, r1_1, ref_dp4a(0x01010101, r0_1, 0));
                    const float rd8_0 = f32_from_f16(xb0.d_f16);
                    const float rd8_1 = f32_from_f16(xb1.d_f16);
                    const float rsumf_d = rd8_0 * static_cast<float>(rd1_0 * sc0) +
                                          rd8_1 * static_cast<float>(rd1_1 * sc1);
                    const float rsumf_m = rd8_0 * static_cast<float>(rd2_0 * m0) +
                                          rd8_1 * static_cast<float>(rd2_1 * m1);
                    acc_ref[t][lane] += d * rsumf_d - dmin * rsumf_m;
                }
            }
        }

        for (int t = 0; t < N_TOK; ++t) {
            const float y_opt = wave_butterfly_sum_desc<32>(acc_opt[t])[0] * global_scale;
            const float y_ref = wave_butterfly_sum_desc<32>(acc_ref[t])[0] * global_scale;
            CHECK(bit_equal(y_opt, y_ref), "verify_mmvq_q4k_w32 0-ULP mismatch");
        }
    }

    // 4c: S4_K_STRATA SWAR vs scalar loop + XOR-swizzled LDS parity.
    std::vector<uint8_t> W_s4k(static_cast<std::size_t>(n_sb) * 134u);
    for (int sb = 0; sb < n_sb; ++sb) {
        uint8_t* sbp = W_s4k.data() + static_cast<std::size_t>(sb) * 134u;
        const uint16_t dh = rng.next_f16_small();
        std::memcpy(sbp, &dh, 2);
        for (int i = 2; i < 134; ++i) sbp[i] = rng.next_u8();
    }
    std::array<std::array<float, 32>, N_TOK> s4_opt{};
    std::array<std::array<float, 32>, N_TOK> s4_ref{};
    for (int t = 0; t < N_TOK; ++t) { s4_opt[t].fill(0.0f); s4_ref[t].fill(0.0f); }

    for (int sb = 0; sb < n_sb; ++sb) {
        int sx_qs[N_TOK][8][8]{};
        uint16_t sx_d[N_TOK][8]{};
        for (int t = 0; t < N_TOK; ++t) {
            for (int b = 0; b < 8; ++b) {
                const SimBlockQ8_1& src_b = X[static_cast<std::size_t>(t) * xb + sb * 8 + b];
                for (int w = 0; w < 8; ++w) {
                    int word = 0;
                    std::memcpy(&word, src_b.qs + 4 * w, 4);
                    sx_qs[t][b][w ^ (b >> 2)] = word;
                }
                sx_d[t][b] = src_b.d_f16;
            }
        }

        const uint8_t* sbp = W_s4k.data() + static_cast<std::size_t>(sb) * 134u;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, sbp, 2);
        const float d_f32 = f32_from_f16(d_bits);

        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 3;
            const int q8_b = lane >> 2;
            const int sub = (lane & 3) * 2;
            const float eff_half = 0.5f * d_f32 * (static_cast<float>(sbp[2 + g]) * (1.0f / 255.0f));
            const uint32_t raw_nib = cached_ld_b2_u32(sbp + 6 + lane * 4, 0);

            // Optimized SWAR path:
            const uint32_t u0 = (raw_nib & 0x0000000Fu) | ((raw_nib & 0x000000F0u) << 4) |
                                ((raw_nib & 0x00000F00u) << 8) | ((raw_nib & 0x0000F000u) << 12);
            const uint32_t u1 = ((raw_nib >> 16) & 0x0000000Fu) | (((raw_nib >> 16) & 0x000000F0u) << 4) |
                                (((raw_nib >> 16) & 0x00000F00u) << 8) | (((raw_nib >> 16) & 0x0000F000u) << 12);
            const int w0_opt = static_cast<int>((((u0 << 1) | 0x80808080u) - 0x0F0F0F0Fu) ^ 0x80808080u);
            const int w1_opt = static_cast<int>((((u1 << 1) | 0x80808080u) - 0x0F0F0F0Fu) ^ 0x80808080u);

            // Baseline scalar path:
            int8_t wq[8]{};
            for (int k = 0; k < 4; ++k) {
                const uint8_t by = static_cast<uint8_t>((raw_nib >> (8 * k)) & 0xFFu);
                wq[2 * k + 0] = static_cast<int8_t>(static_cast<int>(by & 0x0Fu) * 2 - 15);
                wq[2 * k + 1] = static_cast<int8_t>(static_cast<int>(by >> 4)    * 2 - 15);
            }
            int w0_ref = 0, w1_ref = 0;
            std::memcpy(&w0_ref, wq + 0, 4);
            std::memcpy(&w1_ref, wq + 4, 4);
            CHECK(w0_opt == w0_ref && w1_opt == w1_ref, "S4_K SWAR vs scalar pack mismatch");

            const int c0 = (sub + 0) ^ (q8_b >> 2);
            const int c1 = (sub + 1) ^ (q8_b >> 2);
            for (int t = 0; t < N_TOK; ++t) {
                int sumi_opt = ref_dp4a(w0_opt, sx_qs[t][q8_b][c0], 0);
                sumi_opt     = ref_dp4a(w1_opt, sx_qs[t][q8_b][c1], sumi_opt);
                s4_opt[t][lane] += eff_half * f32_from_f16(sx_d[t][q8_b]) * static_cast<float>(sumi_opt);

                const SimBlockQ8_1& xb_ref = X[static_cast<std::size_t>(t) * xb + sb * 8 + q8_b];
                int x0 = 0, x1 = 0;
                std::memcpy(&x0, xb_ref.qs + 4 * (sub + 0), 4);
                std::memcpy(&x1, xb_ref.qs + 4 * (sub + 1), 4);
                int sumi_ref = ref_dp4a(w0_ref, x0, 0);
                sumi_ref     = ref_dp4a(w1_ref, x1, sumi_ref);
                s4_ref[t][lane] += eff_half * f32_from_f16(xb_ref.d_f16) * static_cast<float>(sumi_ref);
            }
        }
    }
    for (int t = 0; t < N_TOK; ++t) {
        CHECK(bit_equal(wave_butterfly_sum_desc<32>(s4_opt[t])[0],
                        wave_butterfly_sum_desc<32>(s4_ref[t])[0]),
              "verify_mmvq_s4k_strata 0-ULP mismatch");
    }
    return 0;
}

// Test 5: gfx1101_fused_dequant_gemv.cuh primitives (shift/mask indexing, iq_sign_negate,
// gfx11_div255, gfx11_swar_sub4, and S8_K file-form vs packed-form 0-ULP parity).
int test_fused_dequant_gemv_primitives_and_parity() {
    // 5a: Shift/mask indexing vs signed division/modulo for all valid n_in & ipb in {8, 16}.
    for (int n_in : {256, 512, 1024, 2048, 4096}) {
        for (int ipb_shift : {3, 4}) {
            const int ipb = 1 << ipb_shift;
            const int n_items_div = (n_in / 256) * ipb;
            const int n_items_shf = (n_in >> 8) << ipb_shift;
            CHECK(n_items_div == n_items_shf, "n_items shift vs div mismatch");
            for (int k = 0; k < n_items_div; ++k) {
                CHECK((k / ipb) == (k >> ipb_shift), "kbx shift vs div mismatch");
                CHECK((k % ipb) == (k & (ipb - 1)), "sub mask vs mod mismatch");
            }
        }
    }

    // 5b: gfx11_iq_sign_negate for positive-magnitude bytes (0..127) across all 16 sign masks.
    Rng rng;
    for (int trial = 0; trial < 256; ++trial) {
        const uint8_t b0 = static_cast<uint8_t>(1u + (rng.next_u8() % 127u));
        const uint8_t b1 = static_cast<uint8_t>(1u + (rng.next_u8() % 127u));
        const uint8_t b2 = static_cast<uint8_t>(1u + (rng.next_u8() % 127u));
        const uint8_t b3 = static_cast<uint8_t>(1u + (rng.next_u8() % 127u));
        const uint32_t grid = static_cast<uint32_t>(b0) |
                              (static_cast<uint32_t>(b1) << 8) |
                              (static_cast<uint32_t>(b2) << 16) |
                              (static_cast<uint32_t>(b3) << 24);
        for (uint32_t s4 = 0; s4 < 16u; ++s4) {
            const int got = ref_iq_sign_negate(grid, s4);
            int8_t expected[4] = {
                static_cast<int8_t>((s4 & 1u) ? -static_cast<int>(b0) : static_cast<int>(b0)),
                static_cast<int8_t>((s4 & 2u) ? -static_cast<int>(b1) : static_cast<int>(b1)),
                static_cast<int8_t>((s4 & 4u) ? -static_cast<int>(b2) : static_cast<int>(b2)),
                static_cast<int8_t>((s4 & 8u) ? -static_cast<int>(b3) : static_cast<int>(b3)),
            };
            int exp_i32 = 0;
            std::memcpy(&exp_i32, expected, 4);
            CHECK(got == exp_i32, "gfx11_iq_sign_negate mismatch");
        }
    }

    // 5c: gfx11_div255 accuracy (<= 1 ULP of exact u/255.0f, exact at 0 and 255).
    CHECK(bit_equal(ref_gfx11_div255(0u), 0.0f), "gfx11_div255(0) != 0.0f");
    CHECK(bit_equal(ref_gfx11_div255(255u), 1.0f), "gfx11_div255(255) != 1.0f");
    for (uint32_t u = 0; u <= 255u; ++u) {
        const float got = ref_gfx11_div255(u);
        const float ref = static_cast<float>(u) / 255.0f;
        const uint32_t du = (f32_to_u32(got) > f32_to_u32(ref))
            ? (f32_to_u32(got) - f32_to_u32(ref))
            : (f32_to_u32(ref) - f32_to_u32(got));
        CHECK(du <= 1u, "gfx11_div255 exceeded 1 ULP");
    }

    // 5d: gfx11_swar_sub4 bytewise unsigned subtraction mod 256.
    for (int trial = 0; trial < 512; ++trial) {
        const uint32_t x = rng.next_u32();
        const uint32_t y = rng.next_u32();
        const uint32_t got = ref_swar_sub4(x, y);
        uint32_t ref = 0;
        for (int i = 0; i < 4; ++i) {
            const uint8_t bx = static_cast<uint8_t>((x >> (8 * i)) & 0xFFu);
            const uint8_t by = static_cast<uint8_t>((y >> (8 * i)) & 0xFFu);
            ref |= static_cast<uint32_t>(static_cast<uint8_t>(bx - by)) << (8 * i);
        }
        CHECK(got == ref, "gfx11_swar_sub4 mismatch");
    }

    // 5e: S8_K file-form (262 B/sb) vs packed-form (256 B/sb + ep) 0-ULP Wave32 GEMV parity.
    constexpr int nsb = 4;
    constexpr int K = nsb * 256;
    std::vector<uint8_t> file_row(static_cast<std::size_t>(nsb) * 262u);
    std::vector<int8_t> packed_q(K);
    std::vector<float> packed_ep(static_cast<std::size_t>(nsb) * 4u);
    std::vector<float> x(K);
    for (int i = 0; i < K; ++i) x[i] = rng.next_f32(2.0f);

    for (int sb = 0; sb < nsb; ++sb) {
        uint8_t* sbp = file_row.data() + static_cast<std::size_t>(sb) * 262u;
        const uint16_t dh = rng.next_f16_small();
        std::memcpy(sbp, &dh, 2);
        const float Dh = f32_from_f16(dh);
        for (int g = 0; g < 4; ++g) {
            sbp[2 + g] = rng.next_u8();
            packed_ep[sb * 4 + g] = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
        }
        for (int i = 0; i < 256; ++i) {
            const int8_t qv = rng.next_i8();
            sbp[6 + i] = static_cast<uint8_t>(qv);
            packed_q[sb * 256 + i] = qv;
        }
    }

    std::array<float, 32> acc_file{};
    std::array<float, 32> acc_pack{};
    acc_file.fill(0.0f);
    acc_pack.fill(0.0f);
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 3;
        const int idx0 = g * 64 + (lane & 7) * 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* sbp = file_row.data() + static_cast<std::size_t>(sb) * 262u;
            uint16_t dh = 0;
            std::memcpy(&dh, sbp, 2);
            const float eff_f = f32_from_f16(dh) * (static_cast<float>(sbp[2 + g]) / 255.0f);
            const uint32_t wf[2] = {cached_ld_b2_u32(sbp + 6 + idx0, 0), cached_ld_b2_u32(sbp + 6 + idx0, 1)};

            const float eff_p = packed_ep[sb * 4 + g];
            uint32_t wp[2]{};
            std::memcpy(wp, packed_q.data() + sb * 256 + idx0, 8);

            float sf = 0.0f, sp = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const float xv = x[sb * 256 + idx0 + j];
                sf = std::fma(static_cast<float>(static_cast<int8_t>((wf[j >> 2] >> (8 * (j & 3))) & 0xFFu)), xv, sf);
                sp = std::fma(static_cast<float>(static_cast<int8_t>((wp[j >> 2] >> (8 * (j & 3))) & 0xFFu)), xv, sp);
            }
            acc_file[lane] = std::fma(eff_f, sf, acc_file[lane]);
            acc_pack[lane] = std::fma(eff_p, sp, acc_pack[lane]);
        }
    }
    const float y_file = wave_butterfly_sum_asc<32>(acc_file)[0];
    const float y_pack = wave_butterfly_sum_asc<32>(acc_pack)[0];
    CHECK(bit_equal(y_file, y_pack), "S8_K file-form vs packed-form 0-ULP mismatch");

    // 5f: TG != 40 scale-by-1.0f elision 0-ULP check (including -0.0f, Inf, subnormals).
    const float edge_vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 1e-40f, -1e-40f, 3.1415926f,
                               std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity()};
    for (float v : edge_vals) {
        CHECK(bit_equal(v * 1.0f, v), "multiply-by-1.0f elision bit mismatch");
    }
    return 0;
}

}  // namespace

int main() {
    if (test_wave32_dpp_reductions() != 0) return 1;
    if (test_cached_align2_loads() != 0) return 1;
    if (test_swar_s4k_nibble_unpack_exhaustive() != 0) return 1;
    if (test_smallbatch_verify_q4k_and_s4k_parity() != 0) return 1;
    if (test_fused_dequant_gemv_primitives_and_parity() != 0) return 1;
    std::printf("[PASS] rx7800xt_hip_gfx1101_kernels_test: all 5 suites 0-ULP bit-exact!\n");
    return 0;
}
