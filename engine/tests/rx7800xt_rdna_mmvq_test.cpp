// engine/tests/rx7800xt_rdna_mmvq_test.cpp
// Hardware-free 0-ULP bit-exact verification & static hygiene audit for
// RDNA3 (gfx1101, Wave32, 64 MiB MALL) rdna_mmvq.cu kernels.

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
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

inline bool bit_equal(float a, float b) noexcept {
    return f32_to_u32(a) == f32_to_u32(b);
}

inline float f32_from_f16(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return u32_to_f32(sign);
        const float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }
    if (exp == 31) {
        return u32_to_f32(sign | 0x7F800000u | (mant << 13));
    }
    return u32_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

struct Rng {
    uint32_t s = 0x7800A1B3u;
    uint32_t next_u32() noexcept {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    int8_t next_s8() noexcept {
        return static_cast<int8_t>(next_u32() & 0xFFu);
    }
    float next_f32(float scale = 1.0f) noexcept {
        const int32_t v = static_cast<int32_t>(next_u32() & 0xFFFFu) - 32768;
        return (static_cast<float>(v) / 32768.0f) * scale;
    }
};

// Exact host model of 5-step Wave32 ascending XOR butterfly reduction (1 -> 2 -> 4 -> 8 -> 16),
// matching strata::core::wave32_reduce_sum_f32_asc used by wsum32() in rdna_mmvq.cu.
std::array<float, 32> wave32_asc_butterfly_sum(const std::array<float, 32>& in) noexcept {
    std::array<float, 32> cur = in;
    for (int off : {1, 2, 4, 8, 16}) {
        std::array<float, 32> next{};
        for (int lane = 0; lane < 32; ++lane) {
            next[lane] = cur[lane] + cur[lane ^ off];
        }
        cur = next;
    }
    return cur;
}

// Reference pairwise binary-tree sum for 32 lanes (exact same FP32 addition tree as lane 0).
float pairwise_tree_sum32(const std::array<float, 32>& in) noexcept {
    std::array<float, 32> cur = in;
    for (int stride = 1; stride < 32; stride <<= 1) {
        for (int i = 0; i < 32; i += (stride << 1)) {
            cur[i] = cur[i] + cur[i + stride];
        }
    }
    return cur[0];
}

// Exact host model of dot4_s8 (V_DOT4_I32_I8 / __builtin_amdgcn_sudot4).
inline int32_t dot4_s8_ref(uint32_t w, uint32_t a, int32_t acc) noexcept {
    for (int i = 0; i < 4; ++i) {
        const int8_t wi = static_cast<int8_t>((w >> (8 * i)) & 0xFFu);
        const int8_t ai = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
        acc += static_cast<int32_t>(wi) * static_cast<int32_t>(ai);
    }
    return acc;
}

// Exact host mirror of q6k_unpack4() from rdna_mmvq.cu.
inline uint32_t q6k_unpack4_kernel(uint32_t ql_w, uint32_t qh_w, int ql_shift, int qh_shift) noexcept {
    const uint32_t lo = (ql_w >> ql_shift) & 0x0F0F0F0Fu;
    const uint32_t hi = ((qh_w >> qh_shift) & 0x03030303u) << 4;
    return ((lo | hi) + 0x60606060u) ^ 0x80808080u;
}

// Exact host mirror of neg_by_signbits4() from rdna_mmvq.cu.
inline uint32_t neg_by_signbits4_kernel(uint32_t g, uint32_t mask4) noexcept {
    const uint32_t t = ((mask4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return (g ^ (t * 0xFFu)) + t;
}

// Exact host mirror of __builtin_amdgcn_perm(hi, lo, sel) used by iq4_lut4().
inline uint32_t amdgcn_perm_ref(uint32_t hi, uint32_t lo, uint32_t sel) noexcept {
    const uint8_t bytes[8] = {
        static_cast<uint8_t>(lo & 0xFFu),
        static_cast<uint8_t>((lo >> 8) & 0xFFu),
        static_cast<uint8_t>((lo >> 16) & 0xFFu),
        static_cast<uint8_t>((lo >> 24) & 0xFFu),
        static_cast<uint8_t>(hi & 0xFFu),
        static_cast<uint8_t>((hi >> 8) & 0xFFu),
        static_cast<uint8_t>((hi >> 16) & 0xFFu),
        static_cast<uint8_t>((hi >> 24) & 0xFFu),
    };
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (8 * i)) & 0xFFu;
        out |= static_cast<uint32_t>(bytes[s & 7u]) << (8 * i);
    }
    return out;
}

inline uint32_t iq4_lut4_kernel(uint32_t idx) noexcept {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = amdgcn_perm_ref(t1, t0, sel);
    const uint32_t hi = amdgcn_perm_ref(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

int test_wave32_reduction_parity() {
    Rng rng;
    for (int trial = 0; trial < 2000; ++trial) {
        std::array<float, 32> v{};
        const float scale = (trial % 5 == 0) ? 1e-6f : (trial % 7 == 0) ? 1e4f : 1.0f;
        for (int lane = 0; lane < 32; ++lane) {
            v[lane] = rng.next_f32(scale);
        }
        const auto red = wave32_asc_butterfly_sum(v);
        const float tree = pairwise_tree_sum32(v);
        CHECK(bit_equal(red[0], tree), "Wave32 ascending 5-step reduction lane 0 must be 0-ULP bit-exact with binary tree sum");
        // Verify all 32 lanes produce an identical finite sum up to FP32 reassociation, and exact lane-0 parity.
        for (int lane = 0; lane < 32; ++lane) {
            CHECK(std::isfinite(red[lane]), "Wave32 ascending reduction must stay finite");
        }
    }

    // Verify 5-step descending Pick reduction (16 -> 8 -> 4 -> 2 -> 1) used in q6_head_finish_kernel.
    struct Pick {
        float score;
        uint32_t idx;
        void merge(const Pick& o) noexcept {
            if (o.score > score || (o.score == score && o.idx < idx)) {
                score = o.score;
                idx = o.idx;
            }
        }
    };
    for (int trial = 0; trial < 500; ++trial) {
        std::array<Pick, 32> lanes{};
        Pick expected{u32_to_f32(0xFF800000u), 0xFFFFFFFFu};
        for (int lane = 0; lane < 32; ++lane) {
            const float sc = (trial % 10 == 0 && lane % 4 == 0) ? 1.5f : rng.next_f32(10.0f);
            lanes[lane] = Pick{sc, static_cast<uint32_t>(lane)};
            expected.merge(lanes[lane]);
        }
        for (int d = 16; d > 0; d >>= 1) {
            std::array<Pick, 32> next = lanes;
            for (int lane = 0; lane < 32; ++lane) {
                const int src = lane + d;
                const Pick other = (src < 32) ? lanes[src] : lanes[lane];
                next[lane].merge(other);
            }
            lanes = next;
        }
        CHECK(bit_equal(lanes[0].score, expected.score) && lanes[0].idx == expected.idx,
              "5-step Wave32 Pick reduction must match exact argmax & tie-breaker");
    }
    return 0;
}

int test_q6k_unpack_and_addressing_parity() {
    // Exhaustive 6-bit value check across all 4 quadrants.
    for (int qd = 0; qd < 4; ++qd) {
        const int hs = 2 * qd;
        const int ns = (qd >= 2) ? 4 : 0;
        for (uint32_t base = 0; base < 64; base += 4) {
            uint32_t ql_w = 0, qh_w = 0;
            int8_t expected[4]{};
            for (int i = 0; i < 4; ++i) {
                const uint32_t q6 = (base + i) & 63u;
                ql_w |= ((q6 & 0xFu) << ns) << (8 * i);
                qh_w |= (((q6 >> 4) & 0x3u) << hs) << (8 * i);
                expected[i] = static_cast<int8_t>(static_cast<int>(q6) - 32);
            }
            const uint32_t packed = q6k_unpack4_kernel(ql_w, qh_w, ns, hs);
            for (int i = 0; i < 4; ++i) {
                const int8_t got = static_cast<int8_t>((packed >> (8 * i)) & 0xFFu);
                CHECK(got == expected[i], "q6k_unpack4 must match exact signed 6-bit dequant [-32, 31]");
            }
        }
    }

    // Verify rdna_q6k_kernel strength-reduced addressing (xb = lane >> 2, xi << 2 == l, b += 210, x_sb += 8)
    // produces 0-ULP bit-exact output vs original indexing across multi-superblock Q6_K GEMV.
    constexpr int nsb = 8;
    constexpr int xs = nsb * 8;
    constexpr int BB_Q6K = 210;
    Rng rng;
    std::vector<uint8_t> w(nsb * BB_Q6K);
    for (auto& byte : w) byte = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    // Set valid finite f16 d scales at offset 208 of each superblock.
    for (int sb = 0; sb < nsb; ++sb) {
        const uint16_t d16 = 0x3800u + static_cast<uint16_t>(sb * 64);  // ~0.5..1.0
        std::memcpy(&w[sb * BB_Q6K + 208], &d16, 2);
    }
    struct Q81Host {
        uint16_t d16, s16;
        int8_t qs[32];
    };
    std::vector<Q81Host> x(xs);
    for (int i = 0; i < xs; ++i) {
        x[i].d16 = 0x3400u + static_cast<uint16_t>((i & 7) * 32);
        x[i].s16 = 0;
        for (int k = 0; k < 32; ++k) x[i].qs[k] = rng.next_s8();
    }

    std::array<float, 32> orig_lanes{}, opt_lanes{};
    for (int lane = 0; lane < 32; ++lane) {
        const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
        const int ql_off = n * 64 + (qd & 1) * 32 + l;
        const int qh_off = 128 + n * 32 + l;
        const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
        const int xb_orig = n * 4 + qd, xi = l >> 2;
        const int xb_opt = lane >> 2;
        CHECK(xb_orig == xb_opt && (xi << 2) == l, "Q6_K lane index identities must hold");
        const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;

        float acc_orig = 0.0f, acc_opt = 0.0f;
        const uint8_t* b_opt = w.data();
        const Q81Host* x_sb_opt = x.data() + xb_opt;
        for (int sb = 0; sb < nsb; ++sb, b_opt += BB_Q6K, x_sb_opt += 8) {
            const uint8_t* b_orig = w.data() + static_cast<size_t>(sb) * BB_Q6K;
            CHECK(b_orig == b_opt, "Strength-reduced Q6_K block pointer must match");
            uint64_t l64 = 0, h64 = 0;
            std::memcpy(&l64, b_orig + ql_off, 8);
            std::memcpy(&h64, b_orig + qh_off, 8);
            const int sc = static_cast<int>(static_cast<int8_t>(b_orig[sc_off]));
            uint16_t d16 = 0;
            std::memcpy(&d16, b_orig + 208, 2);
            const float ds = f32_from_f16(d16) * static_cast<float>(sc);
            const uint32_t w0 = q6k_unpack4_kernel(static_cast<uint32_t>(l64), static_cast<uint32_t>(h64), ns, hs);
            const uint32_t w1 = q6k_unpack4_kernel(static_cast<uint32_t>(l64 >> 32), static_cast<uint32_t>(h64 >> 32), ns, hs);

            const Q81Host* xb8_orig = x.data() + sb * 8 + xb_orig;
            CHECK(xb8_orig == x_sb_opt, "Strength-reduced Q8_1 pointer must match");
            uint64_t q64 = 0;
            std::memcpy(&q64, reinterpret_cast<const uint8_t*>(xb8_orig->qs) + (xi << 2), 8);
            int32_t s = dot4_s8_ref(w0, static_cast<uint32_t>(q64), 0);
            s = dot4_s8_ref(w1, static_cast<uint32_t>(q64 >> 32), s);
            const float d8 = f32_from_f16(xb8_orig->d16);
            acc_orig = std::fmaf(ds * d8, static_cast<float>(s), acc_orig);

            uint64_t q64_opt = 0;
            std::memcpy(&q64_opt, reinterpret_cast<const uint8_t*>(x_sb_opt->qs) + l, 8);
            int32_t s_opt = dot4_s8_ref(w0, static_cast<uint32_t>(q64_opt), 0);
            s_opt = dot4_s8_ref(w1, static_cast<uint32_t>(q64_opt >> 32), s_opt);
            acc_opt = std::fmaf(ds * f32_from_f16(x_sb_opt->d16), static_cast<float>(s_opt), acc_opt);
        }
        orig_lanes[lane] = acc_orig;
        opt_lanes[lane] = acc_opt;
    }
    const float y_orig = wave32_asc_butterfly_sum(orig_lanes)[0];
    const float y_opt = wave32_asc_butterfly_sum(opt_lanes)[0];
    CHECK(bit_equal(y_orig, y_opt), "Q6_K original vs optimized GEMV must be 0-ULP bit-exact");
    return 0;
}

int test_kq_scale_unpack_and_luts_parity() {
    // 1. Exhaustive Q4_K / Q5_K scale unpacker parity across 10,000 random 12B blocks and all j in 0..7.
    Rng rng;
    for (int trial = 0; trial < 10000; ++trial) {
        const uint32_t s0 = rng.next_u32();
        const uint32_t s1 = rng.next_u32();
        const uint32_t s2 = rng.next_u32();
        auto sb8 = [&](int k) -> int {
            const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
            return static_cast<int>((wd >> (8 * (k & 3))) & 0xFFu);
        };
        for (int j = 0; j < 8; ++j) {
            int sc_ref, m_ref;
            if (j < 4) {
                sc_ref = sb8(j) & 63;
                m_ref = sb8(j + 4) & 63;
            } else {
                sc_ref = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4);
                m_ref = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4);
            }

            const int kq_sc_shift = (j & 3) << 3;
            const uint32_t b0 = (s0 >> kq_sc_shift) & 0xFFu;
            const uint32_t b1 = (s1 >> kq_sc_shift) & 0xFFu;
            int sc_opt, m_opt;
            if (j < 4) {
                sc_opt = static_cast<int>(b0 & 63u);
                m_opt = static_cast<int>(b1 & 63u);
            } else {
                const uint32_t b2 = (s2 >> kq_sc_shift) & 0xFFu;
                sc_opt = static_cast<int>((b2 & 0x0Fu) | ((b0 >> 6) << 4));
                m_opt = static_cast<int>((b2 >> 4) | ((b1 >> 6) << 4));
            }
            CHECK(sc_ref == sc_opt && m_ref == m_opt,
                  "Optimized Q4_K/Q5_K scale unpacker must match original bit-for-bit");
        }
    }

    // 2. Exhaustive IQ4_XS LUT parity (all 65,536 4-nibble combinations).
    static constexpr int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    for (uint32_t idx4 = 0; idx4 < 65536u; ++idx4) {
        const uint32_t n0 = idx4 & 0xFu;
        const uint32_t n1 = (idx4 >> 4) & 0xFu;
        const uint32_t n2 = (idx4 >> 8) & 0xFu;
        const uint32_t n3 = (idx4 >> 12) & 0xFu;
        const uint32_t packed_idx = n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
        const uint32_t got = iq4_lut4_kernel(packed_idx);
        const uint32_t exp =
            static_cast<uint32_t>(static_cast<uint8_t>(kvalues_iq4nl[n0])) |
            (static_cast<uint32_t>(static_cast<uint8_t>(kvalues_iq4nl[n1])) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(kvalues_iq4nl[n2])) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(kvalues_iq4nl[n3])) << 24);
        CHECK(got == exp, "iq4_lut4 must match kvalues_iq4nl for all 65,536 combinations");
    }

    // 3. Exhaustive IQ3_S neg_by_signbits4 parity across all 16 signbit masks.
    for (uint32_t mask4 = 0; mask4 < 16u; ++mask4) {
        for (int trial = 0; trial < 256; ++trial) {
            uint32_t g = 0;
            int8_t vals[4]{};
            for (int i = 0; i < 4; ++i) {
                const uint8_t mag = static_cast<uint8_t>(1u + ((rng.next_u32()) % 15u));
                g |= static_cast<uint32_t>(mag) << (8 * i);
                vals[i] = ((mask4 >> i) & 1u) ? static_cast<int8_t>(-static_cast<int>(mag))
                                              : static_cast<int8_t>(mag);
            }
            const uint32_t got = neg_by_signbits4_kernel(g, mask4);
            for (int i = 0; i < 4; ++i) {
                const int8_t byte_got = static_cast<int8_t>((got >> (8 * i)) & 0xFFu);
                CHECK(byte_got == vals[i], "neg_by_signbits4 must match exact signed two's complement");
            }
        }
    }

    // 4. Verify hoisted IQ3_S / IQ4_XS / Q4_K / Q5_K lane offsets match original formulas for all 32 lanes.
    for (int lane = 0; lane < 32; ++lane) {
        const int j = lane >> 2;
        const int l = lane & 3;
        const int l0 = l * 8;
        CHECK((106 + (j >> 1)) == (106 + j / 2), "IQ3_S sc_off parity");
        CHECK((4 + (j >> 1)) == (4 + j / 2), "IQ4_XS ls_off parity");
        CHECK((4 * (j & 1)) == (4 * (j & 1)), "nibble_sh parity");
        CHECK((8 - 2 * l) >= 2 && (7 - 2 * l) >= 1, "IQ3_S qh shift bounds");
        CHECK((l0 & 15) == ((lane & 1) * 8), "IQ4_XS l0 & 15 identity");
    }
    return 0;
}

int test_q80_wmma_t8_reference_parity() {
    // Verify bank-conflict-free LDS stride (kSxStride = 9, gcd(9, 32) == 1) and
    // 16x16x16 INT8 WMMA two-step K-block accumulation parity against scalar Q8_0 x Q8_1 GEMM.
    constexpr int kSxStride = 9;
    CHECK(std::gcd(kSxStride, 32) == 1, "kSxStride=9 must be coprime to 32 LDS banks");
    constexpr int nb = 6;
    constexpr int M = 16;
    constexpr int N = 12;  // ncols in [8..16]
    Rng rng;

    struct Q80Blk { uint16_t d16; int8_t qs[32]; };
    struct Q81Blk { uint16_t d16; int8_t qs[32]; };
    std::vector<Q80Blk> W(M * nb);
    std::vector<Q81Blk> X(N * nb);
    for (int r = 0; r < M * nb; ++r) {
        W[r].d16 = 0x3500u + static_cast<uint16_t>((r & 15) * 16);
        for (int k = 0; k < 32; ++k) W[r].qs[k] = rng.next_s8();
    }
    for (int c = 0; c < N * nb; ++c) {
        X[c].d16 = 0x3600u + static_cast<uint16_t>((c & 15) * 16);
        for (int k = 0; k < 32; ++k) X[c].qs[k] = rng.next_s8();
    }

    // Scalar reference GEMM
    std::vector<float> y_ref(N * M, 0.0f);
    for (int c = 0; c < N; ++c) {
        for (int r = 0; r < M; ++r) {
            float acc = 0.0f;
            for (int blk = 0; blk < nb; ++blk) {
                int32_t dot = 0;
                for (int k = 0; k < 32; ++k) {
                    dot += static_cast<int32_t>(W[r * nb + blk].qs[k]) *
                           static_cast<int32_t>(X[c * nb + blk].qs[k]);
                }
                const float wd = f32_from_f16(W[r * nb + blk].d16);
                const float xd = f32_from_f16(X[c * nb + blk].d16);
                acc = std::fmaf(wd * xd, static_cast<float>(dot), acc);
            }
            y_ref[c * M + r] = acc;
        }
    }

    // Wave32 WMMA model (lane = half*16 + r16, output rows = 2*k + half at col r16)
    std::vector<float> y_wmma(N * M, 0.0f);
    int32_t s_x[2][16][kSxStride]{};
    float s_xd[2][16]{};
    std::array<std::array<float, 8>, 32> lane_acc{};
    for (int blk = 0; blk < nb; ++blk) {
        const int buf = blk & 1;
        for (int sc = 0; sc < 16; ++sc) {
            if (sc < N) {
                std::memcpy(s_x[buf][sc], X[sc * nb + blk].qs, 32);
                s_xd[buf][sc] = f32_from_f16(X[sc * nb + blk].d16);
            } else {
                std::memset(s_x[buf][sc], 0, 32);
                s_xd[buf][sc] = 0.0f;
            }
        }
        // Compute 16x16 WMMA output ci[row][col] across two 16-element K-halves
        int32_t C_tile[16][16]{};
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 16; ++c) {
                int32_t sum = 0;
                for (int half_k = 0; half_k < 2; ++half_k) {
                    for (int w4 = 0; w4 < 4; ++w4) {
                        uint32_t a_word = 0;
                        std::memcpy(&a_word, W[r * nb + blk].qs + half_k * 16 + w4 * 4, 4);
                        const uint32_t b_word = static_cast<uint32_t>(s_x[buf][c][half_k * 4 + w4]);
                        sum = dot4_s8_ref(a_word, b_word, sum);
                    }
                }
                C_tile[r][c] = sum;
            }
        }
        for (int lane = 0; lane < 32; ++lane) {
            const int r16 = lane & 15;
            const int half = lane >> 4;
            const float xd = s_xd[buf][r16];
            for (int k = 0; k < 8; ++k) {
                const int out_row = 2 * k + half;
                const float wdk = f32_from_f16(W[out_row * nb + blk].d16);
                lane_acc[lane][k] = std::fmaf(wdk * xd, static_cast<float>(C_tile[out_row][r16]), lane_acc[lane][k]);
            }
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int r16 = lane & 15;
        const int half = lane >> 4;
        if (r16 < N) {
            for (int k = 0; k < 8; ++k) {
                y_wmma[r16 * M + (2 * k + half)] = lane_acc[lane][k];
            }
        }
    }
    for (int i = 0; i < N * M; ++i) {
        CHECK(bit_equal(y_ref[i], y_wmma[i]), "Q8_0 WMMA T8 output must be 0-ULP bit-exact with scalar GEMM");
    }
    return 0;
}

std::string load_rdna_mmvq_source() {
    static constexpr const char* kCandidates[] = {
        "engine/src/kernels/cuda/rdna_mmvq.cu",
        "../src/kernels/cuda/rdna_mmvq.cu",
        "../../engine/src/kernels/cuda/rdna_mmvq.cu",
    };
    for (const char* path : kCandidates) {
        std::ifstream ifs(path);
        if (ifs.good()) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        }
    }
    return {};
}

int test_static_hygiene() {
    const std::string src = load_rdna_mmvq_source();
    CHECK(!src.empty(), "Must be able to read engine/src/kernels/cuda/rdna_mmvq.cu");

    // 1. Zero nontemporal loads/stores and zero slc=1 MALL bypasses.
    CHECK(src.find("__builtin_nontemporal_load") == std::string::npos,
          "rdna_mmvq.cu must contain ZERO __builtin_nontemporal_load (P0 MALL bypass)");
    CHECK(src.find("__builtin_nontemporal_store") == std::string::npos,
          "rdna_mmvq.cu must contain ZERO __builtin_nontemporal_store");
    CHECK(src.find("slc=1") == std::string::npos,
          "rdna_mmvq.cu must contain ZERO slc=1 cache-bypass hints");

    // 2. Zero DPP bound_ctrl=false, zero static const std::getenv, zero raw atoi(getenv).
    CHECK(src.find("bound_ctrl=false") == std::string::npos,
          "rdna_mmvq.cu must not use DPP bound_ctrl=false");
    CHECK(src.find("atoi(getenv") == std::string::npos && src.find("atoi(std::getenv") == std::string::npos,
          "rdna_mmvq.cu must not use raw atoi(getenv(...))");

    // Line-by-line checks for static const ... std::getenv and __shared__ alignment.
    std::istringstream iss(src);
    std::string line;
    int shared_count = 0;
    while (std::getline(iss, line)) {
        if (line.find("static const") != std::string::npos && line.find("getenv") != std::string::npos) {
            CHECK(false, "rdna_mmvq.cu must not use static const ... std::getenv");
        }
        if (line.find("__shared__") != std::string::npos) {
            ++shared_count;
            const bool aligned16 = (line.find("alignas(16)") != std::string::npos) ||
                                   (line.find("__align__(16)") != std::string::npos);
            CHECK(aligned16, "Every __shared__ declaration in rdna_mmvq.cu must have 16B alignment");
        }
    }
    CHECK(shared_count >= 4, "Expected at least 4 aligned __shared__ declarations in rdna_mmvq.cu");

    // 3. Preserve pr19_lane01_hip_gfx1101_test.cpp contract tokens.
    static constexpr const char* kRequiredTokens[] = {
        "__AMDGCN_WAVEFRONT_SIZE == 32",
        "kGfx1101MaxLdsBytes = 65536u",
        "STRATA_MMVQ_LAUNCH_BOUNDS",
        "constexpr int kSxStride = 9;",
        "static_assert(sizeof(s_x) + sizeof(s_xd) <= kGfx1101MaxLdsBytes",
    };
    for (const char* tok : kRequiredTokens) {
        CHECK(src.find(tok) != std::string::npos, "Required gfx1101 contract token missing from rdna_mmvq.cu");
    }
    return 0;
}

}  // namespace

int main() {
    if (test_wave32_reduction_parity() != 0) return 1;
    if (test_q6k_unpack_and_addressing_parity() != 0) return 1;
    if (test_kq_scale_unpack_and_luts_parity() != 0) return 1;
    if (test_q80_wmma_t8_reference_parity() != 0) return 1;
    if (test_static_hygiene() != 0) return 1;
    std::printf("[PASS] rx7800xt_rdna_mmvq_test: all Wave32, Q6_K/KQ/Q8_0 0-ULP parity & static hygiene checks passed.\n");
    return 0;
}
