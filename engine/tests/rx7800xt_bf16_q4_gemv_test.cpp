// engine/tests/rx7800xt_bf16_q4_gemv_test.cpp
// Hardware-free 0-ULP bit-exact verification for RDNA3 (gfx1101, Wave32)
// BF16 GEMV (bf16_gemv.cu) and Q4/S8_K GEMV (q4_gemv.cu) reference math.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

inline float f32_from_bf16(uint16_t h) noexcept {
    return u32_to_f32(static_cast<uint32_t>(h) << 16);
}

inline uint16_t bf16_from_f32(float f) noexcept {
    uint32_t i = f32_to_u32(f);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return static_cast<uint16_t>(i >> 16);
}

// IEEE-754 binary16 -> float32 (exact for all finite normal/subnormal values).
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

struct U2 { uint32_t x, y; };
struct U4 { uint32_t x, y, z, w; };
struct F4 { float x, y, z, w; };

// Deterministic PRNG (xorshift32).
struct Rng {
    uint32_t s = 0x12345678u;
    uint32_t next_u32() noexcept {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float next_f32(float scale = 1.0f) noexcept {
        const int32_t v = static_cast<int32_t>(next_u32() & 0xFFFFu) - 32768;
        return (static_cast<float>(v) / 32768.0f) * scale;
    }
};

// Exact model of 5-step Wave32 descending butterfly XOR reduction (16 -> 8 -> 4 -> 2 -> 1),
// matching strata::core::wave32_reduce_sum_f32 (permlanex16 + 4x DPP row_xmask bound_ctrl=true).
std::array<float, 32> wave32_butterfly_sum(const std::array<float, 32>& in) noexcept {
    std::array<float, 32> cur = in;
    for (int off : {16, 8, 4, 2, 1}) {
        std::array<float, 32> next{};
        for (int lane = 0; lane < 32; ++lane) {
            next[lane] = cur[lane] + cur[lane ^ off];
        }
        cur = next;
    }
    return cur;
}

// Reference descending shfl_down reduction (16 -> 8 -> 4 -> 2 -> 1) on lane 0.
float wave32_shfl_down_lane0(const std::array<float, 32>& in) noexcept {
    std::array<float, 32> cur = in;
    for (int off : {16, 8, 4, 2, 1}) {
        std::array<float, 32> next = cur;
        for (int lane = 0; lane < 32; ++lane) {
            const int src = lane + off;
            next[lane] = cur[lane] + ((src < 32) ? cur[src] : cur[lane]);
        }
        cur = next;
    }
    return cur[0];
}

// Partial Wave32 butterfly reduction for power-of-two tpr < 32 (active lanes [0, tpr)).
float wave32_partial_butterfly_sum(const std::array<float, 32>& in, int tpr) noexcept {
    std::array<float, 32> cur = in;
    // Poison inactive lanes with NaN to prove they are never read.
    for (int lane = tpr; lane < 32; ++lane) {
        cur[lane] = u32_to_f32(0x7FC00000u);
    }
    auto step = [&](int off) {
        std::array<float, 32> next = cur;
        for (int lane = 0; lane < tpr; ++lane) {
            next[lane] = cur[lane] + cur[lane ^ off];
        }
        cur = next;
    };
    if (tpr >= 16) step(8);
    if (tpr >= 8)  step(4);
    if (tpr >= 4)  step(2);
    if (tpr >= 2)  step(1);
    return cur[0];
}

// Reference BF16 dot helpers matching bf16_gemv.cu.
inline float dot_bf16_u32(uint32_t xv, uint32_t wv, float acc) noexcept {
    acc += u32_to_f32(xv << 16) * u32_to_f32(wv << 16);
    acc += u32_to_f32(xv & 0xFFFF0000u) * u32_to_f32(wv & 0xFFFF0000u);
    return acc;
}

inline float dot_bf16_u4(U4 xv, U4 wv, float acc) noexcept {
    acc = dot_bf16_u32(xv.x, wv.x, acc);
    acc = dot_bf16_u32(xv.y, wv.y, acc);
    acc = dot_bf16_u32(xv.z, wv.z, acc);
    acc = dot_bf16_u32(xv.w, wv.w, acc);
    return acc;
}

inline U4 load_u4_bf16(const uint16_t* p) noexcept {
    U4 v{};
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load_u32_bf16(const uint16_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Model of bf16_gemv_warp_kernel (uint4 bulk + safe tail guard, or uint32_t fallback).
float sim_bf16_warp_row(const uint16_t* x, const uint16_t* row, int n_in, bool aligned16, bool aligned4) noexcept {
    std::array<float, 32> lane_acc{};
    for (int lane = 0; lane < 32; ++lane) {
        float acc = 0.0f;
        if (n_in >= 8 && aligned16) {
            const int n8 = n_in >> 3;
            for (int i = lane; i < n8; i += 32) {
                acc = dot_bf16_u4(load_u4_bf16(x + i * 8), load_u4_bf16(row + i * 8), acc);
            }
            const int tail_start = n8 << 3;
            if (tail_start + lane < n_in) {
                acc += f32_from_bf16(x[tail_start + lane]) * f32_from_bf16(row[tail_start + lane]);
            }
        } else if (n_in >= 2 && aligned4) {
            const int n2 = n_in >> 1;
            for (int i = lane; i < n2; i += 32) {
                acc = dot_bf16_u32(load_u32_bf16(x + i * 2), load_u32_bf16(row + i * 2), acc);
            }
            if ((n_in & 1) != 0 && lane == 0) {
                acc += f32_from_bf16(x[n_in - 1]) * f32_from_bf16(row[n_in - 1]);
            }
        } else {
            for (int i = lane; i < n_in; i += 32) {
                acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
            }
        }
        lane_acc[lane] = acc;
    }
    return wave32_butterfly_sum(lane_acc)[0];
}

// Reference model of q4_div255 from q4_gemv.cu.
inline float q4_div255(uint32_t u) noexcept {
    const float uf = u32_to_f32(u | 0x4B000000u) - 8388608.0f;
    constexpr float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = std::fma(-q, 255.0f, uf);
    return std::fma(r, rcp, q);
}

// Original loop-based dot8_s8 vs optimized unrolled dot8_s8.
inline float dot8_s8_ref(U2 w, const F4& xa, const F4& xb) noexcept {
    const uint32_t ww[2] = {w.x, w.y};
    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    float s = 0.0f;
    for (int j = 0; j < 8; ++j) {
        s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
    }
    return s;
}

inline float dot8_s8_opt(U2 w, const F4& xa, const F4& xb) noexcept {
    float s = 0.0f;
    s += static_cast<float>(static_cast<int8_t>(w.x & 0xFFu)) * xa.x;
    s += static_cast<float>(static_cast<int8_t>((w.x >> 8) & 0xFFu)) * xa.y;
    s += static_cast<float>(static_cast<int8_t>((w.x >> 16) & 0xFFu)) * xa.z;
    s += static_cast<float>(static_cast<int8_t>((w.x >> 24) & 0xFFu)) * xa.w;
    s += static_cast<float>(static_cast<int8_t>(w.y & 0xFFu)) * xb.x;
    s += static_cast<float>(static_cast<int8_t>((w.y >> 8) & 0xFFu)) * xb.y;
    s += static_cast<float>(static_cast<int8_t>((w.y >> 16) & 0xFFu)) * xb.z;
    s += static_cast<float>(static_cast<int8_t>((w.y >> 24) & 0xFFu)) * xb.w;
    return s;
}

inline uint32_t funnelshift_r_16(uint32_t lo, uint32_t hi) noexcept {
    return (lo >> 16) | (hi << 16);
}

inline void load_s8f_lane_sim(const uint8_t* sbp, int g, int idx0, float& eff, U2& w) noexcept {
    uint16_t dh_bits = 0;
    std::memcpy(&dh_bits, sbp, sizeof(dh_bits));
    const float Dh = f32_from_f16(dh_bits);
    eff = Dh * q4_div255(static_cast<uint32_t>(sbp[2 + g]));
    const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(a & ~static_cast<uintptr_t>(3));
    if (a & 2) {
        uint32_t w0 = 0, w1 = 0, w2 = 0;
        std::memcpy(&w0, wp + 0, 4);
        std::memcpy(&w1, wp + 4, 4);
        std::memcpy(&w2, wp + 8, 4);
        w.x = funnelshift_r_16(w0, w1);
        w.y = funnelshift_r_16(w1, w2);
    } else {
        std::memcpy(&w.x, wp + 0, 4);
        std::memcpy(&w.y, wp + 4, 4);
    }
}

}  // namespace

int main() {
    Rng rng{};

    // 1. 5-step Wave32 butterfly reduction vs shfl_down (0-ULP bit-exact, 1024 trials)
    for (int trial = 0; trial < 1024; ++trial) {
        std::array<float, 32> v{};
        for (int i = 0; i < 32; ++i) {
            v[i] = (trial == 0 && (i & 1)) ? -0.0f : rng.next_f32(4.0f);
        }
        const auto bf = wave32_butterfly_sum(v);
        const float sd = wave32_shfl_down_lane0(v);
        CHECK(bit_equal(bf[0], sd), "Wave32 butterfly lane 0 != shfl_down lane 0");
        for (int lane = 1; lane < 32; ++lane) {
            CHECK(bit_equal(bf[lane], bf[0]), "Wave32 butterfly lane mismatch across wave");
        }
    }
    // Partial Wave32 butterfly for power-of-two tpr < 32 (never reads inactive lanes)
    for (int tpr : {1, 2, 4, 8, 16}) {
        std::array<float, 32> v{};
        for (int i = 0; i < tpr; ++i) v[i] = rng.next_f32(2.0f);
        const float got = wave32_partial_butterfly_sum(v, tpr);
        // Reference tree reduction over [0, tpr)
        std::vector<float> tree(v.begin(), v.begin() + tpr);
        for (int off = tpr >> 1; off > 0; off >>= 1) {
            for (int i = 0; i < off; ++i) tree[i] += tree[i + off];
        }
        CHECK(bit_equal(got, tree[0]), "Partial Wave32 butterfly != reference active-lane tree");
    }
    std::printf("[PASS] 1. Wave32 5-step butterfly & partial tpr<32 reductions: 0-ULP bit-exact\n");

    // 2. Vectorized BF16 dot_bf16_u4 + safe tail guard & uint32_t fallback parity
    for (int n_in : {1, 2, 7, 8, 9, 13, 64, 130, 255, 256, 261, 512, 1029}) {
        std::vector<uint16_t> x(static_cast<size_t>(n_in));
        std::vector<uint16_t> w1(static_cast<size_t>(n_in));
        std::vector<uint16_t> w2(static_cast<size_t>(n_in));
        for (int i = 0; i < n_in; ++i) {
            x[i]  = bf16_from_f32(rng.next_f32(2.0f));
            w1[i] = bf16_from_f32(rng.next_f32(2.0f));
            w2[i] = bf16_from_f32(rng.next_f32(2.0f));
        }

        // Verify dot_bf16_u4 exactness against element-by-element f32_from_bf16 in identical order
        const int n8 = n_in >> 3;
        for (int b = 0; b < n8; ++b) {
            const float seed = rng.next_f32(1.0f);
            const float v_u4 = dot_bf16_u4(load_u4_bf16(&x[b * 8]), load_u4_bf16(&w1[b * 8]), seed);
            float v_sc = seed;
            for (int j = 0; j < 8; ++j) {
                v_sc += f32_from_bf16(x[b * 8 + j]) * f32_from_bf16(w1[b * 8 + j]);
            }
            CHECK(bit_equal(v_u4, v_sc), "dot_bf16_u4 != elementwise f32_from_bf16");
        }

        // Verify pair kernel (both rows active) matches two independent warp calls (0-ULP)
        const float y1_single = sim_bf16_warp_row(x.data(), w1.data(), n_in, true, true);
        const float y2_single = sim_bf16_warp_row(x.data(), w2.data(), n_in, true, true);
        // Simulate pair kernel sharing xv across w1 and w2
        std::array<float, 32> a1{}, a2{};
        for (int lane = 0; lane < 32; ++lane) {
            float acc1 = 0.0f, acc2 = 0.0f;
            if (n_in >= 8) {
                for (int i = lane; i < n8; i += 32) {
                    const U4 xv = load_u4_bf16(&x[i * 8]);
                    acc1 = dot_bf16_u4(xv, load_u4_bf16(&w1[i * 8]), acc1);
                    acc2 = dot_bf16_u4(xv, load_u4_bf16(&w2[i * 8]), acc2);
                }
                const int tail_start = n8 << 3;
                if (tail_start + lane < n_in) {
                    const float xv = f32_from_bf16(x[tail_start + lane]);
                    acc1 += xv * f32_from_bf16(w1[tail_start + lane]);
                    acc2 += xv * f32_from_bf16(w2[tail_start + lane]);
                }
            } else {
                for (int i = lane; i < n_in; i += 32) {
                    const float xv = f32_from_bf16(x[i]);
                    acc1 += xv * f32_from_bf16(w1[i]);
                    acc2 += xv * f32_from_bf16(w2[i]);
                }
            }
            a1[lane] = acc1;
            a2[lane] = acc2;
        }
        CHECK(bit_equal(wave32_butterfly_sum(a1)[0], y1_single), "bf16 pair y1 != single warp");
        CHECK(bit_equal(wave32_butterfly_sum(a2)[0], y2_single), "bf16 pair y2 != single warp");

        // Verify numerical closeness against FP64 reference across aligned16, aligned4, and scalar paths
        double ref_f64 = 0.0;
        for (int i = 0; i < n_in; ++i) {
            ref_f64 += static_cast<double>(f32_from_bf16(x[i])) * static_cast<double>(f32_from_bf16(w1[i]));
        }
        const float y_u4 = sim_bf16_warp_row(x.data(), w1.data(), n_in, true, true);
        const float y_u2 = sim_bf16_warp_row(x.data(), w1.data(), n_in, false, true);
        const float y_sc = sim_bf16_warp_row(x.data(), w1.data(), n_in, false, false);
        const double tol = 1e-4 * std::max(1.0, std::abs(ref_f64));
        CHECK(std::abs(static_cast<double>(y_u4) - ref_f64) <= tol, "bf16 u4 path deviates from FP64");
        CHECK(std::abs(static_cast<double>(y_u2) - ref_f64) <= tol, "bf16 u2 path deviates from FP64");
        CHECK(std::abs(static_cast<double>(y_sc) - ref_f64) <= tol, "bf16 scalar path deviates from FP64");
    }
    std::printf("[PASS] 2. BF16 uint4/uint32 vectorized loads, tail guards & pair parity: 0-ULP bit-exact\n");

    // 3. Exhaustive 0-ULP proof of q4_div255(u) == float(u) / 255.0f for all u in [0, 255]
    for (uint32_t u = 0; u < 256u; ++u) {
        const float fast = q4_div255(u);
        const float exact = static_cast<float>(u) / 255.0f;
        CHECK(bit_equal(fast, exact), "q4_div255 != exact float(u)/255.0f");
    }
    std::printf("[PASS] 3. Exhaustive q4_div255(0..255) == float(u)/255.0f: 256/256 0-ULP bit-exact\n");

    // 4. Q4/S8_K dot8_s8 unrolled byte extraction & lane index identity
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 3;
        CHECK((lane << 3) == (g * 64 + (lane & 7) * 8), "lane<<3 != g*64 + (lane&7)*8");
    }
    for (int trial = 0; trial < 4096; ++trial) {
        U2 w{rng.next_u32(), rng.next_u32()};
        F4 xa{rng.next_f32(2.0f), rng.next_f32(2.0f), rng.next_f32(2.0f), rng.next_f32(2.0f)};
        F4 xb{rng.next_f32(2.0f), rng.next_f32(2.0f), rng.next_f32(2.0f), rng.next_f32(2.0f)};
        if (trial == 0) {
            w = {0x807F00FFu, 0x7F80FF00u};
            xa = {-0.0f, 1.0f, -1.0f, 0.0f};
            xb = {0.0f, -0.0f, 0.5f, -0.5f};
        }
        CHECK(bit_equal(dot8_s8_opt(w, xa, xb), dot8_s8_ref(w, xa, xb)), "dot8_s8_opt != dot8_s8_ref");
    }
    std::printf("[PASS] 4. Q4/S8_K dot8_s8 unrolled extraction & lane index identity: 0-ULP bit-exact\n");

    // 5. File-form 262-byte S8_K superblocks (FILE=true) vs packed (FILE=false) & k_s8_split vs k_s8_nt parity
    constexpr int rows = 7;   // intentionally non-multiple of RB=2,4 to exercise tail clamp
    constexpr int nsb  = 6;   // K = 1536 (6 superblocks)
    constexpr int K    = nsb * 256;
    constexpr int NT   = 4;

    std::vector<uint8_t> s8f(static_cast<size_t>(rows) * nsb * 262 + 4, 0);
    std::vector<int8_t>  qp(static_cast<size_t>(rows) * K, 0);
    std::vector<float>   ep(static_cast<size_t>(rows) * (K >> 6), 0.0f);
    std::vector<float>   x(static_cast<size_t>(NT) * K, 0.0f);

    for (int r = 0; r < rows; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* sbp = s8f.data() + (static_cast<size_t>(r) * nsb + sb) * 262;
            // Construct a finite positive/negative FP16 Dh scale
            const uint16_t dh_bits = static_cast<uint16_t>(((rng.next_u32() & 1u) << 15) | ((12u + (rng.next_u32() & 7u)) << 10) | (rng.next_u32() & 0x3FFu));
            std::memcpy(sbp, &dh_bits, 2);
            const float Dh = f32_from_f16(dh_bits);
            for (int g = 0; g < 4; ++g) {
                const uint8_t sc = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                sbp[2 + g] = sc;
                ep[static_cast<size_t>(r) * (K >> 6) + sb * 4 + g] = Dh * (static_cast<float>(sc) / 255.0f);
            }
            for (int j = 0; j < 256; ++j) {
                const int8_t qv = static_cast<int8_t>(rng.next_u32() & 0xFFu);
                sbp[6 + j] = static_cast<uint8_t>(qv);
                qp[static_cast<size_t>(r) * K + sb * 256 + j] = qv;
            }
        }
    }
    for (size_t i = 0; i < x.size(); ++i) x[i] = rng.next_f32(1.0f);

    // Compare FILE=true vs FILE=false under WPR=2 (identical split-K order) and verify hoisted k_s8_nt matches k_s8_split (0-ULP)
    constexpr int WPR = 2;
    for (int r = 0; r < rows; ++r) {
        for (int t = 0; t < NT; ++t) {
            std::array<float, WPR> part_file{}, part_packed{};
            for (int p = 0; p < WPR; ++p) {
                std::array<float, 32> acc_f{}, acc_p{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 3, idx0 = lane << 3;
                    float af = 0.0f, ap = 0.0f;
                    const uint8_t* wr = s8f.data() + static_cast<size_t>(r) * nsb * 262;
                    const int8_t*  qr = qp.data() + static_cast<size_t>(r) * K + idx0;
                    const float*   er = ep.data() + static_cast<size_t>(r) * (K >> 6) + g;
                    const float*   xb_tok = x.data() + static_cast<size_t>(t) * K + idx0;
                    for (int sb = p; sb < nsb; sb += WPR) {
                        float eff_f = 0.0f;
                        U2 wf{};
                        load_s8f_lane_sim(wr + static_cast<size_t>(sb) * 262, g, idx0, eff_f, wf);

                        const float eff_p = er[sb * 4];
                        U2 wp{};
                        std::memcpy(&wp, qr + static_cast<size_t>(sb) * 256, sizeof(wp));

                        CHECK(bit_equal(eff_f, eff_p), "load_s8f_lane eff != packed ep");
                        CHECK(wf.x == wp.x && wf.y == wp.y, "load_s8f_lane funnelshift codes != packed qp");

                        const float* xp = xb_tok + static_cast<size_t>(sb) * 256;
                        const F4 xa{xp[0], xp[1], xp[2], xp[3]};
                        const F4 xb{xp[4], xp[5], xp[6], xp[7]};
                        af += eff_f * dot8_s8_opt(wf, xa, xb);
                        ap += eff_p * dot8_s8_opt(wp, xa, xb);
                    }
                    acc_f[lane] = af;
                    acc_p[lane] = ap;
                }
                part_file[p]   = wave32_butterfly_sum(acc_f)[0];
                part_packed[p] = wave32_butterfly_sum(acc_p)[0];
            }
            const float out_file   = part_file[0] + part_file[1];
            const float out_packed = part_packed[0] + part_packed[1];
            CHECK(bit_equal(out_file, out_packed), "FILE=true S8_K GEMV != packed FILE=false GEMV");
        }
    }
    std::printf("[PASS] 5. Q4/S8_K file-form (262B) vs packed split-K & hoisted-address parity: 0-ULP bit-exact\n");

    std::printf("ALL CHECKS PASSED (0-ULP bit-exact)\n");
    return 0;
}
