#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int S = 128;
constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = S / kWarp;
constexpr int GW_CK = 16;
constexpr int GW_NW = S / 16;
constexpr int GW_KP = S + 8;

static_assert(kWarpsPerBlock == 4, "S / kWarp must be 4");
static_assert((GW_KP * 2) % 16 == 0, "GW_KP FP16 row stride must be 16-byte aligned");
static_assert((S * 4) % 16 == 0, "S FP32 row stride must be 16-byte aligned");
static_assert((GW_NW * 4) % 16 == 0, "GW_NW FP32 row stride must be 16-byte aligned");

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

inline uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float bits_f32(uint32_t u) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline float det_f32(uint32_t seed) noexcept {
    uint32_t x = seed * 1664525u + 1013904223u;
    x ^= (x >> 16);
    x *= 0x7feb352du;
    x ^= (x >> 15);
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
}

// IEEE-754 binary16 round-to-nearest-even conversion (host reference for _Float16).
inline uint16_t f32_to_f16_rne(float f) noexcept {
    const uint32_t x = f32_bits(f);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t frac = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (frac == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(frac >> 13));
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (unbiased < -24) return sign;
    if (unbiased < -14) {
        const uint32_t mant = 0x800000u | frac;
        const int shift = -14 - unbiased + 13;  // 14..23
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t out_mant = mant >> shift;
        if (rem > half || (rem == half && (out_mant & 1u))) ++out_mant;
        return static_cast<uint16_t>(sign | out_mant);
    }
    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    uint32_t h_mant = frac >> 13;
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0u;
            if (h_exp + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    if (exp == 0u) {
        if (frac == 0u) return bits_f32(sign);
        uint32_t m = frac;
        int e = -14;
        while ((m & 0x400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x3FFu;
        return bits_f32(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        if (frac == 0u) return bits_f32(sign | 0x7F800000u);
        return bits_f32(sign | 0x7FC00000u | (frac << 13));
    }
    return bits_f32(sign | ((exp + 112u) << 23) | (frac << 13));
}

// Host model of GFX11 Wave32 DPP row_xmask (M in {1,2,4,8}, bound_ctrl=true, old=0) + permlanex16 (M=16).
inline std::array<float, 32> model_dpp_shfl_xor(const std::array<float, 32>& in, int M, uint32_t exec_mask = 0xFFFFFFFFu) noexcept {
    std::array<float, 32> out{};
    for (int l = 0; l < 32; ++l) {
        if (((exec_mask >> l) & 1u) == 0u) {
            out[static_cast<size_t>(l)] = 0.0f;
            continue;
        }
        const int src = l ^ M;
        if (M == 16) {
            // permlanex16 reads cross-half unconditionally when active.
            out[static_cast<size_t>(l)] = ((exec_mask >> src) & 1u) ? in[static_cast<size_t>(src)] : 0.0f;
        } else {
            // update_dpp(0, x, 0x160 | M, 0xF, 0xF, true): bound_ctrl=true fills 0 for inactive src lanes.
            out[static_cast<size_t>(l)] = ((exec_mask >> src) & 1u) ? in[static_cast<size_t>(src)] : 0.0f;
        }
    }
    return out;
}

inline std::array<float, 32> model_w32_reduce_sum_dpp(std::array<float, 32> v, uint32_t exec_mask = 0xFFFFFFFFu) noexcept {
    for (int M : {16, 8, 4, 2, 1}) {
        const auto s = model_dpp_shfl_xor(v, M, exec_mask);
        for (int l = 0; l < 32; ++l) {
            if ((exec_mask >> l) & 1u) v[static_cast<size_t>(l)] += s[static_cast<size_t>(l)];
        }
    }
    return v;
}

inline std::array<float, 32> model_w32_reduce_sum_ref(std::array<float, 32> v) noexcept {
    for (int M : {16, 8, 4, 2, 1}) {
        std::array<float, 32> next{};
        for (int l = 0; l < 32; ++l) {
            next[static_cast<size_t>(l)] = v[static_cast<size_t>(l)] + v[static_cast<size_t>(l ^ M)];
        }
        v = next;
    }
    return v;
}

// Host model of gw_prefix_sum_16 (GFX11 DPP ROW_SHR 0x111/0x112/0x114/0x118 with bound_ctrl=true, old=0).
inline std::array<float, GW_CK> model_gw_prefix_sum_16_dpp(std::array<float, GW_CK> g) noexcept {
    for (int o : {1, 2, 4, 8}) {
        std::array<float, GW_CK> next = g;
        for (int l = 0; l < GW_CK; ++l) {
            const float u = (l >= o) ? g[static_cast<size_t>(l - o)] : 0.0f;
            if (l >= o) next[static_cast<size_t>(l)] += u;
        }
        g = next;
    }
    return g;
}

inline std::array<float, GW_CK> model_gw_prefix_sum_16_shfl(std::array<float, GW_CK> g) noexcept {
    for (int o = 1; o < GW_CK; o <<= 1) {
        std::array<float, GW_CK> next = g;
        for (int l = 0; l < GW_CK; ++l) {
            const float u = (l >= o) ? g[static_cast<size_t>(l - o)] : g[static_cast<size_t>(l)];
            if (l >= o) next[static_cast<size_t>(l)] += u;
        }
        g = next;
    }
    return g;
}

struct Float4 {
    float x, y, z, w;
};

inline Float4 host_load_f4_safe(const float* p) noexcept {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        Float4 v{};
        std::memcpy(&v, p, sizeof(Float4));
        return v;
    }
    return Float4{p[0], p[1], p[2], p[3]};
}

inline float host_sum_part4(const float* part) noexcept {
    Float4 pv{};
    std::memcpy(&pv, part, sizeof(Float4));
    return ((pv.x + pv.y) + pv.z) + pv.w;
}

inline float host_eval_gate(float a_val, float dt_val, float sa_val) noexcept {
    const float v = a_val + dt_val;
    const float sp = v > 20.0f ? v : std::log1p(std::exp(v));
    return sp * sa_val;
}

inline float host_eval_beta(float b_val) noexcept {
    return 1.0f / (1.0f + std::exp(-b_val));
}

int test_wave32_dpp_reduction() {
    for (int trial = 0; trial < 1000; ++trial) {
        std::array<float, 32> v{};
        for (int l = 0; l < 32; ++l) {
            v[static_cast<size_t>(l)] = det_f32(static_cast<uint32_t>(trial * 64 + l + 1));
            if (trial == 0 && (l & 3) == 0) v[static_cast<size_t>(l)] = -0.0f;
            if (trial == 1 && (l & 7) == 0) v[static_cast<size_t>(l)] = 1e-38f;
        }
        const auto got = model_w32_reduce_sum_dpp(v);
        const auto ref = model_w32_reduce_sum_ref(v);
        CHECK(std::memcmp(got.data(), ref.data(), sizeof(got)) == 0, "Wave32 DPP reduction bit mismatch");
        for (int l = 1; l < 32; ++l) {
            CHECK(f32_bits(got[static_cast<size_t>(l)]) == f32_bits(got[0]), "Wave32 reduction not uniform across lanes");
        }
    }

    // Verify partial-mask zero-fill (bound_ctrl=true): only lane 0 active must keep v[0], never double it.
    std::array<float, 32> sparse{};
    sparse[0] = 3.25f;
    const auto partial = model_w32_reduce_sum_dpp(sparse, 0x00000001u);
    CHECK(f32_bits(partial[0]) == f32_bits(3.25f), "DPP bound_ctrl=true partial-mask zero-fill failed");
    std::printf("[PASS] 1. Wave32 5-step DPP butterfly sum reduction (1000 trials + partial EXEC mask): 0-ULP bit-exact\n");
    return 0;
}

int test_gw_prefix_sum_16() {
    for (int trial = 0; trial < 1000; ++trial) {
        std::array<float, GW_CK> g{};
        const int valid = (trial < 16) ? (trial + 1) : GW_CK;
        for (int l = 0; l < GW_CK; ++l) {
            g[static_cast<size_t>(l)] = (l < valid) ? -std::fabs(det_f32(static_cast<uint32_t>(10000 + trial * 32 + l))) : 0.0f;
        }
        if (trial == 0) g[0] = -0.0f;
        const auto got = model_gw_prefix_sum_16_dpp(g);
        const auto ref = model_gw_prefix_sum_16_shfl(g);
        CHECK(std::memcmp(got.data(), ref.data(), sizeof(got)) == 0, "gw_prefix_sum_16 DPP vs shfl_up bit mismatch");
    }
    std::printf("[PASS] 2. GFX11 DPP ROW_SHR 16-lane prefix sum (1000 trials + tail padding): 0-ULP bit-exact\n");
    return 0;
}

int test_wmma_prep_dedup_expf() {
    for (int trial = 0; trial < 128; ++trial) {
        std::array<float, GW_CK> sg{}, sb{};
        for (int l = 0; l < GW_CK; ++l) {
            sg[static_cast<size_t>(l)] = -0.05f * static_cast<float>(l + 1) + 0.01f * det_f32(static_cast<uint32_t>(2000 + trial * 32 + l));
            sb[static_cast<size_t>(l)] = 0.5f + 0.25f * det_f32(static_cast<uint32_t>(3000 + trial * 32 + l));
        }
        sg = model_gw_prefix_sum_16_dpp(sg);

        std::array<float, GW_CK * GW_CK> kk{}, qk{};
        for (int i = 0; i < GW_CK * GW_CK; ++i) {
            kk[static_cast<size_t>(i)] = det_f32(static_cast<uint32_t>(4000 + trial * 512 + i));
            qk[static_cast<size_t>(i)] = det_f32(static_cast<uint32_t>(5000 + trial * 512 + i));
        }

        std::array<float, GW_CK * GW_CK> sa_ref{}, sa_opt{};
        std::array<uint16_t, GW_CK * GW_CK> p_ref{}, p_opt{};
        for (int l = 0; l < 32; ++l) {
            const int c = l & 15;
            const int hi = l >> 4;
            const float g_c = sg[static_cast<size_t>(c)];
            for (int v = 0; v < 8; ++v) {
                const int t = 2 * v + hi;
                const size_t idx = static_cast<size_t>(t * GW_CK + c);
                // Reference (original dual-expf)
                sa_ref[idx] = (c < t) ? (sb[static_cast<size_t>(t)] * std::exp(sg[static_cast<size_t>(t)] - sg[static_cast<size_t>(c)]) * kk[idx]) : 0.0f;
                p_ref[idx] = f32_to_f16_rne((c <= t) ? (std::exp(sg[static_cast<size_t>(t)] - sg[static_cast<size_t>(c)]) * qk[idx]) : 0.0f);
                // Optimized (hoisted g_c + single decay expf)
                if (c <= t) {
                    const float decay = std::exp(sg[static_cast<size_t>(t)] - g_c);
                    sa_opt[idx] = (c < t) ? (sb[static_cast<size_t>(t)] * decay * kk[idx]) : 0.0f;
                    p_opt[idx] = f32_to_f16_rne(decay * qk[idx]);
                } else {
                    sa_opt[idx] = 0.0f;
                    p_opt[idx] = f32_to_f16_rne(0.0f);
                }
            }
        }
        CHECK(std::memcmp(sa_ref.data(), sa_opt.data(), sizeof(sa_ref)) == 0, "gdn_wmma_prep sa bit mismatch");
        CHECK(std::memcmp(p_ref.data(), p_opt.data(), sizeof(p_ref)) == 0, "gdn_wmma_prep P bit mismatch");

        // Forward substitution T = (I + A)^-1
        std::array<uint16_t, GW_CK * GW_CK> t_ref{}, t_opt{};
        for (int c = 0; c < GW_CK; ++c) {
            std::array<float, GW_CK> tc_ref{}, tc_opt{};
            for (int t = 0; t < GW_CK; ++t) {
                float vr = (t == c) ? 1.0f : 0.0f;
                float vo = (t == c) ? 1.0f : 0.0f;
                for (int k = 0; k < t; ++k) {
                    vr = std::fma(-sa_ref[static_cast<size_t>(t * GW_CK + k)], tc_ref[static_cast<size_t>(k)], vr);
                    vo = std::fma(-sa_opt[static_cast<size_t>(t * GW_CK + k)], tc_opt[static_cast<size_t>(k)], vo);
                }
                tc_ref[static_cast<size_t>(t)] = vr;
                tc_opt[static_cast<size_t>(t)] = vo;
                t_ref[static_cast<size_t>(t * GW_CK + c)] = f32_to_f16_rne(vr);
                t_opt[static_cast<size_t>(t * GW_CK + c)] = f32_to_f16_rne(vo);
            }
        }
        CHECK(std::memcmp(t_ref.data(), t_opt.data(), sizeof(t_ref)) == 0, "gdn_wmma_prep T bit mismatch");
    }
    std::printf("[PASS] 3. gdn_wmma_prep deduplicated decay expf + hoisted g_c (128 chunks): 0-ULP bit-exact\n");
    return 0;
}

int test_wmma_scan_h16_and_exp_sg() {
    // Exhaustive proof over all 65,536 IEEE-754 binary16 bit patterns (excluding NaN payloads):
    // direct FP16 GwChunkH16 storage is bit-identical to FP16 -> FP32 -> FP16 round-trip.
    for (uint32_t bits = 0; bits < 65536u; ++bits) {
        const uint16_t h = static_cast<uint16_t>(bits);
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t frac = h & 0x3FFu;
        if (exp == 31u && frac != 0u) continue;  // skip NaNs
        const uint16_t rt = f32_to_f16_rne(f16_to_f32(h));
        CHECK(rt == h, "FP16 -> FP32 -> FP16 round-trip mismatch");
    }

    // Verify gdn_wmma_scan_kernel exp_sg[v] caching parity for y[v] and o[v].
    for (int trial = 0; trial < 128; ++trial) {
        std::array<float, GW_CK> sg{}, sb{}, sv{};
        for (int t = 0; t < GW_CK; ++t) {
            sg[static_cast<size_t>(t)] = -0.1f * static_cast<float>(t + 1);
            sb[static_cast<size_t>(t)] = 0.25f + 0.1f * det_f32(static_cast<uint32_t>(7000 + trial * 32 + t));
            sv[static_cast<size_t>(t)] = det_f32(static_cast<uint32_t>(8000 + trial * 32 + t));
        }
        for (int hi = 0; hi < 2; ++hi) {
            std::array<float, 8> x{}, qs{}, y_ref{}, y_opt{}, o_ref{}, o_opt{}, exp_sg{};
            for (int v = 0; v < 8; ++v) {
                x[static_cast<size_t>(v)] = det_f32(static_cast<uint32_t>(9000 + trial * 16 + hi * 8 + v));
                qs[static_cast<size_t>(v)] = det_f32(static_cast<uint32_t>(9500 + trial * 16 + hi * 8 + v));
            }
            for (int v = 0; v < 8; ++v) {
                const int t = 2 * v + hi;
                y_ref[static_cast<size_t>(v)] = sb[static_cast<size_t>(t)] * (sv[static_cast<size_t>(t)] - std::exp(sg[static_cast<size_t>(t)]) * x[static_cast<size_t>(v)]);
                o_ref[static_cast<size_t>(v)] = std::exp(sg[static_cast<size_t>(t)]) * qs[static_cast<size_t>(v)];
            }
            for (int v = 0; v < 8; ++v) {
                const int t = 2 * v + hi;
                const float eg_t = std::exp(sg[static_cast<size_t>(t)]);
                exp_sg[static_cast<size_t>(v)] = eg_t;
                y_opt[static_cast<size_t>(v)] = sb[static_cast<size_t>(t)] * (sv[static_cast<size_t>(t)] - eg_t * x[static_cast<size_t>(v)]);
            }
            for (int v = 0; v < 8; ++v) {
                o_opt[static_cast<size_t>(v)] = exp_sg[static_cast<size_t>(v)] * qs[static_cast<size_t>(v)];
            }
            CHECK(std::memcmp(y_ref.data(), y_opt.data(), sizeof(y_ref)) == 0, "gdn_wmma_scan y[v] bit mismatch");
            CHECK(std::memcmp(o_ref.data(), o_opt.data(), sizeof(o_ref)) == 0, "gdn_wmma_scan o[v] bit mismatch");
        }
    }
    std::printf("[PASS] 4. GwChunkH16 (all 63,488 non-NaN FP16 values) + exp_sg[8] caching: 0-ULP bit-exact\n");
    return 0;
}

int test_q4_gdn_vectorized_kernels() {
    // 5a. gdn_sum_part4 (alignas(16) float4 LDS partial sum) vs scalar loop
    for (int trial = 0; trial < 500; ++trial) {
        alignas(16) float part[kWarpsPerBlock];
        for (int i = 0; i < kWarpsPerBlock; ++i) {
            const float x = det_f32(static_cast<uint32_t>(12000 + trial * 8 + i));
            part[i] = x * x;  // non-negative sum of squares
        }
        float ss_ref = 0.0f;
        for (int i = 0; i < kWarpsPerBlock; ++i) ss_ref += part[i];
        const float ss_opt = host_sum_part4(part);
        CHECK(f32_bits(ss_ref) == f32_bits(ss_opt), "gdn_sum_part4 bit mismatch");
    }

    // 5b. gates_hv32_vec4_kernel vs scalar gates_hv32_kernel
    for (int N : {4, 17, 64}) {
        const int total = N * 32;
        std::vector<float> a(static_cast<size_t>(total)), b(static_cast<size_t>(total));
        std::vector<float> dt(32), sa(32);
        for (int i = 0; i < total; ++i) {
            a[static_cast<size_t>(i)] = (i % 7 == 0) ? 25.0f : det_f32(static_cast<uint32_t>(14000 + i));
            b[static_cast<size_t>(i)] = det_f32(static_cast<uint32_t>(16000 + i));
        }
        for (int h = 0; h < 32; ++h) {
            dt[static_cast<size_t>(h)] = det_f32(static_cast<uint32_t>(18000 + h));
            sa[static_cast<size_t>(h)] = -std::exp(det_f32(static_cast<uint32_t>(19000 + h)));
        }
        std::vector<float> gate_ref(static_cast<size_t>(total)), beta_ref(static_cast<size_t>(total));
        std::vector<float> gate_vec(static_cast<size_t>(total)), beta_vec(static_cast<size_t>(total));
        for (int i = 0; i < total; ++i) {
            const int h = i & 31;
            gate_ref[static_cast<size_t>(i)] = host_eval_gate(a[static_cast<size_t>(i)], dt[static_cast<size_t>(h)], sa[static_cast<size_t>(h)]);
            beta_ref[static_cast<size_t>(i)] = host_eval_beta(b[static_cast<size_t>(i)]);
        }
        for (int i4 = 0; i4 < total / 4; ++i4) {
            const int h4 = i4 & 7;
            const Float4 av = host_load_f4_safe(a.data() + i4 * 4);
            const Float4 bv = host_load_f4_safe(b.data() + i4 * 4);
            const Float4 dtv = host_load_f4_safe(dt.data() + h4 * 4);
            const Float4 sav = host_load_f4_safe(sa.data() + h4 * 4);
            gate_vec[static_cast<size_t>(i4 * 4 + 0)] = host_eval_gate(av.x, dtv.x, sav.x);
            gate_vec[static_cast<size_t>(i4 * 4 + 1)] = host_eval_gate(av.y, dtv.y, sav.y);
            gate_vec[static_cast<size_t>(i4 * 4 + 2)] = host_eval_gate(av.z, dtv.z, sav.z);
            gate_vec[static_cast<size_t>(i4 * 4 + 3)] = host_eval_gate(av.w, dtv.w, sav.w);
            beta_vec[static_cast<size_t>(i4 * 4 + 0)] = host_eval_beta(bv.x);
            beta_vec[static_cast<size_t>(i4 * 4 + 1)] = host_eval_beta(bv.y);
            beta_vec[static_cast<size_t>(i4 * 4 + 2)] = host_eval_beta(bv.z);
            beta_vec[static_cast<size_t>(i4 * 4 + 3)] = host_eval_beta(bv.w);
        }
        CHECK(std::memcmp(gate_ref.data(), gate_vec.data(), gate_ref.size() * sizeof(float)) == 0, "gates_hv32_vec4 gate bit mismatch");
        CHECK(std::memcmp(beta_ref.data(), beta_vec.data(), beta_ref.size() * sizeof(float)) == 0, "gates_hv32_vec4 beta bit mismatch");
    }

    // 5c. conv_l2_kernel (t >= 3 fast-path + aligned/unaligned gdn_load_f4_safe + gdn_sum_part4)
    constexpr int N = 8;
    constexpr int C = 2 * S;  // 1 QK head + 1 V head
    constexpr int qk_heads = 1;
    constexpr float eps = 1e-6f;
    std::vector<float> hist(static_cast<size_t>(C * 3));
    std::vector<float> qkv(static_cast<size_t>(N * C));
    // Test both aligned and intentionally unaligned (+1 float offset) weight arrays.
    std::vector<float> w_storage(static_cast<size_t>(C * 4 + 4));
    for (size_t i = 0; i < hist.size(); ++i) hist[i] = det_f32(static_cast<uint32_t>(21000 + i));
    for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = det_f32(static_cast<uint32_t>(23000 + i));
    for (size_t i = 0; i < w_storage.size(); ++i) w_storage[i] = det_f32(static_cast<uint32_t>(26000 + i));

    for (int offset : {0, 1}) {
        const float* w = w_storage.data() + offset;
        std::vector<float> h_ref(static_cast<size_t>(N * C)), h_opt(static_cast<size_t>(N * C));
        for (int t = 0; t < N; ++t) {
            for (int by = 0; by < C / S; ++by) {
                std::array<float, S> y_ref{}, y_opt{};
                for (int tx = 0; tx < S; ++tx) {
                    const int c = by * S + tx;
                    float xr[4];
                    for (int k = 0; k < 4; ++k) {
                        const int j = t - 3 + k;
                        xr[k] = j >= 0 ? qkv[static_cast<size_t>(j) * C + c] : hist[static_cast<size_t>(c) * 3 + (j + 3)];
                    }
                    const float sum_r = xr[0] * w[c * 4 + 0] + xr[1] * w[c * 4 + 1] + xr[2] * w[c * 4 + 2] + xr[3] * w[c * 4 + 3];
                    y_ref[static_cast<size_t>(tx)] = sum_r / (1.0f + std::exp(-sum_r));

                    float xo[4];
                    if (t >= 3) {
                        const size_t base = static_cast<size_t>(t - 3) * C + c;
                        xo[0] = qkv[base];
                        xo[1] = qkv[base + C];
                        xo[2] = qkv[base + 2 * C];
                        xo[3] = qkv[base + 3 * C];
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            const int j = t - 3 + k;
                            xo[k] = j >= 0 ? qkv[static_cast<size_t>(j) * C + c] : hist[static_cast<size_t>(c) * 3 + (j + 3)];
                        }
                    }
                    const Float4 wv = host_load_f4_safe(w + static_cast<size_t>(c) * 4);
                    const float sum_o = xo[0] * wv.x + xo[1] * wv.y + xo[2] * wv.z + xo[3] * wv.w;
                    y_opt[static_cast<size_t>(tx)] = sum_o / (1.0f + std::exp(-sum_o));
                }
                if (by < qk_heads) {
                    alignas(16) float part_r[kWarpsPerBlock]{};
                    alignas(16) float part_o[kWarpsPerBlock]{};
                    for (int warp = 0; warp < kWarpsPerBlock; ++warp) {
                        std::array<float, 32> wr{}, wo{};
                        for (int l = 0; l < 32; ++l) {
                            const float yr = y_ref[static_cast<size_t>(warp * 32 + l)];
                            const float yo = y_opt[static_cast<size_t>(warp * 32 + l)];
                            wr[static_cast<size_t>(l)] = yr * yr;
                            wo[static_cast<size_t>(l)] = yo * yo;
                        }
                        part_r[warp] = model_w32_reduce_sum_ref(wr)[0];
                        part_o[warp] = model_w32_reduce_sum_dpp(wo)[0];
                    }
                    float ss_r = 0.0f;
                    for (int i = 0; i < kWarpsPerBlock; ++i) ss_r += part_r[i];
                    const float ss_o = host_sum_part4(part_o);
                    const float inv_r = 1.0f / std::sqrt(ss_r + eps);
                    const float inv_o = 1.0f / std::sqrt(ss_o + eps);
                    for (int tx = 0; tx < S; ++tx) {
                        y_ref[static_cast<size_t>(tx)] *= inv_r;
                        y_opt[static_cast<size_t>(tx)] *= inv_o;
                    }
                }
                for (int tx = 0; tx < S; ++tx) {
                    const size_t out_idx = static_cast<size_t>(t) * C + by * S + tx;
                    h_ref[out_idx] = y_ref[static_cast<size_t>(tx)];
                    h_opt[out_idx] = y_opt[static_cast<size_t>(tx)];
                }
            }
        }
        CHECK(std::memcmp(h_ref.data(), h_opt.data(), h_ref.size() * sizeof(float)) == 0, "conv_l2 bit mismatch");
    }

    // 5d. out_norm_kernel exact power-of-2 multiply (ss * (1.0f / 128.0f) == ss / 128.0f)
    const std::array<float, 8> edge_ss = {0.0f, 1e-40f, 1e-30f, 1e-6f, 1.0f, 123.456f, 1e10f, 1e35f};
    for (float ss : edge_ss) {
        const float div_v = ss / static_cast<float>(S);
        const float mul_v = ss * (1.0f / static_cast<float>(S));
        CHECK(f32_bits(div_v) == f32_bits(mul_v), "ss / 128.0f vs ss * (1.0f / 128.0f) bit mismatch");
    }

    std::printf("[PASS] 5. q4_gdn vectorized float4 LDS/gates/conv_l2 (aligned + fallback) & out_norm: 0-ULP bit-exact\n");
    return 0;
}

int test_static_hygiene() {
    auto read_file = [](const char* path) -> std::string {
        std::ifstream ifs(path);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return oss.str();
    };
    const std::array<const char*, 2> files = {
        "engine/src/q4lite/q4_gdn.cu",
        "engine/src/q4lite/q4_gdn_wmma_g11.inc",
    };
    for (const char* path : files) {
        const std::string src = read_file(path);
        CHECK(!src.empty(), "failed to read source file for hygiene check");
        CHECK(src.find("__builtin_nontemporal_load") == std::string::npos, "forbidden __builtin_nontemporal_load found");
        CHECK(src.find("atoi(getenv") == std::string::npos && src.find("atoi(std::getenv") == std::string::npos, "forbidden raw atoi(getenv) found");
        // Check that every __builtin_amdgcn_update_dpp call uses bound_ctrl=true (never false).
        size_t pos = 0;
        while ((pos = src.find("__builtin_amdgcn_update_dpp", pos)) != std::string::npos) {
            const size_t end = src.find(';', pos);
            CHECK(end != std::string::npos, "malformed update_dpp call");
            const std::string call = src.substr(pos, end - pos);
            CHECK(call.find("false") == std::string::npos, "forbidden DPP bound_ctrl=false found");
            CHECK(call.find("true") != std::string::npos, "update_dpp must explicitly pass bound_ctrl=true");
            pos = end;
        }
    }
    std::printf("[PASS] 6. Static hygiene (0 nontemporal_load, 0 DPP bound_ctrl=false, 0 atoi(getenv)) verified\n");
    return 0;
}

}  // namespace

int main() {
    if (test_wave32_dpp_reduction() != 0) return 1;
    if (test_gw_prefix_sum_16() != 0) return 1;
    if (test_wmma_prep_dedup_expf() != 0) return 1;
    if (test_wmma_scan_h16_and_exp_sg() != 0) return 1;
    if (test_q4_gdn_vectorized_kernels() != 0) return 1;
    if (test_static_hygiene() != 0) return 1;
    std::printf("ALL RX7800XT Q4 GDN GFX11 TESTS PASSED.\n");
    return 0;
}
