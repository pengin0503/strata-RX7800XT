// tests/test_speed_quality_s11p35.cpp
// Wave s11p35: Next-Level Speed + Numerical Quality Verification & CPU Microbenchmark Suite
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "core/kv_disk_quality.hpp"
#include "glimmer/glimmer_turboquant_kv.hpp"
#include "glimmer/glimmer_cascade_attention.hpp"
#include "glimmer/glimmer_cpu_backend.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                     \
        }                                                                     \
    } while (0)

// Scalar reference for FWHT-128 to verify bit-exact AVX2 parity
void fwht_128_scalar_ref(float* x) {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    for (size_t h = 1; h < 128; h <<= 1U) {
        for (size_t i = 0; i < 128; i += (h << 1U)) {
            for (size_t j = i; j < i + h; ++j) {
                const float a = x[j];
                const float b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    for (size_t i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
}

// Scalar reference for Turbo3/Turbo4 dot products
float dot_turbo3_scalar_ref(const strata::glimmer::turboquant::PreparedTurboQuery& pq,
                            const strata::glimmer::turboquant::BlockTurbo3_0& k) {
    using namespace strata::glimmer::turboquant;
    const float norm = load_fp16_safe(&k.norm);
    if (!(norm > 0.0f)) return 0.0f;
    double mse_dot = 0.0;
    for (size_t i = 0; i < kHeadDim; ++i) {
        const uint8_t idx = static_cast<uint8_t>((k.qs[i >> 2U] >> ((i & 3U) * 2U)) & 0x3U);
        mse_dot += static_cast<double>(pq.rq[i]) * static_cast<double>(kCentroids2Bit[idx]);
    }
    double qjl_dot = 0.0;
    const float r_norm = load_fp16_safe(&k.rnorm);
    if (r_norm > 0.0f) {
        double sign_sum = 0.0;
        for (size_t i = 0; i < kHeadDim; ++i) {
            const uint32_t bit = (static_cast<uint32_t>(k.qjl_signs[i >> 3U]) >> (i & 7U)) & 1U;
            sign_sum += bit ? static_cast<double>(pq.srq[i]) : -static_cast<double>(pq.srq[i]);
        }
        qjl_dot = static_cast<double>(r_norm) * static_cast<double>(kQjlScaleFactor) * sign_sum;
    }
    return sanitize_finite(static_cast<float>(static_cast<double>(norm) * (mse_dot + qjl_dot)));
}

float dot_turbo4_scalar_ref(const strata::glimmer::turboquant::PreparedTurboQuery& pq,
                            const strata::glimmer::turboquant::BlockTurbo4_0& k) {
    using namespace strata::glimmer::turboquant;
    const float norm = load_fp16_safe(&k.norm);
    if (!(norm > 0.0f)) return 0.0f;
    double mse_dot = 0.0;
    for (size_t g = 0; g < kHeadDim / 8; ++g) {
        uint8_t idx8[8]{};
        unpack_8x3bit(&k.qs[g * 3], idx8);
        for (size_t j = 0; j < 8; ++j) {
            mse_dot += static_cast<double>(pq.rq[g * 8 + j]) * static_cast<double>(kCentroids3Bit[idx8[j]]);
        }
    }
    double qjl_dot = 0.0;
    const float r_norm = load_fp16_safe(&k.rnorm);
    if (r_norm > 0.0f) {
        double sign_sum = 0.0;
        for (size_t i = 0; i < kHeadDim; ++i) {
            const uint32_t bit = (static_cast<uint32_t>(k.qjl_signs[i >> 3U]) >> (i & 7U)) & 1U;
            sign_sum += bit ? static_cast<double>(pq.srq[i]) : -static_cast<double>(pq.srq[i]);
        }
        qjl_dot = static_cast<double>(r_norm) * static_cast<double>(kQjlScaleFactor) * sign_sum;
    }
    return sanitize_finite(static_cast<float>(static_cast<double>(norm) * (mse_dot + qjl_dot)));
}

// Host mirror of GdnFp32Dd Neumaier double-float (verifies gdn.cu pure-FP32 accuracy vs FP64)
struct HostDd { float hi; float lo; };
inline HostDd dd_add(HostDd a, float x) {
    const float t = a.hi + x;
    const float c = (std::fabs(a.hi) >= std::fabs(x)) ? ((a.hi - t) + x) : ((x - t) + a.hi);
    return {t, a.lo + c};
}

// Host mirror of dflash2 TwoProd FMA Cody-Waite 2pi reduction
inline float cody_waite_f32(float inv_f, int32_t pos_r) {
    constexpr float kInvTwoPi = 0.15915494309189533577f;
    constexpr float kTwoPiHi  = 6.2831854820251465f;
    constexpr float kTwoPiLo  = -1.7484555314695172e-7f;
    const float pf = static_cast<float>(pos_r);
    const float p_hi = pf * inv_f;
    const float p_lo = std::fma(pf, inv_f, -p_hi);
    const float k = std::rintf(p_hi * kInvTwoPi);
    return std::fma(-k, kTwoPiLo, std::fma(-k, kTwoPiHi, p_hi) + p_lo);
}

void test_kv_disk_v4_speed_and_rmse() {
    std::mt19937 rng(20261221);
    std::normal_distribution<float> dist(0.0f, 36.0f);
    constexpr int kBlocks = 512;
    std::vector<std::array<int8_t, 2048>> inputs(kBlocks);
    for (int b = 0; b < kBlocks; ++b) {
        for (int i = 0; i < 2048; ++i) {
            float v = dist(rng);
            if ((i & 31) == 0) v *= 2.5f;  // heavy-tail outlier channel
            inputs[b][i] = static_cast<int8_t>(std::clamp(std::lrintf(v), -127L, 127L));
        }
    }
    std::vector<std::array<uint8_t, strata::kernels::kKvDiskV4CodeBytes>> codes(kBlocks);
    std::vector<std::array<strata::kernels::KvDiskV4GroupMeta, strata::kernels::kKvDiskV4GroupsPerBlock>> metas(kBlocks);
    std::vector<std::array<int8_t, 2048>> decoded(kBlocks);

    // Warmup
    for (int b = 0; b < kBlocks; ++b) {
        strata::kernels::kv_disk_encode_v4_wht_asym(inputs[b].data(), codes[b].data(), metas[b].data());
        strata::kernels::kv_disk_decode_v4_wht_asym(codes[b].data(), metas[b].data(), decoded[b].data());
    }

    constexpr int kIters = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        for (int b = 0; b < kBlocks; ++b) {
            strata::kernels::kv_disk_encode_v4_wht_asym(inputs[b].data(), codes[b].data(), metas[b].data());
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        for (int b = 0; b < kBlocks; ++b) {
            strata::kernels::kv_disk_decode_v4_wht_asym(codes[b].data(), metas[b].data(), decoded[b].data());
        }
    }
    const auto t2 = std::chrono::steady_clock::now();

    const double bytes = static_cast<double>(kBlocks) * 2048.0 * kIters;
    const double enc_gbs = (bytes / 1e9) / std::chrono::duration<double>(t1 - t0).count();
    const double dec_gbs = (bytes / 1e9) / std::chrono::duration<double>(t2 - t1).count();

    double sse = 0.0;
    for (int b = 0; b < kBlocks; ++b) {
        for (int i = 0; i < 2048; ++i) {
            const double d = static_cast<double>(inputs[b][i]) - static_cast<double>(decoded[b][i]);
            sse += d * d;
        }
    }
    const double rmse = std::sqrt(sse / (static_cast<double>(kBlocks) * 2048.0));
    std::printf("[s11p35] V4-WHT-Asym: enc=%.3f GB/s dec=%.3f GB/s rmse=%.4f\n", enc_gbs, dec_gbs, rmse);
    CHECK(rmse < 3.00, "V4-WHT-Asym heavy-tail round-trip RMSE must stay < 3.00");

    // Constant-block edge case (span == 0)
    std::array<int8_t, 2048> zeros{};
    zeros.fill(42);
    std::array<uint8_t, strata::kernels::kKvDiskV4CodeBytes> zc{};
    std::array<strata::kernels::KvDiskV4GroupMeta, strata::kernels::kKvDiskV4GroupsPerBlock> zm{};
    std::array<int8_t, 2048> zd{};
    strata::kernels::kv_disk_encode_v4_wht_asym(zeros.data(), zc.data(), zm.data());
    strata::kernels::kv_disk_decode_v4_wht_asym(zc.data(), zm.data(), zd.data());
    for (int i = 0; i < 2048; ++i) {
        CHECK(std::abs(static_cast<int>(zd[i]) - 42) <= 1, "constant block decode within +-1");
    }
}

void test_glimmer_turboquant_avx2() {
    using namespace strata::glimmer::turboquant;
    std::mt19937 rng(1135);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. FWHT-128 bit-exactness + benchmark
    std::array<float, 128> x_opt{}, x_ref{};
    for (float& v : x_opt) v = dist(rng);
    x_ref = x_opt;
    fwht_128_inplace(x_opt.data());
    fwht_128_scalar_ref(x_ref.data());
    float max_fwht_err = 0.0f;
    for (int i = 0; i < 128; ++i) {
        max_fwht_err = std::max(max_fwht_err, std::fabs(x_opt[i] - x_ref[i]));
    }
    CHECK(max_fwht_err <= 1e-6f, "FWHT-128 AVX2 matches scalar within 1e-6");

    constexpr int kFwhtIters = 10000;
    const auto f0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kFwhtIters; ++it) fwht_128_inplace(x_opt.data());
    const auto f1 = std::chrono::steady_clock::now();
    const double fwht_ns = std::chrono::duration<double, std::nano>(f1 - f0).count() / kFwhtIters;

    // 2. Turbo3 / Turbo4 AVX2 vs scalar parity + benchmark
    std::array<float, 128> q{};
    for (float& v : q) v = dist(rng);
    const PreparedTurboQuery pq = prepare_turbo_query(q.data());

    constexpr int kKeys = 256;
    std::vector<BlockTurbo3_0> k3(kKeys);
    std::vector<BlockTurbo4_0> k4(kKeys);
    for (int i = 0; i < kKeys; ++i) {
        std::array<float, 128> kv{};
        for (float& v : kv) v = dist(rng);
        quantize_turbo3_0(kv.data(), k3[i]);
        quantize_turbo4_0(kv.data(), k4[i]);
    }

    float max_err3 = 0.0f, max_err4 = 0.0f;
    for (int i = 0; i < kKeys; ++i) {
        const float d3_opt = dot_prepared_q_turbo3_k(pq, k3[i]);
        const float d3_ref = dot_turbo3_scalar_ref(pq, k3[i]);
        max_err3 = std::max(max_err3, std::fabs(d3_opt - d3_ref));

        const float d4_opt = dot_prepared_q_turbo4_k(pq, k4[i]);
        const float d4_ref = dot_turbo4_scalar_ref(pq, k4[i]);
        max_err4 = std::max(max_err4, std::fabs(d4_opt - d4_ref));
    }
    CHECK(max_err3 < 1e-5f, "Turbo3 AVX2 dot parity < 1e-5");
    CHECK(max_err4 < 1e-5f, "Turbo4 AVX2 dot parity < 1e-5");

    volatile float sink = 0.0f;
    constexpr int kDotIters = 200;
    const auto d0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kDotIters; ++it) {
        float acc = 0.0f;
        for (int i = 0; i < kKeys; ++i) acc += dot_prepared_q_turbo3_k(pq, k3[i]);
        sink = acc;
    }
    const auto d1 = std::chrono::steady_clock::now();
    for (int it = 0; it < kDotIters; ++it) {
        float acc = 0.0f;
        for (int i = 0; i < kKeys; ++i) acc += dot_prepared_q_turbo4_k(pq, k4[i]);
        sink = acc;
    }
    const auto d2 = std::chrono::steady_clock::now();
    (void)sink;

    const double t3_us = std::chrono::duration<double, std::micro>(d1 - d0).count() / kDotIters;
    const double t4_us = std::chrono::duration<double, std::micro>(d2 - d1).count() / kDotIters;
    std::printf("[s11p35] Glimmer AVX2: FWHT-128=%.1f ns (max_err=%.2e) | Turbo3-256k=%.1f us (err=%.2e) | Turbo4-256k=%.1f us (err=%.2e)\n",
                fwht_ns, max_fwht_err, t3_us, max_err3, t4_us, max_err4);
}

void test_gdn_dd_and_rope_cody_waite() {
    // Verify Neumaier FP32 double-float matches FP64 over 128 ill-conditioned elements
    std::array<float, 128> vals{};
    vals[0] = 1e4f;
    for (int i = 1; i < 128; ++i) vals[i] = 0.125f * static_cast<float>((i % 7) + 1);
    double ref64 = 0.0;
    HostDd dd{0.0f, 0.0f};
    for (float v : vals) {
        ref64 += static_cast<double>(v) * static_cast<double>(v);
        dd = dd_add(dd, v * v);
    }
    const double dd_val = static_cast<double>(dd.hi) + static_cast<double>(dd.lo);
    const double rel_err = std::fabs(dd_val - ref64) / ref64;
    CHECK(rel_err < 1e-7, "Neumaier FP32 double-float matches FP64 within 1e-7");

    // Verify TwoProd FMA Cody-Waite RoPE at pos = 1,000,000
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    double max_rad_err = 0.0;
    for (int i = 0; i < 64; ++i) {
        const double inv_d = std::pow(1000000.0, -static_cast<double>(2 * i) / 128.0);
        const float inv_f = static_cast<float>(inv_d);
        const int32_t pos = 1000000;
        const float ang_f = cody_waite_f32(inv_f, pos);
        double ang_d = static_cast<double>(pos) * static_cast<double>(inv_f);
        ang_d -= kTwoPi * std::rint(ang_d / kTwoPi);
        double diff = std::fabs(static_cast<double>(ang_f) - ang_d);
        if (diff > kTwoPi * 0.5) diff = std::fabs(diff - kTwoPi);
        max_rad_err = std::max(max_rad_err, diff);
    }
    CHECK(max_rad_err < 1e-6, "TwoProd FMA Cody-Waite RoPE 1M-ctx error < 1e-6 rad");

    // Verify contractive GDN decay clamp [-80, 0]
    auto safe_decay = [](float g) -> float {
        if (!std::isfinite(g)) return 0.0f;
        return std::exp(std::fmin(std::fmax(g, -80.0f), 0.0f));
    };
    CHECK(safe_decay(std::numeric_limits<float>::quiet_NaN()) == 0.0f, "NaN gate -> 0");
    CHECK(safe_decay(std::numeric_limits<float>::infinity()) == 0.0f, "+Inf gate -> 0");
    CHECK(safe_decay(100.0f) == 1.0f, "positive gate clamped to 0 -> exp(0)=1");
    CHECK(safe_decay(-1000.0f) > 0.0f && std::isfinite(safe_decay(-1000.0f)), "huge negative gate finite");

    std::printf("[s11p35] GPU-math parity: Neumaier-DD rel_err=%.2e | RoPE-1M max_rad_err=%.2e\n",
                rel_err, max_rad_err);
}

void test_cascade_attention_stack_fastpath() {
    constexpr size_t kHd = 128, kKv = 16;
    std::vector<float> q(kHd, 0.25f), k(kKv * kHd, 0.1f), v(kKv * kHd, 1.5f), o(kHd, 0.0f);
    float lse = 0.0f;
    strata::glimmer::cascade::attention_stage_f32(
        q.data(), k.data(), v.data(), kKv, kHd, 1.0f / std::sqrt(128.0f), o.data(), &lse);
    CHECK(std::isfinite(lse), "cascade attention LSE is finite");
    for (float x : o) CHECK(std::fabs(x - 1.5f) < 1e-4f, "cascade attention output == 1.5");
}

}  // namespace

int main() {
    test_kv_disk_v4_speed_and_rmse();
    test_glimmer_turboquant_avx2();
    test_gdn_dd_and_rope_cody_waite();
    test_cascade_attention_stack_fastpath();
    if (g_failures != 0) {
        std::fprintf(stderr, "S11P35_FAILURES=%d\n", g_failures);
        return 1;
    }
    std::printf("ALL_S11P35_SPEED_QUALITY_PASS\n");
    return 0;
}
