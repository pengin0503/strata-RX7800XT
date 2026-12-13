#include "../engine/src/mix/mix_longctx_yarn_leansparse.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double cosine_similarity(const float* a, const float* b, size_t n) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double relative_l2_error(const float* ref, const float* approx, size_t n) {
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(approx[i]);
        err2 += d * d;
        ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return ref2 > 0.0 ? std::sqrt(err2 / ref2) : 0.0;
}

double l2_norm(const float* v, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    }
    return std::sqrt(s);
}

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILURE: " + msg);
    }
}

void test_yarn_rope() {
    using namespace strata::mix;

    // 1. Identity when target_ctx <= orig_ctx (both 131072 and 262144)
    for (uint32_t ctx : {131072u, 262144u}) {
        YarnRopeConfig cfg;
        cfg.dim = 64;
        cfg.rope_theta = 1000000.0;
        cfg.orig_ctx = 262144;
        cfg.target_ctx = ctx;
        const YarnRopeSchedule sched = compute_yarn_inv_freqs(cfg);

        require(std::fabs(sched.scale - 1.0) < 1e-12, "YaRN identity scale must be 1.0");
        require(std::fabs(sched.mscale - 1.0) < 1e-12, "YaRN identity mscale must be 1.0");
        require(sched.inv_freqs.size() == 32u, "YaRN inv_freqs size must be dim/2");

        for (uint32_t i = 0; i < 32u; ++i) {
            const float expected =
                static_cast<float>(1.0 / std::pow(cfg.rope_theta, (2.0 * i) / cfg.dim));
            require(std::fabs(sched.inv_freqs[i] - expected) < 1e-7f,
                    "YaRN identity inv_freq mismatch");
            require(sched.ramp_weights[i] == 0.0f, "YaRN identity ramp_weight must be 0");
        }
    }

    // 2. Scaling at 512K (524288) and 1M (1048576)
    for (uint32_t target_ctx : {524288u, 1048576u}) {
        YarnRopeConfig cfg;
        cfg.dim = 64;
        cfg.rope_theta = 1000000.0;
        cfg.orig_ctx = 262144;
        cfg.target_ctx = target_ctx;
        cfg.beta_fast = 32.0;
        cfg.beta_slow = 1.0;

        const YarnRopeSchedule sched = compute_yarn_inv_freqs(cfg);
        const double expected_scale = static_cast<double>(target_ctx) / 262144.0;
        const double expected_mscale = 0.1 * std::log(expected_scale) + 1.0;

        require(std::fabs(sched.scale - expected_scale) < 1e-12, "YaRN scale mismatch");
        require(std::fabs(sched.mscale - expected_mscale) < 1e-12, "YaRN mscale mismatch");

        // Monotonic non-decreasing smooth ramp weights in [0, 1]
        for (size_t i = 0; i < sched.ramp_weights.size(); ++i) {
            require(sched.ramp_weights[i] >= 0.0f && sched.ramp_weights[i] <= 1.0f,
                    "YaRN ramp_weight out of [0,1]");
            if (i > 0) {
                require(sched.ramp_weights[i] >= sched.ramp_weights[i - 1],
                        "YaRN ramp_weight must be monotonically non-decreasing");
            }
            const double base_f =
                1.0 / std::pow(cfg.rope_theta, (2.0 * static_cast<double>(i)) / cfg.dim);
            const double low_bound = base_f / expected_scale;
            require(sched.inv_freqs[i] <= static_cast<float>(base_f * 1.0001) &&
                        sched.inv_freqs[i] >= static_cast<float>(low_bound * 0.9999),
                    "YaRN inv_freq must lie between base/scale and base");
        }

        // High frequency (i=0) preserved at extrapolation; lowest frequency scaled
        require(sched.ramp_weights.front() == 0.0f, "Highest frequency should not be interpolated");
        require(sched.ramp_weights.back() > 0.99f, "Lowest frequency should be fully interpolated");

        // Verify RoPE rotation preserves norm scaled by mscale
        std::vector<float> vec(cfg.dim, 0.0f);
        for (uint32_t i = 0; i < cfg.dim; ++i) {
            vec[i] = static_cast<float>((static_cast<int>(i % 7) - 3) * 0.5);
        }
        const double before = l2_norm(vec.data(), cfg.dim);
        apply_yarn_rope_inplace(vec.data(), cfg.dim, target_ctx - 1u, sched, true);
        const double after = l2_norm(vec.data(), cfg.dim);
        require(std::fabs(after - before * sched.mscale) < 1e-4 * before,
                "YaRN RoPE rotation norm scaling mismatch");
    }

    std::cout << "[PASS] YaRN RoPE identity (<=256K) & scaling (512K/1M)\n";
}

void test_leansparse_quantizer() {
    using namespace strata::mix;

    constexpr size_t kDim = 320; // 1M (1,048,576) x 320 FP32 = 1,280 MiB
    constexpr size_t kOneMillion = 1048576;
    constexpr size_t kNumSamples = 64;

    // 1. Exact compression-ratio accounting for 1M ix_pooled
    const auto acc_int4 = LeanSparseQuantizer::compute_accounting(
        kOneMillion, kDim, LeanSparseMode::Int4PackedSymmetric, 64);
    const auto acc_int8 = LeanSparseQuantizer::compute_accounting(
        kOneMillion, kDim, LeanSparseMode::Int8Symmetric, 320);

    require(std::fabs(acc_int4.raw_mib() - 1280.0) < 1e-9, "Raw 1M ix_pooled must be 1280 MiB");
    require(acc_int4.quantized_mib() >= 165.0 && acc_int4.quantized_mib() <= 185.0,
            "INT4 1M ix_pooled should be ~170 MiB");
    require(acc_int8.quantized_mib() >= 315.0 && acc_int8.quantized_mib() <= 335.0,
            "INT8 1M ix_pooled should be ~320 MiB");
    require(acc_int4.compression_ratio() > 7.0, "INT4 compression ratio should exceed 7x");
    require(acc_int8.compression_ratio() > 3.8, "INT8 compression ratio should exceed 3.8x");

    // 2. Accuracy & fast dot product checks
    std::mt19937 rng(20261210u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    double min_cos_int8 = 1.0;
    double min_cos_int4 = 1.0;
    double max_dot_err_int8 = 0.0;
    double max_dot_err_int4 = 0.0;

    std::vector<float> query(kDim);
    for (size_t i = 0; i < kDim; ++i) {
        query[i] = dist(rng);
    }

    for (size_t s = 0; s < kNumSamples; ++s) {
        std::vector<float> x(kDim);
        for (size_t i = 0; i < kDim; ++i) {
            x[i] = dist(rng);
        }

        const auto q8 = LeanSparseQuantizer::quantize_int8(x.data(), kDim, 64);
        const auto d8 = LeanSparseQuantizer::dequantize_int8(q8);
        const double cos8 = cosine_similarity(x.data(), d8.data(), kDim);
        min_cos_int8 = std::min(min_cos_int8, cos8);

        const float fast_dot8 = LeanSparseQuantizer::dot_int8(query.data(), q8);
        double ref_dot8 = 0.0;
        for (size_t i = 0; i < kDim; ++i) {
            ref_dot8 += static_cast<double>(query[i]) * static_cast<double>(d8[i]);
        }
        max_dot_err_int8 = std::max(max_dot_err_int8, std::fabs(fast_dot8 - ref_dot8));

        const auto q4 = LeanSparseQuantizer::quantize_int4(x.data(), kDim, 64);
        const auto d4 = LeanSparseQuantizer::dequantize_int4(q4);
        const double cos4 = cosine_similarity(x.data(), d4.data(), kDim);
        min_cos_int4 = std::min(min_cos_int4, cos4);

        const float fast_dot4 = LeanSparseQuantizer::dot_int4(query.data(), q4);
        double ref_dot4 = 0.0;
        for (size_t i = 0; i < kDim; ++i) {
            ref_dot4 += static_cast<double>(query[i]) * static_cast<double>(d4[i]);
        }
        max_dot_err_int4 = std::max(max_dot_err_int4, std::fabs(fast_dot4 - ref_dot4));
    }

    require(min_cos_int8 > 0.99, "LeanSparse INT8 cosine similarity must be > 0.99");
    require(min_cos_int4 > 0.97, "LeanSparse INT4 cosine similarity must be > 0.97");
    require(max_dot_err_int8 < 1e-4, "LeanSparse fast dot_int8 mismatch");
    require(max_dot_err_int4 < 1e-4, "LeanSparse fast dot_int4 mismatch");

    std::cout << std::fixed << std::setprecision(4)
              << "[PASS] LeanSparse INT8 (min_cos=" << min_cos_int8
              << ", 1M=" << acc_int8.quantized_mib() << " MiB) & 4-bit (min_cos=" << min_cos_int4
              << ", 1M=" << acc_int4.quantized_mib() << " MiB)\n";
}

void test_cold_rope_protected_kv_codec() {
    using namespace strata::mix;

    // Verify 3.5-bit payload accounting
    require(ColdKvCompressedVector::payload_bytes() == 112u,
            "Cold KV payload must be 112 bytes (40 RoPE + 72 NoPE)");
    require(std::fabs(ColdKvCompressedVector::payload_bits_per_dim() - 3.5) < 1e-12,
            "Cold KV payload must be exactly 3.5 bits/dim");

    // Verify FWHT self-inverse orthogonality on 64d
    std::mt19937 rng(424242u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::array<float, 64> fwht_orig{};
    std::array<float, 64> fwht_buf{};
    for (size_t i = 0; i < 64u; ++i) {
        fwht_orig[i] = dist(rng);
        fwht_buf[i] = fwht_orig[i];
    }
    ColdRopeProtectedKvCodec::fwht64_inplace(fwht_buf.data());
    require(std::fabs(l2_norm(fwht_buf.data(), 64u) - l2_norm(fwht_orig.data(), 64u)) < 1e-4,
            "FWHT must preserve L2 norm");
    ColdRopeProtectedKvCodec::fwht64_inplace(fwht_buf.data());
    require(relative_l2_error(fwht_orig.data(), fwht_buf.data(), 64u) < 1e-5,
            "FWHT must be self-inverse");

    // Test 128 KV vectors (including channel outliers in NoPE 192d)
    constexpr size_t kNumTokens = 128;
    std::vector<ColdRopeProtectedKvCodec::TieredKvEntry> cache;
    cache.reserve(kNumTokens);

    double avg_cos = 0.0;
    double min_cos = 1.0;
    double avg_rope_err = 0.0;
    double avg_nope_err = 0.0;
    double max_nope_norm_rel_err = 0.0;

    for (size_t t = 0; t < kNumTokens; ++t) {
        std::array<float, ColdRopeProtectedKvCodec::kTotalDim> kv{};
        for (size_t i = 0; i < kv.size(); ++i) {
            kv[i] = dist(rng);
        }
        // Inject realistic LLM KV channel outliers in NoPE slice
        kv[64 + 7] *= 5.0f;
        kv[64 + 81] *= 6.0f;
        kv[64 + 149] *= 4.5f;

        // First 16 tokens hot, remaining 112 tokens cold (zero eviction)
        const KvTier tier = (t < 16u) ? KvTier::Hot : KvTier::Cold;
        cache.push_back(ColdRopeProtectedKvCodec::store_token(kv.data(), tier));

        if (tier == KvTier::Hot) {
            const auto rec = ColdRopeProtectedKvCodec::load_token(cache.back());
            require(relative_l2_error(kv.data(), rec.data(), kv.size()) == 0.0,
                    "Hot-tier KV must be bit-exact");
        } else {
            const auto rec = ColdRopeProtectedKvCodec::load_token(cache.back());
            const double cos_all = cosine_similarity(kv.data(), rec.data(), kv.size());
            const double rope_err = relative_l2_error(kv.data(), rec.data(), 64u);
            const double nope_err = relative_l2_error(kv.data() + 64u, rec.data() + 64u, 192u);

            avg_cos += cos_all;
            min_cos = std::min(min_cos, cos_all);
            avg_rope_err += rope_err;
            avg_nope_err += nope_err;

            for (size_t b = 0; b < 3u; ++b) {
                const double n_ref = l2_norm(kv.data() + 64u + b * 64u, 64u);
                const double n_rec = l2_norm(rec.data() + 64u + b * 64u, 64u);
                const double rel_n = std::fabs(n_rec - n_ref) / n_ref;
                max_nope_norm_rel_err = std::max(max_nope_norm_rel_err, rel_n);
            }
        }
    }

    const size_t cold_count = kNumTokens - 16u;
    avg_cos /= static_cast<double>(cold_count);
    avg_rope_err /= static_cast<double>(cold_count);
    avg_nope_err /= static_cast<double>(cold_count);

    const auto stats = ColdRopeProtectedKvCodec::summarize_cache(cache);
    require(stats.hot_tokens == 16u && stats.cold_tokens == cold_count,
            "Cold/Hot token count mismatch");
    require(stats.evicted_tokens == 0u, "Zero token eviction must hold");
    require(avg_cos > 0.985, "Cold RoPE-protected KV avg cosine similarity must be > 0.985");
    require(avg_rope_err < avg_nope_err, "RoPE 64d error must be strictly < NoPE 192d error");
    require(max_nope_norm_rel_err < 0.01, "NoPE norm-preserving scale must preserve L2 norm");

    std::cout << std::fixed << std::setprecision(4)
              << "[PASS] ColdRoPE-Protected 3.5b KV (avg_cos=" << avg_cos
              << ", min_cos=" << min_cos << ", rope_err=" << avg_rope_err
              << " < nope_err=" << avg_nope_err
              << ", max_norm_err=" << max_nope_norm_rel_err
              << ", evicted=" << stats.evicted_tokens << ")\n";
}

} // namespace

int main() {
    try {
        test_yarn_rope();
        test_leansparse_quantizer();
        test_cold_rope_protected_kv_codec();
        std::cout << "ALL C++ TESTS PASSED\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
