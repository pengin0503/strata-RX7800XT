// engine/tests/incoherence_block_dequant_plan_test.cpp
//
// Standalone C++20 test suite for Pack 23 Lane 5:
// ExLlamaV3 / QuIP# / QTip Incoherence-Rotated Weight-Block Dequant Planner & FWHT Codec.

#include "strata/core/incoherence_block_dequant_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_tests_passed = 0;
int g_tests_failed = 0;

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

void unset_env_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

struct ScopedEnvReset {
    const char* name;
    explicit ScopedEnvReset(const char* n) : name(n) {}
    ~ScopedEnvReset() { unset_env_var(name); }
};

#define EXPECT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " EXPECT_TRUE("   \
                      << #cond << ") failed\n";                                        \
            ++g_tests_failed;                                                          \
            return;                                                                    \
        }                                                                              \
    } while (false)

#define EXPECT_EQ(a, b)                                                                \
    do {                                                                               \
        const auto _a = (a);                                                           \
        const auto _b = (b);                                                           \
        if (!(_a == _b)) {                                                             \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " EXPECT_EQ("     \
                      << #a << ", " << #b << ") failed\n";                             \
            ++g_tests_failed;                                                          \
            return;                                                                    \
        }                                                                              \
    } while (false)

#define EXPECT_NEAR(a, b, tol)                                                         \
    do {                                                                               \
        const double _a = static_cast<double>(a);                                      \
        const double _b = static_cast<double>(b);                                      \
        const double _tol = static_cast<double>(tol);                                  \
        if (!(std::fabs(_a - _b) <= _tol)) {                                           \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " EXPECT_NEAR("   \
                      << _a << ", " << _b << ", " << _tol << ") failed\n";             \
            ++g_tests_failed;                                                          \
            return;                                                                    \
        }                                                                              \
    } while (false)

#define RUN_TEST(fn)                                                                   \
    do {                                                                               \
        const int before_fail = g_tests_failed;                                        \
        fn();                                                                          \
        if (g_tests_failed == before_fail) {                                           \
            ++g_tests_passed;                                                          \
        }                                                                              \
    } while (false)

// Deterministic outlier-spiked weight vector simulating LLM projection channels
// with 1-2 heavy activation/weight outliers embedded in small Gaussian-like bulk weights.
std::vector<float> make_outlier_spiked_weights(std::size_t n) {
    std::vector<float> w(n, 0.0f);
    for (std::size_t i = 0u; i < n; ++i) {
        // Deterministic pseudo-bulk weights in [-0.35, +0.35]
        const double phase = static_cast<double>(i) * 1.61803398875 + 0.37;
        w[i] = static_cast<float>(0.28 * std::sin(phase * 3.1) + 0.09 * std::cos(phase * 7.3));
    }
    // Inject strong channel outliers (typical of Llama/Qwen down_proj/o_proj channels)
    w[3 % n] = 12.5f;
    if (n >= 32u) {
        w[19 % n] = -9.75f;
    }
    return w;
}

void test_dynamic_env_toggle() {
    using namespace strata::core;
    ScopedEnvReset guard(kEnvIncoherenceDequant);

    unset_env_var(kEnvIncoherenceDequant);
    EXPECT_TRUE(!incoherence_dequant_enabled());

    set_env_var(kEnvIncoherenceDequant, "1");
    EXPECT_TRUE(incoherence_dequant_enabled());

    set_env_var(kEnvIncoherenceDequant, "0");
    EXPECT_TRUE(!incoherence_dequant_enabled());

    set_env_var(kEnvIncoherenceDequant, "true");
    EXPECT_TRUE(!incoherence_dequant_enabled());

    set_env_var(kEnvIncoherenceDequant, "1");
    EXPECT_TRUE(incoherence_dequant_enabled());

    unset_env_var(kEnvIncoherenceDequant);
    EXPECT_TRUE(!incoherence_dequant_enabled());
}

void test_arch_dispatch_gfx1101_sm86_zen5() {
    using namespace strata::core;
    ScopedEnvReset fp8_guard(kEnvIncoherenceKvFp8);
    unset_env_var(kEnvIncoherenceKvFp8);

    // RX 7800 XT (gfx1101, RDNA 3 Wave32)
    {
        IncoherencePlanRequest req{};
        req.target_arch = IncoherenceTargetArch::Gfx1101Rdna3Wave32;
        req.block_size = 32u;
        req.bits = 3u;
        const auto plan = plan_incoherence_block_dequant(req);
        EXPECT_TRUE(plan.valid);
        EXPECT_EQ(plan.status, IncoherenceStatus::Ok);
        EXPECT_EQ(plan.lut_storage, IncoherenceLutStorage::VgprWave32Lut);
        EXPECT_EQ(plan.lanes_per_exec_unit, 32u);
        EXPECT_EQ(plan.lds_bytes, 0u);
        EXPECT_TRUE(plan.zero_lds_lut);
        EXPECT_TRUE(plan.vgpr_count > 0u);
        EXPECT_EQ(plan.zmm_register_count, 0u);
        EXPECT_EQ(plan.lut_entries, 8u);
        EXPECT_EQ(plan.fwht_stages, 5u);
        EXPECT_TRUE(std::strstr(plan.isa_lut_instruction, "v_perm_b32") != nullptr);
        EXPECT_TRUE(std::strstr(plan.isa_lut_instruction, "ds_bpermute") != nullptr);
    }

    // RTX 3060 (sm_86, Ampere Warp32)
    {
        IncoherencePlanRequest req{};
        req.target_arch = IncoherenceTargetArch::Sm86AmpereWarp32;
        req.block_size = 64u;
        req.bits = 4u;
        const auto plan = plan_incoherence_block_dequant(req);
        EXPECT_TRUE(plan.valid);
        EXPECT_EQ(plan.status, IncoherenceStatus::Ok);
        EXPECT_EQ(plan.lut_storage, IncoherenceLutStorage::Warp32PrmtLut);
        EXPECT_EQ(plan.lanes_per_exec_unit, 32u);
        EXPECT_EQ(plan.lds_bytes, 0u);
        EXPECT_TRUE(plan.zero_lds_lut);
        EXPECT_TRUE(plan.vgpr_count > 0u);
        EXPECT_EQ(plan.zmm_register_count, 0u);
        EXPECT_EQ(plan.lut_entries, 16u);
        EXPECT_EQ(plan.fwht_stages, 6u);
        EXPECT_TRUE(std::strstr(plan.isa_lut_instruction, "prmt.b32") != nullptr);
        EXPECT_TRUE(std::strstr(plan.isa_lut_instruction, "__shfl_sync") != nullptr);
    }

    // Ryzen 7 9700X (Zen 5 AVX-512 VBMI2)
    {
        IncoherencePlanRequest req{};
        req.target_arch = IncoherenceTargetArch::Zen5Avx512Vbmi2;
        req.block_size = 64u;
        req.bits = 3u;
        const auto plan = plan_incoherence_block_dequant(req);
        EXPECT_TRUE(plan.valid);
        EXPECT_EQ(plan.status, IncoherenceStatus::Ok);
        EXPECT_EQ(plan.lut_storage, IncoherenceLutStorage::Avx512VpermbLut);
        EXPECT_EQ(plan.lanes_per_exec_unit, 16u);
        EXPECT_EQ(plan.lds_bytes, 0u);
        EXPECT_EQ(plan.vgpr_count, 0u);
        EXPECT_TRUE(plan.zmm_register_count > 0u);
        EXPECT_TRUE(plan.zmm_register_count <= 32u);
        EXPECT_TRUE(std::strstr(plan.isa_lut_instruction, "vpermb") != nullptr);
    }

    // Generic scalar fallback
    {
        IncoherencePlanRequest req{};
        req.target_arch = IncoherenceTargetArch::GenericScalar;
        req.block_size = 16u;
        req.bits = 2u;
        const auto plan = plan_incoherence_block_dequant(req);
        EXPECT_TRUE(plan.valid);
        EXPECT_EQ(plan.status, IncoherenceStatus::Ok);
        EXPECT_EQ(plan.lut_storage, IncoherenceLutStorage::ScalarTableFallback);
        EXPECT_EQ(plan.lanes_per_exec_unit, 1u);
        EXPECT_EQ(plan.fwht_stages, 4u);
    }
}

void test_exact_compression_ratios_and_footprints() {
    using namespace strata::core;
    ScopedEnvReset fp8_guard(kEnvIncoherenceKvFp8);
    unset_env_var(kEnvIncoherenceKvFp8);

    const std::uint32_t block_sizes[] = {16u, 32u, 64u};
    const std::uint8_t bit_widths[] = {2u, 3u, 4u};

    for (std::uint32_t bs : block_sizes) {
        for (std::uint8_t b : bit_widths) {
            IncoherencePlanRequest req{};
            req.target_arch = IncoherenceTargetArch::Gfx1101Rdna3Wave32;
            req.block_size = bs;
            req.bits = b;
            req.fp16_scale = true;
            const auto plan = plan_incoherence_block_dequant(req);
            EXPECT_TRUE(plan.valid);

            const std::uint32_t expected_payload = (bs * b) / 8u;
            const std::uint32_t expected_total = expected_payload + 2u;
            const std::uint32_t expected_fp16 = bs * 2u;
            const double expected_ratio =
                static_cast<double>(expected_fp16) / static_cast<double>(expected_total);
            const double expected_bpw =
                (8.0 * static_cast<double>(expected_total)) / static_cast<double>(bs);

            EXPECT_EQ(plan.payload_bytes, expected_payload);
            EXPECT_EQ(plan.scale_bytes, 2u);
            EXPECT_EQ(plan.total_block_bytes, expected_total);
            EXPECT_EQ(plan.fp16_block_bytes, expected_fp16);
            EXPECT_NEAR(plan.compression_ratio_vs_fp16, expected_ratio, 1e-12);
            EXPECT_NEAR(plan.effective_bits_per_weight, expected_bpw, 1e-12);
        }
    }

    // Spot-check 64-elem 3-bit FP16 scale: 24 B payload + 2 B scale = 26 B vs 128 B FP16.
    IncoherencePlanRequest spot{};
    spot.block_size = 64u;
    spot.bits = 3u;
    spot.fp16_scale = true;
    const auto p64 = plan_incoherence_block_dequant(spot);
    EXPECT_EQ(p64.total_block_bytes, 26u);
    EXPECT_NEAR(p64.compression_ratio_vs_fp16, 128.0 / 26.0, 1e-12);
}

void test_fp8_strict_rejection() {
    using namespace strata::core;
    ScopedEnvReset fp8_guard(kEnvIncoherenceKvFp8);
    unset_env_var(kEnvIncoherenceKvFp8);
    EXPECT_TRUE(incoherence_fp8_invariant_ok());

    // 1. Format-level FP8 rejection in planner (even when env is unset)
    for (auto fp8_fmt : {IncoherenceNumericFormat::Fp8E4M3, IncoherenceNumericFormat::Fp8E5M2}) {
        IncoherencePlanRequest req{};
        req.block_size = 32u;
        req.bits = 4u;
        req.requested_format = fp8_fmt;
        const auto plan = plan_incoherence_block_dequant(req);
        EXPECT_TRUE(!plan.valid);
        EXPECT_EQ(plan.status, IncoherenceStatus::Fp8Rejected);
    }

    // 2. Format-level FP8 rejection in codec
    {
        const auto w = make_outlier_spiked_weights(32u);
        IncoherenceCodecConfig cfg{};
        cfg.bits = 4u;
        cfg.format = IncoherenceNumericFormat::Fp8E4M3;
        const auto enc = encode_incoherence_block_f32(w, cfg);
        EXPECT_TRUE(!enc.ok());
        EXPECT_EQ(enc.status, IncoherenceStatus::Fp8Rejected);
    }

    // 3. Env-level STRATA_KV_FP8=1 rejection across planner, encoder, and decoder
    const auto w = make_outlier_spiked_weights(32u);
    IncoherenceCodecConfig valid_cfg{};
    valid_cfg.bits = 3u;
    const auto valid_enc = encode_incoherence_block_f32(w, valid_cfg);
    EXPECT_TRUE(valid_enc.ok());

    set_env_var(kEnvIncoherenceKvFp8, "1");
    EXPECT_TRUE(!incoherence_fp8_invariant_ok());
    EXPECT_TRUE(incoherence_fp8_env_requested());

    IncoherencePlanRequest req{};
    req.block_size = 32u;
    req.bits = 3u;
    EXPECT_EQ(plan_incoherence_block_dequant(req).status, IncoherenceStatus::Fp8Rejected);
    EXPECT_EQ(encode_incoherence_block_f32(w, valid_cfg).status, IncoherenceStatus::Fp8Rejected);
    EXPECT_EQ(decode_incoherence_block_f32(valid_enc).status, IncoherenceStatus::Fp8Rejected);

    // 4. Restoring STRATA_KV_FP8=0 dynamically restores operation
    set_env_var(kEnvIncoherenceKvFp8, "0");
    EXPECT_TRUE(incoherence_fp8_invariant_ok());
    EXPECT_EQ(plan_incoherence_block_dequant(req).status, IncoherenceStatus::Ok);
    EXPECT_EQ(decode_incoherence_block_f32(valid_enc).status, IncoherenceStatus::Ok);
}

void test_fwht_orthonormality_and_outlier_spreading() {
    using namespace strata::core;
    constexpr std::size_t kN = 64u;
    std::vector<float> orig = make_outlier_spiked_weights(kN);
    std::vector<float> work = orig;

    double energy_before = 0.0;
    for (float v : orig) energy_before += static_cast<double>(v) * static_cast<double>(v);

    EXPECT_EQ(fwht_orthonormal_inplace_f32(work.data(), kN), IncoherenceStatus::Ok);

    // Parseval's theorem: L2 energy preserved, peak amplitude drastically reduced.
    double energy_after = 0.0;
    float max_after = 0.0f;
    for (float v : work) {
        energy_after += static_cast<double>(v) * static_cast<double>(v);
        max_after = std::max(max_after, std::fabs(v));
    }
    EXPECT_NEAR(energy_before, energy_after, 1e-3);
    EXPECT_TRUE(max_after < 4.0f);  // Original spike was 12.5f

    // Involution: applying orthonormal FWHT a second time recovers orig.
    EXPECT_EQ(fwht_orthonormal_inplace_f32(work.data(), kN), IncoherenceStatus::Ok);
    for (std::size_t i = 0u; i < kN; ++i) {
        EXPECT_NEAR(work[i], orig[i], 1e-4);
    }
}

void test_fwht_3bit_4bit_cuts_mse_over_2x_on_outliers() {
    using namespace strata::core;
    ScopedEnvReset fp8_guard(kEnvIncoherenceKvFp8);
    unset_env_var(kEnvIncoherenceKvFp8);

    const std::size_t block_sizes[] = {32u, 64u};
    const std::uint8_t bit_widths[] = {3u, 4u};
    const IncoherenceQuantMode modes[] = {
        IncoherenceQuantMode::UniformSymmetric,
        IncoherenceQuantMode::GaussianLloydMaxCodebook
    };

    for (std::size_t n : block_sizes) {
        const std::vector<float> weights = make_outlier_spiked_weights(n);
        for (std::uint8_t bits : bit_widths) {
            for (IncoherenceQuantMode mode : modes) {
                // FWHT-rotated encode -> decode
                IncoherenceCodecConfig cfg{};
                cfg.bits = bits;
                cfg.quant_mode = mode;
                cfg.use_rademacher_signs = true;
                const auto encoded = encode_incoherence_block_f32(weights, cfg);
                EXPECT_TRUE(encoded.ok());
                EXPECT_EQ(encoded.packed_codes.size(), (n * bits) / 8u);

                const auto decoded = decode_incoherence_block_f32(encoded);
                EXPECT_TRUE(decoded.ok());
                EXPECT_EQ(decoded.weights.size(), n);

                // Unrotated baseline with identical bit-width & quantization mode
                const auto unrotated = quantize_unrotated_block_f32(weights.data(), n, bits, mode);
                EXPECT_TRUE(unrotated.ok());

                const double mse_rot =
                    compute_incoherence_mse_f32(weights.data(), decoded.weights.data(), n);
                const double mse_unrot =
                    compute_incoherence_mse_f32(weights.data(), unrotated.weights.data(), n);

                EXPECT_TRUE(std::isfinite(mse_rot));
                EXPECT_TRUE(std::isfinite(mse_unrot));
                EXPECT_TRUE(mse_rot > 0.0);
                // Hard requirement: FWHT-rotated quantization cuts MSE by >2x on outlier-spiked blocks!
                EXPECT_TRUE(mse_unrot > mse_rot * 2.0);
            }
        }
    }
}

void test_2bit_roundtrip_and_zero_norm_safety() {
    using namespace strata::core;
    ScopedEnvReset fp8_guard(kEnvIncoherenceKvFp8);
    unset_env_var(kEnvIncoherenceKvFp8);

    // 2-bit Gaussian codebook round-trip
    {
        const auto w = make_outlier_spiked_weights(64u);
        IncoherenceCodecConfig cfg{};
        cfg.bits = 2u;
        cfg.quant_mode = IncoherenceQuantMode::GaussianLloydMaxCodebook;
        const auto enc = encode_incoherence_block_f32(w, cfg);
        EXPECT_TRUE(enc.ok());
        EXPECT_EQ(enc.packed_codes.size(), 16u);
        const auto dec = decode_incoherence_block_f32(enc);
        EXPECT_TRUE(dec.ok());
        EXPECT_EQ(dec.weights.size(), 64u);
        for (float v : dec.weights) {
            EXPECT_TRUE(std::isfinite(v));
        }
    }

    // Zero-norm block: exact zero reconstruction with no NaN / div-by-zero
    {
        const std::vector<float> zeros(32u, 0.0f);
        IncoherenceCodecConfig cfg{};
        cfg.bits = 3u;
        const auto enc = encode_incoherence_block_f32(zeros, cfg);
        EXPECT_TRUE(enc.ok());
        EXPECT_TRUE(enc.is_zero_block);
        EXPECT_NEAR(enc.scale, 0.0f, 1e-12);
        const auto dec = decode_incoherence_block_f32(enc);
        EXPECT_TRUE(dec.ok());
        EXPECT_EQ(dec.weights.size(), 32u);
        for (float v : dec.weights) {
            EXPECT_EQ(v, 0.0f);
        }
    }
}

void test_nan_inf_nonpow2_and_corrupted_guards() {
    using namespace strata::core;
    ScopedEnvReset fp8_guard(kEnvIncoherenceKvFp8);
    unset_env_var(kEnvIncoherenceKvFp8);

    // Non-power-of-two block sizes rejected in planner, FWHT, and codec
    {
        IncoherencePlanRequest req{};
        req.block_size = 24u;
        req.bits = 3u;
        EXPECT_EQ(plan_incoherence_block_dequant(req).status,
                  IncoherenceStatus::NonPowerOfTwoBlockSize);

        std::vector<float> v24(24u, 1.0f);
        EXPECT_EQ(fwht_orthonormal_inplace_f32(v24.data(), v24.size()),
                  IncoherenceStatus::NonPowerOfTwoBlockSize);
        EXPECT_EQ(encode_incoherence_block_f32(v24).status,
                  IncoherenceStatus::NonPowerOfTwoBlockSize);
    }

    // Unsupported block size & bit width in planner
    {
        IncoherencePlanRequest req{};
        req.block_size = 128u;
        req.bits = 3u;
        EXPECT_EQ(plan_incoherence_block_dequant(req).status,
                  IncoherenceStatus::InvalidBlockSize);

        req.block_size = 32u;
        req.bits = 5u;
        EXPECT_EQ(plan_incoherence_block_dequant(req).status,
                  IncoherenceStatus::UnsupportedBitWidth);
    }

    // NaN / +Inf / -Inf input rejection
    {
        std::vector<float> w_nan(32u, 0.5f);
        w_nan[7] = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(encode_incoherence_block_f32(w_nan).status, IncoherenceStatus::NaNDetected);

        std::vector<float> w_pinf(32u, 0.5f);
        w_pinf[12] = std::numeric_limits<float>::infinity();
        EXPECT_EQ(encode_incoherence_block_f32(w_pinf).status, IncoherenceStatus::InfDetected);

        std::vector<float> w_ninf(32u, 0.5f);
        w_ninf[20] = -std::numeric_limits<float>::infinity();
        EXPECT_EQ(encode_incoherence_block_f32(w_ninf).status, IncoherenceStatus::InfDetected);
    }

    // Corrupted encoded block & non-finite scale on decode
    {
        const auto w = make_outlier_spiked_weights(32u);
        auto enc = encode_incoherence_block_f32(w);
        EXPECT_TRUE(enc.ok());

        auto bad_len = enc;
        bad_len.packed_codes.pop_back();
        EXPECT_EQ(decode_incoherence_block_f32(bad_len).status, IncoherenceStatus::CorruptedBlock);

        auto bad_nan = enc;
        bad_nan.scale = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(decode_incoherence_block_f32(bad_nan).status, IncoherenceStatus::NaNDetected);

        auto bad_inf = enc;
        bad_inf.scale = std::numeric_limits<float>::infinity();
        EXPECT_EQ(decode_incoherence_block_f32(bad_inf).status, IncoherenceStatus::InfDetected);

        auto bad_neg = enc;
        bad_neg.scale = -1.0f;
        EXPECT_EQ(decode_incoherence_block_f32(bad_neg).status, IncoherenceStatus::CorruptedBlock);
    }
}

void test_adversarial_regressions() {
    using namespace strata::core;
    ScopedEnvReset fp8_guard(kEnvIncoherenceKvFp8);
    unset_env_var(kEnvIncoherenceKvFp8);

    // 1. FWHT double-precision butterfly avoids intermediate float32 overflow on large impulse,
    //    and fails closed atomically with InfDetected on true float32 output overflow.
    {
        std::vector<float> impulse(64u, 0.0f);
        impulse[0] = 2.0e38f;
        EXPECT_EQ(fwht_orthonormal_inplace_f32(impulse.data(), impulse.size()),
                  IncoherenceStatus::Ok);
        for (float v : impulse) {
            EXPECT_TRUE(std::isfinite(v));
            EXPECT_NEAR(v, 2.0e38f / 8.0f, 1.0e33);
        }

        // True mathematical float32 overflow: 64 * 2e38 / 8 = 1.6e39 > FLT_MAX -> InfDetected, data untouched.
        std::vector<float> all_huge(64u, 2.0e38f);
        EXPECT_EQ(fwht_orthonormal_inplace_f32(all_huge.data(), all_huge.size()),
                  IncoherenceStatus::InfDetected);
        for (float v : all_huge) {
            EXPECT_EQ(v, 2.0e38f);
        }
    }

    // 2. Invalid enum values fail closed across planner, encoder, decoder, and unrotated baseline.
    {
        IncoherencePlanRequest req{};
        req.target_arch = static_cast<IncoherenceTargetArch>(99u);
        auto p_arch = plan_incoherence_block_dequant(req);
        EXPECT_TRUE(!p_arch.valid);
        EXPECT_EQ(p_arch.status, IncoherenceStatus::InvalidInput);

        req = IncoherencePlanRequest{};
        req.quant_mode = static_cast<IncoherenceQuantMode>(99u);
        auto p_mode = plan_incoherence_block_dequant(req);
        EXPECT_TRUE(!p_mode.valid);
        EXPECT_EQ(p_mode.status, IncoherenceStatus::InvalidInput);

        req = IncoherencePlanRequest{};
        req.requested_format = static_cast<IncoherenceNumericFormat>(99u);
        auto p_fmt = plan_incoherence_block_dequant(req);
        EXPECT_TRUE(!p_fmt.valid);
        EXPECT_EQ(p_fmt.status, IncoherenceStatus::InvalidInput);

        const auto w = make_outlier_spiked_weights(32u);
        IncoherenceCodecConfig bad_mismatch{};
        bad_mismatch.bits = 4u;
        bad_mismatch.format = IncoherenceNumericFormat::Int2Incoherence;
        EXPECT_EQ(encode_incoherence_block_f32(w, bad_mismatch).status,
                  IncoherenceStatus::UnsupportedBitWidth);

        IncoherenceCodecConfig bad_fmt{};
        bad_fmt.format = static_cast<IncoherenceNumericFormat>(99u);
        EXPECT_EQ(encode_incoherence_block_f32(w, bad_fmt).status,
                  IncoherenceStatus::InvalidInput);

        IncoherenceCodecConfig bad_mode{};
        bad_mode.quant_mode = static_cast<IncoherenceQuantMode>(99u);
        EXPECT_EQ(encode_incoherence_block_f32(w, bad_mode).status,
                  IncoherenceStatus::InvalidInput);

        auto enc = encode_incoherence_block_f32(w);
        EXPECT_TRUE(enc.ok());
        auto bad_bs1 = enc;
        bad_bs1.block_size = 1u;
        bad_bs1.packed_codes.assign(1u, 0u);
        EXPECT_EQ(decode_incoherence_block_f32(bad_bs1).status,
                  IncoherenceStatus::InvalidBlockSize);

        auto bad_dec_mode = enc;
        bad_dec_mode.quant_mode = static_cast<IncoherenceQuantMode>(99u);
        EXPECT_EQ(decode_incoherence_block_f32(bad_dec_mode).status,
                  IncoherenceStatus::InvalidInput);
    }

    // 3. quantize_unrotated_block_f32: overflow fails closed, invalid quant_mode & FP8 env rejected.
    {
        std::vector<float> huge(32u, 1.0e38f);
        huge[0] = 3.4e38f;
        huge[1] = 3.4e38f;
        const auto ovf = quantize_unrotated_block_f32(
            huge.data(), huge.size(), 4u, IncoherenceQuantMode::GaussianLloydMaxCodebook);
        EXPECT_TRUE(!ovf.ok());
        EXPECT_EQ(ovf.status, IncoherenceStatus::InfDetected);
        EXPECT_TRUE(ovf.weights.empty());

        const auto w = make_outlier_spiked_weights(32u);
        const auto bad_m = quantize_unrotated_block_f32(
            w.data(), w.size(), 3u, static_cast<IncoherenceQuantMode>(99u));
        EXPECT_EQ(bad_m.status, IncoherenceStatus::InvalidInput);

        set_env_var(kEnvIncoherenceKvFp8, "1");
        const auto fp8_rej = quantize_unrotated_block_f32(
            w.data(), w.size(), 3u, IncoherenceQuantMode::UniformSymmetric);
        EXPECT_EQ(fp8_rej.status, IncoherenceStatus::Fp8Rejected);
        unset_env_var(kEnvIncoherenceKvFp8);
    }
}

}  // namespace

int main() {
    RUN_TEST(test_dynamic_env_toggle);
    RUN_TEST(test_arch_dispatch_gfx1101_sm86_zen5);
    RUN_TEST(test_exact_compression_ratios_and_footprints);
    RUN_TEST(test_fp8_strict_rejection);
    RUN_TEST(test_fwht_orthonormality_and_outlier_spreading);
    RUN_TEST(test_fwht_3bit_4bit_cuts_mse_over_2x_on_outliers);
    RUN_TEST(test_2bit_roundtrip_and_zero_norm_safety);
    RUN_TEST(test_nan_inf_nonpow2_and_corrupted_guards);
    RUN_TEST(test_adversarial_regressions);

    std::cout << "incoherence_block_dequant_plan_test: passed=" << g_tests_passed
              << " failed=" << g_tests_failed << "\n";
    return (g_tests_failed == 0) ? 0 : 1;
}
