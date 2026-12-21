// Wave s11p33: Cross-Engine Golden Numerical Quality & Integrity Test Suite.
// Standalone C++20 host verification (ASan/UBSan clean, -Wall -Wextra -Werror).
// Auto-discovered by tools/run_hardware_free_sanitizers.sh.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#include "engine/src/core/kv_disk_quality.hpp"
#include "engine/src/core/numerical_quality_contract.hpp"
#include "engine/src/core/verify_logprob_rows.hpp"
#include "engine/src/kernels/hip/gdn_numerical_guard_gfx1101.hpp"
#include "engine/src/kernels/hip/gfx1101_fused_qknorm_rope_kvquant.cuh"
#include "engine/src/kernels/hip/swift_w11_vec4_moe_combine_gfx1101.hpp"
#include "engine/src/glimmer/glimmer_dflash2_speculative.hpp"
#include "engine/src/glimmer/glimmer_gpu_sampler.hpp"
#include "engine/src/glimmer/glimmer_q8_1_quant_fast.hpp"
#include "engine/src/glimmer/glimmer_quant_dequant.hpp"
#include "engine/src/glimmer/glimmer_turboquant_kv.hpp"

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

int main() {
    using namespace strata::core::quality;
    using namespace strata::kernels;
    using namespace strata::kernels::gdn_num;

    // 1. Track 1: Softmax exp & safe division NaN/Inf immunity + Neumaier long-ctx drift
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        CHECK(safe_softmax_exp_f32(qnan) == 0.0f, "NaN diff must yield 0");
        CHECK(safe_softmax_exp_f32(inf) == 1.0f, "+Inf diff must clamp to 1");
        CHECK(safe_softmax_exp_f32(-inf) == 0.0f, "-Inf diff must yield 0");
        CHECK(safe_softmax_exp_f32(120.0f) == 1.0f, "positive finite diff must clamp to 1");
        CHECK(safe_softmax_exp_f32(-200.0f) == 0.0f, "underflow diff must flush to 0");
        CHECK(safe_softmax_norm_f32(inf, 1.0f) == 0.0f, "Inf numerator must return 0");
        CHECK(safe_softmax_norm_f32(1.0f, 0.0f) == 0.0f, "0 denom must return 0");

        float sum_n = 0.0f, comp_n = 0.0f;
        float sum_raw = 0.0f;
        double sum_ref = 0.0;
        neumaier_fma_f32(sum_n, comp_n, 1.0f, 1.0f);
        sum_raw += 1.0f;
        sum_ref += 1.0;
        for (int i = 0; i < 16384; ++i) {
            neumaier_fma_f32(sum_n, comp_n, 1e-6f, 1.0f);
            sum_raw += 1e-6f;
            sum_ref += 1e-6;
        }
        const double err_neumaier = std::fabs(static_cast<double>(sum_n + comp_n) - sum_ref);
        const double err_raw = std::fabs(static_cast<double>(sum_raw) - sum_ref);
        CHECK(err_neumaier <= err_raw && err_neumaier < kQsaNeumaierMaxDrift1M,
              "Neumaier 16k-chunk merge must cut accumulation drift");
        std::printf("[Track 1] QSA Softmax/Neumaier PASS (err_neumaier=%.3e vs raw=%.3e)\n",
                    err_neumaier, err_raw);
    }

    // 2. Track 2: RoPE 1M-token phase precision & QK-Norm overflow/subnormal immunity
    {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        double max_phase_err = 0.0;
        double max_ortho_err = 0.0;
        for (int pair = 0; pair < 64; ++pair) {
            float c = 0.0f, s = 0.0f;
            rope_cs_f64_reduced(1000000, pair, 128, 10000.0, 1.0, 0.0, 0.0, 0.0, 1.0, c, s);
            const double inv = std::pow(10000.0, -2.0 * static_cast<double>(pair) / 128.0);
            const double exact_theta = 1000000.0 * inv;
            const double c_ref = std::cos(exact_theta);
            const double s_ref = std::sin(exact_theta);
            const double err = std::hypot(static_cast<double>(c) - c_ref, static_cast<double>(s) - s_ref);
            if (err > max_phase_err) max_phase_err = err;
            const double ortho = std::fabs(static_cast<double>(c) * c + static_cast<double>(s) * s - 1.0);
            if (ortho > max_ortho_err) max_ortho_err = ortho;
            (void)kTwoPi;
        }
        CHECK(max_phase_err < kRopeMaxPhaseErr1M, "RoPE 1M phase error must be < 1e-6 rad");
        CHECK(max_ortho_err < 2.5e-7, "RoPE orthogonality error must be < 2.5e-7");

        // Overflow-regime QK-Norm (x ~ 1e20)
        float big[128], out_big[128];
        for (int i = 0; i < 128; ++i) big[i] = 1.0e20f;
        strata::kernels::hip_fused_t7::host_qknorm_hd128(big, nullptr, 1e-6f, out_big);
        for (int i = 0; i < 128; ++i) {
            CHECK(std::isfinite(out_big[i]) && std::fabs(out_big[i] - 1.0f) < 1e-5f,
                  "amax-scaled QK-Norm must survive 1e20 overflow regime");
        }
        std::printf("[Track 2] RoPE-1M & QK-Norm PASS (max_phase_err=%.3e rad, max_ortho=%.3e)\n",
                    max_phase_err, max_ortho_err);
    }

    // 3. Track 3: GDN contractive decay & NaN/0*Inf immunity
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        CHECK(safe_gdn_decay(50.0f) == 1.0f, "positive log-gate must clamp to contractive 1.0");
        CHECK(safe_gdn_decay(qnan) == 0.0f, "NaN log-gate must return 0");
        CHECK(safe_gdn_decay(-100.0f) == 0.0f || safe_gdn_decay(-100.0f) >= 0.0f, "underflow safe");
        const float lg = safe_gdn_log_gate(-1e30f, 0.0f, 100.0f);
        CHECK(std::isfinite(lg) && lg <= 0.0f, "a_log=100 * softplus(-1e30) must not produce NaN");
        CHECK(safe_rsqrt_norm(qnan, 1e-6f) == 0.0f, "NaN sum-sq must not trigger fmaxf(NaN, floor)");
        CHECK(safe_silu_f32(-inf) == 0.0f, "SiLU(-Inf) must be 0 without -Inf/+Inf NaN");
        CHECK(sanitize_state_elem(1e20f) == kGdnStateElemCap, "state elem cap enforced");

        // 10,000-step near-zero decay drift vs FP64 reference
        double s64 = 1.0;
        float s32 = 1.0f;
        const float g_step = -1e-4f;
        for (int t = 0; t < 10000; ++t) {
            s64 *= std::exp(static_cast<double>(g_step));
            s32 *= safe_gdn_decay(g_step);
        }
        const double drift = std::fabs(static_cast<double>(s32) - s64) / s64;
        CHECK(drift < 5e-4, "10k-step GDN decay drift must stay < 5e-4");
        std::printf("[Track 3] GDN Contractive Decay PASS (10k-step rel_drift=%.3e)\n", drift);
    }

    // 4. Track 4: MoE Combine NaN-safe sigmoid & sign-preserving FP16 saturation
    {
        using namespace strata::kernels::swift_w11_vec4_moe_combine;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        CHECK(rdna3_sigmoid_f32(qnan) == 0.0f, "NaN sigmoid must return 0");
        CHECK(rdna3_sigmoid_f32(inf) == 1.0f, "+Inf sigmoid must return 1");
        CHECK(rdna3_sigmoid_f32(-inf) == 0.0f, "-Inf sigmoid must return 0");
        CHECK(fp32_to_fp16_rne_safe(inf) == 0x7BFFu, "+Inf must saturate to +65504 (0x7BFF)");
        CHECK(fp32_to_fp16_rne_safe(-inf) == 0xFBFFu, "-Inf must saturate to -65504 (0xFBFF)");
        CHECK(fp32_to_fp16_rne_safe(qnan) == 0u, "NaN must map to +0");
        std::printf("[Track 4] MoE Router/Combine Safety PASS\n");
    }

    // 5. Track 5: Q8_1 scalar RNE parity & FP16 RNE rounding
    {
        using namespace strata::glimmer::q8_fast;
        alignas(32) float x[32];
        for (int i = 0; i < 32; ++i) x[i] = static_cast<float>(i - 16) * 0.5f;
        uint8_t blk_scalar[36]{};
        strata::glimmer::q8_fast::detail::quantize_block_q8_1_scalar(x, blk_scalar);
        uint16_t d_bits = 0, s_bits = 0;
        std::memcpy(&d_bits, blk_scalar, 2);
        std::memcpy(&s_bits, blk_scalar + 2, 2);
        CHECK(d_bits != 0 && std::isfinite(fp16_to_fp32_safe(s_bits)), "Q8_1 scalar RNE valid");

        // Glimmer FP32->FP16 RNE check (1.0 + 3/4 ULP should round UP to 0x3C01, not truncate to 0x3C00)
        const float up_val = 1.0f + 0.000732421875f;  // 1.0 + 3 * 2^-12
        CHECK(strata::glimmer::quant::fp32_to_fp16_safe(up_val) == 0x3C01u,
              "glimmer fp32_to_fp16_safe must round-to-nearest-even (0x3C01)");
        std::printf("[Track 5] Q8_1 & FP16 RNE Parity PASS\n");
    }

    // 6. Track 6: Sampler NaN temperature guard & logprob Neumaier precision
    {
        strata::glimmer::gpu_sampler::DeviceSamplerParams sp{};
        sp.temperature = std::numeric_limits<float>::quiet_NaN();
        CHECK(sp.is_greedy(), "NaN temperature must route safely to greedy");
        CHECK(strata::glimmer::gpu_sampler::detail::sanitize_logit(sp.temperature) == -1.0e30f,
              "host sanitize_logit must match device sentinel -1e30f");

        std::vector<float> logits(4096, 0.0f);
        logits[0] = 50.0f;
        const auto sums = strata::core::detail::logprob_ordered_sums(logits.data(), 4096, 50.0, 0);
        CHECK(std::isfinite(sums.sum) && std::isfinite(sums.without) && sums.without > 0.0,
              "Neumaier logprob_ordered_sums must stay finite");
        std::printf("[Track 6] Sampler & Logprob Precision PASS\n");
    }

    // 7. Track 7: Speculative Decoding Exact Lossless Marginal Preservation
    {
        const double p[4] = {0.4, 0.3, 0.2, 0.1};
        const double q[4] = {0.1, 0.5, 0.4, 0.0};  // q[3] == 0!
        CHECK(exact_spec_accept_prob_f64(p[3], q[3]) == 0.0, "q==0 must never be accepted");
        double accept_mass = 0.0;
        double z_res = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double a = exact_spec_accept_prob_f64(p[i], q[i]);
            accept_mass += q[i] * a;
            if (p[i] > q[i]) z_res += (p[i] - q[i]);
        }
        const double rej = 1.0 - accept_mass;
        double tvd = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double a = exact_spec_accept_prob_f64(p[i], q[i]);
            const double r = (p[i] > q[i]) ? ((p[i] - q[i]) / z_res) : 0.0;
            const double marginal = q[i] * a + rej * r;
            tvd += 0.5 * std::fabs(marginal - p[i]);
        }
        CHECK(tvd < kSpecVerifyMaxTvd, "exact rejection sampling TVD must be < 1e-12");
        std::printf("[Track 7] Speculative Exact Marginal PASS (TVD=%.3e)\n", tvd);
    }

    // 8. Track 8: KV Disk WHT-32 + MSE-Optimal Clipping & Sink+Tail Protection
    {
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 12.0f);
        int8_t v_in[2048];
        for (int i = 0; i < 2048; ++i) {
            float val = nd(rng);
            if (i % 32 == 0) val = (i % 64 == 0) ? 125.0f : -125.0f;  // heavy-tailed outliers
            v_in[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(val)), -127, 127));
        }
        uint8_t v_packed[kKvDiskV4CodeBytes];
        KvDiskV4GroupMeta metas[kKvDiskV4GroupsPerBlock];
        int8_t v_dec[2048];
        kv_disk_encode_v4_wht_asym(v_in, v_packed, metas);
        kv_disk_decode_v4_wht_asym(v_packed, metas, v_dec);

        // Compare against plain unrotated symmetric Q4
        double mse_wht32 = 0.0, mse_plain = 0.0;
        for (int g = 0; g < 64; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(static_cast<float>(v_in[g * 32 + i])));
            const float step = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                const double orig = static_cast<double>(v_in[g * 32 + i]);
                const double e_wht = orig - static_cast<double>(v_dec[g * 32 + i]);
                mse_wht32 += e_wht * e_wht;
                const int pq = (step > 0.0f) ? std::clamp(static_cast<int>(std::lrintf(static_cast<float>(orig) / step)), -7, 7) : 0;
                const double e_plain = orig - static_cast<double>(pq) * static_cast<double>(step);
                mse_plain += e_plain * e_plain;
            }
        }
        const double rmse_wht32 = std::sqrt(mse_wht32 / 2048.0);
        const double rmse_plain = std::sqrt(mse_plain / 2048.0);
        CHECK(rmse_wht32 < rmse_plain * 0.30, "WHT-32 + MSE clip must beat plain Q4 by >3.3x");

        // Sink + Tail protection boundary checks
        CHECK(kv_disk_is_protected_block(0, 100, 4, 32), "sink block 0 protected");
        CHECK(kv_disk_is_protected_block(3, 100, 4, 32), "sink block 3 protected");
        CHECK(!kv_disk_is_protected_block(4, 100, 4, 32), "middle cold block 4 compressed");
        CHECK(!kv_disk_is_protected_block(67, 100, 4, 32), "block 67 compressed");
        CHECK(kv_disk_is_protected_block(68, 100, 4, 32), "recent tail block 68 protected");
        CHECK(kv_disk_is_protected_block(99, 100, 4, 32), "latest block 99 protected");
        std::printf("[Track 8] KV Disk WHT-32+MSE Clip PASS (rmse=%.3f vs plain_q4=%.3f, %.2fx better)\n",
                    rmse_wht32, rmse_plain, rmse_plain / rmse_wht32);
    }

    // 9. Track 9: Glimmer TurboQuant QJL unit-sphere norm bound
    {
        using namespace strata::glimmer::turboquant;
        std::mt19937 rng(123);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        float x[128], dec[128];
        double norm_sq = 0.0;
        for (int i = 0; i < 128; ++i) {
            x[i] = nd(rng);
            norm_sq += static_cast<double>(x[i]) * x[i];
        }
        const double x_norm = std::sqrt(norm_sq);
        BlockTurbo3_0 blk{};
        quantize_turbo3_0(x, blk);
        dequantize_turbo3_0(blk, dec, true);
        double dec_norm_sq = 0.0;
        for (int i = 0; i < 128; ++i) {
            CHECK(std::isfinite(dec[i]), "TurboQuant output must be finite");
            dec_norm_sq += static_cast<double>(dec[i]) * dec[i];
        }
        const double ratio = std::sqrt(dec_norm_sq) / x_norm;
        CHECK(ratio <= 1.01, "TurboQuant QJL unit-sphere clamp must prevent sqrt(pi/2) norm inflation");
        std::printf("[Track 9] Glimmer TurboQuant QJL Norm PASS (norm_ratio=%.4f)\n", ratio);
    }

    std::printf("ALL_S11P33_QUALITY_SUITES_PASS\n");
    return 0;
}
